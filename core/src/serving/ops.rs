//! The transitions of [`Serving`]: each input in terms of the three machines' inputs, and their
//! outputs in terms of the effects the backend performs.
//!
//! Every transition keeps [`Serving::spec_inv`]: each machine's invariant and the agreements
//! between them (`links.rs`). A machine's input is given only once `Serving` checked, on the
//! state it reads, that the machine takes it (its guard), or, for a `Contexts` input whose
//! refusal is possible, once it read the machine's state after it; what a refused input would
//! have left unaligned is undone by an input the machine always takes (`Withdraw`, `Discard`).

// `verus!` expands a destructuring `let` into explicit field patterns.
#![allow(non_shorthand_field_patterns)]

use core::num::NonZeroU32;

use vstd::prelude::*;

use super::Map;
#[cfg(verus_keep_ghost)]
use super::frames::*;
#[cfg(verus_keep_ghost)]
use super::links::*;
use super::*;
use crate::contexts::Request as CtxRequest;
#[cfg(verus_keep_ghost)]
use crate::contexts::{
    commit_rest, decls_view, spec_add_request, spec_admit, spec_commit, spec_demote, spec_dev_n,
    spec_dev_rec, spec_discard, spec_discard_enabled, spec_fault, spec_fault_enabled, spec_forget,
    spec_forget_enabled, spec_forward, spec_import, spec_import_enabled, spec_keep_tail,
    spec_learned, spec_load, spec_move, spec_pick, spec_pick_enabled, spec_placed,
    spec_placed_count, spec_preempt, spec_ran_count, spec_reclaim, spec_replace,
    spec_replace_enabled, spec_reserve, spec_same_record, spec_short, spec_store, spec_stutter,
    spec_tier_learned, spec_trim, spec_upper, spec_withdraw, spec_withdraw_enabled,
};
use crate::decision::{Candidates, Pick};
use crate::requests::RequestRecord;
#[cfg(verus_keep_ghost)]
use crate::requests::{
    ActiveStep, other_records_unchanged, rec_tla_eq, spec_in_flight_sum, spec_take,
};
use crate::scheduler::Work;

verus! {

/// What `Contexts` gave for one input of `Serving`, beyond the effects already queued.
pub(crate) struct Drained {
    /// The reservations picked: `(base, top, reserve)`.
    pub(crate) picked: Vec<(usize, usize, Vec<(usize, usize)>)>,
    /// Whether a shared block was reclaimed or demoted.
    pub(crate) reclaimed: bool,
    /// The cells a `Withdrawn` left unreleased (`dropped`): only a reservation the pool had not
    /// placed reserved them.
    pub(crate) dropped: Vec<(usize, usize)>,
}

/// `post` agrees with `pre` on everything the agreements read.
pub(crate) open spec fn spec_same_links(pre: Serving, post: Serving) -> bool {
    &&& post.requests.records_spec() == pre.requests.records_spec()
    &&& post.requests.ranks_spec() == pre.requests.ranks_spec()
    &&& post.requests.engine_alive_spec() == pre.requests.engine_alive_spec()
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
        post.requests.engine_alive_spec() == pre.requests.engine_alive_spec(),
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
            final(self).contexts.ver == old(self).contexts.ver,
            final(self).requests == old(self).requests,
            final(self).scheduler == old(self).scheduler,
            final(self).pending == old(self).pending,
            final(self).aside@ == old(self).aside@,
            final(self).ids == old(self).ids,
    {
        let mut drained = Drained { picked: Vec::new(), reclaimed: false, dropped: Vec::new() };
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
                self.contexts.ver == old(self).contexts.ver,
                self.requests == old(self).requests,
                self.scheduler == old(self).scheduler,
                self.pending == old(self).pending,
                self.aside@ == old(self).aside@,
                self.ids == old(self).ids,
            decreases n - i,
        {
            match self.contexts.take_output() {
                Some(CtxOutput::Admitted { prefix, mapped, live, cloned, .. }) => {
                    self.emit(Output::Map(Map { request: id, slot, group, prefix, blocks: mapped, live, cloned }));
                },
                Some(CtxOutput::Picked { base, top, reserve, .. }) => {
                    drained.picked.push((base, top, reserve));
                },
                Some(CtxOutput::Committed { published, released, .. }) => {
                    // Every block and snapshot the commit took goes to the pool's commit under
                    // its key, duplicates of blocks the group holds included: the pool keeps
                    // whichever copy it still holds, and a duplicate block stays the request's
                    // own. A commit maps nothing, so it never gives up pages the request reads
                    // for a block the pool may no longer hold.
                    if published.len() > 0 {
                        self.emit(Output::Publish(Publish { request: id, slot, group, blocks: published, tokens: None }));
                    }
                    if released.len() > 0 {
                        self.emit(Output::Release(Release { request: id, slot, group, cells: released }));
                    }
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
                Some(CtxOutput::Reclaimed { block, .. }) => {
                    drained.reclaimed = true;
                    self.emit(Output::Reclaim(Reclaim { block, granted: true }));
                },
                Some(CtxOutput::Demoted { block, .. }) => {
                    // The block's copy is in the tier: its pages in the group may go.
                    drained.reclaimed = true;
                    self.emit(Output::Reclaim(Reclaim { block, granted: true }));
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
}



impl Serving {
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

    /// Sets whether a lending drain holds the request in `slot` for its lend.
    fn set_lend_due(&mut self, slot: usize, due: bool)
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
                &&& b.handoff == a.handoff
            },
    {
        match self.take_entry(slot) {
            Some(mut e) => {
                e.lend_due = due;
                self.put_entry(slot, Some(e));
            },
            None => {},
        }
    }
}

impl Serving {
    // -----------------------------------------------------------------------
    // Questions
    // -----------------------------------------------------------------------

    /// Asks the model what the request in `slot` computes next, when it runs, has no question
    /// open, no reservation waiting, no copy between hosts and no lend a drain holds it for, and
    /// its positions computed or in flight changed since it was last asked.
    fn ask_next(&mut self, slot: usize)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            Self::spec_same_machines(*old(self), *final(self)),
            spec_same_marks(*old(self), *final(self)),
            spec_same_answers(*old(self), *final(self)),
            forall|l: Set<int>| old(self).spec_linked(l) ==> #[trigger] final(self).spec_linked(l),
    {
        if slot >= self.entries.len() || slot >= self.contexts.reqs.len() {
            return;
        }
        let (id, prompt, eligible, asked_at) = match &self.entries[slot] {
            Some(e) => {
                let open = e.question.is_some();
                let ended = e.ended.is_some();
                // A request whose withdrawn reservation the pool has not answered takes no step
                // until it does: its next reservation would name the same positions. A request a
                // lending drain holds is asked nothing more ([`Serving::hold`]).
                let free = e.handoff.is_none() && e.unanswered.is_none() && !e.lend_due;
                let eligible = !ended && !e.reserved && !open && free;
                (e.id, e.prompt, eligible, e.asked_at)
            },
            None => return,
        };
        let runs = match self.contexts.reqs[slot].state {
            RequestState::Running => true,
            _ => false,
        };
        if !runs || !eligible {
            return;
        }
        let computed = self.contexts.reqs[slot].n;
        let upper = self.contexts.upper_of(slot);
        let in_flight = if upper >= computed { upper - computed } else { 0 };
        if asked_at.0 == computed && asked_at.1 == in_flight {
            return;
        }
        self.ask(slot, id, prompt);
    }

    /// Asks the model what request `id`, which holds `slot` and stages `prompt` positions,
    /// computes next over its facts now, opening the slot's question.
    fn ask(&mut self, slot: usize, id: RequestId, prompt: usize)
        requires
            old(self).wf(),
            slot < old(self).entries@.len(),
            slot < old(self).contexts.reqs@.len(),
        ensures
            final(self).wf(),
            Self::spec_same_machines(*old(self), *final(self)),
            spec_same_marks(*old(self), *final(self)),
            spec_same_answers(*old(self), *final(self)),
            forall|l: Set<int>| old(self).spec_linked(l) ==> #[trigger] final(self).spec_linked(l),
    {
        let ghost pre = *self;
        let computed = self.contexts.reqs[slot].n;
        let upper = self.contexts.upper_of(slot);
        let in_flight = if upper >= computed { upper - computed } else { 0 };
        let generated = match self.requests.get(id) {
            Some(record) => record.generated.len(),
            None => 0,
        };
        let inputs = copy_inputs(&self.contexts.reqs[slot].inputs);
        let asked = self.question();
        self.emit(Output::Next(Next {
            asked,
            request: id,
            view: RequestView { prompt, computed, in_flight, generated },
            inputs,
        }));
        self.set_question(slot, Some(asked), (computed, in_flight));
        proof {
            assert forall|l: Set<int>| pre.spec_linked(l) implies #[trigger] self.spec_linked(l) by {
                lemma_same_marks(pre, *self, l);
            };
        }
    }

    // -----------------------------------------------------------------------
    // The model's answer
    // -----------------------------------------------------------------------

    fn nexted(&mut self, nexted: Nexted)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
    {
        let ghost pre = *self;
        let Nexted { asked, request, forward } = nexted;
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
        let runs = match self.contexts.reqs[slot].state {
            RequestState::Running => true,
            _ => false,
        };
        let (answers, ended, asked_at, awaits, due) = match &self.entries[slot] {
            Some(e) => {
                let answers = match e.question {
                    Some(q) => q == asked,
                    None => false,
                };
                let ended = e.ended.is_some();
                (answers && e.id == request, ended, e.asked_at, e.unanswered.is_some(), e.lend_due)
            },
            None => (false, true, (0, 0), false, false),
        };
        if !answers || (!ended && !runs) {
            self.refuse();
            proof {
                lemma_same_links(pre, *self, Set::empty());
            }
            return;
        }
        self.set_question(slot, None, asked_at);
        proof {
            lemma_same_marks(pre, *self, Set::empty());
        }
        // A request whose withdrawn reservation the pool has not answered states no positions:
        // it is asked again once the answer arrives, over the functions served then.
        if ended || awaits {
            return;
        }
        proof {
            assert(self.contexts.reqs@[slot as int].state == RequestState::Running);
        }

        // The positions the model stated, within the step bound, the request's length and, for a
        // prompt not yet issued, the prompt: a step stages prompt tokens or continues from the
        // device, never both.
        let pending: u32 = match forward {
            None => 0,
            Some((function, positions)) => {
                let ghost before = *self;
                self.set_function(slot, function);
                proof {
                    lemma_same_marks(before, *self, Set::empty());
                }
                let prompt = match &self.entries[slot] {
                    Some(e) => e.prompt,
                    None => 0,
                };
                let upper = self.contexts.upper_of(slot);
                let room = if upper < self.contexts.max_len { self.contexts.max_len - upper } else { 0 };
                let mut bound = positions as usize;
                if bound > self.contexts.max_bound {
                    bound = self.contexts.max_bound;
                }
                if bound > room {
                    bound = room;
                }
                if upper < prompt && bound > prompt - upper {
                    bound = prompt - upper;
                }
                if bound > u32::MAX as usize {
                    bound = u32::MAX as usize;
                }
                bound as u32
            },
        };
        // A request a lending drain holds computes nothing more here: an answer asked before the
        // drain's deadline states no positions.
        let pending: u32 = if due { 0 } else { pending };

        self.demand(request, pending);
    }

    /// States `pending` positions for the next step of the running request `request` to the
    /// scheduler (its `Demand`), replacing what it held: a request of no pending position is not
    /// a candidate of the step's decision. Changes nothing for any other request.
    fn demand(&mut self, request: RequestId, pending: u32)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
            final(self).entries@ == old(self).entries@,
            final(self).contexts == old(self).contexts,
    {
        let slot = match self.slot_of(request) {
            Some(slot) => slot,
            None => return,
        };
        let live = match &self.entries[slot] {
            Some(e) => e.id == request && e.ended.is_none(),
            None => false,
        };
        let runs = match self.contexts.reqs[slot].state {
            RequestState::Running => true,
            _ => false,
        };
        if !live || !runs {
            return;
        }
        let ghost before = *self;
        self.scheduler.take(SchedInput::Demand { request, pending });
        let ghost taken = self.scheduler;
        let _ = self.drain_scheduler();
        proof {
            crate::scheduler::lemma_sched_step(before.scheduler, taken, SchedInput::Demand { request, pending });
            assert forall|x: RequestId| x != request implies #[trigger] self.spec_scheduled(x) == before.spec_scheduled(x) by {};
            lemma_sched_frame(before, *self, slot as int, request);
            lemma_except(before, Set::empty(), slot as int);
            assert(before.spec_link(slot as int, spec_lag(Set::empty(), slot as int)));
            let e = self.entries@[slot as int].unwrap();
            let r = self.requests.records_spec()[request];
            let c = self.contexts.reqs@[slot as int];
            assert(c.state == RequestState::Running);
            assert(spec_live(r, c, e, before.spec_scheduled(request), 0));
            assert(spec_runs(r, c, e, before.spec_scheduled(request), 0));
            assert(self.spec_scheduled(request) is Some);
            // `Demand` keeps the steps the scheduler counts in flight.
            assert(spec_count(self.spec_scheduled(request)) == spec_count(before.spec_scheduled(request)));
            lemma_runs_recounted(r, c, e, before.spec_scheduled(request), 0, self.spec_scheduled(request), 0);
            assert(spec_runs(r, c, e, self.spec_scheduled(request), 0));
            assert(self.spec_link(slot as int, spec_lag(Set::empty(), slot as int)));
            lemma_conclude(before, *self, slot as int, request, Set::empty());
        }
    }

    // -----------------------------------------------------------------------
    // Shared blocks and the time
    // -----------------------------------------------------------------------

    fn learned(&mut self, learned: Learned)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
    {
        let Learned { group, blocks } = learned;
        let mut blocks = blocks;
        while blocks.len() > 0
            invariant
                self.spec_inv(),
            decreases blocks@.len(),
        {
            let (block, key) = match blocks.pop() {
                Some(b) => b,
                None => break,
            };
            let ghost before = *self;
            self.contexts.take(CtxInput::Learned { group: group as usize, block, key });
            let mut none: Vec<(usize, usize)> = Vec::new();
            let _ = self.drain_contexts(0, 0, group, 0, &mut none);
            proof {
                reveal(spec_learned);
                lemma_same_links(before, *self, Set::empty());
            }
        }
    }

    /// The pool keeps a copy of shared block `block` in the host tier, or (`demote`) evicts it
    /// there: [`Store`] asks for the copy when the layer knows the block and the tier does not
    /// hold its digest. A demotion of a block whose digest the tier holds needs no copy and is
    /// decided at once, as [`Input::Reclaim`] is. Anything else is refused.
    fn store(&mut self, block: usize, demote: bool)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
    {
        let ghost pre = *self;
        let (g, idx) = match self.contexts.find_block(block) {
            Some(found) => found,
            None => {
                if demote {
                    self.emit(Output::Reclaim(Reclaim { block, granted: false }));
                } else {
                    self.refuse();
                }
                proof {
                    lemma_same_links(pre, *self, Set::empty());
                }
                return;
            },
        };
        let digest = *self.contexts.shared[g].key_at(idx);
        if self.contexts.tier_holds(&digest) {
            if demote {
                self.stored(Stored { block, demote: true });
            } else {
                self.refuse();
                proof {
                    lemma_same_links(pre, *self, Set::empty());
                }
            }
            return;
        }
        self.emit(Output::Store(Store { group: g as GroupId, block, digest, demote }));
        proof {
            lemma_same_links(pre, *self, Set::empty());
        }
    }

    /// The pool stored block `block`'s copy in the host tier: the tier counts it from now on
    /// (`Contexts` `Store`), and a demotion evicts the block from its group when no request of
    /// the group holds it ([`Reclaim`], granted or not; `Contexts` `Demote`).
    fn stored(&mut self, stored: Stored)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
    {
        let ghost pre = *self;
        let Stored { block, demote } = stored;
        let mut none: Vec<(usize, usize)> = Vec::new();
        if demote {
            self.contexts.take(CtxInput::Demote { block });
            let drained = self.drain_contexts(0, 0, 0, 0, &mut none);
            if !drained.reclaimed {
                self.emit(Output::Reclaim(Reclaim { block, granted: false }));
            }
            proof {
                reveal(spec_demote);
                lemma_same_links(pre, *self, Set::empty());
            }
        } else {
            let group = match self.contexts.find_block(block) {
                Some((g, _)) => g,
                None => {
                    self.refuse();
                    proof {
                        lemma_same_links(pre, *self, Set::empty());
                    }
                    return;
                },
            };
            self.contexts.take(CtxInput::Store { group, block });
            let _ = self.drain_contexts(0, 0, 0, 0, &mut none);
            proof {
                reveal(spec_store);
                lemma_same_links(pre, *self, Set::empty());
            }
        }
    }

    /// Asks the pool to load the tier's blocks under `digests` that `group` lacks into it
    /// ([`Prefetch`]); none asked when every one is in the group or not in the tier.
    fn prefetch(&mut self, group: GroupId, digests: Vec<Key>)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
    {
        let ghost pre = *self;
        if group as usize >= self.contexts.shared.len() {
            self.refuse();
            proof {
                lemma_same_links(pre, *self, Set::empty());
            }
            return;
        }
        let mut wanted: Vec<Key> = Vec::new();
        let mut i: usize = 0;
        while i < digests.len()
            invariant
                self.wf(),
                *self == pre,
                (group as usize) < self.contexts.shared@.len(),
            decreases digests@.len() - i,
        {
            let x = digests[i];
            if self.contexts.tier_holds(&x) && !self.contexts.shared[group as usize].contains_key(&x) {
                wanted.push(x);
            }
            i += 1;
        }
        if wanted.len() > 0 {
            self.emit(Output::Prefetch(Prefetch { group, digests: wanted }));
        }
        proof {
            lemma_same_links(pre, *self, Set::empty());
        }
    }

    /// The pool loaded tier blocks into a group: `Contexts` takes each (`Load`), which the group
    /// knows from now on; a request waiting for them is admitted then.
    fn loaded(&mut self, loaded: Loaded)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
    {
        let Loaded { request, group, blocks } = loaded;
        let mut blocks = blocks;
        while blocks.len() > 0
            invariant
                self.spec_inv(),
            decreases blocks@.len(),
        {
            let (block, digest) = match blocks.pop() {
                Some(b) => b,
                None => break,
            };
            let ghost before = *self;
            self.contexts.take(CtxInput::Load { group: group as usize, block, digest });
            let mut none: Vec<(usize, usize)> = Vec::new();
            let _ = self.drain_contexts(0, 0, group, 0, &mut none);
            proof {
                reveal(spec_load);
                lemma_same_links(before, *self, Set::empty());
            }
        }
        match request {
            Some(request) => self.admit_waiting(request),
            None => {},
        }
    }

    /// The pool listed the shared blocks it holds in a group for a continuation waiting for
    /// them ([`List`]): `Contexts` learns each block its catalogue does not know, under the
    /// stated digest, context and form of the declaration version in effect (`Learned`; a block
    /// it knows, or an identity it knows, changes nothing), then each block the pool's host tier
    /// holds that its tier does not (`TierLearned`, under the same version; one it holds changes
    /// nothing), and the request is admitted then (or waits for the host tier's blocks that
    /// would let it start deeper, [`Load`]).
    fn listed(&mut self, listed: Listed)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
    {
        let Listed { request, group, blocks, tiered } = listed;
        let mut blocks = blocks;
        while blocks.len() > 0
            invariant
                self.spec_inv(),
            decreases blocks@.len(),
        {
            let (block, digest, ctx, form) = match blocks.pop() {
                Some(b) => b,
                None => break,
            };
            let key = BlockKey::stated(self.contexts.ver, ctx, form, digest);
            let ghost before = *self;
            self.contexts.take(CtxInput::Learned { group: group as usize, block, key });
            let mut none: Vec<(usize, usize)> = Vec::new();
            let _ = self.drain_contexts(0, 0, group, 0, &mut none);
            proof {
                reveal(spec_learned);
                lemma_same_links(before, *self, Set::empty());
            }
        }
        let mut tiered = tiered;
        while tiered.len() > 0
            invariant
                self.spec_inv(),
            decreases tiered@.len(),
        {
            let (digest, ctx, form) = match tiered.pop() {
                Some(t) => t,
                None => break,
            };
            let key = BlockKey::stated(self.contexts.ver, ctx, form, digest);
            let ghost before = *self;
            self.contexts.take(CtxInput::TierLearned { key });
            let mut none: Vec<(usize, usize)> = Vec::new();
            let _ = self.drain_contexts(0, 0, group, 0, &mut none);
            proof {
                reveal(spec_tier_learned);
                lemma_same_links(before, *self, Set::empty());
            }
        }
        self.resume(request);
    }

    fn reclaim(&mut self, block: usize)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
    {
        let ghost pre = *self;
        self.contexts.take(CtxInput::Reclaim { block });
        let mut none: Vec<(usize, usize)> = Vec::new();
        let drained = self.drain_contexts(0, 0, 0, 0, &mut none);
        if !drained.reclaimed {
            self.emit(Output::Reclaim(Reclaim { block, granted: false }));
        }
        proof {
            reveal(spec_reclaim);
            lemma_same_links(pre, *self, Set::empty());
        }
    }

    fn tick(&mut self, now: u64)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
    {
        let ghost pre = *self;
        self.scheduler.take(SchedInput::Tick { now });
        let ghost taken = self.scheduler;
        let _ = self.drain_scheduler();
        proof {
            crate::scheduler::lemma_sched_step(pre.scheduler, taken, SchedInput::Tick { now });
            lemma_same_links(pre, *self, Set::empty());
        }
        let ghost ticked = *self;
        self.now = now;
        proof {
            lemma_same_links(ticked, *self, Set::empty());
        }
        self.evict_due();
    }

    // -----------------------------------------------------------------------
    // The end of a request
    // -----------------------------------------------------------------------

    /// Ends the request in `slot` in every machine for `cause`: `Contexts` discards it,
    /// `Requests` discards its record unless a stop fact ended it, the scheduler drops it and the
    /// pending answer forgets its reservation. It is forgotten at once when no launched row of it
    /// is on the device, else once the last ends.
    fn end(&mut self, slot: usize, cause: End, Ghost(l): Ghost<Set<int>>)
        requires
            old(self).wf(),
            spec_linked_except(*old(self), l, slot as int),
            slot < old(self).entries@.len(),
            slot < old(self).contexts.reqs@.len(),
            old(self).entries@[slot as int] is Some,
            old(self).contexts.reqs@[slot as int].state != RequestState::Free,
            old(self).requests.records_spec().dom().contains(old(self).entries@[slot as int].unwrap().id),
            old(self).ids.map_view().dom().contains(old(self).entries@[slot as int].unwrap().id),
            old(self).ids.map_view()[old(self).entries@[slot as int].unwrap().id] == slot,
        ensures
            final(self).wf(),
            final(self).spec_linked(l.remove(slot as int)),
            final(self).entries@.len() == old(self).entries@.len(),
            forall|s: int| 0 <= s < old(self).entries@.len() && s != slot
                ==> #[trigger] final(self).entries@[s] == old(self).entries@[s],
    {
        let ghost pre = *self;
        let mut e = match self.take_entry(slot) {
            Some(e) => e,
            None => return,
        };
        let id = e.id;
        let ghost taken = *self;
        proof {
            lemma_same_frame(pre, taken, slot as int, id);
        }

        // `Contexts`: the request ends, whatever steps it has in flight.
        let ends = match self.contexts.reqs[slot].state {
            RequestState::Running | RequestState::Waiting => true,
            _ => false,
        };
        if ends {
            let ghost before = *self;
            self.contexts.discard(slot);
            let group = e.group;
            // A copy between hosts still reads or writes the cells, as a launched row does.
            let busy = if e.handoff.is_some() && e.rows < usize::MAX { e.rows + 1 } else { e.rows };
            let _ = self.drain_contexts(id, slot, group, busy, &mut e.deferred);
            proof {
                reveal(spec_discard);
                lemma_ctx_frame(before, *self, slot as int, id);
                lemma_frame_trans(pre, before, *self, slot as int, id);
            }
        }
        proof {
            assert(self.contexts.reqs@[slot as int].state == RequestState::Done);
        }

        // `Requests`: the record ends unless it already did.
        let runs = match self.requests.get(id) {
            Some(record) => match record.state {
                RecordState::Running => true,
                RecordState::Done => false,
            },
            None => false,
        };
        if runs {
            let ghost before = *self;
            self.requests.take(ReqInput::Discard { request: id });
            self.drain_requests(cause);
            proof {
                lemma_req_frame(before, *self, slot as int, id);
                lemma_frame_trans(pre, before, *self, slot as int, id);
            }
        }
        proof {
            assert(self.requests.records_spec()[id].state == RecordState::Done);
        }

        // The scheduler: the request leaves it.
        if self.scheduler.pending(id).is_some() {
            let ghost before = *self;
            self.scheduler.take(SchedInput::Dropped { request: id });
            let ghost taken = self.scheduler;
            let _ = self.drain_scheduler();
            proof {
                crate::scheduler::lemma_sched_step(before.scheduler, taken, SchedInput::Dropped { request: id });
                assert forall|x: RequestId| x != id implies #[trigger] self.spec_scheduled(x) == before.spec_scheduled(x) by {};
                lemma_sched_frame(before, *self, slot as int, id);
                lemma_frame_trans(pre, before, *self, slot as int, id);
            }
        }
        proof {
            assert(!self.scheduler.spec_requests_map().dom().contains(id));
        }

        let reserved = e.reserved;
        e.ended = Some(cause);
        e.question = None;
        let idle = e.rows == 0 && e.handoff.is_none();
        let ghost before = *self;
        self.put_entry(slot, Some(e));
        proof {
            lemma_same_frame(before, *self, slot as int, id);
            lemma_frame_trans(pre, before, *self, slot as int, id);
            assert(self.spec_link(slot as int, 0));
            let l2 = l.remove(slot as int);
            assert(spec_linked_except(pre, l2, slot as int)) by {
                assert forall|s: int| 0 <= s < pre.entries@.len() && s != slot implies
                    #[trigger] pre.spec_link(s, spec_lag(l2, s)) by {
                    assert(pre.spec_link(s, spec_lag(l, s)));
                };
            };
            assert(self.spec_link(slot as int, spec_lag(l2, slot as int)));
            lemma_conclude(pre, *self, slot as int, id, l2);
        }
        if reserved {
            let ghost before = *self;
            self.drop_planned(id);
            proof {
                lemma_same_links(before, *self, l.remove(slot as int));
            }
        }
        if idle {
            self.forget(slot, Ghost(l.remove(slot as int)));
        }
    }

    /// The request in `slot` ended and nothing of it runs on the device: what it released is
    /// released, and its slot, record and execution-cache entry are forgotten.
    fn forget(&mut self, slot: usize, Ghost(l): Ghost<Set<int>>)
        requires
            old(self).wf(),
            old(self).spec_linked(l),
            !l.contains(slot as int),
        ensures
            final(self).wf(),
            final(self).spec_linked(l),
            final(self).entries@.len() == old(self).entries@.len(),
            forall|s: int| 0 <= s < old(self).entries@.len() && s != slot
                ==> #[trigger] final(self).entries@[s] == old(self).entries@[s],
    {
        let ghost pre = *self;
        if slot >= self.entries.len() || slot >= self.contexts.reqs.len() {
            return;
        }
        let forgettable = match &self.entries[slot] {
            Some(e) => match e.ended {
                Some(_) => e.rows == 0 && e.handoff.is_none(),
                None => false,
            },
            None => false,
        };
        if !forgettable {
            return;
        }
        proof {
            assert(pre.spec_link(slot as int, spec_lag(l, slot as int)));
        }
        let e = match self.take_entry(slot) {
            Some(e) => e,
            None => return,
        };
        let Entry { id, group, deferred, .. } = e;
        if deferred.len() > 0 {
            self.emit(Output::Release(Release { request: id, slot, group, cells: deferred }));
        }
        self.contexts.forget(slot);
        let mut none: Vec<(usize, usize)> = Vec::new();
        let _ = self.drain_contexts(id, slot, group, 0, &mut none);
        self.requests.take(ReqInput::Forget { request: id });
        self.drain_requests(End::Failed);
        let _ = self.ids.remove(&id);
        self.emit(Output::Forget(Forget { request: id }));
        proof {
            reveal(spec_forget);
            assert(self.requests.records_spec() == pre.requests.records_spec().remove(id));
            lemma_forgotten(pre, *self, slot as int, id, l);
        }
    }

    /// The pending answer and the rows set aside forget the reservation of `request`. Returns
    /// the positions the model stated for the request's next step when its row was set aside,
    /// which the scheduler no longer holds.
    fn drop_planned(&mut self, request: RequestId) -> (stated: Option<u32>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            spec_same_links(*old(self), *final(self)),
    {
        let _ = self.take_planned(request);
        self.drop_aside(request)
    }

    /// Takes the row of `request` out of the pending answer: its work leaves its batch (a batch
    /// left with no work leaves the answer), and its row leaves the answer's rows; an answer left
    /// with no row is no longer open. Returns the work and the row taken, if the answer held them.
    fn take_planned(&mut self, request: RequestId) -> (res: Option<(Work, Planned)>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            spec_same_links(*old(self), *final(self)),
            final(self).aside@ == old(self).aside@,
            res matches Some((w, p)) ==> w.request == request && p.row.request == request,
    {
        let (batches, planned) = match self.pending.take() {
            Some(p) => p,
            None => return None,
        };
        let mut taken_work: Option<Work> = None;
        let mut kept_batches: Vec<Batch> = Vec::new();
        let mut batches = reversed(batches);
        while batches.len() > 0
            invariant
                taken_work matches Some(w) ==> w.request == request,
            decreases batches@.len(),
        {
            let batch = match batches.pop() {
                Some(b) => b,
                None => break,
            };
            let group = batch.group;
            let mut rest = reversed(batch.work);
            let mut work: Vec<Work> = Vec::new();
            while rest.len() > 0
                invariant
                    taken_work matches Some(w) ==> w.request == request,
                decreases rest@.len(),
            {
                match rest.pop() {
                    Some(w) => {
                        if w.request != request {
                            work.push(w);
                        } else if taken_work.is_none() {
                            taken_work = Some(w);
                        }
                    },
                    None => {},
                }
            }
            if work.len() > 0 {
                kept_batches.push(Batch { group, work });
            }
        }
        let mut taken_row: Option<Planned> = None;
        let mut kept: Vec<Planned> = Vec::new();
        let mut planned = reversed(planned);
        while planned.len() > 0
            invariant
                taken_row matches Some(p) ==> p.row.request == request,
            decreases planned@.len(),
        {
            match planned.pop() {
                Some(p) => {
                    if p.row.request != request {
                        kept.push(p);
                    } else if taken_row.is_none() {
                        taken_row = Some(p);
                    }
                },
                None => {},
            }
        }
        if kept.len() > 0 {
            self.pending = Some((kept_batches, kept));
        }
        match (taken_work, taken_row) {
            (Some(w), Some(p)) => Some((w, p)),
            _ => None,
        }
    }

    /// The rows set aside forget the row of `request`, if they hold it; returns the positions
    /// the model stated for the request's next step when it was set aside.
    fn drop_aside(&mut self, request: RequestId) -> (stated: Option<u32>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            spec_same_links(*old(self), *final(self)),
            final(self).pending == old(self).pending,
    {
        let mut stated: Option<u32> = None;
        let mut kept: Vec<(Work, Planned, u32)> = Vec::new();
        let mut held: Vec<(Work, Planned, u32)> = Vec::new();
        core::mem::swap(&mut held, &mut self.aside);
        let mut aside = reversed(held);
        while aside.len() > 0
            decreases aside@.len(),
        {
            match aside.pop() {
                Some(row) => {
                    if row.1.row.request != request {
                        kept.push(row);
                    } else {
                        stated = Some(row.2);
                    }
                },
                None => {},
            }
        }
        self.aside = kept;
        stated
    }

    fn cancelled(&mut self, request: RequestId)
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
        let running = match &self.entries[slot] {
            Some(e) => e.ended.is_none(),
            None => false,
        };
        if !running {
            self.refuse();
            proof {
                lemma_same_links(pre, *self, Set::empty());
            }
            return;
        }
        proof {
            assert(pre.spec_link(slot as int, spec_lag(Set::empty(), slot as int)));
            lemma_except(pre, Set::empty(), slot as int);
            assert(Set::<int>::empty().remove(slot as int) =~= Set::<int>::empty());
        }
        self.end(slot, End::Cancelled, Ghost(Set::empty()));
    }
}

impl Serving {
    // -----------------------------------------------------------------------
    // P/D disaggregation: lending and importing a request's positions
    // -----------------------------------------------------------------------

    /// The lender's side: the running request `request`, with no step in flight, no reservation
    /// and no row on the device, lends its committed positions to the host that continues it
    /// ([`Lend`]). It leaves the scheduler and an open question about it is answered by nothing;
    /// no step of it runs and none of its cells is released until the copy ends
    /// ([`Input::Lent`]). Any other request is refused. A request a lending drain holds lends
    /// for the drain ([`Lend::drains`]).
    fn lend(&mut self, request: RequestId)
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
            Some(e) => e.id == request && !e.reserved && e.rows == 0 && e.ended.is_none() && e.handoff.is_none()
                && e.unanswered.is_none(),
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

        // The scheduler: the request leaves it; nothing of it is decided here any more.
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

        let group = e.group;
        let through = self.contexts.reqs[slot].n;
        let drain = e.lend_due;
        e.question = None;
        e.asked_at = (usize::MAX, usize::MAX);
        e.handoff = Some(Handoff::Lend);
        let ghost before = *self;
        self.put_entry(slot, Some(e));
        proof {
            lemma_same_frame(before, *self, slot as int, request);
            lemma_frame_trans(pre, before, *self, slot as int, request);
            let r = self.requests.records_spec()[request];
            let c = self.contexts.reqs@[slot as int];
            assert(c == pre.contexts.reqs@[slot as int]);
            assert(spec_runs(r, c, self.entries@[slot as int].unwrap(), self.spec_scheduled(request), 0));
            assert(self.spec_link(slot as int, spec_lag(Set::empty(), slot as int)));
            lemma_conclude(pre, *self, slot as int, request, Set::empty());
        }
        let ghost lent = *self;
        self.emit(Output::Lend(Lend { request, slot, group, through, drain }));
        proof {
            lemma_same_links(lent, *self, Set::empty());
        }
    }

    /// The end of a [`Lend`]: the cells it read may be released. When the other host took its
    /// copy the request ends here ([`End::Handed`]); when it took none the request runs on here,
    /// unless a drain lent it: it leaves then as the drain evicts ([`End::Evicted`]), with no
    /// tail, and is computed again where it continues. A request that ended while its positions
    /// were copied is forgotten now.
    fn lent(&mut self, lent: Lent)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
    {
        let ghost pre = *self;
        let Lent { request, slot, taken } = lent;
        if slot >= self.entries.len() || slot >= self.contexts.reqs.len() {
            self.refuse();
            proof {
                lemma_same_links(pre, *self, Set::empty());
            }
            return;
        }
        let (ours, ended, due) = match &self.entries[slot] {
            Some(e) => (e.id == request && matches!(e.handoff, Some(Handoff::Lend)), e.ended.is_some(), e.lend_due),
            None => (false, false, false),
        };
        if !ours {
            self.refuse();
            proof {
                lemma_same_links(pre, *self, Set::empty());
            }
            return;
        }
        self.set_handoff(slot, None);
        proof {
            lemma_same_marks(pre, *self, Set::empty());
        }
        if ended {
            self.forget(slot, Ghost(Set::empty()));
            return;
        }
        if taken || due {
            proof {
                assert(self.spec_link(slot as int, spec_lag(Set::empty(), slot as int)));
                lemma_except(*self, Set::empty(), slot as int);
                assert(Set::<int>::empty().remove(slot as int) =~= Set::<int>::empty());
            }
            let cause = if taken { End::Handed } else { End::Evicted };
            self.end(slot, cause, Ghost(Set::empty()));
        } else {
            self.ask_next(slot);
        }
    }

    /// The borrower's side, at the arrival of the request in `slot`: it imports the positions
    /// past the prefix it maps through `through`, which another host computed, as one step of
    /// its own (`Contexts` `Import`), placed and filled by the pool ([`Import`]); the model is
    /// asked nothing about it until the copy ends ([`Input::Imported`]). With nothing to import
    /// (it maps them all) the model is asked for its next step.
    fn start_import(&mut self, slot: usize, through: usize)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
    {
        let ghost pre = *self;
        if slot >= self.entries.len() || slot >= self.contexts.reqs.len() {
            return;
        }
        let (request, group, rows, free) = match &self.entries[slot] {
            Some(e) => (e.id, e.group, e.rows, !e.reserved && e.ended.is_none() && e.handoff.is_none() && e.unanswered.is_none()),
            None => return,
        };
        let runs = match self.contexts.reqs[slot].state {
            RequestState::Running => true,
            _ => false,
        };
        let held = match self.slot_of(request) {
            Some(s) => s == slot,
            None => false,
        };
        if !free || !runs || !held || self.contexts.reqs[slot].steps.len() > 0
            || through <= self.contexts.reqs[slot].n || through > self.contexts.reqs[slot].rec.len()
        {
            self.ask_next(slot);
            return;
        }
        let ghost before = *self;
        proof {
            assert(spec_import_enabled(self.contexts, slot, through));
            assert(before.spec_link(slot as int, spec_lag(Set::empty(), slot as int)));
            lemma_except(before, Set::empty(), slot as int);
        }
        let n = self.contexts.reqs[slot].n;
        self.contexts.import(slot, through);
        let mut none: Vec<(usize, usize)> = Vec::new();
        let mut drained = self.drain_contexts(request, slot, group, 0, &mut none);
        let ghost imported = *self;
        self.set_marks(slot, true, rows);
        let ghost marked = *self;
        self.set_handoff(slot, Some(Handoff::Import));
        proof {
            reveal(spec_reserve);
            lemma_ctx_frame(before, imported, slot as int, request);
            lemma_same_frame(imported, marked, slot as int, request);
            lemma_same_frame(marked, *self, slot as int, request);
            lemma_frame_trans(before, imported, marked, slot as int, request);
            lemma_frame_trans(before, marked, *self, slot as int, request);
            let r = self.requests.records_spec()[request];
            let c0 = before.contexts.reqs@[slot as int];
            let c = self.contexts.reqs@[slot as int];
            assert(c0.state == RequestState::Running);
            assert(r == before.requests.records_spec()[request]);
            assert(spec_runs(r, c0, before.entries@[slot as int].unwrap(), before.spec_scheduled(request), 0));
            assert(r.steps@.len() == 0);
            assert(c.steps@.len() == 1);
            assert(!c.steps@.last().forwarded);
            assert(self.spec_link(slot as int, spec_lag(Set::empty(), slot as int)));
            lemma_conclude(before, *self, slot as int, request, Set::empty());
        }
        let ghost reserved = *self;
        match drained.picked.pop() {
            Some((base, top, reserve)) => {
                self.emit(Output::Import(Import { request, slot, group, base, top, reserve }));
            },
            None => {
                self.emit(Output::Import(Import { request, slot, group, base: n, top: through, reserve: Vec::new() }));
            },
        }
        proof {
            lemma_same_links(reserved, *self, Set::empty());
        }
    }

    /// The end of an [`Import`]. With the other host's tokens, the import's step lands as a row
    /// of the request does: `Contexts` places it, records what the other host computed and
    /// commits it, publishing the blocks and snapshots it filled under the layer's own keys
    /// ([`Publish`]); `Requests` takes the same step, commits its positions and records the
    /// tokens, which reach the client ([`Emit`]). When the copy failed, the reservation is
    /// dropped and the request computes those positions here; the pool entered none of the
    /// import's blocks in the owner's table, so nothing of the reservation is released. A request that ended
    /// while its positions were copied is forgotten now.
    fn imported(&mut self, imported: Imported)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
    {
        let ghost pre = *self;
        let Imported { request, slot, top, tokens } = imported;
        if slot >= self.entries.len() || slot >= self.contexts.reqs.len() {
            self.refuse();
            proof {
                lemma_same_links(pre, *self, Set::empty());
            }
            return;
        }
        proof {
            // An end of the request leaves every agreement in force.
            assert(Set::<int>::empty().remove(slot as int) =~= Set::<int>::empty());
        }
        let (ours, ended, group, rows) = match &self.entries[slot] {
            Some(e) => (e.id == request && matches!(e.handoff, Some(Handoff::Import)), e.ended.is_some(), e.group, e.rows),
            None => (false, false, 0, 0),
        };
        if !ours {
            self.refuse();
            proof {
                lemma_same_links(pre, *self, Set::empty());
            }
            return;
        }
        if ended {
            self.set_handoff(slot, None);
            proof {
                lemma_same_marks(pre, *self, Set::empty());
            }
            self.forget(slot, Ghost(Set::empty()));
            return;
        }

        // The import's step is the request's only one, unplaced, and the scheduler holds none.
        let held = match self.slot_of(request) {
            Some(s) => s == slot,
            None => false,
        };
        let steps = &self.contexts.reqs[slot].steps;
        let shaped = steps.len() == 1 && !steps[0].placed && !steps[0].forwarded && steps[0].asked == top;
        let runs = match self.contexts.reqs[slot].state {
            RequestState::Running => true,
            _ => false,
        };
        let launches = match self.requests.get(request) {
            Some(record) => record.steps.len() == 0 && record.steps.len() < self.requests.max_in_flight()
                && record.rec_pos <= usize::MAX - top,
            None => false,
        };
        if !held || !shaped || !runs || !launches || rows != 0 || self.scheduler.pending(request).is_some() {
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
        let ghost c0 = pre.contexts.reqs@[slot as int];
        let ghost r0 = pre.requests.records_spec()[request];
        let ghost e0 = pre.entries@[slot as int].unwrap();
        proof {
            assert(spec_runs(r0, c0, e0, pre.spec_scheduled(request), 0));
            assert(pre.spec_scheduled(request) is None);
            assert(r0.steps@.len() == 0);
        }

        let tokens = match tokens {
            Some(tokens) => tokens,
            None => {
                // The copy failed: the reservation is dropped, and the request computes the
                // positions here from those it maps.
                let ghost before = *self;
                self.contexts.short(slot);
                let mut none: Vec<(usize, usize)> = Vec::new();
                let _ = self.drain_contexts(request, slot, group, 0, &mut none);
                let ghost shorted = *self;
                proof {
                    reveal(spec_short);
                    lemma_ctx_frame(before, shorted, slot as int, request);
                    lemma_frame_trans(pre, before, shorted, slot as int, request);
                }
                if self.contexts.reqs[slot].steps.len() > 0 {
                    // `Contexts` kept the reservation: the request cannot go on.
                    self.set_marks(slot, false, 0);
                    self.set_handoff(slot, None);
                    self.end_framed(slot, End::Failed, Ghost(pre), Ghost(Set::empty()), Ghost(request));
                    return;
                }
                self.set_marks(slot, false, 0);
                let ghost marked = *self;
                self.set_handoff(slot, None);
                proof {
                    lemma_same_frame(shorted, marked, slot as int, request);
                    lemma_same_frame(marked, *self, slot as int, request);
                    lemma_frame_trans(before, shorted, marked, slot as int, request);
                    lemma_frame_trans(before, marked, *self, slot as int, request);
                    let r = self.requests.records_spec()[request];
                    let c = self.contexts.reqs@[slot as int];
                    assert(r == r0);
                    assert(c.state == RequestState::Running);
                    assert(c.n == c0.n);
                    assert(c.rec@ == c0.rec@);
                    assert(c.steps@.len() == 0);
                    assert(spec_runs(r, c, self.entries@[slot as int].unwrap(), self.spec_scheduled(request), 0));
                    assert(self.spec_link(slot as int, spec_lag(Set::empty(), slot as int)));
                    lemma_conclude(pre, *self, slot as int, request, Set::empty());
                }
                self.ask_next(slot);
                return;
            },
        };

        // `Contexts`: the pool placed the import's reservation.
        let ghost before = *self;
        self.contexts.take(CtxInput::Placed { request: slot, through: top });
        let mut none: Vec<(usize, usize)> = Vec::new();
        let _ = self.drain_contexts(request, slot, group, 0, &mut none);
        let ghost placed = *self;
        proof {
            reveal(spec_placed);
            lemma_ctx_frame(before, placed, slot as int, request);
        }
        let ok = self.contexts.reqs[slot].steps.len() == 1 && self.contexts.reqs[slot].steps[0].placed;
        if !ok {
            proof {
                lemma_frame_trans(pre, before, placed, slot as int, request);
            }
            self.set_marks(slot, false, 0);
            self.set_handoff(slot, None);
            self.end_framed(slot, End::Failed, Ghost(pre), Ghost(Set::empty()), Ghost(request));
            return;
        }
        let ghost c1 = self.contexts.reqs@[slot as int];
        proof {
            reveal(spec_placed);
            assert(c1.state == RequestState::Running);
            assert(c1.n == c0.n);
            assert(c1.rec@ == c0.rec@);
            assert(!c1.steps@[0].forwarded);
            lemma_none_ran(c1.steps@);
        }

        // `Requests`: the import is the request's step, launched as a row's is.
        let bound = self.contexts.reqs[slot].steps[0].bound;
        self.requests.take(ReqInput::Launch { request, bound });
        self.drain_requests(End::Failed);
        let ghost launched = *self;
        proof {
            lemma_req_frame(placed, launched, slot as int, request);
            lemma_frame_trans(pre, before, placed, slot as int, request);
            lemma_frame_trans(pre, placed, launched, slot as int, request);
        }
        let in_flight = match self.requests.get(request) {
            Some(record) => record.steps.len() == 1,
            None => false,
        };
        if !in_flight {
            self.set_marks(slot, false, 0);
            self.set_handoff(slot, None);
            self.end_framed(slot, End::Failed, Ghost(pre), Ghost(Set::empty()), Ghost(request));
            return;
        }
        let ghost r1 = self.requests.records_spec()[request];
        proof {
            assert(r1.state == RecordState::Running);
            assert(r1.mounted);
            assert(r1.rec_pos == r0.rec_pos);
            assert(r1.prompt@ == r0.prompt@);
            assert(r1.generated@ == r0.generated@);
            assert(!r1.steps@[0].context_committed);
            assert(r1.steps@[0].ranks_done.set_view() =~= Set::<u32>::empty());
            assert(r0.rec_pos == c0.n);
        }

        // `Contexts`: what the other host computed lands, publishing what it filled.
        let landed = self.land_row(slot, request, group, 0, &tokens, Ghost(pre), Ghost(c1));
        let (n, m, length) = match landed {
            Some(landed) => landed,
            None => {
                self.set_marks(slot, false, 0);
                self.set_handoff(slot, None);
                self.end_framed(slot, End::Failed, Ghost(pre), Ghost(Set::empty()), Ghost(request));
                return;
            },
        };

        // `Requests`: the same positions commit, and the tokens are recorded.
        let ghost toks = tokens@;
        let recorded = self.record_row(Ghost(slot as int), request, n, m, tokens, BTreeMap::new(), Ghost(pre), Ghost(r1));
        self.set_marks(slot, false, 0);
        self.set_handoff(slot, None);
        match recorded {
            None => {
                self.end_framed(slot, End::Failed, Ghost(pre), Ghost(Set::empty()), Ghost(request));
                return;
            },
            Some(true) => {
                self.end_framed(slot, End::Stopped, Ghost(pre), Ghost(Set::empty()), Ghost(request));
                return;
            },
            Some(false) => {},
        }
        if length {
            self.end_framed(slot, End::Length, Ghost(pre), Ghost(Set::empty()), Ghost(request));
            return;
        }
        proof {
            let r3 = self.requests.records_spec()[request];
            let c3 = self.contexts.reqs@[slot as int];
            let e3 = self.entries@[slot as int].unwrap();
            assert(c3.rec@ =~= r3.prompt@ + r3.generated@) by {
                assert(r0.prompt@ + r0.generated@ + toks =~= r0.prompt@ + (r0.generated@ + toks));
            };
            assert(self.spec_scheduled(request) is None);
            assert(spec_runs(r3, c3, e3, self.spec_scheduled(request), 0));
            assert(self.spec_link(slot as int, spec_lag(Set::empty(), slot as int)));
            lemma_conclude(pre, *self, slot as int, request, Set::empty());
        }
        self.ask_next(slot);
    }
}

impl Serving {
    // -----------------------------------------------------------------------
    // Preemption and resumption
    // -----------------------------------------------------------------------

    /// The engine takes back every position of the running request `request`, which has no step
    /// in flight, no reservation of the pending answer and no row on the device: `Contexts`
    /// preempts it (its cells are released, [`Release`]) and it waits there with its record;
    /// `Requests` unmounts its record, which reaches no position; the scheduler drops it, and an
    /// open question about it is answered by nothing. Any other request is refused.
    fn preempt(&mut self, request: RequestId)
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
    /// the pending answer and no row on the device: `Contexts` preempts it (its cells are
    /// released, [`Release`]) and it waits there with its record; `Requests` unmounts its record,
    /// which reaches no position; the scheduler drops it, and an open question about it is
    /// answered by nothing. Nothing of any other slot changes.
    fn preempt_slot(&mut self, slot: usize)
        requires
            old(self).spec_inv(),
            slot < old(self).entries@.len(),
            slot < old(self).contexts.reqs@.len(),
            old(self).entries@[slot as int] is Some,
            !old(self).entries@[slot as int].unwrap().reserved,
            old(self).entries@[slot as int].unwrap().rows == 0,
            old(self).entries@[slot as int].unwrap().ended is None,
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
            final(self).contexts.reqs@[slot as int].state == RequestState::Waiting,
            final(self).contexts.reqs@[slot as int].steps@.len() == 0,
            final(self).pending == old(self).pending,
            final(self).contexts.ver == old(self).contexts.ver,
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
        e.question = None;
        e.asked_at = (usize::MAX, usize::MAX);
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
    fn resume(&mut self, request: RequestId)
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
    fn admit_waiting(&mut self, request: RequestId)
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
        let _ = self.drain_contexts(request, slot, group, 0, &mut none);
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
            let ghost before = *self;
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
}

impl Serving {
    // -----------------------------------------------------------------------
    // A change of the deployment's declaration
    // -----------------------------------------------------------------------

    /// Whether no request `Serving` holds has a reservation of the pending answer or a row on
    /// the device.
    fn all_idle(&self) -> (res: bool)
        ensures
            res ==> forall|s: int| 0 <= s < self.entries@.len() && (#[trigger] self.entries@[s]) is Some
                ==> !self.entries@[s].unwrap().reserved && self.entries@[s].unwrap().rows == 0,
    {
        let mut slot: usize = 0;
        while slot < self.entries.len()
            invariant
                slot <= self.entries@.len(),
                forall|s: int| 0 <= s < slot && (#[trigger] self.entries@[s]) is Some
                    ==> !self.entries@[s].unwrap().reserved && self.entries@[s].unwrap().rows == 0,
            decreases self.entries@.len() - slot,
        {
            match &self.entries[slot] {
                Some(e) => {
                    if e.reserved || e.rows > 0 {
                        return false;
                    }
                },
                None => {},
            }
            slot += 1;
        }
        true
    }

    /// The deployment's packages are replaced at a step boundary by ones whose context
    /// declaration is `decls` (the same declaration when `None`) and whose commits snapshot the
    /// overwritten contexts `snapshots` (the same when `None`): every running request is
    /// preempted ([`Release`] of its cells; it waits with its record), then `Contexts` advances
    /// its declaration version and takes the new declaration's tables for every slot, so a key
    /// of the old version names no block a request maps again. The backend resumes the preempted
    /// requests ([`Input::Resume`]). Refused, changing nothing, while an answer waits for its
    /// placements, a request has a reservation or a row on the device, a step is in flight, the
    /// version is exhausted, or a declaration is one the layer cannot run.
    fn replace(&mut self, decls: Option<Vec<ContextDecl>>, snapshots: Option<Vec<usize>>)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
    {
        let ghost pre = *self;
        let ghost arg = decls_view(decls);
        if self.pending.is_some() || !self.all_idle() || !self.contexts.replaceable(&decls) {
            self.refuse();
            proof {
                lemma_same_links(pre, *self, Set::empty());
            }
            return;
        }

        // Every running request gives up its positions, as a preemption does.
        let n = self.entries.len();
        let mut slot: usize = 0;
        while slot < n
            invariant
                self.spec_inv(),
                slot <= n,
                n == self.entries@.len(),
                spec_replace_enabled(self.contexts, arg),
                forall|s: int| 0 <= s < n && (#[trigger] self.entries@[s]) is Some
                    ==> !self.entries@[s].unwrap().reserved && self.entries@[s].unwrap().rows == 0,
                forall|s: int| 0 <= s < slot && s < self.contexts.reqs@.len()
                    ==> (#[trigger] self.contexts.reqs@[s]).state != RequestState::Running,
            decreases n - slot,
        {
            let ghost before = *self;
            let live = match &self.entries[slot] {
                Some(e) => e.ended.is_none(),
                None => false,
            };
            let runs = live && slot < self.contexts.reqs.len() && match self.contexts.reqs[slot].state {
                RequestState::Running => true,
                _ => false,
            };
            if runs {
                self.preempt_slot(slot);
                proof {
                    assert forall|s: int| 0 <= s < n && (#[trigger] self.entries@[s]) is Some implies
                        !self.entries@[s].unwrap().reserved && self.entries@[s].unwrap().rows == 0 by {
                        if s != slot {
                            assert(self.entries@[s] == before.entries@[s]);
                        }
                    };
                    assert forall|r: int| 0 <= r < self.contexts.reqs@.len() implies
                        (#[trigger] self.contexts.reqs@[r]).steps@.len() == 0 by {
                        if r != slot {
                            assert(self.contexts.reqs@[r] == before.contexts.reqs@[r]);
                        }
                    };
                    match arg {
                        Some(ds) => {
                            assert forall|c: int| 0 <= c < ds.len() implies self.contexts.decl_ok(#[trigger] ds[c]) by {
                                assert(before.contexts.decl_ok(ds[c]));
                            };
                        },
                        None => {},
                    }
                }
            } else {
                proof {
                    // A slot no running request holds: free, ended or preempted.
                    if (slot as int) < self.contexts.reqs@.len() {
                        assert(self.spec_link(slot as int, spec_lag(Set::empty(), slot as int)));
                    }
                }
            }
            slot += 1;
        }
        proof {
            assert forall|s: int| 0 <= s < self.contexts.reqs@.len() implies
                (#[trigger] self.contexts.reqs@[s]).state != RequestState::Running by {
                if s >= n {
                    assert(self.contexts.reqs@[s].state == RequestState::Free);
                }
            };
        }

        // `Contexts` advances its version and takes the new declaration in every slot.
        let ghost before = *self;
        self.contexts.replace(decls);
        let ghost replaced = self.contexts;
        // `Replace` queues no output the backend performs: a waiting request holds no cell.
        let mut none: Vec<(usize, usize)> = Vec::new();
        let _ = self.drain_contexts(0, 0, 0, 0, &mut none);
        proof {
            lemma_replaced(before, replaced, *self, arg);
        }
        match snapshots {
            Some(snapshots) => {
                let ghost unset = *self;
                self.snapshots = snapshots;
                proof {
                    lemma_same_links(unset, *self, Set::empty());
                }
            },
            None => {},
        }
    }
}

/// `Replace` with no running request: every slot keeps its agreements, a preempted request's
/// link reading its context request with no position and no step, its record kept, under the
/// new declaration's tables.
proof fn lemma_replaced(pre: Serving, replaced: Contexts, post: Serving, decls: Option<Seq<ContextDecl>>)
    requires
        pre.spec_inv(),
        spec_replace(pre.contexts, replaced, decls),
        forall|s: int| 0 <= s < pre.contexts.reqs@.len()
            ==> (#[trigger] pre.contexts.reqs@[s]).state != RequestState::Running,
        post.wf(),
        post.contexts.reqs@ == replaced.reqs@,
        post.requests == pre.requests,
        post.scheduler == pre.scheduler,
        post.entries@ == pre.entries@,
        post.ids == pre.ids,
    ensures
        post.spec_inv(),
{
    reveal(spec_replace);
    assert forall|s: int| 0 <= s < post.entries@.len() implies #[trigger] post.spec_link(s, spec_lag(Set::empty(), s)) by {
        assert(pre.spec_link(s, spec_lag(Set::empty(), s)));
        let c0 = pre.contexts.reqs@[s];
        let c = post.contexts.reqs@[s];
        assert(c.state == c0.state);
        match pre.entries@[s] {
            None => {},
            Some(e) => {
                let r = pre.requests.records_spec()[e.id];
                let sched = pre.spec_scheduled(e.id);
                assert(post.spec_scheduled(e.id) == sched);
                if e.ended is None {
                    assert(spec_waits(r, c0, e, sched));
                    assert(c.rec@ == c0.rec@);
                    assert(spec_waits(r, c, e, sched));
                }
            },
        }
    };
    assert forall|s: int| post.entries@.len() <= s < post.contexts.reqs@.len()
        implies (#[trigger] post.contexts.reqs@[s]).state == RequestState::Free by {
        assert(pre.contexts.reqs@[s].state == RequestState::Free);
    };
}

impl Serving {
    // -----------------------------------------------------------------------
    // Drain
    // -----------------------------------------------------------------------

    /// The scheduler admits nothing from now on; every preempted request leaves at once, and
    /// every request, once `deadline` passed; with `lend`, a request still running then leaves
    /// through a lend of its positions ([`Serving::lend_due`]).
    fn drain(&mut self, deadline: Option<u64>, lend: bool)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
    {
        let ghost pre = *self;
        self.cordoned = true;
        self.deadline = deadline;
        self.lend = lend;
        proof {
            lemma_same_links(pre, *self, Set::empty());
        }
        self.evict_all(true);
        self.evict_due();
    }

    /// The scheduler admits requests again; a drain's deadline no longer applies, and a request
    /// the drain held for its lend that has not lent yet is asked for its next step again.
    fn uncordon(&mut self)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
    {
        let ghost pre = *self;
        self.cordoned = false;
        self.deadline = None;
        self.lend = false;
        proof {
            lemma_same_links(pre, *self, Set::empty());
        }
        let n = self.entries.len();
        let mut slot: usize = 0;
        while slot < n
            invariant
                self.spec_inv(),
                self.entries@.len() == n,
            decreases n - slot,
        {
            let due = match &self.entries[slot] {
                Some(e) => e.lend_due,
                None => false,
            };
            if due {
                let ghost before = *self;
                self.set_lend_due(slot, false);
                proof {
                    lemma_same_marks(before, *self, Set::empty());
                }
                self.ask_next(slot);
            }
            slot += 1;
        }
    }

    /// Whether a draining scheduler's deadline passed.
    fn deadline_passed(&self) -> bool {
        self.cordoned && match self.deadline {
            Some(deadline) => self.now >= deadline,
            None => false,
        }
    }

    /// Evicts every request a draining scheduler still holds once its deadline passed; a drain
    /// that lends evicts only the preempted ones, the running ones leaving through their lends
    /// ([`Serving::lend_due`]).
    fn evict_due(&mut self)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
    {
        if self.deadline_passed() {
            self.evict_all(self.lend);
        }
    }

    /// Once a lending drain's deadline passed, holds every running request for its lend and
    /// lends each one that is idle: no step in flight, no reservation, no row on the device and
    /// no withdrawn reservation the pool has not answered (the preconditions of
    /// [`Serving::lend`]). It runs after every input, so a request lends with the input that
    /// made it idle (the landing of its last step, the pool's refusal of its reservation, its
    /// answer to a withdrawn one, the end of its import), never a tick later; it never keeps a
    /// tail ([`Serving::evict`] does not reach it).
    fn lend_due(&mut self)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
    {
        if !self.lend || !self.deadline_passed() {
            return;
        }
        let n = self.entries.len();
        let mut slot: usize = 0;
        while slot < n
            invariant
                self.spec_inv(),
            decreases n - slot,
        {
            self.lend_slot(slot);
            slot += 1;
        }
    }

    /// The request in `slot`, if it runs, has not ended and takes part in no copy between
    /// hosts, is held for its lend ([`Serving::hold`]) and lends once it is idle.
    fn lend_slot(&mut self, slot: usize)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
    {
        if slot >= self.entries.len() || slot >= self.contexts.reqs.len() {
            return;
        }
        let (id, live, marked, idle) = match &self.entries[slot] {
            // A withdrawn reservation the pool has not answered keeps the request from a copy
            // between hosts until the answer ([`Serving::lend`]): it lends with that answer.
            Some(e) => (
                e.id,
                e.ended.is_none() && e.handoff.is_none(),
                e.lend_due,
                !e.reserved && e.rows == 0 && e.unanswered.is_none(),
            ),
            None => return,
        };
        let runs = match self.contexts.reqs[slot].state {
            RequestState::Running => true,
            _ => false,
        };
        let held = match self.slot_of(id) {
            Some(s) => s == slot,
            None => false,
        };
        if !live || !runs || !held {
            return;
        }
        // Holding it changes none of what makes it idle.
        let quiet = idle && self.contexts.reqs[slot].steps.len() == 0;
        if !marked {
            self.hold(slot, id);
        }
        if quiet {
            self.lend(id);
        }
    }

    /// Holds the running request `request` in `slot` for a drain's lend: the model is asked
    /// nothing more about it ([`Serving::ask_next`]), and the scheduler holds no positions for
    /// its next step, so no decision picks it again; its steps in flight and a reservation the
    /// pending answer holds for it run to their ends.
    fn hold(&mut self, slot: usize, request: RequestId)
        requires
            old(self).spec_inv(),
            slot < old(self).entries@.len(),
            slot < old(self).contexts.reqs@.len(),
            old(self).entries@[slot as int] is Some,
            old(self).entries@[slot as int].unwrap().id == request,
            old(self).entries@[slot as int].unwrap().ended is None,
            old(self).contexts.reqs@[slot as int].state == RequestState::Running,
            old(self).ids.map_view().dom().contains(request),
            old(self).ids.map_view()[request] == slot,
        ensures
            final(self).spec_inv(),
    {
        let ghost pre = *self;
        self.set_lend_due(slot, true);
        proof {
            lemma_same_marks(pre, *self, Set::empty());
        }
        let stated = match self.scheduler.pending(request) {
            Some(pending) => pending > 0,
            None => false,
        };
        if !stated {
            return;
        }

        let ghost before = *self;
        self.scheduler.take(SchedInput::Demand { request, pending: 0 });
        let ghost taken = self.scheduler;
        let _ = self.drain_scheduler();
        proof {
            crate::scheduler::lemma_sched_step(before.scheduler, taken, SchedInput::Demand { request, pending: 0 });
            assert forall|x: RequestId| x != request implies #[trigger] self.spec_scheduled(x) == before.spec_scheduled(x) by {};
            lemma_sched_frame(before, *self, slot as int, request);
            lemma_except(before, Set::empty(), slot as int);
            assert(before.spec_link(slot as int, spec_lag(Set::empty(), slot as int)));
            let e = self.entries@[slot as int].unwrap();
            let r = self.requests.records_spec()[request];
            let c = self.contexts.reqs@[slot as int];
            assert(c.state == RequestState::Running);
            assert(spec_live(r, c, e, before.spec_scheduled(request), 0));
            assert(spec_runs(r, c, e, before.spec_scheduled(request), 0));
            assert(self.spec_scheduled(request) is Some);
            // `Demand` keeps the steps the scheduler counts in flight.
            assert(spec_count(self.spec_scheduled(request)) == spec_count(before.spec_scheduled(request)));
            lemma_runs_recounted(r, c, e, before.spec_scheduled(request), 0, self.spec_scheduled(request), 0);
            assert(spec_runs(r, c, e, self.spec_scheduled(request), 0));
            assert(self.spec_link(slot as int, spec_lag(Set::empty(), slot as int)));
            lemma_conclude(before, *self, slot as int, request, Set::empty());
        }
    }

    /// Ends, as evicted, every request whose record has not ended (with `waiting`, the
    /// preempted ones only).
    fn evict_all(&mut self, waiting: bool)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
    {
        let n = self.entries.len();
        let mut slot: usize = 0;
        while slot < n
            invariant
                self.spec_inv(),
            decreases n - slot,
        {
            self.evict(slot, waiting);
            slot += 1;
        }
    }

    /// The running request in `slot` keeps the partial last block of each context as a tail
    /// ([`CtxInput::KeepTail`]) before it leaves: the request that continues it on the engine that
    /// serves next clones the tail instead of computing those positions again. Its cells, record
    /// and steps are unchanged; the tails leave as a [`Publish`] with their token count.
    fn keep_tail(&mut self, slot: usize, id: RequestId, group: GroupId)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
            spec_same_links(*old(self), *final(self)),
    {
        let ghost before = *self;
        self.contexts.take(CtxInput::KeepTail { request: slot });
        let mut none: Vec<(usize, usize)> = Vec::new();
        let _ = self.drain_contexts(id, slot, group, 0, &mut none);
        proof {
            reveal(spec_keep_tail);
            lemma_same_links(before, *self, Set::empty());
        }
    }

    /// Ends the request in `slot` as evicted when its record has not ended (with `waiting`,
    /// only when it is preempted). A running request keeps its partial last blocks as tails
    /// first.
    fn evict(&mut self, slot: usize, waiting: bool)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
    {
        if slot >= self.entries.len() || slot >= self.contexts.reqs.len() {
            return;
        }
        let id = match &self.entries[slot] {
            Some(e) => match e.ended {
                Some(_) => return,
                None => e.id,
            },
            None => return,
        };
        let preempted = match self.contexts.reqs[slot].state {
            RequestState::Waiting => true,
            _ => false,
        };
        if waiting && !preempted {
            return;
        }
        match self.slot_of(id) {
            Some(s) => {
                if s != slot {
                    return;
                }
            },
            None => return,
        }
        if !preempted {
            let group = match &self.entries[slot] {
                Some(e) => e.group,
                None => return,
            };
            self.keep_tail(slot, id, group);
        }
        let ghost pre = *self;
        proof {
            assert(pre.spec_link(slot as int, spec_lag(Set::empty(), slot as int)));
            lemma_except(pre, Set::empty(), slot as int);
            assert(Set::<int>::empty().remove(slot as int) =~= Set::<int>::empty());
        }
        self.end(slot, End::Evicted, Ghost(Set::empty()));
    }
}

impl Serving {
    // -----------------------------------------------------------------------
    // A change of group
    // -----------------------------------------------------------------------

    /// The request `request`, running or preempted, with no step in flight, no reservation of
    /// the pending answer and no row on the device, moves to `group`, keeping every position it
    /// holds: `Contexts` moves it (the shared blocks it holds that `group` does not know are
    /// copied there under their keys), the pool performs the copy ([`Migrate`]), and its later
    /// steps run on `group`. Any other request, an unknown group, or the request's own group is
    /// refused.
    fn move_group(&mut self, request: RequestId, group: GroupId)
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
        let (idle, from) = match &self.entries[slot] {
            Some(e) => (
                e.id == request && !e.reserved && e.rows == 0 && e.ended.is_none() && e.handoff.is_none()
                    && e.unanswered.is_none(),
                e.group,
            ),
            None => (false, 0),
        };
        let held = match self.contexts.reqs[slot].state {
            RequestState::Running | RequestState::Waiting => true,
            _ => false,
        };
        if !idle || !held || self.contexts.reqs[slot].steps.len() > 0 || group == from
            || group as usize >= self.contexts.shared.len()
        {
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

        // `Contexts` moves the request: it keeps its positions, cells and steps.
        let ghost before = self.contexts;
        self.contexts.move_group(slot, group as usize);
        let ghost moved = self.contexts;
        let mut none: Vec<(usize, usize)> = Vec::new();
        let _ = self.drain_contexts(request, slot, group, 0, &mut none);
        proof {
            if !spec_stutter(before, moved) {
                lemma_moved(before, moved, slot, group as usize);
            }
        }
        let there = self.contexts.reqs[slot].group == group as usize;
        if there {
            e.group = group;
        }
        let ghost unput = *self;
        self.put_entry(slot, Some(e));
        if !there {
            self.refuse();
        }
        proof {
            // Moved or not, the slot's request keeps every field the agreements read.
            if spec_stutter(before, moved) {
                assert(moved.reqs@ == before.reqs@);
            }
            lemma_ctx_frame(taken, unput, slot as int, request);
            lemma_frame_trans(pre, taken, unput, slot as int, request);
            lemma_same_frame(unput, *self, slot as int, request);
            lemma_frame_trans(pre, unput, *self, slot as int, request);
            let r = self.requests.records_spec()[request];
            let c0 = pre.contexts.reqs@[slot as int];
            let c = self.contexts.reqs@[slot as int];
            let e0 = pre.entries@[slot as int].unwrap();
            let e1 = self.entries@[slot as int].unwrap();
            assert(r == pre.requests.records_spec()[request]);
            assert(self.spec_scheduled(request) == pre.spec_scheduled(request));
            assert(c.steps@ == c0.steps@);
            assert(c.state == c0.state && c.n == c0.n && c.rec@ == c0.rec@);
            if c0.state == RequestState::Waiting {
                assert(spec_waits(r, c0, e0, pre.spec_scheduled(request)));
                assert(spec_waits(r, c, e1, self.spec_scheduled(request)));
            } else {
                assert(spec_runs(r, c0, e0, pre.spec_scheduled(request), 0));
                assert(spec_runs(r, c, e1, self.spec_scheduled(request), 0));
            }
            assert(self.spec_link(slot as int, spec_lag(Set::empty(), slot as int)));
            lemma_conclude(pre, *self, slot as int, request, Set::empty());
        }
    }

    /// The pool's identities of the shared blocks a [`Migrate`] copied: each binds the copy
    /// `Contexts` keeps in the group under its digest, so a later [`Input::Reclaim`] of it finds
    /// it. A digest the group does not know, or one already bound, binds nothing.
    fn migrated(&mut self, migrated: Migrated)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
    {
        let Migrated { group, blocks } = migrated;
        let mut keys: Vec<(usize, BlockKey)> = Vec::new();
        let mut blocks = blocks;
        if (group as usize) < self.contexts.shared.len() {
            while blocks.len() > 0
                invariant
                    self.spec_inv(),
                    (group as usize) < self.contexts.shared@.len(),
                decreases blocks@.len(),
            {
                let (block, digest) = match blocks.pop() {
                    Some(b) => b,
                    None => break,
                };
                proof {
                    assert(self.contexts.shared@[group as int].wf());
                }
                match self.contexts.shared[group as usize].get(&digest) {
                    Some(entry) => {
                        let unbound = entry.id.is_none();
                        if unbound {
                            keys.push((block, BlockKey {
                                ver: entry.ver,
                                ctx: entry.ctx,
                                form: entry.form,
                                digest,
                                tokens: Ghost(entry.tokens@),
                            }));
                        }
                    },
                    None => {},
                }
            }
        }
        self.learned(Learned { group, blocks: keys });
    }
}

/// `MoveGroup` of an idle request: it is in the new group with every position, cell, step and
/// its record kept, and no other request changed.
proof fn lemma_moved(pre: Contexts, post: Contexts, slot: usize, group: usize)
    requires
        spec_move(pre, post, slot, group),
    ensures
        post.reqs@.len() == pre.reqs@.len(),
        forall|s: int| 0 <= s < pre.reqs@.len() && s != slot ==> #[trigger] post.reqs@[s] == pre.reqs@[s],
        post.reqs@[slot as int].group == group,
        post.reqs@[slot as int].state == pre.reqs@[slot as int].state,
        post.reqs@[slot as int].rec@ == pre.reqs@[slot as int].rec@,
        post.reqs@[slot as int].n == pre.reqs@[slot as int].n,
        post.reqs@[slot as int].steps@ == pre.reqs@[slot as int].steps@,
{
    reveal(spec_move);
}

/// `Preempt` of an idle running request: it waits with no position and no step, its record
/// kept, and no other request changed.
proof fn lemma_preempted(pre: Contexts, post: Contexts, slot: usize)
    requires
        spec_preempt(pre, post, slot),
    ensures
        post.reqs@.len() == pre.reqs@.len(),
        forall|s: int| 0 <= s < pre.reqs@.len() && s != slot ==> #[trigger] post.reqs@[s] == pre.reqs@[s],
        post.reqs@[slot as int].state == RequestState::Waiting,
        post.reqs@[slot as int].rec@ == pre.reqs@[slot as int].rec@,
        post.reqs@[slot as int].n == 0,
        post.reqs@[slot as int].steps@.len() == 0,
        post.ver == pre.ver,
        post.max_ahead == pre.max_ahead,
{
    reveal(spec_preempt);
}

/// After `forget`, the slot is free, no request is held there, and the tables hold.
proof fn lemma_forgotten(pre: Serving, post: Serving, slot: int, id: RequestId, l: Set<int>)
    requires
        pre.spec_linked(l),
        !l.contains(slot),
        0 <= slot < pre.entries@.len(),
        pre.entries@[slot] is Some,
        pre.entries@[slot].unwrap().id == id,
        pre.entries@[slot].unwrap().ended is Some,
        post.entries@ == pre.entries@.update(slot, None),
        post.contexts.reqs@.len() == pre.contexts.reqs@.len(),
        post.contexts.reqs@[slot].state == RequestState::Free,
        forall|s2: int| 0 <= s2 < pre.contexts.reqs@.len() && s2 != slot ==> #[trigger] post.contexts.reqs@[s2] == pre.contexts.reqs@[s2],
        post.ids.map_view() == pre.ids.map_view().remove(id),
        post.requests.records_spec() == pre.requests.records_spec().remove(id),
        post.requests.ranks_spec() == pre.requests.ranks_spec(),
        post.requests.engine_alive_spec() == pre.requests.engine_alive_spec(),
        post.scheduler.spec_requests_map() == pre.scheduler.spec_requests_map(),
    ensures
        post.spec_linked(l),
{
    assert(pre.spec_link(slot, spec_lag(l, slot)));
    assert(!pre.scheduler.spec_requests_map().dom().contains(id));
    assert forall|s: int| 0 <= s < post.entries@.len() implies #[trigger] post.spec_link(s, spec_lag(l, s)) by {
        if s != slot {
            assert(pre.spec_link(s, spec_lag(l, s)));
            if pre.entries@[s] is Some {
                let x = pre.entries@[s].unwrap().id;
                assert(pre.ids.map_view()[x] == s);
                assert(x != id);
                assert(post.spec_scheduled(x) == pre.spec_scheduled(x));
            }
        }
    };
    assert forall|x: RequestId| #[trigger] post.ids.map_view().dom().contains(x) implies {
        let s = post.ids.map_view()[x];
        &&& 0 <= s < post.entries@.len()
        &&& post.entries@[s as int].is_some()
        &&& post.entries@[s as int].unwrap().id == x
    } by {
        let s = pre.ids.map_view()[x];
        assert(pre.entries@[s as int].is_some());
        assert(s != slot);
    };
    assert forall|x: RequestId| #[trigger] post.scheduler.spec_requests_map().dom().contains(x)
        implies post.ids.map_view().dom().contains(x) by {
        assert(x != id);
    };
    assert forall|s: int| post.entries@.len() <= s < post.contexts.reqs@.len()
        implies (#[trigger] post.contexts.reqs@[s]).state == RequestState::Free by {
        assert(pre.contexts.reqs@[s].state == RequestState::Free);
    };
    assert(post.requests.records_spec().dom() =~= post.ids.map_view().dom());
}

/// Whether a work of `batches` names `request`.
fn mentions(batches: &Vec<Batch>, request: RequestId) -> (res: bool)
    ensures
        res == crate::scheduler::spec_batches_mention(batches@, request),
{
    let mut bi: usize = 0;
    while bi < batches.len()
        invariant
            bi <= batches@.len(),
            forall|b: int, w: int| 0 <= b < bi && 0 <= w < batches@[b].work@.len()
                ==> #[trigger] batches@[b].work@[w].request != request,
        decreases batches@.len() - bi,
    {
        let mut wi: usize = 0;
        while wi < batches[bi].work.len()
            invariant
                bi < batches@.len(),
                wi <= batches@[bi as int].work@.len(),
                forall|b: int, w: int| 0 <= b < bi && 0 <= w < batches@[b].work@.len()
                    ==> #[trigger] batches@[b].work@[w].request != request,
                forall|w: int| 0 <= w < wi ==> #[trigger] batches@[bi as int].work@[w].request != request,
            decreases batches@[bi as int].work@.len() - wi,
        {
            if batches[bi].work[wi].request == request {
                return true;
            }
            wi += 1;
        }
        proof {
            assert forall|b: int, w: int| 0 <= b < bi + 1 && 0 <= w < batches@[b].work@.len()
                implies #[trigger] batches@[b].work@[w].request != request by {
                if b == bi {
                    assert(batches@[bi as int].work@[w].request != request);
                }
            };
        }
        bi += 1;
    }
    false
}

/// Whether a row of `planned` is of `request`.
pub(crate) open spec fn spec_planned_has(planned: Seq<Planned>, request: RequestId) -> bool {
    exists|k: int| 0 <= k < planned.len() && (#[trigger] planned[k]).row.request == request
}

/// Whether every request a work of `batches` names is the request of a row of `planned`.
fn covers(batches: &Vec<Batch>, planned: &Vec<Planned>) -> (res: bool)
    ensures
        res ==> forall|r: RequestId| #[trigger] crate::scheduler::spec_batches_mention(batches@, r)
            ==> spec_planned_has(planned@, r),
{
    let mut bi: usize = 0;
    while bi < batches.len()
        invariant
            bi <= batches@.len(),
            forall|b: int, w: int| 0 <= b < bi && 0 <= w < batches@[b].work@.len()
                ==> spec_planned_has(planned@, #[trigger] batches@[b].work@[w].request),
        decreases batches@.len() - bi,
    {
        let mut wi: usize = 0;
        while wi < batches[bi].work.len()
            invariant
                bi < batches@.len(),
                wi <= batches@[bi as int].work@.len(),
                forall|b: int, w: int| 0 <= b < bi && 0 <= w < batches@[b].work@.len()
                    ==> spec_planned_has(planned@, #[trigger] batches@[b].work@[w].request),
                forall|w: int| 0 <= w < wi ==> spec_planned_has(planned@, #[trigger] batches@[bi as int].work@[w].request),
            decreases batches@[bi as int].work@.len() - wi,
        {
            let request = batches[bi].work[wi].request;
            let mut k: usize = 0;
            let mut found = false;
            while k < planned.len()
                invariant
                    k <= planned@.len(),
                    found ==> spec_planned_has(planned@, request),
                decreases planned@.len() - k,
            {
                if planned[k].row.request == request {
                    found = true;
                    proof {
                        assert(planned@[k as int].row.request == request);
                    }
                }
                k += 1;
            }
            if !found {
                return false;
            }
            wi += 1;
        }
        proof {
            assert forall|b: int, w: int| 0 <= b < bi + 1 && 0 <= w < batches@[b].work@.len()
                implies spec_planned_has(planned@, #[trigger] batches@[b].work@[w].request) by {
                if b == bi {
                    assert(spec_planned_has(planned@, batches@[bi as int].work@[w].request));
                }
            };
        }
        bi += 1;
    }
    proof {
        assert forall|r: RequestId| #[trigger] crate::scheduler::spec_batches_mention(batches@, r)
            implies spec_planned_has(planned@, r) by {
            let (b, w) = choose|b: int, w: int| 0 <= b < batches@.len() && 0 <= w < batches@[b].work@.len()
                && batches@[b].work@[w].request == r;
            assert(spec_planned_has(planned@, batches@[b].work@[w].request));
        };
    }
    true
}

/// A row of the pending answer that can launch in `s`: its request holds the slot, has the
/// reservation, placed and of the row's bound, and `Requests` takes its step.
pub(crate) open spec fn spec_launchable(s: Serving, p: Planned) -> bool {
    let slot = p.row.slot as int;
    let id = p.row.request;
    &&& 0 <= slot < s.entries@.len()
    &&& slot < s.contexts.reqs@.len()
    &&& s.entries@[slot] is Some
    &&& s.entries@[slot].unwrap().id == id
    &&& s.entries@[slot].unwrap().reserved
    &&& s.entries@[slot].unwrap().ended is None
    &&& s.ids.map_view().dom().contains(id)
    &&& s.ids.map_view()[id] == slot
    &&& s.contexts.reqs@[slot].steps@.len() > 0
    &&& s.contexts.reqs@[slot].steps@.last().placed
    &&& s.contexts.reqs@[slot].steps@.last().bound == p.row.bound
    &&& p.row.bound >= 1
    &&& crate::requests::spec_launch_guard(s.requests, id, p.row.bound)
    &&& s.spec_scheduled(id) is Some
}

impl Serving {
    /// Whether `p` can launch now ([`spec_launchable`]).
    fn launchable(&self, p: &Planned) -> (res: bool)
        requires
            self.spec_inv(),
        ensures
            res ==> spec_launchable(*self, *p),
    {
        let slot = p.row.slot;
        let request = p.row.request;
        if slot >= self.entries.len() || slot >= self.contexts.reqs.len() || p.row.bound == 0 {
            return false;
        }
        let ours = match &self.entries[slot] {
            Some(e) => e.id == request && e.reserved && e.ended.is_none(),
            None => false,
        };
        if !ours {
            return false;
        }
        match self.slot_of(request) {
            Some(s) => {
                if s != slot {
                    return false;
                }
            },
            None => return false,
        }
        let steps = &self.contexts.reqs[slot].steps;
        if steps.len() == 0 || !steps[steps.len() - 1].placed || steps[steps.len() - 1].bound != p.row.bound {
            return false;
        }
        if self.scheduler.pending(request).is_none() {
            return false;
        }
        match self.requests.get(request) {
            Some(record) => {
                let runs = match record.state {
                    RecordState::Running => true,
                    RecordState::Done => false,
                };
                let in_flight = record.in_flight();
                runs && record.mounted && record.steps.len() < self.requests.max_in_flight()
                    && in_flight < usize::MAX && record.rec_pos <= usize::MAX - in_flight
                    && p.row.bound <= usize::MAX - record.rec_pos - in_flight
            },
            None => false,
        }
    }

    /// Withdraws the reservation the request of `p` holds in the pending answer, if it holds one.
    /// A reservation the pool has not placed leaves the cells only it reserved unreleased, kept
    /// with the request until the pool answers its `Grow` ([`Unanswered`]).
    #[verifier::spinoff_prover]
    fn withdraw_planned(&mut self, p: &Planned)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
    {
        let ghost pre = *self;
        let slot = p.row.slot;
        let request = p.row.request;
        if slot >= self.entries.len() || slot >= self.contexts.reqs.len() {
            return;
        }
        let (ours, group, rows) = match &self.entries[slot] {
            Some(e) => (e.id == request && e.reserved && e.ended.is_none(), e.group, e.rows),
            None => (false, 0, 0),
        };
        if !ours {
            return;
        }
        proof {
            assert(pre.spec_link(slot as int, spec_lag(Set::empty(), slot as int)));
            lemma_except(pre, Set::empty(), slot as int);
        }
        // The reservation is the request's newest step; the pool has answered its `Grow` only
        // if the step is placed.
        let count = self.contexts.reqs[slot].steps.len();
        let (unplaced, through) = if count > 0 {
            let newest = &self.contexts.reqs[slot].steps[count - 1];
            (!newest.placed, newest.asked)
        } else {
            (false, 0)
        };
        self.contexts.withdraw(slot);
        let mut none: Vec<(usize, usize)> = Vec::new();
        let drained = self.drain_contexts(request, slot, group, rows, &mut none);
        let ghost withdrawn = *self;
        self.set_marks(slot, false, rows);
        proof {
            reveal(spec_withdraw);
            lemma_ctx_frame(pre, withdrawn, slot as int, request);
            lemma_same_frame(withdrawn, *self, slot as int, request);
            lemma_frame_trans(pre, withdrawn, *self, slot as int, request);
            let r = self.requests.records_spec()[request];
            let c0 = pre.contexts.reqs@[slot as int];
            let c = self.contexts.reqs@[slot as int];
            assert(c.steps@ == c0.steps@.subrange(0, c0.steps@.len() - 1));
            assert forall|i: int| 0 <= i < r.steps@.len() implies {
                &&& (#[trigger] r.steps@[i]).bound == c.steps@[i].bound
                &&& c.steps@[i].placed
                &&& !c.steps@[i].forwarded
                &&& r.steps@[i].ranks_done.set_view() =~= Set::<u32>::empty()
                &&& !r.steps@[i].context_committed
                &&& r.steps@[i].committed == 0
            } by {
                assert(c.steps@[i] == c0.steps@[i]);
            };
            assert(self.spec_link(slot as int, spec_lag(Set::empty(), slot as int)));
            lemma_conclude(pre, *self, slot as int, request, Set::empty());
        }
        if unplaced {
            // The request is no candidate of a decision until the pool answers: the scheduler
            // holds no positions for it, and it is asked again with the answer.
            let ghost before = *self;
            self.set_unanswered(slot, Some(Unanswered { through, cells: drained.dropped }));
            proof {
                lemma_same_marks(before, *self, Set::empty());
            }
            self.demand(request, 0);
        }
        let ghost before = *self;
        self.drop_planned(request);
        proof {
            lemma_same_links(before, *self, Set::empty());
        }
    }
}

/// The steps in flight a scheduler entry counts (none when it holds no entry).
pub(crate) open spec fn spec_count(scheduled: Option<(u32, Option<GroupId>, u32, u32)>) -> int {
    match scheduled {
        Some(x) => x.2 as int,
        None => 0,
    }
}

/// The agreements of a running request read of the scheduler only the steps it counts, less
/// the ones it counted out.
proof fn lemma_runs_recounted(
    r: RequestRecord,
    c: CtxRequest,
    e: Entry,
    a: Option<(u32, Option<GroupId>, u32, u32)>,
    la: int,
    b: Option<(u32, Option<GroupId>, u32, u32)>,
    lb: int,
)
    requires
        spec_runs(r, c, e, a, la),
        spec_count(b) + lb == spec_count(a) + la,
    ensures
        spec_runs(r, c, e, b, lb),
{
    assert(spec_count(a) == r.steps@.len() - la);
    match b {
        Some(x) => assert(x.2 as int == r.steps@.len() - lb),
        None => assert(r.steps@.len() - lb == 0),
    }
}

/// The agreements of a request whose record has not ended read of the scheduler only the steps
/// it counts, less the ones it counted out, and whether it holds the request.
proof fn lemma_live_recounted(
    r: RequestRecord,
    c: CtxRequest,
    e: Entry,
    a: Option<(u32, Option<GroupId>, u32, u32)>,
    la: int,
    b: Option<(u32, Option<GroupId>, u32, u32)>,
    lb: int,
)
    requires
        spec_live(r, c, e, a, la),
        spec_count(b) + lb == spec_count(a) + la,
        a.is_none() ==> b.is_none(),
    ensures
        spec_live(r, c, e, b, lb),
{
    if c.state != RequestState::Waiting {
        lemma_runs_recounted(r, c, e, a, la, b, lb);
    }
}

/// Steps of equal bounds reserve as many positions.
proof fn lemma_in_flight_eq(a: Seq<crate::requests::ActiveStep>, b: Seq<crate::requests::ActiveStep>)
    requires
        a.len() == b.len(),
        forall|i: int| 0 <= i < a.len() ==> (#[trigger] a[i]).bound == b[i].bound,
    ensures
        crate::requests::spec_in_flight_sum(a) == crate::requests::spec_in_flight_sum(b),
    decreases a.len(),
{
    if a.len() > 0 {
        lemma_in_flight_eq(a.drop_last(), b.drop_last());
    }
}

/// The scheduler launched the answer `batches` whose rows `planned` `Requests` already holds in
/// flight (their slots `lagged`): the agreements hold of every slot again.
#[verifier::spinoff_prover]
proof fn lemma_launched(
    pre: Serving,
    post: Serving,
    taken: Scheduler,
    lagged: Set<int>,
    planned: Seq<Planned>,
    batches: Seq<Batch>,
)
    requires
        pre.spec_linked(lagged),
        pre.scheduler.inv(),
        Scheduler::spec_picked_accepted(pre.scheduler, taken, pre.scheduler.spec_question(), batches),
        post.scheduler.spec_requests_map() == taken.spec_requests_map(),
        post.requests == pre.requests,
        post.contexts.reqs@ == pre.contexts.reqs@,
        post.entries@ == pre.entries@,
        post.ids == pre.ids,
        forall|s: int| #[trigger] lagged.contains(s) ==> exists|j: int| 0 <= j < planned.len() && (#[trigger] planned[j]).row.slot == s,
        forall|j: int| 0 <= j < planned.len() ==> {
            let p = #[trigger] planned[j];
            &&& lagged.contains(p.row.slot as int)
            &&& crate::scheduler::spec_batches_mention(batches, p.row.request)
            &&& pre.ids.map_view().dom().contains(p.row.request)
            &&& pre.ids.map_view()[p.row.request] == p.row.slot
        },
        forall|r: RequestId| #[trigger] crate::scheduler::spec_batches_mention(batches, r)
            ==> spec_planned_has(planned, r),
    ensures
        post.spec_linked(Set::empty()),
{
    let m0 = pre.scheduler.spec_requests_map();
    let m1 = post.scheduler.spec_requests_map();
    assert(m1.dom() == m0.dom());
    assert forall|s: int| 0 <= s < post.entries@.len() implies #[trigger] post.spec_link(s, spec_lag(Set::empty(), s)) by {
        assert(pre.spec_link(s, spec_lag(lagged, s)));
        match pre.entries@[s] {
            None => {},
            Some(e) => {
                let id = e.id;
                if lagged.contains(s) {
                    let j = choose|j: int| 0 <= j < planned.len() && (#[trigger] planned[j]).row.slot == s;
                    assert(planned[j].row.request == id);
                    assert(crate::scheduler::spec_batches_mention(batches, id));
                    // A request the answer names is one the scheduler holds: one more of its steps
                    // is in flight.
                    let (bi, wi) = choose|bi: int, wi: int|
                        0 <= bi < batches.len()
                        && 0 <= wi < batches[bi].work@.len()
                        && batches[bi].work@[wi].request == id;
                    assert(pre.scheduler.spec_batches_valid(batches));
                    assert(m0.dom().contains(batches[bi].work@[wi].request));
                    assert(m1[id].2 == m0[id].2 + 1);
                    assert(post.spec_scheduled(id) == Some(m1[id]));
                    assert(pre.spec_scheduled(id) == Some(m0[id]));
                    if e.ended is None {
                        lemma_live_recounted(
                            pre.requests.records_spec()[id],
                            pre.contexts.reqs@[s],
                            e,
                            pre.spec_scheduled(id),
                            1,
                            post.spec_scheduled(id),
                            0,
                        );
                    }
                } else {
                    if crate::scheduler::spec_batches_mention(batches, id) {
                        assert(spec_planned_has(planned, id));
                        let k = choose|k: int| 0 <= k < planned.len() && (#[trigger] planned[k]).row.request == id;
                        assert(lagged.contains(planned[k].row.slot as int));
                        assert(planned[k].row.slot == s);
                    }
                    assert(!crate::scheduler::spec_batches_mention(batches, id));
                    if m0.dom().contains(id) {
                        assert(m1[id].2 == m0[id].2);
                        assert(post.spec_scheduled(id) == Some(m1[id]));
                        assert(pre.spec_scheduled(id) == Some(m0[id]));
                    } else {
                        assert(post.spec_scheduled(id) is None);
                    }
                    if e.ended is None {
                        lemma_live_recounted(
                            pre.requests.records_spec()[id],
                            pre.contexts.reqs@[s],
                            e,
                            pre.spec_scheduled(id),
                            0,
                            post.spec_scheduled(id),
                            0,
                        );
                    }
                }
            },
        }
    };
    assert forall|id: RequestId| #[trigger] post.scheduler.spec_requests_map().dom().contains(id)
        implies post.ids.map_view().dom().contains(id) by {
        assert(m0.dom().contains(id));
    };
}

impl Serving {
    // -----------------------------------------------------------------------
    // The step's decision: reserve, place, launch
    // -----------------------------------------------------------------------

    /// Reserves the positions of an answer of the step's decision, which has the form the
    /// decision's brand gives it. An answer the scheduler refuses, or one that names a request
    /// whose positions cannot be reserved, changes nothing and leaves as a fault.
    pub(crate) fn reserve(&mut self, batches: Vec<Batch>)
        requires
            old(self).spec_inv(),
            old(self).scheduler.spec_batches_formed(batches@),
        ensures
            final(self).spec_inv(),
    {
        let ghost pre = *self;
        if self.pending.is_some() {
            return;
        }
        match self.scheduler.check(&batches) {
            Err(fault) => {
                self.emit(Output::Fault(fault));
                proof {
                    lemma_same_links(pre, *self, Set::empty());
                }
                return;
            },
            Ok(()) => {},
        }

        // An answer that computes nothing is the step's whole decision: the scheduler judges it
        // now (its watchdog counts the steps a ready request is passed over).
        let mut works: usize = 0;
        let mut bi: usize = 0;
        while bi < batches.len()
            invariant
                bi <= batches@.len(),
                works == 0 ==> forall|b: int| 0 <= b < bi ==> (#[trigger] batches@[b]).work@.len() == 0,
            decreases batches@.len() - bi,
        {
            if batches[bi].work.len() > 0 {
                works = 1;
            }
            bi += 1;
        }
        if works == 0 {
            let ghost before = *self;
            self.scheduler.apply(batches);
            let ghost taken = self.scheduler;
            let _ = self.drain_scheduler();
            proof {
                assert forall|r: RequestId| !crate::scheduler::spec_batches_mention(batches@, r) by {};
                assert forall|x: RequestId| spec_counted(#[trigger] self.spec_scheduled(x), before.spec_scheduled(x)) by {};
                lemma_sched_frame(before, *self, 0, 0);
                assert forall|s: int| 0 <= s < self.entries@.len()
                    implies #[trigger] self.spec_link(s, spec_lag(Set::empty(), s)) by {
                    assert(before.spec_link(s, spec_lag(Set::empty(), s)));
                    lemma_link_frame(before, *self, s, 0);
                };
                assert forall|id: RequestId| #[trigger] self.scheduler.spec_requests_map().dom().contains(id)
                    implies self.ids.map_view().dom().contains(id) by {
                    assert(before.scheduler.spec_requests_map().dom().contains(id));
                };
            }
            return;
        }

        // Every work's positions are reserved and asked of the pool, or none are.
        let mut planned: Vec<Planned> = Vec::new();
        let mut failed: Option<Fault> = None;
        let mut bi: usize = 0;
        while bi < batches.len() && failed.is_none()
            invariant
                self.spec_inv(),
            decreases batches@.len() - bi,
        {
            let group = batches[bi].group;
            let mut wi: usize = 0;
            while wi < batches[bi].work.len() && failed.is_none()
                invariant
                    self.spec_inv(),
                    bi < batches@.len(),
                decreases batches@[bi as int].work@.len() - wi,
            {
                let request = batches[bi].work[wi].request;
                let tokens = batches[bi].work[wi].tokens;
                let bound = tokens as usize;
                let slot = match self.slot_of(request) {
                    Some(slot) => slot,
                    None => {
                        failed = Some(Fault::BeyondPending { request, tokens, pending: 0 });
                        break;
                    },
                };
                let (function, prompt, rows, free) = match &self.entries[slot] {
                    Some(e) => (e.function, e.prompt, e.rows, e.id == request && !e.reserved && e.group == group
                        && e.ended.is_none() && e.handoff.is_none() && e.unanswered.is_none()),
                    None => (0, 0, 0, false),
                };
                let runs = match self.contexts.reqs[slot].state {
                    RequestState::Running => true,
                    _ => false,
                };
                if !free || !runs || self.contexts.reqs[slot].steps.len() >= self.contexts.max_in_flight
                    || bound == 0 || bound > self.contexts.max_bound
                {
                    failed = Some(Fault::BeyondPending { request, tokens, pending: 0 });
                    break;
                }
                let base = self.contexts.upper_of(slot);
                if base > self.contexts.max_len || bound > self.contexts.max_len - base {
                    failed = Some(Fault::BeyondPending { request, tokens, pending: 0 });
                    break;
                }
                let ghost before = *self;
                proof {
                    assert(spec_pick_enabled(self.contexts, slot, bound));
                    assert(before.spec_link(slot as int, spec_lag(Set::empty(), slot as int)));
                    lemma_except(before, Set::empty(), slot as int);
                }
                self.contexts.pick(slot, bound);
                let mut none: Vec<(usize, usize)> = Vec::new();
                let mut drained = self.drain_contexts(request, slot, group, 0, &mut none);
                let ghost picked = *self;
                self.set_marks(slot, true, rows);
                proof {
                    reveal(spec_reserve);
                    lemma_ctx_frame(before, picked, slot as int, request);
                    lemma_same_frame(picked, *self, slot as int, request);
                    lemma_frame_trans(before, picked, *self, slot as int, request);
                    let r = self.requests.records_spec()[request];
                    let c0 = before.contexts.reqs@[slot as int];
                    let c = self.contexts.reqs@[slot as int];
                    assert(c0.state == RequestState::Running);
                    assert(r == before.requests.records_spec()[request]);
                    assert(spec_runs(r, c0, before.entries@[slot as int].unwrap(), before.spec_scheduled(request), 0));
                    assert forall|i: int| 0 <= i < r.steps@.len() implies {
                        &&& (#[trigger] r.steps@[i]).bound == c.steps@[i].bound
                        &&& c.steps@[i].placed
                        &&& !c.steps@[i].forwarded
                        &&& r.steps@[i].ranks_done.set_view() =~= Set::<u32>::empty()
                        &&& !r.steps@[i].context_committed
                        &&& r.steps@[i].committed == 0
                    } by {
                        assert(c.steps@[i] == c0.steps@[i]);
                    };
                    assert(self.spec_link(slot as int, spec_lag(Set::empty(), slot as int)));
                    lemma_conclude(before, *self, slot as int, request, Set::empty());
                }
                let top = base + bound;
                let ghost reserved = *self;
                match drained.picked.pop() {
                    Some((b, t, reserve)) => {
                        self.emit(Output::Grow(Grow { request, slot, group, base: b, top: t, reserve }));
                    },
                    None => {
                        self.emit(Output::Grow(Grow { request, slot, group, base, top, reserve: Vec::new() }));
                    },
                }
                proof {
                    lemma_same_links(reserved, *self, Set::empty());
                }
                let staged = if base < prompt {
                    Some((base, if top < prompt { top } else { prompt }))
                } else {
                    None
                };
                let encodes = encodes_of(&self.contexts.reqs[slot].inputs, base, top);
                planned.push(Planned {
                    group,
                    row: LaunchRow { request, slot, function, bound, base, staged, samples: top >= prompt, encodes },
                });
                wi += 1;
            }
            bi += 1;
        }

        match failed {
            Some(fault) => {
                // Withdraw what was reserved: the answer changes nothing.
                let mut k: usize = 0;
                while k < planned.len()
                    invariant
                        self.spec_inv(),
                    decreases planned@.len() - k,
                {
                    self.withdraw_planned(&planned[k]);
                    k += 1;
                }
                let ghost withdrawn = *self;
                self.emit(Output::Fault(fault));
                proof {
                    lemma_same_links(withdrawn, *self, Set::empty());
                }
            },
            None => {
                let ghost reserved = *self;
                self.pending = Some((batches, planned));
                proof {
                    lemma_same_links(reserved, *self, Set::empty());
                }
            },
        }
    }

    /// The pool's answer to a reservation.
    fn grown(&mut self, grown: Grown)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
    {
        let ghost pre = *self;
        let Grown { request, slot, through, placed } = grown;
        if slot >= self.entries.len() || slot >= self.contexts.reqs.len() {
            self.refuse();
            proof {
                lemma_same_links(pre, *self, Set::empty());
            }
            return;
        }
        let (reserved, group, rows, awaited) = match &self.entries[slot] {
            Some(e) => (
                e.id == request && e.reserved && e.ended.is_none(),
                e.group,
                e.rows,
                e.id == request && match &e.unanswered {
                    Some(u) => u.through == through,
                    None => false,
                },
            ),
            None => (false, 0, 0, false),
        };
        // The answer to a reservation withdrawn before it arrived.
        if awaited {
            self.answered(request, slot, group, placed);
            return;
        }
        if !reserved {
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
        let mut none: Vec<(usize, usize)> = Vec::new();
        if placed {
            self.contexts.take(CtxInput::Placed { request: slot, through });
            let ghost taken = self.contexts;
            let _ = self.drain_contexts(request, slot, group, rows, &mut none);
            proof {
                reveal(spec_placed);
                lemma_ctx_frame(pre, *self, slot as int, request);
                let r = self.requests.records_spec()[request];
                let c0 = pre.contexts.reqs@[slot as int];
                let c = self.contexts.reqs@[slot as int];
                let e = pre.entries@[slot as int].unwrap();
                assert(r == pre.requests.records_spec()[request]);
                assert(spec_runs(r, c0, e, pre.spec_scheduled(request), 0));
                if !spec_stutter(pre.contexts, taken) {
                    assert(spec_placed(pre.contexts, taken, slot, through));
                }
                assert(c.steps@.len() == c0.steps@.len());
                assert forall|i: int| 0 <= i < c.steps@.len() implies {
                    &&& (#[trigger] c.steps@[i]).bound == c0.steps@[i].bound
                    &&& c.steps@[i].forwarded == c0.steps@[i].forwarded
                    &&& c0.steps@[i].placed ==> c.steps@[i].placed
                } by {};
                assert forall|i: int| 0 <= i < r.steps@.len() implies {
                    &&& (#[trigger] r.steps@[i]).bound == c.steps@[i].bound
                    &&& c.steps@[i].placed
                    &&& !c.steps@[i].forwarded
                    &&& r.steps@[i].ranks_done.set_view() =~= Set::<u32>::empty()
                    &&& !r.steps@[i].context_committed
                    &&& r.steps@[i].committed == 0
                } by {
                    assert(r.steps@[i].bound == c0.steps@[i].bound);
                    assert(c0.steps@[i].placed);
                };
                assert(c.steps@.last() == c.steps@[c.steps@.len() - 1]);
                assert(self.spec_link(slot as int, spec_lag(Set::empty(), slot as int)));
                lemma_conclude(pre, *self, slot as int, request, Set::empty());
            }
        } else {
            // The reservation's step is dropped and its positions released; the request stays
            // ready with the positions the model stated.
            let before_len = self.contexts.reqs[slot].steps.len();
            self.contexts.take(CtxInput::Short { request: slot });
            let ghost taken = self.contexts;
            let _ = self.drain_contexts(request, slot, group, rows, &mut none);
            let shorted = slot < self.contexts.reqs.len() && self.contexts.reqs[slot].steps.len() < before_len;
            let ghost shrunk = *self;
            if shorted {
                self.set_marks(slot, false, rows);
            }
            proof {
                reveal(spec_short);
                let r = self.requests.records_spec()[request];
                let c0 = pre.contexts.reqs@[slot as int];
                let c = self.contexts.reqs@[slot as int];
                let e = pre.entries@[slot as int].unwrap();
                assert(r == pre.requests.records_spec()[request]);
                assert(spec_runs(r, c0, e, pre.spec_scheduled(request), 0));
                lemma_ctx_frame(pre, shrunk, slot as int, request);
                lemma_same_frame(shrunk, *self, slot as int, request);
                lemma_frame_trans(pre, shrunk, *self, slot as int, request);
                if shorted {
                    // The short reservation was the last step, the only one not placed.
                    assert(!spec_stutter(pre.contexts, taken));
                    assert(spec_short(pre.contexts, taken, slot));
                    if c0.steps@.last().placed {
                        lemma_all_placed(c0.steps@);
                    } else {
                        assert forall|i: int| 0 <= i < c0.steps@.len() - 1 implies (#[trigger] c0.steps@[i]).placed by {
                            assert(r.steps@[i].bound == c0.steps@[i].bound);
                        };
                        lemma_placed_but_last(c0.steps@);
                    }
                    assert(c.steps@ == c0.steps@.subrange(0, c0.steps@.len() - 1));
                    assert forall|i: int| 0 <= i < r.steps@.len() implies {
                        &&& (#[trigger] r.steps@[i]).bound == c.steps@[i].bound
                        &&& c.steps@[i].placed
                        &&& !c.steps@[i].forwarded
                        &&& r.steps@[i].ranks_done.set_view() =~= Set::<u32>::empty()
                        &&& !r.steps@[i].context_committed
                        &&& r.steps@[i].committed == 0
                    } by {
                        assert(c.steps@[i] == c0.steps@[i]);
                    };
                } else {
                    assert(c.steps@.len() >= c0.steps@.len());
                    if !spec_stutter(pre.contexts, taken) {
                        assert(spec_short(pre.contexts, taken, slot));
                        assert(false);
                    }
                }
                assert(self.spec_link(slot as int, spec_lag(Set::empty(), slot as int)));
                lemma_conclude(pre, *self, slot as int, request, Set::empty());
            }
            if shorted {
                let ghost before = *self;
                let stated = self.drop_planned(request);
                proof {
                    lemma_same_links(before, *self, Set::empty());
                }
                // A row set aside left the scheduler without the request's stated positions:
                // it holds them again, so the request stays ready, as any short row's does.
                if let Some(stated) = stated {
                    self.restate(slot, request, stated);
                }
            } else {
                let ghost before = *self;
                self.refuse();
                proof {
                    lemma_same_links(before, *self, Set::empty());
                }
            }
        }
    }

    /// The pool's answer to the `Grow` of a reservation of the request in `slot` withdrawn before
    /// it arrived ([`Unanswered`]). Placed, the pool holds the blocks of the cells only that
    /// reservation reserved, which are released; short, it gave them up, and they are
    /// forgotten. Either way the request may take its next step, and the model is asked it again
    /// ([`Serving::ask_again`]): whatever it stated before may name functions the groups no longer
    /// serve ([`Input::Invalidate`] while the answer was awaited).
    fn answered(&mut self, request: RequestId, slot: usize, group: GroupId, placed: bool)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
    {
        let ghost pre = *self;
        if slot >= self.entries.len() {
            return;
        }
        let unanswered = match self.take_entry(slot) {
            Some(mut e) => {
                let u = e.unanswered.take();
                self.put_entry(slot, Some(e));
                u
            },
            None => None,
        };
        let ghost taken = *self;
        proof {
            lemma_same_marks(pre, taken, Set::empty());
        }
        if let Some(u) = unanswered {
            if placed && u.cells.len() > 0 {
                self.emit(Output::Release(Release { request, slot, group, cells: u.cells }));
                proof {
                    lemma_same_links(taken, *self, Set::empty());
                }
            }
            self.ask_again(slot);
        }
    }

    /// `Input::Withdraw`: the open answer leaves whole, each of its reservations withdrawn,
    /// placed or not, and each of its requests asked again; nothing of it launches. The rows set
    /// aside from an answer leave the same way.
    fn withdraw(&mut self)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
    {
        let ghost pre = *self;
        let planned = match self.pending.take() {
            Some((_, planned)) => planned,
            None => Vec::new(),
        };
        let mut aside: Vec<(Work, Planned, u32)> = Vec::new();
        core::mem::swap(&mut aside, &mut self.aside);
        proof {
            lemma_same_links(pre, *self, Set::empty());
        }
        if planned.len() == 0 && aside.len() == 0 {
            let ghost taken = *self;
            self.refuse();
            proof {
                lemma_same_links(taken, *self, Set::empty());
            }
            return;
        }
        let mut k: usize = 0;
        while k < planned.len()
            invariant
                self.spec_inv(),
            decreases planned@.len() - k,
        {
            self.withdraw_planned(&planned[k]);
            self.ask_next(planned[k].row.slot);
            proof {
                assert(self.spec_linked(Set::empty()));
            }
            k += 1;
        }
        let mut k: usize = 0;
        while k < aside.len()
            invariant
                self.spec_inv(),
            decreases aside@.len() - k,
        {
            self.withdraw_planned(&aside[k].1);
            self.ask_next(aside[k].1.row.slot);
            proof {
                assert(self.spec_linked(Set::empty()));
            }
            k += 1;
        }
    }

    /// `Input::Defer`: the row of `request` leaves the open answer, its reservation kept and its
    /// `Grow` outstanding, and is set aside until the pool answers it ([`Serving::rejoin`]); the
    /// rest of the answer launches without it once the pool placed the rest. Refused unless the
    /// answer holds a reservation of `request` the pool has not placed and at least one other row.
    fn defer(&mut self, request: RequestId)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
    {
        let ghost pre = *self;
        let rows = match &self.pending {
            Some((_, planned)) => planned.len(),
            None => 0,
        };
        let unplaced = match self.slot_of(request) {
            Some(slot) => {
                let ours = match &self.entries[slot] {
                    Some(e) => e.id == request && e.reserved && e.ended.is_none(),
                    None => false,
                };
                let steps = &self.contexts.reqs[slot].steps;
                ours && steps.len() > 0 && !steps[steps.len() - 1].placed
            },
            None => false,
        };
        if rows < 2 || !unplaced {
            self.refuse();
            proof {
                lemma_same_links(pre, *self, Set::empty());
            }
            return;
        }
        let stated = match self.scheduler.pending(request) {
            Some(stated) => stated,
            None => 0,
        };
        match self.take_planned(request) {
            Some((work, row)) => {
                let slot = row.row.slot;
                self.aside.push((work, row, stated));
                proof {
                    lemma_same_links(pre, *self, Set::empty());
                }
                // While aside the scheduler holds no positions of the request: no decision
                // picks it, as none picks a request whose row waits in the open answer.
                self.restate(slot, request, 0);
            },
            None => {
                self.refuse();
                proof {
                    lemma_same_links(pre, *self, Set::empty());
                }
            },
        }
    }

    /// The scheduler holds `pending` positions as those the model stated for the next step of
    /// `request`, the request in `slot` (`Demand`), which keeps the steps it counts in flight.
    fn restate(&mut self, slot: usize, request: RequestId, pending: u32)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
    {
        let ghost pre = *self;
        if slot >= self.entries.len() || slot >= self.contexts.reqs.len() {
            return;
        }
        let ours = match &self.entries[slot] {
            Some(e) => e.id == request && e.ended.is_none(),
            None => false,
        };
        let runs = match self.contexts.reqs[slot].state {
            RequestState::Running => true,
            _ => false,
        };
        let held = match self.slot_of(request) {
            Some(s) => s == slot,
            None => false,
        };
        if !ours || !runs || !held || self.scheduler.pending(request).is_none() {
            return;
        }
        let ghost before = *self;
        self.scheduler.take(SchedInput::Demand { request, pending });
        let ghost taken = self.scheduler;
        let _ = self.drain_scheduler();
        proof {
            crate::scheduler::lemma_sched_step(before.scheduler, taken, SchedInput::Demand { request, pending });
            assert forall|x: RequestId| x != request implies #[trigger] self.spec_scheduled(x) == before.spec_scheduled(x) by {};
            lemma_sched_frame(before, *self, slot as int, request);
            lemma_except(before, Set::empty(), slot as int);
            assert(before.spec_link(slot as int, spec_lag(Set::empty(), slot as int)));
            let e = self.entries@[slot as int].unwrap();
            let r = self.requests.records_spec()[request];
            let c = self.contexts.reqs@[slot as int];
            assert(spec_live(r, c, e, before.spec_scheduled(request), 0));
            assert(spec_runs(r, c, e, before.spec_scheduled(request), 0));
            assert(self.spec_scheduled(request) is Some);
            assert(spec_count(self.spec_scheduled(request)) == spec_count(before.spec_scheduled(request)));
            lemma_runs_recounted(r, c, e, before.spec_scheduled(request), 0, self.spec_scheduled(request), 0);
            assert(spec_runs(r, c, e, self.spec_scheduled(request), 0));
            assert(self.spec_link(slot as int, spec_lag(Set::empty(), slot as int)));
            lemma_conclude(before, *self, slot as int, request, Set::empty());
        }
    }

    /// The rows set aside that the pool placed form the open answer, when none is open: their
    /// works in batches by group, in the order they were set aside. The scheduler judges them as
    /// they launch ([`Serving::try_launch`]). Rows the pool has not answered stay aside, and so
    /// do placed rows whose batches the scheduler has no room for.
    pub fn rejoin(&mut self)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
    {
        let ghost pre = *self;
        if self.pending.is_some() || self.aside.len() == 0 {
            return;
        }
        let mut held: Vec<(Work, Planned, u32)> = Vec::new();
        core::mem::swap(&mut held, &mut self.aside);
        let mut rest = reversed(held);
        let mut joined: Vec<(Work, Planned, u32)> = Vec::new();
        let mut waiting: Vec<(Work, Planned, u32)> = Vec::new();
        let mut batches: Vec<Batch> = Vec::new();
        let mut planned: Vec<Planned> = Vec::new();
        while rest.len() > 0
            invariant
                self.wf(),
            decreases rest@.len(),
        {
            let (work, row, stated) = match rest.pop() {
                Some(r) => r,
                None => break,
            };
            let slot = row.row.slot;
            let placed = slot < self.contexts.reqs.len() && self.contexts.reqs[slot].steps.len() > 0
                && self.contexts.reqs[slot].steps[self.contexts.reqs[slot].steps.len() - 1].placed;
            if placed {
                // The row's work joins its group's batch, or opens one.
                let mut at: Option<usize> = None;
                let mut bi: usize = 0;
                while bi < batches.len()
                    invariant
                        bi <= batches@.len(),
                        at matches Some(i) ==> i < batches@.len(),
                    decreases batches@.len() - bi,
                {
                    if at.is_none() && batches[bi].group == row.group {
                        at = Some(bi);
                    }
                    bi += 1;
                }
                if let Some(i) = at {
                    let mut batch = batches.remove(i);
                    batch.work.push(work.clone());
                    batches.insert(i, batch);
                } else {
                    let mut work_of: Vec<Work> = Vec::new();
                    work_of.push(work.clone());
                    batches.push(Batch { group: row.group, work: work_of });
                }
                planned.push(row.clone());
                joined.push((work, row, stated));
            } else {
                waiting.push((work, row, stated));
            }
        }
        if planned.len() > 0 && self.scheduler.formed(&batches) {
            self.aside = waiting;
            proof {
                lemma_same_links(pre, *self, Set::empty());
            }
            // The scheduler holds each joined request's stated positions again, from which the
            // launch takes the row's.
            let mut k: usize = 0;
            while k < joined.len()
                invariant
                    self.spec_inv(),
                decreases joined@.len() - k,
            {
                self.restate(joined[k].1.row.slot, joined[k].1.row.request, joined[k].2);
                k += 1;
            }
            let ghost restated = *self;
            self.pending = Some((batches, planned));
            proof {
                lemma_same_links(restated, *self, Set::empty());
            }
        } else {
            // No room for the placed rows' batches yet: every row stays aside, in its order.
            let mut back = reversed(joined);
            while back.len() > 0
                decreases back@.len(),
            {
                match back.pop() {
                    Some(r) => waiting.push(r),
                    None => {},
                }
            }
            self.aside = waiting;
            proof {
                lemma_same_links(pre, *self, Set::empty());
            }
        }
        self.try_launch();
    }

    /// `Input::Invalidate`: no answer the model gave before stands. The open answer leaves whole
    /// ([`Serving::withdraw`]), and each slot's request is asked again ([`Serving::ask_again`]).
    fn invalidate(&mut self)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
    {
        if self.pending.is_some() || self.aside.len() > 0 {
            self.withdraw();
        }
        let count = self.entries.len();
        let mut slot: usize = 0;
        while slot < count
            invariant
                self.spec_inv(),
            decreases count - slot,
        {
            self.ask_again(slot);
            slot += 1;
        }
    }

    /// Asks the model again what the request in `slot` computes next, when it runs, has no
    /// question open, no reservation, no copy between hosts, no withdrawn reservation awaiting
    /// the pool's answer and no lending drain holds it: the positions the model stated for its
    /// next step before are cleared (`Demand` of none), so no decision picks it until the new
    /// answer, and the question is asked whatever was asked before. A request whose question is
    /// open is left to that question's answer; one awaiting the pool's answer is asked again
    /// with it.
    fn ask_again(&mut self, slot: usize)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
    {
        if slot >= self.entries.len() || slot >= self.contexts.reqs.len() {
            return;
        }
        let (request, prompt, eligible) = match &self.entries[slot] {
            Some(e) => (
                e.id,
                e.prompt,
                // A request a lending drain holds is asked nothing more ([`Serving::hold`]).
                e.ended.is_none() && !e.reserved && e.question.is_none() && e.handoff.is_none()
                    && e.unanswered.is_none() && !e.lend_due,
            ),
            None => return,
        };
        let runs = match self.contexts.reqs[slot].state {
            RequestState::Running => true,
            _ => false,
        };
        if !runs || !eligible {
            return;
        }

        // The scheduler holds no positions for the request until the model answers again.
        self.demand(request, 0);
        self.ask(slot, request, prompt);
    }

    /// Launches the pending answer once the pool placed every reservation it holds: `Requests`
    /// records each work's step in flight, the scheduler launches the answer, and each group's
    /// batch leaves as a [`Launch`]. An answer the scheduler no longer takes, or one of whose rows
    /// can no longer launch, withdraws every reservation it holds and launches nothing.
    fn try_launch(&mut self)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
    {
        let ghost pre = *self;
        let ready = match &self.pending {
            None => false,
            Some((_, planned)) => {
                let mut all = true;
                let mut k: usize = 0;
                while k < planned.len()
                    invariant
                        self.spec_inv(),
                    decreases planned@.len() - k,
                {
                    let slot = planned[k].row.slot;
                    let placed = slot < self.contexts.reqs.len() && self.contexts.reqs[slot].steps.len() > 0
                        && self.contexts.reqs[slot].steps[self.contexts.reqs[slot].steps.len() - 1].placed;
                    if !placed {
                        all = false;
                    }
                    k += 1;
                }
                all
            },
        };
        if !ready {
            return;
        }
        let (batches, planned) = match self.pending.take() {
            Some(p) => p,
            None => return,
        };
        proof {
            lemma_same_links(pre, *self, Set::empty());
        }

        // The answer as the scheduler now judges it, and every row of it.
        let formed = self.scheduler.question() < u64::MAX && self.scheduler.formed(&batches);
        let mut valid = formed && match self.scheduler.check(&batches) {
            Ok(()) => true,
            Err(_) => false,
        } && covers(&batches, &planned);
        let mut k: usize = 0;
        while k < planned.len() && valid
            invariant
                self.spec_inv(),
                k <= planned@.len(),
                valid ==> self.scheduler.spec_question() < u64::MAX,
                valid ==> self.scheduler.spec_batches_formed(batches@),
                valid ==> self.scheduler.spec_batches_valid(batches@),
                valid ==> forall|r: RequestId| #[trigger] crate::scheduler::spec_batches_mention(batches@, r)
                    ==> spec_planned_has(planned@, r),
                valid ==> forall|j: int| 0 <= j < k ==> {
                    &&& spec_launchable(*self, #[trigger] planned@[j])
                    &&& crate::scheduler::spec_batches_mention(batches@, planned@[j].row.request)
                },
                valid ==> forall|i: int, j: int| 0 <= i < j < k ==> (#[trigger] planned@[i]).row.slot != (#[trigger] planned@[j]).row.slot,
            decreases planned@.len() - k,
        {
            let fits = self.launchable(&planned[k]) && mentions(&batches, planned[k].row.request);
            let mut distinct = true;
            let mut i: usize = 0;
            while i < k && distinct
                invariant
                    i <= k,
                    k < planned@.len(),
                    distinct ==> forall|j: int| 0 <= j < i ==> planned@[j].row.slot != planned@[k as int].row.slot,
                decreases k - i,
            {
                if planned[i].row.slot == planned[k].row.slot {
                    distinct = false;
                }
                i += 1;
            }
            if !fits || !distinct {
                valid = false;
            }
            k += 1;
        }
        if !valid {
            let ghost taken = *self;
            self.refuse();
            proof {
                lemma_same_links(taken, *self, Set::empty());
            }
            let mut k: usize = 0;
            while k < planned.len()
                invariant
                    self.spec_inv(),
                decreases planned@.len() - k,
            {
                self.withdraw_planned(&planned[k]);
                self.ask_next(planned[k].row.slot);
                proof {
                    assert(self.spec_linked(Set::empty()));
                }
                k += 1;
            }
            return;
        }
        let ghost scheduled = self.scheduler;

        // `Requests`: each work's step is in flight; the scheduler counts them once it launches.
        let ghost mut lagged: Set<int> = Set::empty();
        let mut k: usize = 0;
        while k < planned.len()
            invariant
                k <= planned@.len(),
                self.wf(),
                self.spec_linked(lagged),
                self.scheduler == scheduled,
                scheduled.spec_question() < u64::MAX,
                scheduled.spec_batches_formed(batches@),
                scheduled.spec_batches_valid(batches@),
                forall|r: RequestId| #[trigger] crate::scheduler::spec_batches_mention(batches@, r)
                    ==> spec_planned_has(planned@, r),
                forall|j: int| 0 <= j < planned@.len()
                    ==> crate::scheduler::spec_batches_mention(batches@, (#[trigger] planned@[j]).row.request),
                forall|j: int| k <= j < planned@.len() ==> spec_launchable(*self, #[trigger] planned@[j]),
                forall|i: int, j: int| 0 <= i < j < planned@.len() ==> (#[trigger] planned@[i]).row.slot != (#[trigger] planned@[j]).row.slot,
                forall|j: int| 0 <= j < k ==> lagged.contains((#[trigger] planned@[j]).row.slot as int),
                forall|j: int| 0 <= j < planned@.len() ==> {
                    &&& self.ids.map_view().dom().contains((#[trigger] planned@[j]).row.request)
                    &&& self.ids.map_view()[planned@[j].row.request] == planned@[j].row.slot
                },
                forall|s: int| #[trigger] lagged.contains(s) ==> exists|j: int| 0 <= j < k && (#[trigger] planned@[j]).row.slot == s,
            decreases planned@.len() - k,
        {
            let slot = planned[k].row.slot;
            let request = planned[k].row.request;
            let bound = planned[k].row.bound;
            let rows = match &self.entries[slot] {
                Some(e) => e.rows,
                None => 0,
            };
            let ghost before = *self;
            proof {
                assert(spec_launchable(before, planned@[k as int]));
                assert(!lagged.contains(slot as int)) by {
                    if lagged.contains(slot as int) {
                        let j = choose|j: int| 0 <= j < k && (#[trigger] planned@[j]).row.slot == slot;
                        assert(planned@[j].row.slot != planned@[k as int].row.slot);
                    }
                };
                assert(before.spec_link(slot as int, spec_lag(lagged, slot as int)));
                lemma_except(before, lagged, slot as int);
            }
            self.requests.take(ReqInput::Launch { request, bound });
            self.drain_requests(End::Failed);
            let ghost launched = *self;
            if rows < usize::MAX {
                self.set_marks(slot, false, rows + 1);
            }
            proof {
                lemma_req_frame(before, launched, slot as int, request);
                lemma_same_frame(launched, *self, slot as int, request);
                lemma_frame_trans(before, launched, *self, slot as int, request);
                let l2 = lagged.insert(slot as int);
                let r0 = before.requests.records_spec()[request];
                let r = self.requests.records_spec()[request];
                let c = self.contexts.reqs@[slot as int];
                assert(r.steps@.len() == r0.steps@.len() + 1);
                assert(r0.steps@.len() < usize::MAX);
                assert forall|i: int| 0 <= i < r.steps@.len() implies {
                    &&& (#[trigger] r.steps@[i]).bound == c.steps@[i].bound
                    &&& c.steps@[i].placed
                    &&& !c.steps@[i].forwarded
                    &&& r.steps@[i].ranks_done.set_view() =~= Set::<u32>::empty()
                    &&& !r.steps@[i].context_committed
                    &&& r.steps@[i].committed == 0
                } by {
                    if i < r0.steps@.len() {
                        assert(r.steps@[i] == r0.steps@[i]);
                    } else {
                        assert(c.steps@[i] == c.steps@.last());
                    }
                };
                assert(spec_linked_except(before, l2, slot as int)) by {
                    assert forall|s: int| 0 <= s < before.entries@.len() && s != slot implies
                        #[trigger] before.spec_link(s, spec_lag(l2, s)) by {
                        assert(before.spec_link(s, spec_lag(lagged, s)));
                    };
                };
                assert(self.spec_link(slot as int, spec_lag(l2, slot as int)));
                lemma_conclude(before, *self, slot as int, request, l2);
                assert forall|j: int| k < j < planned@.len() implies spec_launchable(*self, #[trigger] planned@[j]) by {
                    let pj = planned@[j];
                    let x = pj.row.request;
                    assert(spec_launchable(before, pj));
                    assert(pj.row.slot != slot);
                    assert(x != request);
                    assert(before.ids.map_view().dom().contains(x));
                    let a = before.requests.records_spec()[x];
                    let b = self.requests.records_spec()[x];
                    assert(crate::requests::rec_tla_eq(b, a));
                    assert forall|i: int| 0 <= i < a.steps@.len() implies (#[trigger] a.steps@[i]).bound == b.steps@[i].bound by {
                        assert(crate::requests::step_tla_eq(b.steps@[i], a.steps@[i]));
                    };
                    lemma_in_flight_eq(a.steps@, b.steps@);
                    assert(spec_counted(self.spec_scheduled(x), before.spec_scheduled(x)));
                };
                lagged = l2;
            }
            k += 1;
        }

        // The scheduler launches the answer and counts every row of it.
        let ghost before = *self;
        self.scheduler.apply(batches);
        let ghost taken = self.scheduler;
        let launches = self.drain_scheduler();
        proof {
            assert(Scheduler::spec_picked_accepted(before.scheduler, taken, before.scheduler.spec_question(), batches@));
            lemma_launched(before, *self, taken, lagged, planned@, batches@);
        }

        // Each group's batch leaves with its rows.
        let mut slots: Vec<usize> = Vec::new();
        let mut planned = planned;
        let mut launches = reversed(launches);
        while launches.len() > 0
            invariant
                self.spec_inv(),
            decreases launches@.len(),
        {
            let launch = match launches.pop() {
                Some(l) => l,
                None => break,
            };
            let group = launch.group();
            let mut rows: Vec<LaunchRow> = Vec::new();
            let mut rest: Vec<Planned> = Vec::new();
            let mut others = reversed(planned);
            while others.len() > 0
                decreases others@.len(),
            {
                match others.pop() {
                    Some(p) => {
                        if p.group == group {
                            slots.push(p.row.slot);
                            rows.push(p.row);
                        } else {
                            rest.push(p);
                        }
                    },
                    None => {},
                }
            }
            planned = rest;
            let ghost before = *self;
            self.emit(Output::Launch(Launch { launch, rows }));
            proof {
                lemma_same_links(before, *self, Set::empty());
            }
        }

        // The steps in flight changed: the model is asked for the step after them.
        let mut k: usize = 0;
        while k < slots.len()
            invariant
                self.spec_inv(),
            decreases slots@.len() - k,
        {
            self.ask_next(slots[k]);
            k += 1;
        }
    }
}

// ---------------------------------------------------------------------------
// The end of a batch: what each machine's transition leaves of the request
// ---------------------------------------------------------------------------

/// `Forward` of a request none of whose steps ran: its oldest step ran, its record the request's
/// followed by the tokens it committed.
proof fn lemma_forwarded(pre: Contexts, post: Contexts, slot: usize, tokens: Seq<Token>)
    requires
        spec_forward(pre, post, slot, tokens),
        spec_ran_count(pre.reqs@[slot as int].steps@) == 0,
    ensures
        post.reqs@.len() == pre.reqs@.len(),
        forall|s: int| 0 <= s < pre.reqs@.len() && s != slot ==> #[trigger] post.reqs@[s] == pre.reqs@[s],
        pre.reqs@[slot as int].steps@.len() > 0,
        ({
            let p = pre.reqs@[slot as int];
            let q = post.reqs@[slot as int];
            &&& q.state == RequestState::Running
            &&& q.n == p.n
            &&& q.rec@ == p.rec@
            &&& q.steps@.len() == p.steps@.len()
            &&& forall|j: int| 0 < j < p.steps@.len() ==> #[trigger] q.steps@[j] == p.steps@[j]
            &&& q.steps@[0].forwarded
            &&& q.steps@[0].bound == p.steps@[0].bound
            &&& q.steps@[0].record@ == p.rec@ + tokens
        }),
{
    reveal(spec_forward);
    let p = pre.reqs@[slot as int];
    let s = p.steps@[0];
    let top = spec_dev_n(p) + s.bound as int;
    if top < spec_dev_rec(p).len() as int {
        assert(p.rec@ + tokens =~= p.rec@);
    }
}

/// `Commit` of a request whose oldest step ran: below the length limit the step lands, its
/// committed positions and record becoming the request's; at the limit the request ends.
proof fn lemma_committed(pre: Contexts, post: Contexts, slot: usize, snapshots: Seq<usize>)
    requires
        spec_commit(pre, post, slot, snapshots),
    ensures
        post.reqs@.len() == pre.reqs@.len(),
        forall|s: int| 0 <= s < pre.reqs@.len() && s != slot ==> #[trigger] post.reqs@[s] == pre.reqs@[s],
        post.reqs@[slot as int].state == RequestState::Running
            || post.reqs@[slot as int].state == RequestState::Done,
        post.reqs@[slot as int].state == RequestState::Running ==> {
            let p = pre.reqs@[slot as int];
            let q = post.reqs@[slot as int];
            &&& p.steps@.len() > 0
            &&& q.n == p.steps@[0].committed_pos
            &&& q.rec@ == p.steps@[0].record@
            &&& q.steps@ == p.steps@.subrange(1, p.steps@.len() as int)
        },
{
    reveal(spec_commit);
}

/// What a step of `Requests` keeps of record `q` and of every other record (`a` before, `b`
/// after): all but its steps, and the steps but the oldest.
pub(crate) open spec fn spec_head_only(pre: Requests, post: Requests, q: RequestId) -> bool {
    let a = pre.records_spec()[q];
    let b = post.records_spec()[q];
    &&& post.records_spec().dom() =~= pre.records_spec().dom()
    &&& crate::requests::other_records_unchanged(pre, post, q)
    &&& post.ranks_spec() =~= pre.ranks_spec()
    &&& post.engine_alive_spec() == pre.engine_alive_spec()
    &&& post.max_in_flight_spec() == pre.max_in_flight_spec()
    &&& b.state == a.state
    &&& b.prompt@ == a.prompt@
    &&& b.generated@ == a.generated@
    &&& b.rec_pos == a.rec_pos
    &&& b.mounted == a.mounted
    &&& b.steps@.len() == a.steps@.len()
    &&& forall|j: int| 0 < j < a.steps@.len() ==> #[trigger] b.steps@[j] == a.steps@[j]
    &&& b.steps@[0].bound == a.steps@[0].bound
}

/// `RankFinish` on the only rank, of a request whose oldest step no rank ended and nothing of
/// it committed: rank 0 ended it.
proof fn lemma_rank_finished(pre: Requests, post: Requests, q: RequestId)
    requires
        spec_take(pre, post, ReqInput::RankFinish { request: q, rank: 0 }),
        pre.engine_alive_spec(),
        pre.ranks_spec() =~= Set::<u32>::empty().insert(0),
        pre.records_spec().dom().contains(q),
        pre.records_spec()[q].mounted,
        pre.records_spec()[q].steps@.len() >= 1,
        !pre.records_spec()[q].steps@[0].context_committed,
        pre.records_spec()[q].steps@[0].ranks_done.set_view() =~= Set::<u32>::empty(),
    ensures
        spec_head_only(pre, post, q),
        post.records_spec()[q].steps@[0].ranks_done.set_view() =~= pre.ranks_spec(),
        !post.records_spec()[q].steps@[0].context_committed,
{
    let a = pre.records_spec()[q];
    assert(!a.steps@[0].ranks_done.set_view().contains(0));
    assert(crate::requests::spec_rank_finish_guard(pre, q, 0));
    // The step rank 0 ends is the oldest: no older one was ended or committed.
    assert forall|idx: int|
        #![trigger a.steps@[idx]]
        0 <= idx < a.steps@.len()
        && (forall|j: int| 0 <= j < idx ==>
            (a.steps@[j].context_committed || a.steps@[j].ranks_done.set_view().contains(0)))
        implies idx == 0 by {
        if idx > 0 {
            assert(a.steps@[0].context_committed || a.steps@[0].ranks_done.set_view().contains(0));
        }
    };
}

/// `ContextCommit` that took the oldest step of a request, which nothing committed before: its
/// `committed` positions committed.
proof fn lemma_context_committed(pre: Requests, post: Requests, q: RequestId, committed: usize)
    requires
        spec_take(pre, post, ReqInput::ContextCommit { request: q, committed }),
        pre.records_spec().dom().contains(q),
        pre.records_spec()[q].steps@.len() >= 1,
        !pre.records_spec()[q].steps@[0].context_committed,
        post.records_spec().dom().contains(q),
        post.records_spec()[q].steps@.len() >= 1,
        post.records_spec()[q].steps@[0].context_committed,
    ensures
        spec_head_only(pre, post, q),
        post.records_spec()[q].steps@[0].context_committed,
        post.records_spec()[q].steps@[0].committed == committed,
{
    let a = pre.records_spec()[q];
    if !crate::requests::spec_context_commit_guard(pre, q, committed) {
        assert(post.records_spec()[q] == pre.records_spec()[q]);
    }
    assert forall|idx: int|
        #![trigger a.steps@[idx]]
        0 <= idx < a.steps@.len() && (forall|j: int| 0 <= j < idx ==> a.steps@[j].context_committed)
        implies idx == 0 by {
        if idx > 0 {
            assert(a.steps@[0].context_committed);
        }
    };
}

/// `RecordCommitTokens` that took the oldest step of a request and left it running: the step's
/// committed positions and tokens are the record's.
proof fn lemma_recorded(
    pre: Requests,
    post: Requests,
    q: RequestId,
    tokens: Vec<Token>,
    named: BTreeMap<String, Vec<u8>>,
)
    requires
        spec_take(pre, post, ReqInput::RecordCommitTokens { request: q, tokens, named_outputs: named }),
        pre.records_spec().dom().contains(q),
        pre.records_spec()[q].state == RecordState::Running,
        post.records_spec().dom().contains(q),
        post.records_spec()[q].state == RecordState::Running,
        post.records_spec()[q].steps@.len() < pre.records_spec()[q].steps@.len(),
    ensures
        crate::requests::spec_record_commit_tokens(pre, post, q, tokens@),
{
    if !crate::requests::spec_record_guard(pre, q, tokens@) {
        assert(post.records_spec()[q] == pre.records_spec()[q]);
    }
}

/// The agreements of a request whose oldest step landed in `Contexts` and in `Requests`, below
/// the length limit and meeting no stop fact: L1 to L3 hold again, the scheduler's count no
/// longer lagging.
proof fn lemma_landed(
    r0: RequestRecord,
    r3: RequestRecord,
    c0: CtxRequest,
    c3: CtxRequest,
    e0: Entry,
    e3: Entry,
    scheduled: Option<(u32, Option<GroupId>, u32, u32)>,
    tokens: Seq<Token>,
)
    requires
        spec_runs(r0, c0, e0, scheduled, 1),
        r3.state == RecordState::Running,
        r3.mounted,
        c3.state == RequestState::Running,
        r3.rec_pos == c3.n,
        c3.rec@ == c0.rec@ + tokens,
        r3.prompt@ == r0.prompt@,
        r3.generated@ == r0.generated@ + tokens,
        c3.steps@.len() == c0.steps@.len() - 1,
        forall|i: int| 0 <= i < c3.steps@.len() ==> #[trigger] c3.steps@[i] == c0.steps@[i + 1],
        r3.steps@.len() == r0.steps@.len() - 1,
        forall|i: int| 0 <= i < r3.steps@.len() ==> #[trigger] r3.steps@[i] == r0.steps@[i + 1],
        e3.reserved == e0.reserved,
        e3.rows as int == e0.rows as int - 1,
    ensures
        spec_runs(r3, c3, e3, scheduled, 0),
{
    assert(c3.rec@ =~= r3.prompt@ + r3.generated@) by {
        assert(r0.prompt@ + r0.generated@ + tokens =~= r0.prompt@ + (r0.generated@ + tokens));
    };
    assert forall|i: int| 0 <= i < r3.steps@.len() implies {
        &&& (#[trigger] r3.steps@[i]).bound == c3.steps@[i].bound
        &&& c3.steps@[i].placed
        &&& !c3.steps@[i].forwarded
        &&& r3.steps@[i].ranks_done.set_view() =~= Set::<u32>::empty()
        &&& !r3.steps@[i].context_committed
        &&& r3.steps@[i].committed == 0
    } by {
        assert(r3.steps@[i] == r0.steps@[i + 1]);
        assert(c3.steps@[i] == c0.steps@[i + 1]);
        assert(r0.steps@[i + 1].bound == c0.steps@[i + 1].bound);
    };
    if e3.reserved {
        assert(c3.steps@.last() == c3.steps@[c3.steps@.len() - 1]);
        assert(c3.steps@[c3.steps@.len() - 1] == c0.steps@[c0.steps@.len() - 1]);
    }
}

/// A row of the batch that ended, its request held in slot `slot` and counted out of the batch
/// by the scheduler (`(request, slot)`): the request runs there.
pub(crate) open spec fn spec_member(s: Serving, group: GroupId, m: (RequestId, usize)) -> bool {
    let (request, slot) = m;
    &&& s.ids.map_view().dom().contains(request)
    &&& s.ids.map_view()[request] == slot
    &&& (slot as int) < s.entries@.len()
    &&& s.entries@[slot as int] is Some
    &&& s.entries@[slot as int].unwrap().id == request
    &&& s.entries@[slot as int].unwrap().ended is None
    &&& s.scheduler.spec_requests_map().dom().contains(request)
    &&& s.scheduler.spec_requests_map()[request].1 == Some(group)
    &&& s.scheduler.spec_requests_map()[request].2 >= 1
}

/// `l` holds the slots of `members` from the `k`th on.
pub(crate) open spec fn spec_member_slots(l: Set<int>, members: Seq<(RequestId, usize)>, k: int) -> bool {
    forall|s: int| #[trigger] l.contains(s) <==> exists|j: int| k <= j < members.len() && (#[trigger] members[j]).1 as int == s
}

/// The scheduler counted the batch `done` out of group `group`: its members (the requests of it
/// whose steps run on the group, `members`) lag by one step, and every other request is as it was.
proof fn lemma_counted_out(
    pre: Serving,
    post: Serving,
    taken: Scheduler,
    step: u64,
    group: GroupId,
    done: Seq<RequestId>,
    members: Seq<(RequestId, usize)>,
    lagged: Set<int>,
)
    requires
        pre.spec_inv(),
        spec_member_slots(lagged, members, 0),
        pre.scheduler.spec_finishes_oldest(step, group),
        Scheduler::spec_finished(pre.scheduler, taken, step, group),
        (group as int) < pre.scheduler.spec_group_batches().len(),
        pre.scheduler.spec_group_batches()[group as int]@.len() > 0,
        done == pre.scheduler.spec_group_batches()[group as int]@[0]@,
        post.scheduler.spec_requests_map() == taken.spec_requests_map(),
        post.requests.records_spec() == pre.requests.records_spec(),
        post.requests.ranks_spec() == pre.requests.ranks_spec(),
        post.requests.engine_alive_spec() == pre.requests.engine_alive_spec(),
        post.contexts.reqs@ == pre.contexts.reqs@,
        post.entries@ == pre.entries@,
        post.ids.map_view() == pre.ids.map_view(),
        forall|j: int| 0 <= j < members.len() ==> spec_member(pre, group, #[trigger] members[j]),
        forall|j: int| 0 <= j < members.len()
            ==> crate::scheduler::spec_vec_contains(done, (#[trigger] members[j]).0),
        forall|r: RequestId|
            pre.scheduler.spec_requests_map().dom().contains(r)
            && pre.scheduler.spec_requests_map()[r].1 == Some(group)
            && #[trigger] crate::scheduler::spec_vec_contains(done, r)
            ==> exists|j: int| 0 <= j < members.len() && (#[trigger] members[j]).0 == r,
    ensures
        post.spec_linked(lagged),
{
    let m0 = pre.scheduler.spec_requests_map();
    let m1 = post.scheduler.spec_requests_map();
    assert(m1.dom() == m0.dom());
    assert forall|s: int| 0 <= s < post.entries@.len() implies #[trigger] post.spec_link(s, spec_lag(lagged, s)) by {
        assert(pre.spec_link(s, spec_lag(Set::empty(), s)));
        match pre.entries@[s] {
            None => {},
            Some(e) => {
                let id = e.id;
                if lagged.contains(s) {
                    let j = choose|j: int| 0 <= j < members.len() && (#[trigger] members[j]).1 as int == s;
                    assert(spec_member(pre, group, members[j]));
                    assert(members[j].0 == id);
                    assert(crate::scheduler::spec_vec_contains(done, id));
                    assert(e.ended is None);
                } else {
                    if m0.dom().contains(id) && m0[id].1 == Some(group) && crate::scheduler::spec_vec_contains(done, id) {
                        let j = choose|j: int| 0 <= j < members.len() && (#[trigger] members[j]).0 == id;
                        assert(spec_member(pre, group, members[j]));
                        assert(members[j].1 as int == s);
                        assert(lagged.contains(s));
                    }
                    if m0.dom().contains(id) {
                        assert(m1[id] == m0[id]);
                    }
                }
            },
        }
    };
    assert forall|id: RequestId| #[trigger] post.scheduler.spec_requests_map().dom().contains(id)
        implies post.ids.map_view().dom().contains(id) by {
        assert(m0.dom().contains(id));
    };
}

/// Whether a row of `members` is in slot `slot`.
fn holds_slot(members: &Vec<(RequestId, usize)>, slot: usize) -> (res: bool)
    ensures
        res == exists|j: int| 0 <= j < members@.len() && (#[trigger] members@[j]).1 == slot,
{
    let mut j: usize = 0;
    while j < members.len()
        invariant
            j <= members@.len(),
            forall|k: int| 0 <= k < j ==> (#[trigger] members@[k]).1 != slot,
        decreases members@.len() - j,
    {
        if members[j].1 == slot {
            return true;
        }
        j += 1;
    }
    false
}

/// Takes the outcome of `request`'s row out of `results`; a row with no outcome failed.
fn take_outcome(results: &mut Vec<(RequestId, usize, RowOutcome)>, request: RequestId) -> RowOutcome {
    let mut found: Option<RowOutcome> = None;
    let mut rest: Vec<(RequestId, usize, RowOutcome)> = Vec::new();
    core::mem::swap(results, &mut rest);
    let mut rest = reversed(rest);
    while rest.len() > 0
        decreases rest@.len(),
    {
        match rest.pop() {
            Some((r, slot, outcome)) => {
                let first = r == request && found.is_none();
                if first {
                    found = Some(outcome);
                } else {
                    results.push((r, slot, outcome));
                }
            },
            None => {},
        }
    }
    match found {
        Some(outcome) => outcome,
        None => RowOutcome::Failed,
    }
}

impl Serving {
    /// Ends the request in `slot`, which stays held there in every machine since `pre` while
    /// nothing but what is kept of it changed.
    fn end_framed(
        &mut self,
        slot: usize,
        cause: End,
        Ghost(pre): Ghost<Serving>,
        Ghost(l): Ghost<Set<int>>,
        Ghost(id): Ghost<RequestId>,
    )
        requires
            old(self).wf(),
            spec_linked_except(pre, l, slot as int),
            spec_frame(pre, *old(self), slot as int, id),
            slot < pre.entries@.len(),
            pre.entries@[slot as int] is Some,
            pre.entries@[slot as int].unwrap().id == id,
            pre.ids.map_view().dom().contains(id),
            pre.ids.map_view()[id] == slot,
            pre.requests.records_spec().dom().contains(id),
            old(self).entries@.len() == pre.entries@.len(),
            old(self).contexts.reqs@.len() == pre.contexts.reqs@.len(),
            old(self).entries@[slot as int] is Some,
            old(self).entries@[slot as int].unwrap().id == id,
            old(self).ids.map_view() == pre.ids.map_view(),
            old(self).requests.records_spec().dom().contains(id),
            old(self).contexts.reqs@[slot as int].state != RequestState::Free,
        ensures
            final(self).wf(),
            final(self).spec_linked(l.remove(slot as int)),
            final(self).entries@.len() == old(self).entries@.len(),
            forall|s: int| 0 <= s < old(self).entries@.len() && s != slot
                ==> #[trigger] final(self).entries@[s] == old(self).entries@[s],
    {
        proof {
            lemma_except_frame(pre, *self, l, slot as int, id);
            assert(self.entries@.len() <= self.contexts.reqs@.len());
        }
        self.end(slot, cause, Ghost(l));
    }

    /// The end of a launched batch: the scheduler counts the batch out of its group, then each
    /// request it counted out commits its row (or ends, for a row that failed), and each row of
    /// a request that already ended leaves the device. A batch reported out of the order its
    /// group ran them changes nothing.
    fn finished(&mut self, finished: Finished)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
    {
        let ghost pre = *self;
        let Finished { launch, rows, outcomes } = finished;
        let group = launch.group();
        let step = launch.step();
        if !self.scheduler.finishes_oldest(step, group) {
            self.refuse();
            proof {
                lemma_same_links(pre, *self, Set::empty());
            }
            return;
        }

        // The requests the scheduler counts out of the batch: those of it whose steps run on the
        // group, each slot once.
        let batch = self.scheduler.oldest_batch(group);
        let mut members: Vec<(RequestId, usize)> = Vec::new();
        let ghost mut l: Set<int> = Set::empty();
        let mut i: usize = 0;
        while i < batch.len()
            invariant
                *self == pre,
                pre.spec_inv(),
                i <= batch@.len(),
                spec_member_slots(l, members@, 0),
                forall|j: int| 0 <= j < members@.len() ==> spec_member(pre, group, #[trigger] members@[j]),
                forall|j: int| 0 <= j < members@.len()
                    ==> crate::scheduler::spec_vec_contains(batch@, (#[trigger] members@[j]).0),
                forall|j: int, k: int| 0 <= j < k < members@.len()
                    ==> (#[trigger] members@[j]).1 != (#[trigger] members@[k]).1,
                forall|k: int| 0 <= k < i
                    && pre.scheduler.spec_requests_map().dom().contains(#[trigger] batch@[k])
                    && pre.scheduler.spec_requests_map()[batch@[k]].1 == Some(group)
                    ==> exists|j: int| 0 <= j < members@.len() && (#[trigger] members@[j]).0 == batch@[k],
            decreases batch@.len() - i,
        {
            let ghost members0 = members@;
            let request = batch[i];
            let counted = match self.scheduler.scheduled_group(request) {
                Some(Some(g)) => g == group,
                _ => false,
            };
            if counted {
                proof {
                    // The scheduler holds only requests `Serving` holds, and none that ended.
                    assert(pre.ids.map_view().dom().contains(request));
                    let s = pre.ids.map_view()[request];
                    assert(pre.spec_link(s as int, spec_lag(Set::empty(), s as int)));
                }
                match self.slot_of(request) {
                    Some(slot) => {
                        if !holds_slot(&members, slot) {
                            let ghost listed = members@;
                            members.push((request, slot));
                            proof {
                                let l2 = l.insert(slot as int);
                                assert forall|s: int| #[trigger] l2.contains(s) <==> exists|j: int| 0 <= j < members@.len() && (#[trigger] members@[j]).1 as int == s by {
                                    if s == slot as int {
                                        assert(members@[members@.len() - 1].1 as int == s);
                                    } else if l2.contains(s) {
                                        let j = choose|j: int| 0 <= j < listed.len() && (#[trigger] listed[j]).1 as int == s;
                                        assert(members@[j] == listed[j]);
                                    } else if exists|j: int| 0 <= j < members@.len() && (#[trigger] members@[j]).1 as int == s {
                                        let j = choose|j: int| 0 <= j < members@.len() && (#[trigger] members@[j]).1 as int == s;
                                        assert(j < listed.len());
                                        assert(listed[j] == members@[j]);
                                    }
                                };
                                l = l2;
                                assert(spec_member(pre, group, members@[members@.len() - 1]));
                                assert(crate::scheduler::spec_vec_contains(batch@, request));
                            }
                        } else {
                            proof {
                                let j = choose|j: int| 0 <= j < members@.len() && (#[trigger] members@[j]).1 == slot;
                                assert(spec_member(pre, group, members@[j]));
                                assert(members@[j].0 == request);
                            }
                        }
                    },
                    None => {},
                }
                proof {
                    assert(exists|j: int| 0 <= j < members@.len() && (#[trigger] members@[j]).0 == request);
                }
            }
            proof {
                assert forall|k: int| 0 <= k < i + 1
                    && pre.scheduler.spec_requests_map().dom().contains(#[trigger] batch@[k])
                    && pre.scheduler.spec_requests_map()[batch@[k]].1 == Some(group)
                    implies exists|j: int| 0 <= j < members@.len() && (#[trigger] members@[j]).0 == batch@[k] by {
                    if k == i {
                        assert(counted);
                    } else {
                        let j = choose|j: int| 0 <= j < members0.len() && (#[trigger] members0[j]).0 == batch@[k];
                        assert(members@[j] == members0[j]);
                    }
                };
            }
            i += 1;
        }

        // The scheduler counts the batch out of its group.
        let ghost before = *self;
        let ghost counted_out = SchedInput::Finished(crate::scheduler::Finished { step, group });
        self.scheduler.take(SchedInput::Finished(crate::scheduler::Finished { step, group }));
        let ghost taken = self.scheduler;
        let _ = self.drain_scheduler();
        proof {
            crate::scheduler::lemma_sched_step(before.scheduler, taken, counted_out);
            assert forall|r: RequestId|
                pre.scheduler.spec_requests_map().dom().contains(r)
                && pre.scheduler.spec_requests_map()[r].1 == Some(group)
                && #[trigger] crate::scheduler::spec_vec_contains(batch@, r)
                implies exists|j: int| 0 <= j < members@.len() && (#[trigger] members@[j]).0 == r by {
                let k = choose|k: int| 0 <= k < batch@.len() && batch@[k] == r;
                assert(pre.scheduler.spec_requests_map().dom().contains(batch@[k]));
            };
            lemma_counted_out(pre, *self, taken, step, group, batch@, members@, l);
        }

        // Each row with its outcome, in the order of the batch's rows.
        let mut outcomes = outcomes;
        while outcomes.len() > rows.len()
            invariant
                self.wf(),
                self.spec_linked(l),
            decreases outcomes@.len(),
        {
            let _ = outcomes.pop();
        }
        let mut results: Vec<(RequestId, usize, RowOutcome)> = Vec::new();
        let mut i: usize = rows.len();
        while i > 0
            invariant
                self.wf(),
                self.spec_linked(l),
                i <= rows@.len(),
                outcomes@.len() <= i,
            decreases i,
        {
            i -= 1;
            let outcome = if outcomes.len() == i + 1 {
                match outcomes.pop() {
                    Some(o) => o,
                    None => RowOutcome::Failed,
                }
            } else {
                RowOutcome::Failed
            };
            results.push((rows[i].request, rows[i].slot, outcome));
        }

        // Each request the scheduler counted out commits its row.
        let mut k: usize = 0;
        while k < members.len()
            invariant
                self.wf(),
                self.spec_linked(l),
                k <= members@.len(),
                spec_member_slots(l, members@, k as int),
                forall|j: int, j2: int| 0 <= j < j2 < members@.len()
                    ==> (#[trigger] members@[j]).1 != (#[trigger] members@[j2]).1,
                self.entries@.len() == pre.entries@.len(),
                forall|j: int| k <= j < members@.len() ==> {
                    let slot = (#[trigger] members@[j]).1 as int;
                    &&& slot < self.entries@.len()
                    &&& self.entries@[slot] is Some
                    &&& self.entries@[slot].unwrap().ended is None
                },
            decreases members@.len() - k,
        {
            let (request, slot) = members[k];
            let outcome = take_outcome(&mut results, request);
            let ghost before = *self;
            proof {
                assert(l.contains(slot as int)) by {
                    assert(members@[k as int].1 as int == slot as int);
                };
            }
            self.finish_row(slot, outcome, Ghost(l));
            proof {
                let l2 = l.remove(slot as int);
                assert forall|s: int| #[trigger] l2.contains(s) <==> exists|j: int| k + 1 <= j < members@.len() && (#[trigger] members@[j]).1 as int == s by {
                    if exists|j: int| k + 1 <= j < members@.len() && (#[trigger] members@[j]).1 as int == s {
                        let j = choose|j: int| k + 1 <= j < members@.len() && (#[trigger] members@[j]).1 as int == s;
                        assert(members@[k as int].1 != members@[j].1);
                        assert(l.contains(s));
                    }
                    if l2.contains(s) {
                        assert(l.contains(s));
                        let j = choose|j: int| k <= j < members@.len() && (#[trigger] members@[j]).1 as int == s;
                        assert(j != k);
                    }
                };
                assert forall|j: int| k + 1 <= j < members@.len() implies {
                    let slot2 = (#[trigger] members@[j]).1 as int;
                    &&& slot2 < self.entries@.len()
                    &&& self.entries@[slot2] is Some
                    &&& self.entries@[slot2].unwrap().ended is None
                } by {
                    assert(members@[k as int].1 != members@[j].1);
                    assert(before.entries@[members@[j].1 as int] is Some);
                };
                l = l2;
            }
            k += 1;
        }
        proof {
            assert(l =~= Set::<int>::empty()) by {
                assert forall|s: int| !l.contains(s) by {
                    if l.contains(s) {
                        let j = choose|j: int| k <= j < members@.len() && (#[trigger] members@[j]).1 as int == s;
                    }
                };
            };
        }

        // The rows of requests that already ended leave the device.
        while results.len() > 0
            invariant
                self.spec_inv(),
            decreases results@.len(),
        {
            match results.pop() {
                Some((request, slot, _)) => self.retire_row(request, slot),
                None => {},
            }
        }
    }

    /// One row of the batch that ended, of the running request in `slot` the scheduler counted
    /// out of the batch (`l` holds the slot): `Contexts` records what the device computed and
    /// commits the step, then `Requests` commits the same positions and records the tokens. A
    /// row that failed, or a result a machine does not take, ends the request; so does a token
    /// meeting a stop fact, or the record reaching the length limit.
    fn finish_row(&mut self, slot: usize, outcome: RowOutcome, Ghost(l): Ghost<Set<int>>)
        requires
            old(self).wf(),
            old(self).spec_linked(l),
            l.contains(slot as int),
            slot < old(self).entries@.len(),
            old(self).entries@[slot as int] is Some,
            old(self).entries@[slot as int].unwrap().ended is None,
        ensures
            final(self).wf(),
            final(self).spec_linked(l.remove(slot as int)),
            final(self).entries@.len() == old(self).entries@.len(),
            forall|s: int| 0 <= s < old(self).entries@.len() && s != slot ==> {
                &&& (#[trigger] final(self).entries@[s]).is_some() == old(self).entries@[s].is_some()
                &&& old(self).entries@[s].is_some() ==> {
                    &&& final(self).entries@[s].unwrap().id == old(self).entries@[s].unwrap().id
                    &&& final(self).entries@[s].unwrap().ended == old(self).entries@[s].unwrap().ended
                }
            },
    {
        let ghost pre = *self;
        let (request, group, reserved, rows) = match &self.entries[slot] {
            Some(e) => (e.id, e.group, e.reserved, e.rows),
            None => return,
        };
        let ghost r0 = pre.requests.records_spec()[request];
        let ghost c0 = pre.contexts.reqs@[slot as int];
        let ghost e0 = pre.entries@[slot as int].unwrap();
        proof {
            assert(pre.spec_link(slot as int, spec_lag(l, slot as int)));
            lemma_except(pre, l, slot as int);
            assert(spec_runs(r0, c0, e0, pre.spec_scheduled(request), 1));
            assert(r0.steps@.len() >= 1);
            assert(slot < pre.contexts.reqs@.len());
            // No step of the request ran: each runs only once its batch ended.
            assert forall|i: int| 0 <= i < c0.steps@.len() implies !(#[trigger] c0.steps@[i]).forwarded by {
                if i < r0.steps@.len() {
                    assert(r0.steps@[i].bound == c0.steps@[i].bound);
                } else {
                    assert(c0.steps@[i] == c0.steps@.last());
                }
            };
            lemma_none_ran(c0.steps@);
        }

        // The row is off the device.
        self.set_marks(slot, reserved, rows - 1);
        proof {
            lemma_same_frame(pre, *self, slot as int, request);
        }
        let (tokens, named) = match outcome {
            RowOutcome::Failed => {
                self.end_framed(slot, End::Failed, Ghost(pre), Ghost(l), Ghost(request));
                return;
            },
            RowOutcome::Done { tokens, named } => (tokens, named),
        };

        // `Contexts`: the oldest step ran on the device and lands.
        let landed = self.land_row(slot, request, group, rows - 1, &tokens, Ghost(pre), Ghost(c0));
        let (n, m, length) = match landed {
            Some(landed) => landed,
            None => {
                self.end_framed(slot, End::Failed, Ghost(pre), Ghost(l), Ghost(request));
                return;
            },
        };

        // `Requests`: the same positions commit, and the tokens are recorded.
        let ghost toks = tokens@;
        let recorded = self.record_row(Ghost(slot as int), request, n, m, tokens, named, Ghost(pre), Ghost(r0));
        match recorded {
            None => {
                self.end_framed(slot, End::Failed, Ghost(pre), Ghost(l), Ghost(request));
                return;
            },
            Some(true) => {
                self.end_framed(slot, End::Stopped, Ghost(pre), Ghost(l), Ghost(request));
                return;
            },
            Some(false) => {},
        }
        if length {
            self.end_framed(slot, End::Length, Ghost(pre), Ghost(l), Ghost(request));
            return;
        }
        proof {
            let r3 = self.requests.records_spec()[request];
            let c3 = self.contexts.reqs@[slot as int];
            lemma_landed(r0, r3, c0, c3, e0, self.entries@[slot as int].unwrap(), pre.spec_scheduled(request), toks);
            let l2 = l.remove(slot as int);
            assert(spec_linked_except(pre, l2, slot as int)) by {
                assert forall|s: int| 0 <= s < pre.entries@.len() && s != slot implies
                    #[trigger] pre.spec_link(s, spec_lag(l2, s)) by {
                    assert(pre.spec_link(s, spec_lag(l, s)));
                };
            };
            assert(self.spec_scheduled(request) == pre.spec_scheduled(request));
            assert(self.spec_link(slot as int, spec_lag(l2, slot as int)));
            lemma_conclude(pre, *self, slot as int, request, l2);
        }
        self.ask_next(slot);
    }

    /// `Contexts`' part of a row that computed: the oldest step of the request in `slot` (`c0`
    /// there, none of whose steps ran) ran on the device committing `tokens` past the record,
    /// and lands. `Some((n, m, length))` when both inputs were taken and the step committed
    /// positions `n .. m` within its bound: `length` when the record reached the length limit
    /// and the request ended, else the request's committed positions and record are the step's.
    /// `None` when either was refused.
    fn land_row(
        &mut self,
        slot: usize,
        request: RequestId,
        group: GroupId,
        rows: usize,
        tokens: &Vec<Token>,
        Ghost(pre): Ghost<Serving>,
        Ghost(c0): Ghost<CtxRequest>,
    ) -> (res: Option<(usize, usize, bool)>)
        requires
            old(self).wf(),
            spec_frame(pre, *old(self), slot as int, request),
            (slot as int) < old(self).contexts.reqs@.len(),
            old(self).contexts.reqs@[slot as int] == c0,
            c0.state == RequestState::Running,
            spec_ran_count(c0.steps@) == 0,
            c0.steps@.len() > 0,
            !c0.steps@[0].forwarded,
        ensures
            final(self).wf(),
            spec_frame(pre, *final(self), slot as int, request),
            final(self).requests == old(self).requests,
            final(self).scheduler == old(self).scheduler,
            final(self).entries@ == old(self).entries@,
            final(self).ids == old(self).ids,
            final(self).contexts.reqs@.len() == old(self).contexts.reqs@.len(),
            final(self).contexts.reqs@[slot as int].state != RequestState::Free,
            match res {
                Some((n, m, length)) => {
                    let c = final(self).contexts.reqs@[slot as int];
                    &&& n == c0.n
                    &&& n < m
                    &&& m - n <= c0.steps@[0].bound
                    &&& length == (c.state == RequestState::Done)
                    &&& !length ==> {
                        &&& c.state == RequestState::Running
                        &&& c.n == m
                        &&& c.rec@ == c0.rec@ + tokens@
                        &&& c.steps@.len() == c0.steps@.len() - 1
                        &&& forall|i: int| 0 <= i < c.steps@.len() ==> #[trigger] c.steps@[i] == c0.steps@[i + 1]
                    }
                },
                None => true,
            },
    {
        let ghost start = *self;
        let n = self.contexts.reqs[slot].n;
        let ran_tokens = copy_tokens(tokens);
        let mut none: Vec<(usize, usize)> = Vec::new();
        self.contexts.take(CtxInput::Forward { request: slot, tokens: ran_tokens });
        let ghost forwarded = self.contexts;
        let _ = self.drain_contexts(request, slot, group, rows, &mut none);
        let ghost fwd = *self;
        proof {
            if !spec_stutter(start.contexts, forwarded) {
                lemma_forwarded(start.contexts, forwarded, slot, tokens@);
            }
            lemma_ctx_frame(start, fwd, slot as int, request);
            lemma_frame_trans(pre, start, fwd, slot as int, request);
        }
        let ran = self.contexts.reqs[slot].steps.len() > 0 && self.contexts.reqs[slot].steps[0].forwarded;
        if !ran {
            return None;
        }
        proof {
            assert(!spec_stutter(start.contexts, forwarded));
        }

        let m = self.contexts.reqs[slot].steps[0].committed_pos;
        let bound = self.contexts.reqs[slot].steps[0].bound;
        let held = self.contexts.reqs[slot].steps.len();
        // A request that writes nothing takes no snapshot.
        let snapshots = if self.contexts.reqs[slot].no_write { Vec::new() } else { copy_indices(&self.snapshots) };
        let ghost snapped = snapshots@;
        self.contexts.take(CtxInput::Commit { request: slot, snapshots });
        let ghost landed_c = self.contexts;
        let _ = self.drain_contexts(request, slot, group, rows, &mut none);
        let ghost com = *self;
        proof {
            if !spec_stutter(fwd.contexts, landed_c) {
                lemma_committed(fwd.contexts, landed_c, slot, snapped);
            }
            lemma_ctx_frame(fwd, com, slot as int, request);
            lemma_frame_trans(pre, fwd, com, slot as int, request);
        }
        let (landed, length) = match self.contexts.reqs[slot].state {
            RequestState::Running => (self.contexts.reqs[slot].steps.len() < held, false),
            RequestState::Done => (true, true),
            _ => (false, false),
        };
        if !landed || m <= n || m - n > bound {
            return None;
        }
        proof {
            assert(!spec_stutter(fwd.contexts, landed_c));
            let cf = forwarded.reqs@[slot as int];
            let c = self.contexts.reqs@[slot as int];
            if !length {
                assert forall|i: int| 0 <= i < c.steps@.len() implies #[trigger] c.steps@[i] == c0.steps@[i + 1] by {
                    assert(c.steps@[i] == cf.steps@[i + 1]);
                };
            }
        }
        Some((n, m, length))
    }

    /// `Requests`' part of a row that computed: rank 0 ended the oldest step of `request`
    /// (record `r0`), positions `n .. m` commit and `tokens` are recorded. `Some(false)` when
    /// all three were taken and the record runs on, its committed positions `m` and its tokens
    /// followed by `tokens`; `Some(true)` when a token met a stop fact and the record ended;
    /// `None` when an input was refused.
    fn record_row(
        &mut self,
        Ghost(slot): Ghost<int>,
        request: RequestId,
        n: usize,
        m: usize,
        tokens: Vec<Token>,
        named: BTreeMap<String, Vec<u8>>,
        Ghost(pre): Ghost<Serving>,
        Ghost(r0): Ghost<RequestRecord>,
    ) -> (res: Option<bool>)
        requires
            old(self).wf(),
            spec_frame(pre, *old(self), slot, request),
            old(self).requests.records_spec().dom().contains(request),
            old(self).requests.records_spec()[request] == r0,
            old(self).requests.engine_alive_spec(),
            old(self).requests.ranks_spec() =~= Set::<u32>::empty().insert(0),
            r0.state == RecordState::Running,
            r0.mounted,
            r0.steps@.len() >= 1,
            !r0.steps@[0].context_committed,
            r0.steps@[0].ranks_done.set_view() =~= Set::<u32>::empty(),
            r0.rec_pos == n,
            n < m,
        ensures
            final(self).wf(),
            spec_frame(pre, *final(self), slot, request),
            final(self).contexts == old(self).contexts,
            final(self).scheduler == old(self).scheduler,
            final(self).entries@ == old(self).entries@,
            final(self).ids == old(self).ids,
            final(self).requests.records_spec().dom().contains(request),
            res == Some(false) ==> {
                let r = final(self).requests.records_spec()[request];
                &&& r.state == RecordState::Running
                &&& r.mounted
                &&& r.rec_pos == m
                &&& r.prompt@ == r0.prompt@
                &&& r.generated@ == r0.generated@ + tokens@
                &&& r.steps@.len() == r0.steps@.len() - 1
                &&& forall|i: int| 0 <= i < r.steps@.len() ==> #[trigger] r.steps@[i] == r0.steps@[i + 1]
            },
    {
        let ghost start = *self;
        self.requests.take(ReqInput::RankFinish { request, rank: 0 });
        let ghost ranked_r = self.requests;
        self.drain_requests(End::Failed);
        let ghost ranked = *self;
        proof {
            lemma_rank_finished(start.requests, ranked_r, request);
            lemma_req_frame(start, ranked, slot, request);
            lemma_frame_trans(pre, start, ranked, slot, request);
        }

        self.requests.take(ReqInput::ContextCommit { request, committed: m - n });
        let ghost cc_r = self.requests;
        self.drain_requests(End::Failed);
        let ghost cc = *self;
        proof {
            if crate::requests::spec_stutter(ranked.requests, cc_r) {
                lemma_same_frame(ranked, cc, slot, request);
            } else {
                lemma_req_frame(ranked, cc, slot, request);
            }
            lemma_frame_trans(pre, ranked, cc, slot, request);
        }
        let committed = match self.requests.get(request) {
            Some(record) => record.steps.len() > 0 && record.steps[0].context_committed,
            None => false,
        };
        if !committed {
            return None;
        }
        proof {
            lemma_context_committed(ranked.requests, cc_r, request, (m - n) as usize);
        }

        let held = match self.requests.get(request) {
            Some(record) => record.steps.len(),
            None => 0,
        };
        let ghost toks = tokens;
        let ghost outputs = named;
        self.requests.take(ReqInput::RecordCommitTokens { request, tokens, named_outputs: named });
        let ghost rc_r = self.requests;
        self.drain_requests(End::Failed);
        let ghost rc = *self;
        proof {
            if crate::requests::spec_stutter(cc.requests, rc_r) {
                lemma_same_frame(cc, rc, slot, request);
            } else {
                lemma_req_frame(cc, rc, slot, request);
            }
            lemma_frame_trans(pre, cc, rc, slot, request);
        }
        let (recorded, stopped) = match self.requests.get(request) {
            Some(record) => match record.state {
                RecordState::Running => (record.steps.len() < held, false),
                RecordState::Done => (true, true),
            },
            None => (false, false),
        };
        if !recorded {
            return None;
        }
        if stopped {
            return Some(true);
        }
        proof {
            lemma_recorded(cc.requests, rc_r, request, toks, outputs);
            let r1 = ranked.requests.records_spec()[request];
            let r2 = cc.requests.records_spec()[request];
            let r3 = self.requests.records_spec()[request];
            assert forall|i: int| 0 <= i < r3.steps@.len() implies #[trigger] r3.steps@[i] == r0.steps@[i + 1] by {
                assert(r3.steps@[i] == r2.steps@[i + 1]);
                assert(r2.steps@[i + 1] == r1.steps@[i + 1]);
            };
        }
        Some(false)
    }

    /// A row of a request that ended before its batch did: the row is off the device, and the
    /// request is forgotten once no row of it is.
    fn retire_row(&mut self, request: RequestId, slot: usize)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
    {
        let ghost pre = *self;
        if slot >= self.entries.len() || slot >= self.contexts.reqs.len() {
            self.refuse();
            proof {
                lemma_same_links(pre, *self, Set::empty());
            }
            return;
        }
        let (ours, reserved, rows) = match &self.entries[slot] {
            Some(e) => (e.id == request && e.rows > 0 && e.ended.is_some(), e.reserved, e.rows),
            None => (false, false, 0),
        };
        if !ours {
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
        self.set_marks(slot, reserved, rows - 1);
        proof {
            lemma_same_frame(pre, *self, slot as int, request);
            assert(self.spec_link(slot as int, spec_lag(Set::empty(), slot as int)));
            lemma_conclude(pre, *self, slot as int, request, Set::empty());
        }
        if rows == 1 {
            self.forget(slot, Ghost(Set::empty()));
        }
    }
}

// ---------------------------------------------------------------------------
// A lost batch: what a fault of a group leaves of each machine
// ---------------------------------------------------------------------------

/// `Contexts` request `c` runs on group `group` with steps in flight: a fault of the group loses
/// them (`Contexts.tla` `Fault(g)`'s `lost`).
pub(crate) open spec fn spec_hit(c: CtxRequest, group: GroupId) -> bool {
    &&& c.state == RequestState::Running
    &&& c.steps@.len() > 0
    &&& c.group == group as usize
}

/// What a fault of its group leaves of a request before `Serving` aligns the other machines with
/// `Contexts`: there its steps are gone and it holds its committed positions (or, when a lost step
/// settled an overwritten value in place, it waits holding none); its `Requests` record still
/// runs, mounted, at the positions it committed.
pub(crate) open spec fn spec_faulted(r: RequestRecord, c: CtxRequest, e: Entry) -> bool {
    &&& e.ended is None
    &&& r.state == RecordState::Running
    &&& r.mounted
    &&& c.steps@.len() == 0
    &&& c.rec@ == r.prompt@ + r.generated@
    &&& ((c.state == RequestState::Running && c.n == r.rec_pos)
        || (c.state == RequestState::Waiting && c.n == 0))
}

/// Slot `s` holds a request a fault of its group left as [`spec_faulted`] states.
pub(crate) open spec fn spec_faulted_at(s0: Serving, s: int) -> bool {
    &&& 0 <= s < s0.entries@.len()
    &&& s < s0.contexts.reqs@.len()
    &&& s0.entries@[s] is Some
    &&& ({
        let e = s0.entries@[s].unwrap();
        &&& s0.ids.map_view().dom().contains(e.id)
        &&& s0.ids.map_view()[e.id] == s
        &&& s0.requests.records_spec().dom().contains(e.id)
        &&& spec_faulted(s0.requests.records_spec()[e.id], s0.contexts.reqs@[s], e)
    })
}

/// The agreements hold for every slot but those of `faulted`, each of which holds a request a
/// fault left as [`spec_faulted`] states.
pub(crate) open spec fn spec_linked_but(s0: Serving, faulted: ISet<int>) -> bool {
    &&& s0.spec_tables()
    &&& forall|s: int| 0 <= s < s0.entries@.len() && !faulted.contains(s)
        ==> #[trigger] s0.spec_link(s, spec_lag(Set::empty(), s))
    &&& forall|s: int| #[trigger] faulted.contains(s) ==> spec_faulted_at(s0, s)
}

/// The slots `slots` from the `k`th on.
pub(crate) open spec fn spec_slots_from(slots: Seq<usize>, k: int) -> ISet<int> {
    ISet::new(|s: int| exists|j: int| k <= j < slots.len() && slots[j] as int == s)
}

/// A fault of `group` in `Contexts` (`faulting` before it) leaves every slot it did not hit with
/// its agreements and every slot it hit as [`spec_faulted`] states.
proof fn lemma_fault_links(faulting: Serving, mid: Contexts, post: Serving, group: GroupId, hit: ISet<int>)
    requires
        faulting.spec_inv(),
        post.wf(),
        spec_fault(faulting.contexts, mid, group as usize)
            || (mid.reqs@ == faulting.contexts.reqs@ && hit =~= ISet::<int>::empty()),
        post.contexts.reqs@ == mid.reqs@,
        forall|s: int| #[trigger] hit.contains(s)
            <==> (0 <= s < faulting.contexts.reqs@.len() && spec_hit(faulting.contexts.reqs@[s], group)),
        post.requests == faulting.requests,
        post.scheduler == faulting.scheduler,
        post.entries@ == faulting.entries@,
        post.ids == faulting.ids,
    ensures
        spec_linked_but(post, hit),
{
    reveal(spec_fault);
    let pre = faulting;
    assert(post.contexts.reqs@.len() == pre.contexts.reqs@.len());
    assert(mid.reqs@.len() == pre.contexts.reqs@.len());
    assert forall|s: int| 0 <= s < pre.contexts.reqs@.len() && !hit.contains(s)
        implies #[trigger] post.contexts.reqs@[s] == pre.contexts.reqs@[s] by {
        if spec_fault(pre.contexts, mid, group as usize) {
            assert(!spec_hit(pre.contexts.reqs@[s], group));
            assert(mid.reqs@[s] == pre.contexts.reqs@[s]);
        }
    };
    assert forall|s: int| 0 <= s < post.entries@.len() && !hit.contains(s)
        implies #[trigger] post.spec_link(s, spec_lag(Set::empty(), s)) by {
        assert(pre.spec_link(s, spec_lag(Set::empty(), s)));
        assert(post.contexts.reqs@[s] == pre.contexts.reqs@[s]);
        if pre.entries@[s] is Some {
            assert(post.spec_scheduled(pre.entries@[s].unwrap().id) == pre.spec_scheduled(pre.entries@[s].unwrap().id));
        }
    };
    assert forall|s: int| #[trigger] hit.contains(s) implies spec_faulted_at(post, s) by {
        let p = pre.contexts.reqs@[s];
        let q = post.contexts.reqs@[s];
        assert(spec_hit(p, group));
        if s >= pre.entries@.len() {
            assert(p.state == RequestState::Free);
        }
        assert(pre.spec_link(s, spec_lag(Set::empty(), s)));
        let e = pre.entries@[s].unwrap();
        let r = pre.requests.records_spec()[e.id];
        assert(spec_runs(r, p, e, pre.spec_scheduled(e.id), 0));
        assert(!hit.contains(s) || spec_fault(pre.contexts, mid, group as usize));
        assert(spec_same_record(q, p));
    };
    assert forall|s: int| post.entries@.len() <= s < post.contexts.reqs@.len()
        implies (#[trigger] post.contexts.reqs@[s]).state == RequestState::Free by {
        assert(pre.contexts.reqs@[s].state == RequestState::Free);
        assert(!spec_hit(pre.contexts.reqs@[s], group));
    };
}

/// Whether `slots` holds `slot`.
fn holds(slots: &Vec<usize>, slot: usize) -> (res: bool)
    ensures
        res == exists|j: int| 0 <= j < slots@.len() && slots@[j] == slot,
{
    let mut j: usize = 0;
    while j < slots.len()
        invariant
            j <= slots@.len(),
            forall|k: int| 0 <= k < j ==> slots@[k] != slot,
        decreases slots@.len() - j,
    {
        if slots[j] == slot {
            return true;
        }
        j += 1;
    }
    false
}

impl Serving {
    // -----------------------------------------------------------------------
    // A lost batch
    // -----------------------------------------------------------------------

    /// Whether the model declares a context overwritten in place.
    fn overwrites(&self) -> bool {
        let mut c: usize = 0;
        while c < self.contexts.decls.len()
            decreases self.contexts.decls@.len() - c,
        {
            if matches!(self.contexts.decls[c].kind, crate::contexts::Kind::Overwrite) {
                return true;
            }
            c += 1;
        }
        false
    }

    /// The slots, in ascending order, of the requests a fault of `group` hits (running there
    /// with steps in flight), each with whether a launched row of it is on the device.
    fn faulted_slots(&self, group: GroupId) -> (res: (Vec<usize>, Vec<bool>))
        requires
            self.spec_inv(),
        ensures
            res.1@.len() == res.0@.len(),
            forall|i: int, j: int| 0 <= i < j < res.0@.len() ==> res.0@[i] < res.0@[j],
            forall|s: int| #[trigger] spec_slots_from(res.0@, 0).contains(s)
                <==> (0 <= s < self.contexts.reqs@.len() && spec_hit(self.contexts.reqs@[s], group)),
    {
        let mut slots: Vec<usize> = Vec::new();
        let mut ran: Vec<bool> = Vec::new();
        let n = self.entries.len();
        let mut slot: usize = 0;
        while slot < n
            invariant
                self.spec_inv(),
                n == self.entries@.len(),
                slot <= n,
                ran@.len() == slots@.len(),
                forall|i: int, j: int| 0 <= i < j < slots@.len() ==> slots@[i] < slots@[j],
                forall|j: int| 0 <= j < slots@.len() ==> slots@[j] < slot,
                forall|s: int| (exists|j: int| 0 <= j < slots@.len() && slots@[j] as int == s)
                    <==> (0 <= s < slot && s < self.contexts.reqs@.len() && #[trigger] spec_hit(self.contexts.reqs@[s], group)),
            decreases n - slot,
        {
            let ghost listed = slots@;
            let c = &self.contexts.reqs[slot];
            let hit = matches!(c.state, RequestState::Running) && c.steps.len() > 0 && c.group == group as usize;
            if hit {
                let rows = match &self.entries[slot] {
                    Some(e) => e.rows > 0,
                    None => false,
                };
                slots.push(slot);
                ran.push(rows);
            }
            proof {
                assert forall|s: int| (exists|j: int| 0 <= j < slots@.len() && slots@[j] as int == s)
                    <==> (0 <= s < slot + 1 && s < self.contexts.reqs@.len() && #[trigger] spec_hit(self.contexts.reqs@[s], group)) by {
                    if exists|j: int| 0 <= j < slots@.len() && slots@[j] as int == s {
                        let j = choose|j: int| 0 <= j < slots@.len() && slots@[j] as int == s;
                        if j < listed.len() {
                            assert(listed[j] == slots@[j]);
                        }
                    }
                    if s == slot && hit {
                        assert(slots@[slots@.len() - 1] as int == s);
                    }
                    if 0 <= s < slot && s < self.contexts.reqs@.len() && spec_hit(self.contexts.reqs@[s], group) {
                        assert(exists|j: int| 0 <= j < listed.len() && listed[j] as int == s);
                        let j = choose|j: int| 0 <= j < listed.len() && listed[j] as int == s;
                        assert(slots@[j] == listed[j]);
                    }
                };
            }
            slot += 1;
        }
        proof {
            assert forall|s: int| 0 <= s < self.contexts.reqs@.len() && #[trigger] spec_hit(self.contexts.reqs@[s], group)
                implies s < n by {
                if s >= n {
                    assert(self.contexts.reqs@[s].state == RequestState::Free);
                }
            };
            assert forall|s: int| #[trigger] spec_slots_from(slots@, 0).contains(s)
                <==> (0 <= s < self.contexts.reqs@.len() && spec_hit(self.contexts.reqs@[s], group)) by {
                assert(spec_slots_from(slots@, 0).contains(s)
                    == (exists|j: int| 0 <= j < slots@.len() && slots@[j] as int == s));
                if 0 <= s < self.contexts.reqs@.len() && spec_hit(self.contexts.reqs@[s], group) {
                    assert(s < n);
                }
            };
        }
        (slots, ran)
    }

    /// Whether every request the scheduler runs on `group` holds a slot of `slots`.
    fn scheduled_within(&self, group: GroupId, slots: &Vec<usize>) -> (res: bool)
        requires
            self.spec_inv(),
        ensures
            res ==> forall|x: RequestId| #[trigger] self.scheduler.spec_requests_map().dom().contains(x)
                && self.scheduler.spec_requests_map()[x].1 == Some(group)
                ==> exists|j: int| 0 <= j < slots@.len() && slots@[j] as int == self.ids.map_view()[x],
    {
        let n = self.entries.len();
        let mut slot: usize = 0;
        while slot < n
            invariant
                self.spec_inv(),
                n == self.entries@.len(),
                slot <= n,
                forall|s: int| 0 <= s < slot && (#[trigger] self.entries@[s]) is Some
                    && self.scheduler.spec_requests_map().dom().contains(self.entries@[s].unwrap().id)
                    && self.scheduler.spec_requests_map()[self.entries@[s].unwrap().id].1 == Some(group)
                    ==> exists|j: int| 0 <= j < slots@.len() && slots@[j] as int == s,
            decreases n - slot,
        {
            match &self.entries[slot] {
                Some(e) => {
                    let on = match self.scheduler.scheduled_group(e.id) {
                        Some(Some(g)) => g == group,
                        _ => false,
                    };
                    if on && !holds(slots, slot) {
                        return false;
                    }
                },
                None => {},
            }
            slot += 1;
        }
        proof {
            assert forall|x: RequestId| #[trigger] self.scheduler.spec_requests_map().dom().contains(x)
                && self.scheduler.spec_requests_map()[x].1 == Some(group)
                implies exists|j: int| 0 <= j < slots@.len() && slots@[j] as int == self.ids.map_view()[x] by {
                let s = self.ids.map_view()[x];
                assert(self.entries@[s as int].unwrap().id == x);
            };
        }
        true
    }

    /// Takes `Contexts`' queued outputs after a fault: the cells each request it hit gave up are
    /// released ([`Release`]), one effect per request.
    fn drain_fault(&mut self)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            spec_same_links(*old(self), *final(self)),
            final(self).contexts.reqs@ == old(self).contexts.reqs@,
            final(self).requests == old(self).requests,
            final(self).scheduler == old(self).scheduler,
            final(self).pending == old(self).pending,
            final(self).ids == old(self).ids,
    {
        let n = self.contexts.outputs.len();
        let mut i: usize = 0;
        while i < n
            invariant
                self.wf(),
                spec_same_links(*old(self), *self),
                self.contexts.reqs@ == old(self).contexts.reqs@,
                self.requests == old(self).requests,
                self.scheduler == old(self).scheduler,
                self.pending == old(self).pending,
                self.ids == old(self).ids,
            decreases n - i,
        {
            match self.contexts.take_output() {
                Some(CtxOutput::FaultRecovered { released, .. }) => self.release_faulted(released),
                Some(_) => {},
                None => {},
            }
            i += 1;
        }
    }

    /// Releases `released` (`(slot, context, index)`, each request's cells consecutive): one
    /// [`Release`] per request.
    fn release_faulted(&mut self, released: Vec<(usize, usize, usize)>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            Self::spec_same_tables(*old(self), *final(self)),
    {
        let mut rest = reversed(released);
        let mut cells: Vec<(usize, usize)> = Vec::new();
        let mut current: usize = 0;
        while rest.len() > 0
            invariant
                self.wf(),
                Self::spec_same_tables(*old(self), *self),
            decreases rest@.len(),
        {
            let (slot, c, k) = match rest.pop() {
                Some(cell) => cell,
                None => break,
            };
            if cells.len() > 0 && slot != current {
                let mut flushed: Vec<(usize, usize)> = Vec::new();
                core::mem::swap(&mut cells, &mut flushed);
                self.release_cells(current, flushed);
            }
            current = slot;
            cells.push((c, k));
        }
        if cells.len() > 0 {
            self.release_cells(current, cells);
        }
    }

    /// Releases `cells` of the request in `slot`.
    fn release_cells(&mut self, slot: usize, cells: Vec<(usize, usize)>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            Self::spec_same_tables(*old(self), *final(self)),
    {
        if slot < self.entries.len() {
            let (request, group) = match &self.entries[slot] {
                Some(e) => (e.id, e.group),
                None => return,
            };
            self.emit(Output::Release(Release { request, slot, group, cells }));
        }
    }

    /// Aligns `Requests`, the scheduler and what `Serving` keeps of the request in `slot`, which
    /// a fault of its group hit, with `Contexts`: `Requests` drops its steps and mounts its record
    /// again at the positions it committed (and, when `Contexts` left it waiting, preempts it),
    /// the scheduler drops it, the pending answer forgets its reservation, and none of its rows
    /// is on the device. The model is asked again once it runs.
    #[verifier::spinoff_prover]
    fn recover_slot(&mut self, slot: usize, Ghost(faulted): Ghost<ISet<int>>)
        requires
            old(self).wf(),
            spec_linked_but(*old(self), faulted),
            faulted.contains(slot as int),
        ensures
            final(self).wf(),
            spec_linked_but(*final(self), faulted.remove(slot as int)),
            final(self).entries@.len() == old(self).entries@.len(),
            final(self).contexts.reqs@ == old(self).contexts.reqs@,
            final(self).ids.map_view() == old(self).ids.map_view(),
            final(self).entries@[slot as int] is Some,
            final(self).entries@[slot as int].unwrap().id == old(self).entries@[slot as int].unwrap().id,
            !final(self).entries@[slot as int].unwrap().reserved,
            final(self).entries@[slot as int].unwrap().rows == 0,
            final(self).entries@[slot as int].unwrap().ended is None,
            forall|s: int| 0 <= s < old(self).entries@.len() && s != slot
                ==> #[trigger] final(self).entries@[s] == old(self).entries@[s],
            final(self).scheduler.spec_requests_map()
                =~= old(self).scheduler.spec_requests_map().remove(old(self).entries@[slot as int].unwrap().id),
    {
        let ghost pre = *self;
        proof {
            assert(spec_faulted_at(pre, slot as int));
        }
        let (request, reserved) = match &self.entries[slot] {
            Some(e) => (e.id, e.reserved),
            None => return,
        };
        let ghost r0 = pre.requests.records_spec()[request];
        let ghost c = pre.contexts.reqs@[slot as int];

        // The pending answer forgets its reservation: its positions `Contexts` already released.
        if reserved {
            self.drop_planned(request);
        }
        let ghost planned = *self;
        proof {
            lemma_same_frame(pre, planned, slot as int, request);
        }

        // `Requests`: the steps are dropped, and the record is mounted again where it committed.
        self.requests.take(ReqInput::Lose { request });
        self.drain_requests(End::Failed);
        let ghost lost_r = *self;
        self.requests.take(ReqInput::Mount { request });
        self.drain_requests(End::Failed);
        let ghost mounted = *self;
        proof {
            lemma_req_frame(planned, lost_r, slot as int, request);
            lemma_req_frame(lost_r, mounted, slot as int, request);
            lemma_frame_trans(planned, lost_r, mounted, slot as int, request);
        }
        let waits = match self.contexts.reqs[slot].state {
            RequestState::Waiting => true,
            _ => false,
        };
        if waits {
            // `Contexts` left it waiting with no position: the record reaches none.
            self.requests.take(ReqInput::Preempt { request });
            self.drain_requests(End::Failed);
            proof {
                lemma_req_frame(mounted, *self, slot as int, request);
                lemma_frame_trans(planned, mounted, *self, slot as int, request);
            }
        }
        let ghost recorded = *self;

        // The scheduler: the request leaves it, and every batch in flight.
        if self.scheduler.pending(request).is_some() {
            let ghost before = *self;
            self.scheduler.take(SchedInput::Dropped { request });
            let ghost dropped = self.scheduler;
            let _ = self.drain_scheduler();
            proof {
                crate::scheduler::lemma_sched_step(before.scheduler, dropped, SchedInput::Dropped { request });
                assert forall|x: RequestId| x != request implies #[trigger] self.spec_scheduled(x) == before.spec_scheduled(x) by {};
                lemma_sched_frame(before, *self, slot as int, request);
                lemma_frame_trans(planned, before, *self, slot as int, request);
            }
        }
        let ghost scheduled = *self;
        proof {
            assert(!self.scheduler.spec_requests_map().dom().contains(request));
            assert(spec_frame(planned, recorded, slot as int, request));
            assert(spec_frame(planned, scheduled, slot as int, request));
        }

        // No row of it is on the device, and the model is asked again.
        let mut e = match self.take_entry(slot) {
            Some(e) => e,
            None => return,
        };
        e.reserved = false;
        e.rows = 0;
        e.question = None;
        e.asked_at = (usize::MAX, usize::MAX);
        // A copy into the group's pages from another host is lost with the group (E3: the loss
        // is reported once nothing of the group runs): the request computes its positions here,
        // and the copy's late answer is refused.
        e.handoff = None;
        let ghost unput = *self;
        self.put_entry(slot, Some(e));
        proof {
            lemma_same_frame(scheduled, unput, slot as int, request);
            lemma_same_frame(unput, *self, slot as int, request);
            lemma_frame_trans(scheduled, unput, *self, slot as int, request);
            lemma_frame_trans(planned, scheduled, *self, slot as int, request);
            lemma_frame_trans(pre, planned, *self, slot as int, request);
            let post = *self;
            let r = post.requests.records_spec()[request];
            let e1 = post.entries@[slot as int].unwrap();
            assert(post.contexts.reqs@[slot as int] == c);
            assert(r.rec_pos == if waits { 0 } else { r0.rec_pos });
            if waits {
                assert(spec_waits(r, c, e1, post.spec_scheduled(request)));
            } else {
                assert(spec_runs(r, c, e1, post.spec_scheduled(request), 0));
            }
            assert(post.spec_link(slot as int, spec_lag(Set::empty(), slot as int)));
            // Every other slot keeps its agreements, or what the fault left of it.
            lemma_faulted_frame(pre, post, slot as int, request, faulted);
        }
    }
}

/// An input that changed only what `Serving` and its machines keep of request `id` in slot
/// `slot` (and the pending answer), leaving the slot's own agreements holding, keeps every
/// other slot's agreements or what a fault left of it.
proof fn lemma_faulted_frame(pre: Serving, post: Serving, slot: int, id: RequestId, faulted: ISet<int>)
    requires
        spec_linked_but(pre, faulted),
        faulted.contains(slot),
        spec_frame(pre, post, slot, id),
        pre.entries@[slot] is Some,
        pre.entries@[slot].unwrap().id == id,
        pre.ids.map_view()[id] == slot,
        post.entries@.len() == pre.entries@.len(),
        post.contexts.reqs@ == pre.contexts.reqs@,
        post.ids.map_view() == pre.ids.map_view(),
        post.entries@[slot] is Some,
        post.entries@[slot].unwrap().id == id,
        post.requests.records_spec().dom().contains(id),
        post.spec_link(slot, spec_lag(Set::empty(), slot)),
    ensures
        spec_linked_but(post, faulted.remove(slot)),
{
    assert(spec_faulted_at(pre, slot));
    lemma_frame_tables(pre, post, slot, id);
    assert forall|s: int| 0 <= s < post.entries@.len() && !faulted.remove(slot).contains(s)
        implies #[trigger] post.spec_link(s, spec_lag(Set::empty(), s)) by {
        if s != slot {
            assert(pre.spec_link(s, spec_lag(Set::empty(), s)));
            if pre.entries@[s] is Some {
                let x = pre.entries@[s].unwrap().id;
                assert(pre.ids.map_view()[x] == s);
                assert(x != id);
            }
            lemma_link_frame(pre, post, s, spec_lag(Set::empty(), s));
        }
    };
    assert forall|s: int| #[trigger] faulted.remove(slot).contains(s) implies spec_faulted_at(post, s) by {
        assert(spec_faulted_at(pre, s));
        let x = pre.entries@[s].unwrap().id;
        assert(x != id);
        assert(post.entries@[s] == pre.entries@[s]);
        assert(rec_tla_eq(post.requests.records_spec()[x], pre.requests.records_spec()[x]));
    };
}

impl Serving {
    /// A batch of a group was lost ([`Launch::lost`]): every step in flight on the group is lost.
    /// `Contexts` drops the steps of the group's running requests and the positions they were
    /// given (`Fault(g)`, [`Release`]); each of those requests drops its steps in `Requests` and is
    /// mounted again at the positions it committed, leaves the scheduler and the pending answer,
    /// and has no row on the device; the scheduler counts every batch of the group out; a
    /// request that ended with a row of the group on the device is forgotten. A request one of
    /// whose rows was on the device, when the model declares an overwritten context, may have
    /// lost that context's value to the lost row: it is preempted and waits for
    /// [`Input::Resume`]; every other request continues from its committed positions. A report of
    /// a batch that is not the oldest in flight on its group changes nothing, and so does one
    /// while the scheduler runs on the group a request `Contexts` does not hold there.
    fn lost(&mut self, lost: Lost)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
    {
        let ghost pre = *self;
        let Lost { launch } = lost;
        let group = launch.group();
        let step = launch.step();
        if !self.scheduler.finishes_oldest(step, group) {
            self.refuse();
            proof {
                lemma_same_links(pre, *self, Set::empty());
            }
            return;
        }

        // The requests the fault hits, and the agreement that the scheduler runs no other there.
        let (slots, ran) = self.faulted_slots(group);
        let ghost hit = spec_slots_from(slots@, 0);
        if !self.scheduled_within(group, &slots) {
            self.refuse();
            proof {
                lemma_same_links(pre, *self, Set::empty());
            }
            return;
        }
        let overwrites = self.overwrites();

        // `Contexts`: every step in flight on the group is lost.
        let ghost mut mid = self.contexts;
        if slots.len() > 0 {
            proof {
                let first = slots@[0] as int;
                assert(exists|j: int| 0 <= j < slots@.len() && slots@[j] as int == first);
                assert(hit.contains(first));
                assert(spec_hit(self.contexts.reqs@[first], group));
                assert(spec_fault_enabled(self.contexts, group as usize));
            }
            self.contexts.fault(group as usize);
            proof {
                mid = self.contexts;
            }
            self.drain_fault();
        }
        proof {
            if slots.len() == 0 {
                assert(hit =~= ISet::<int>::empty());
            }
            lemma_fault_links(pre, mid, *self, group, hit);
        }

        // Each request it hit is aligned with `Contexts`.
        let mut k: usize = 0;
        while k < slots.len()
            invariant
                self.wf(),
                k <= slots@.len(),
                spec_linked_but(*self, spec_slots_from(slots@, k as int)),
                self.entries@.len() == pre.entries@.len(),
                self.ids.map_view() == pre.ids.map_view(),
                forall|i: int, j: int| 0 <= i < j < slots@.len() ==> slots@[i] < slots@[j],
                forall|j: int| 0 <= j < k ==> {
                    let s = (#[trigger] slots@[j]) as int;
                    &&& s < self.entries@.len()
                    &&& self.entries@[s] is Some
                    &&& !self.scheduler.spec_requests_map().dom().contains(self.entries@[s].unwrap().id)
                },
                forall|x: RequestId| #[trigger] self.scheduler.spec_requests_map().dom().contains(x)
                    && self.scheduler.spec_requests_map()[x].1 == Some(group)
                    ==> exists|j: int| k <= j < slots@.len() && slots@[j] as int == self.ids.map_view()[x],
            decreases slots@.len() - k,
        {
            let slot = slots[k];
            let ghost before = *self;
            proof {
                assert(spec_slots_from(slots@, k as int).contains(slot as int));
            }
            self.recover_slot(slot, Ghost(spec_slots_from(slots@, k as int)));
            proof {
                assert(spec_slots_from(slots@, k as int).remove(slot as int) =~= spec_slots_from(slots@, k + 1)) by {
                    assert forall|s: int| spec_slots_from(slots@, k as int).remove(slot as int).contains(s)
                        <==> spec_slots_from(slots@, k + 1).contains(s) by {
                        if spec_slots_from(slots@, k + 1).contains(s) {
                            let j = choose|j: int| k + 1 <= j < slots@.len() && slots@[j] as int == s;
                            assert(slots@[k as int] < slots@[j]);
                        }
                        if spec_slots_from(slots@, k as int).contains(s) && s != slot as int {
                            let j = choose|j: int| k <= j < slots@.len() && slots@[j] as int == s;
                            assert(j != k);
                        }
                    };
                };
                let id = before.entries@[slot as int].unwrap().id;
                assert forall|x: RequestId| #[trigger] self.scheduler.spec_requests_map().dom().contains(x)
                    && self.scheduler.spec_requests_map()[x].1 == Some(group)
                    implies exists|j: int| k + 1 <= j < slots@.len() && slots@[j] as int == self.ids.map_view()[x] by {
                    assert(before.scheduler.spec_requests_map().dom().contains(x));
                    assert(x != id);
                    let j = choose|j: int| k <= j < slots@.len() && slots@[j] as int == before.ids.map_view()[x];
                    if j == k {
                        assert(before.entries@[slot as int].unwrap().id == x);
                    }
                };
                assert forall|j: int| 0 <= j < k + 1 implies {
                    let s = (#[trigger] slots@[j]) as int;
                    &&& s < self.entries@.len()
                    &&& self.entries@[s] is Some
                    &&& !self.scheduler.spec_requests_map().dom().contains(self.entries@[s].unwrap().id)
                } by {
                    if j < k {
                        assert(slots@[j] < slots@[k as int]);
                        assert(self.entries@[slots@[j] as int] == before.entries@[slots@[j] as int]);
                    }
                };
            }
            k += 1;
        }
        proof {
            assert(spec_slots_from(slots@, k as int) =~= ISet::<int>::empty());
            assert forall|s: int| 0 <= s < self.entries@.len()
                implies #[trigger] self.spec_link(s, spec_lag(Set::empty(), s)) by {};
        }

        // The scheduler counts every batch of the group out: none names a request it holds.
        let mut next = self.scheduler.oldest_step(group);
        while next.is_some()
            invariant
                self.spec_inv(),
                forall|x: RequestId| #[trigger] self.scheduler.spec_requests_map().dom().contains(x)
                    ==> self.scheduler.spec_requests_map()[x].1 != Some(group),
                match next {
                    Some(oldest) => self.scheduler.spec_finishes_oldest(oldest, group),
                    None => true,
                },
            decreases
                if (group as int) < self.scheduler.spec_group_steps().len() {
                    self.scheduler.spec_group_steps()[group as int]@.len()
                } else {
                    0
                },
        {
            if let Some(oldest) = next {
                let ghost before = *self;
                let ghost counted_out = SchedInput::Finished(crate::scheduler::Finished { step: oldest, group });
                self.scheduler.take(SchedInput::Finished(crate::scheduler::Finished { step: oldest, group }));
                let ghost taken = self.scheduler;
                let _ = self.drain_scheduler();
                proof {
                    crate::scheduler::lemma_sched_step(before.scheduler, taken, counted_out);
                    assert(self.scheduler.spec_requests_map() =~= before.scheduler.spec_requests_map());
                    lemma_same_links(before, *self, Set::empty());
                }
            }
            next = self.scheduler.oldest_step(group);
        }

        // The rows of requests that ended with a row of the group on the device are off it.
        let n = self.entries.len();
        let mut slot: usize = 0;
        while slot < n
            invariant
                self.spec_inv(),
            decreases n - slot,
        {
            self.retire_lost(slot, group);
            slot += 1;
        }

        // A request whose row may have overwritten a context's value in place is preempted; the
        // model is asked again about every other one.
        let mut k: usize = 0;
        while k < slots.len()
            invariant
                self.spec_inv(),
                ran@.len() == slots@.len(),
            decreases slots@.len() - k,
        {
            let slot = slots[k];
            let idle = slot < self.entries.len() && slot < self.contexts.reqs.len() && match &self.entries[slot] {
                Some(e) => !e.reserved && e.rows == 0 && e.ended.is_none(),
                None => false,
            } && match self.contexts.reqs[slot].state {
                RequestState::Running => true,
                _ => false,
            } && self.contexts.reqs[slot].steps.len() == 0;
            if overwrites && ran[k] && idle {
                self.preempt_slot(slot);
            } else {
                self.ask_next(slot);
            }
            k += 1;
        }
    }

    /// The request in `slot`, which ended, with a row on the device on `group` that was lost:
    /// none of its rows runs, and it is forgotten.
    fn retire_lost(&mut self, slot: usize, group: GroupId)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
    {
        let ghost pre = *self;
        if slot >= self.entries.len() || slot >= self.contexts.reqs.len() {
            return;
        }
        let (reserved, gone) = match &self.entries[slot] {
            Some(e) => (e.reserved, e.ended.is_some() && e.rows > 0 && e.group == group),
            None => return,
        };
        if !gone {
            return;
        }
        let ghost request = pre.entries@[slot as int].unwrap().id;
        proof {
            assert(pre.spec_link(slot as int, spec_lag(Set::empty(), slot as int)));
            lemma_except(pre, Set::empty(), slot as int);
        }
        self.set_marks(slot, reserved, 0);
        proof {
            lemma_same_frame(pre, *self, slot as int, request);
            assert(self.spec_link(slot as int, spec_lag(Set::empty(), slot as int)));
            lemma_conclude(pre, *self, slot as int, request, Set::empty());
        }
        self.forget(slot, Ghost(Set::empty()));
    }
}

// ---------------------------------------------------------------------------
// Arrival: what each machine's transition leaves of the request
// ---------------------------------------------------------------------------

/// `AddRequest`: the request waits in the lowest free slot (a new one past the others when none
/// is free), its record the prompt.
proof fn lemma_added(
    pre: Contexts,
    post: Contexts,
    home: usize,
    prompt: Seq<Token>,
    inputs: Seq<Placeholder>,
    salt: Seq<u8>,
    skip: bool,
    no_write: bool,
)
    requires
        spec_add_request(pre, post, home, prompt, inputs, salt, skip, no_write),
        0 <= crate::contexts::spec_first_free(pre.reqs@, 0) <= pre.reqs@.len(),
    ensures
        ({
            let r = crate::contexts::spec_first_free(pre.reqs@, 0);
            &&& post.reqs@.len() == if r < pre.reqs@.len() { pre.reqs@.len() } else { pre.reqs@.len() + 1 }
            &&& forall|s: int| 0 <= s < pre.reqs@.len() && s != r ==> #[trigger] post.reqs@[s] == pre.reqs@[s]
            &&& post.reqs@[r].state == RequestState::Waiting
            &&& post.reqs@[r].rec@ == prompt
            &&& post.reqs@[r].steps@.len() == 0
        }),
{
    reveal(spec_add_request);
}

/// `Admit` of a waiting request: it runs, having committed a block-aligned prefix of its record,
/// shorter than the record.
proof fn lemma_admitted(pre: Contexts, post: Contexts, slot: usize)
    requires
        spec_admit(pre, post, slot),
    ensures
        post.reqs@.len() == pre.reqs@.len(),
        forall|s: int| 0 <= s < pre.reqs@.len() && s != slot ==> #[trigger] post.reqs@[s] == pre.reqs@[s],
        post.reqs@[slot as int].state == RequestState::Running,
        post.reqs@[slot as int].rec@ == pre.reqs@[slot as int].rec@,
        post.reqs@[slot as int].n < pre.reqs@[slot as int].rec@.len(),
        post.reqs@[slot as int].steps@.len() == 0,
{
    reveal(spec_admit);
}

/// `Discard` then `Forget` of a waiting request: its slot is free again.
proof fn lemma_unregistered(a: Contexts, b: Contexts, b2: Contexts, c: Contexts, slot: usize)
    requires
        (slot as int) < a.reqs@.len(),
        a.reqs@[slot as int].state == RequestState::Waiting,
        spec_discard(a, b, slot),
        b2.reqs@ == b.reqs@,
        spec_forget_enabled(b2, slot) ==> spec_forget(b2, c, slot),
    ensures
        c.reqs@.len() == a.reqs@.len(),
        forall|s: int| 0 <= s < a.reqs@.len() && s != slot ==> #[trigger] c.reqs@[s] == a.reqs@[s],
        c.reqs@[slot as int].state == RequestState::Free,
{
    reveal(spec_discard);
    reveal(spec_forget);
}

/// The request `id` was registered in the free slot `slot` and refused: everything the
/// agreements read is as it was but the slot's `Contexts` request, free again.
proof fn lemma_refused_arrival(pre: Serving, post: Serving, slot: int)
    requires
        pre.spec_inv(),
        0 <= slot <= pre.contexts.reqs@.len(),
        post.contexts.reqs@.len() == if slot < pre.contexts.reqs@.len() { pre.contexts.reqs@.len() } else { pre.contexts.reqs@.len() + 1 },
        forall|s: int| 0 <= s < pre.contexts.reqs@.len() && s != slot ==> #[trigger] post.contexts.reqs@[s] == pre.contexts.reqs@[s],
        post.contexts.reqs@[slot].state == RequestState::Free,
        slot < pre.contexts.reqs@.len() ==> pre.contexts.reqs@[slot].state == RequestState::Free,
        post.requests.records_spec() == pre.requests.records_spec(),
        post.requests.ranks_spec() == pre.requests.ranks_spec(),
        post.requests.engine_alive_spec() == pre.requests.engine_alive_spec(),
        post.scheduler.spec_requests_map() == pre.scheduler.spec_requests_map(),
        post.entries@ == pre.entries@,
        post.ids.map_view() == pre.ids.map_view(),
    ensures
        post.spec_linked(Set::empty()),
{
    assert forall|s: int| 0 <= s < post.entries@.len() implies #[trigger] post.spec_link(s, spec_lag(Set::empty(), s)) by {
        assert(pre.spec_link(s, spec_lag(Set::empty(), s)));
        if s == slot {
            assert(pre.entries@[s] is None);
        } else {
            match pre.entries@[s] {
                None => {},
                Some(e) => {
                    assert(post.spec_scheduled(e.id) == pre.spec_scheduled(e.id));
                },
            }
        }
    };
    assert forall|s: int| post.entries@.len() <= s < post.contexts.reqs@.len()
        implies (#[trigger] post.contexts.reqs@[s]).state == RequestState::Free by {
        if s != slot {
            assert(pre.contexts.reqs@[s].state == RequestState::Free);
        }
    };
    assert forall|id: RequestId| #[trigger] post.ids.map_view().dom().contains(id) implies {
        let s = post.ids.map_view()[id];
        &&& 0 <= s < post.entries@.len()
        &&& post.entries@[s as int].is_some()
        &&& post.entries@[s as int].unwrap().id == id
    } by {
        assert(pre.ids.map_view().dom().contains(id));
    };
}

/// The request `id` was admitted in the free slot `slot`, held there with the entry the slot now
/// holds, and its agreements hold: every agreement holds.
proof fn lemma_arrived(pre: Serving, post: Serving, slot: int, id: RequestId)
    requires
        pre.spec_inv(),
        !pre.ids.map_view().dom().contains(id),
        0 <= slot <= pre.contexts.reqs@.len(),
        post.contexts.reqs@.len() == if slot < pre.contexts.reqs@.len() { pre.contexts.reqs@.len() } else { pre.contexts.reqs@.len() + 1 },
        forall|s: int| 0 <= s < pre.contexts.reqs@.len() && s != slot ==> #[trigger] post.contexts.reqs@[s] == pre.contexts.reqs@[s],
        slot < pre.contexts.reqs@.len() ==> pre.contexts.reqs@[slot].state == RequestState::Free,
        post.requests.records_spec().dom() =~= pre.requests.records_spec().dom().insert(id),
        crate::requests::other_records_unchanged(pre.requests, post.requests, id),
        post.requests.ranks_spec() == pre.requests.ranks_spec(),
        post.requests.engine_alive_spec() == pre.requests.engine_alive_spec(),
        post.scheduler.spec_requests_map() == pre.scheduler.spec_requests_map(),
        post.entries@.len() == if slot < pre.entries@.len() { pre.entries@.len() as int } else { slot + 1 },
        forall|s: int| 0 <= s < pre.entries@.len() && s != slot ==> #[trigger] post.entries@[s] == pre.entries@[s],
        forall|s: int| pre.entries@.len() <= s < post.entries@.len() && s != slot ==> (#[trigger] post.entries@[s]) is None,
        post.entries@[slot] is Some,
        post.entries@[slot].unwrap().id == id,
        post.ids.map_view() == pre.ids.map_view().insert(id, slot as usize),
        post.spec_link(slot, 0),
    ensures
        post.spec_linked(Set::empty()),
{
    let l = Set::<int>::empty();
    assert(pre.entries@.len() <= pre.contexts.reqs@.len());
    assert(slot < pre.entries@.len() ==> pre.entries@[slot] is None) by {
        if slot < pre.entries@.len() {
            assert(pre.spec_link(slot, spec_lag(l, slot)));
        }
    };
    assert forall|s: int| 0 <= s < post.entries@.len() implies #[trigger] post.spec_link(s, spec_lag(l, s)) by {
        if s != slot {
            if s < pre.entries@.len() {
                assert(pre.spec_link(s, spec_lag(l, s)));
                match pre.entries@[s] {
                    None => {},
                    Some(e) => {
                        let x = e.id;
                        assert(pre.ids.map_view()[x] == s);
                        assert(x != id);
                        assert(post.spec_scheduled(x) == pre.spec_scheduled(x));
                        lemma_runs_tla_eq(
                            post.requests.records_spec()[x],
                            pre.requests.records_spec()[x],
                            pre.contexts.reqs@[s],
                            e,
                            pre.spec_scheduled(x),
                            0,
                        );
                    },
                }
            } else {
                assert(post.entries@[s] is None);
                assert(pre.contexts.reqs@[s].state == RequestState::Free);
            }
        }
    };
    assert forall|s: int| post.entries@.len() <= s < post.contexts.reqs@.len()
        implies (#[trigger] post.contexts.reqs@[s]).state == RequestState::Free by {
        assert(s != slot);
        assert(pre.contexts.reqs@[s].state == RequestState::Free);
    };
    assert forall|x: RequestId| #[trigger] post.ids.map_view().dom().contains(x) implies {
        let s = post.ids.map_view()[x];
        &&& 0 <= s < post.entries@.len()
        &&& post.entries@[s as int].is_some()
        &&& post.entries@[s as int].unwrap().id == x
    } by {
        if x != id {
            let s = pre.ids.map_view()[x];
            assert(pre.entries@[s as int].is_some());
            assert(s != slot);
        }
    };
    assert(post.requests.records_spec().dom() =~= post.ids.map_view().dom());
    assert forall|x: RequestId| #[trigger] post.scheduler.spec_requests_map().dom().contains(x)
        implies post.ids.map_view().dom().contains(x) by {
        assert(pre.ids.map_view().dom().contains(x));
    };
}

impl Serving {
    /// A request routed to this scheduler: `Contexts` registers it in its lowest free slot and
    /// admits it, mapping the deepest cached prefix every context reaches, and `Requests` admits
    /// and mounts its record, which reaches that prefix with no step; the backend's execution
    /// cache takes its parameters ([`Admit`]) and the model is asked for its first step. A
    /// request of a number served already, an empty prompt or one no shorter than the length
    /// limit, or a group that does not exist, is refused.
    fn arrive(&mut self, arrival: Arrival)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
    {
        let ghost pre = *self;
        let Arrival {
            request,
            prompt,
            seed,
            stop,
            home,
            params,
            inputs,
            salt,
            skip_reading_prefix_cache,
            no_write,
            continues,
            import,
        } = arrival;
        // An import names positions of the prompt.
        let imports_within = match import {
            Some(through) => through <= prompt.len(),
            None => true,
        };
        if self.cordoned || self.ids.contains_key(&request) || prompt.len() == 0 || prompt.len() >= self.contexts.max_len
            || home as usize >= self.contexts.shared.len() || !inputs_within(&inputs, prompt.len()) || !imports_within
        {
            self.emit(Output::Emit(Emit { request, event: Event::End(End::Refused) }));
            proof {
                lemma_same_links(pre, *self, Set::empty());
            }
            return;
        }

        // `Contexts` registers the request in its lowest free slot, which holds no request.
        let slot = self.contexts.first_free();
        let mut none: Vec<(usize, usize)> = Vec::new();
        let registered = copy_tokens(&prompt);
        let ghost rows = inputs@;
        let ghost key = salt@;
        self.contexts.take(CtxInput::AddRequest {
            home: home as usize,
            prompt: registered,
            inputs,
            salt,
            skip_reading_prefix_cache,
            no_write,
        });
        let ghost added = self.contexts;
        let _ = self.drain_contexts(request, slot, home, 0, &mut none);
        let waits = slot < self.contexts.reqs.len() && match self.contexts.reqs[slot].state {
            RequestState::Waiting => true,
            _ => false,
        };
        if !waits {
            proof {
                if !spec_stutter(pre.contexts, added) {
                    lemma_added(pre.contexts, added, home as usize, prompt@, rows, key, skip_reading_prefix_cache, no_write);
                }
            }
            self.refuse();
            self.emit(Output::Emit(Emit { request, event: Event::End(End::Refused) }));
            proof {
                lemma_same_links(pre, *self, Set::empty());
            }
            return;
        }
        proof {
            assert(!spec_stutter(pre.contexts, added));
            lemma_added(pre.contexts, added, home as usize, prompt@, rows, key, skip_reading_prefix_cache, no_write);
        }
        let ghost waiting = self.contexts;

        // Blocks of the host tier would let it start deeper: it waits, holding no position,
        // until the pool loaded them ([`Load`]). A request that imports its prompt's positions
        // takes them from the host that computed them instead.
        // A continuation of a record another engine computed waits, holding no position, for
        // the blocks the pool holds in its group: that engine published them through its own
        // catalogue, which this one never learned.
        if continues && !skip_reading_prefix_cache && import.is_none() {
            let list = Output::List(List { request, slot, group: home });
            self.arrive_waiting(request, slot, home, prompt, seed, stop, params, list, Ghost(pre));
            return;
        }
        let hits = self.contexts.tier_hits(slot);
        if hits.len() > 0 && import.is_none() {
            let load = Output::Load(Load::new(request, slot, home, hits));
            self.arrive_waiting(request, slot, home, prompt, seed, stop, params, load, Ghost(pre));
            return;
        }

        // `Contexts` admits it, mapping the deepest cached prefix every context reaches.
        self.contexts.take(CtxInput::Admit { request: slot });
        let ghost admitted = self.contexts;
        let _ = self.drain_contexts(request, slot, home, 0, &mut none);
        proof {
            if !spec_stutter(waiting, admitted) {
                lemma_admitted(waiting, admitted, slot);
            }
        }
        let runs = match self.contexts.reqs[slot].state {
            RequestState::Running => true,
            _ => false,
        };
        if !runs {
            // `Contexts` did not admit it: the registration is undone.
            proof {
                if !spec_stutter(waiting, admitted) {
                    lemma_admitted(waiting, admitted, slot);
                }
                assert(spec_discard_enabled(self.contexts, slot));
            }
            let ghost undone = self.contexts;
            self.contexts.discard(slot);
            let ghost discarded = self.contexts;
            let _ = self.drain_contexts(request, slot, home, 0, &mut none);
            let ghost drained = self.contexts;
            self.contexts.forget(slot);
            let ghost forgotten = self.contexts;
            let _ = self.drain_contexts(request, slot, home, 0, &mut none);
            self.refuse();
            self.emit(Output::Emit(Emit { request, event: Event::End(End::Refused) }));
            proof {
                lemma_unregistered(undone, discarded, drained, forgotten, slot);
                lemma_refused_arrival(pre, *self, slot as int);
            }
            return;
        }
        proof {
            assert(!spec_stutter(waiting, admitted));
            lemma_admitted(waiting, admitted, slot);
        }

        // `Requests` admits and mounts the record, which reaches the cached prefix with no step.
        let prefix = self.contexts.reqs[slot].n;
        let prompt_len = prompt.len();
        let ghost before = *self;
        self.requests.take(ReqInput::Admit { request, prompt, seed, stop });
        self.drain_requests(End::Refused);
        let ghost admitted_r = self.requests;
        self.requests.take(ReqInput::Mount { request });
        self.drain_requests(End::Refused);
        let ghost mounted_r = self.requests;
        if prefix > 0 {
            self.requests.take(ReqInput::Mapped { request, prefix });
            self.drain_requests(End::Refused);
        }
        let ghost recorded = *self;
        proof {
            assert(!before.requests.records_spec().dom().contains(request));
            let r = self.requests.records_spec()[request];
            assert(r.state == RecordState::Running);
            assert(r.mounted);
            assert(r.rec_pos == prefix);
            assert(r.steps@.len() == 0);
            assert(r.generated@.len() == 0);
            assert(crate::requests::other_records_unchanged(before.requests, self.requests, request)) by {
                assert forall|x: RequestId| x != request && before.requests.records_spec().dom().contains(x)
                    implies crate::requests::rec_tla_eq(self.requests.records_spec()[x], before.requests.records_spec()[x]) by {
                    lemma_tla_eq_trans(
                        mounted_r.records_spec()[x],
                        admitted_r.records_spec()[x],
                        before.requests.records_spec()[x],
                    );
                    if prefix == 0 {
                        lemma_tla_eq_refl(mounted_r.records_spec()[x]);
                    }
                    lemma_tla_eq_trans(
                        self.requests.records_spec()[x],
                        mounted_r.records_spec()[x],
                        before.requests.records_spec()[x],
                    );
                };
            };
        }

        // The slot's entry, and the request's number.
        let ghost unextended = *self;
        while self.entries.len() <= slot
            invariant
                self.wf(),
                Serving::spec_same_machines(unextended, *self),
                self.entries@.len() >= unextended.entries@.len(),
                forall|s: int| 0 <= s < unextended.entries@.len() ==> #[trigger] self.entries@[s] == unextended.entries@[s],
                forall|s: int| unextended.entries@.len() <= s < self.entries@.len() ==> (#[trigger] self.entries@[s]) is None,
                self.entries@.len() <= if (slot as int) < unextended.entries@.len() { unextended.entries@.len() as int } else { slot as int + 1 },
            decreases slot + 1 - self.entries@.len(),
        {
            self.entries.push(None);
        }
        let ghost extended = *self;
        self.put_entry(slot, Some(Entry {
            id: request,
            group: home,
            prompt: prompt_len,
            ended: None,
            reserved: false,
            rows: 0,
            question: None,
            asked_at: (usize::MAX, usize::MAX),
            function: 0,
            deferred: Vec::new(),
            handoff: None,
            unanswered: None,
            lend_due: false,
        }));
        let _ = self.ids.insert(request, slot);
        self.emit(Output::Admit(Admit { request, params }));
        proof {
            let r = self.requests.records_spec()[request];
            let c = self.contexts.reqs@[slot as int];
            assert(c.rec@ =~= r.prompt@ + r.generated@);
            assert(self.spec_scheduled(request) is None);
            assert(self.spec_link(slot as int, 0));
            lemma_arrived(pre, *self, slot as int, request);
        }
        match import {
            Some(through) => self.start_import(slot, through),
            None => self.ask_next(slot),
        }
    }
}

impl Serving {
    /// The arrival of `request`, registered waiting in `Contexts` slot `slot` (free before the
    /// arrival `pre`), whose start the host tier's blocks `digests` would deepen: `Requests`
    /// admits its record, which is not mounted and reaches no position, the backend's execution
    /// cache takes its parameters ([`Admit`]), and the pool is asked to load the blocks
    /// ([`Load`]). It is admitted in `Contexts` once they are loaded ([`Load::loaded`]).
    fn arrive_waiting(
        &mut self,
        request: RequestId,
        slot: usize,
        home: GroupId,
        prompt: Vec<Token>,
        seed: u64,
        stop: Stop,
        params: Vec<u8>,
        asked: Output,
        Ghost(pre): Ghost<Serving>,
    )
        requires
            old(self).wf(),
            pre.spec_inv(),
            !pre.ids.map_view().dom().contains(request),
            !pre.requests.records_spec().dom().contains(request),
            old(self).requests == pre.requests,
            old(self).scheduler == pre.scheduler,
            old(self).entries@ == pre.entries@,
            old(self).ids == pre.ids,
            0 <= slot <= pre.contexts.reqs@.len(),
            old(self).contexts.reqs@.len() == if slot < pre.contexts.reqs@.len() { pre.contexts.reqs@.len() } else { pre.contexts.reqs@.len() + 1 },
            forall|s: int| 0 <= s < pre.contexts.reqs@.len() && s != slot ==> #[trigger] old(self).contexts.reqs@[s] == pre.contexts.reqs@[s],
            slot < pre.contexts.reqs@.len() ==> pre.contexts.reqs@[slot as int].state == RequestState::Free,
            old(self).contexts.reqs@[slot as int].state == RequestState::Waiting,
            old(self).contexts.reqs@[slot as int].rec@ == prompt@,
            prompt@.len() > 0,
        ensures
            final(self).spec_inv(),
    {
        let prompt_len = prompt.len();
        let ghost before = *self;
        self.requests.take(ReqInput::Admit { request, prompt, seed, stop });
        self.drain_requests(End::Refused);
        proof {
            let r = self.requests.records_spec()[request];
            assert(r.state == RecordState::Running);
            assert(!r.mounted);
            assert(r.rec_pos == 0);
            assert(r.steps@.len() == 0);
            assert(r.generated@.len() == 0);
            assert(crate::requests::other_records_unchanged(before.requests, self.requests, request));
        }

        // The slot's entry, and the request's number.
        let ghost unextended = *self;
        while self.entries.len() <= slot
            invariant
                self.wf(),
                Serving::spec_same_machines(unextended, *self),
                self.entries@.len() >= unextended.entries@.len(),
                forall|s: int| 0 <= s < unextended.entries@.len() ==> #[trigger] self.entries@[s] == unextended.entries@[s],
                forall|s: int| unextended.entries@.len() <= s < self.entries@.len() ==> (#[trigger] self.entries@[s]) is None,
                self.entries@.len() <= if (slot as int) < unextended.entries@.len() { unextended.entries@.len() as int } else { slot as int + 1 },
            decreases slot + 1 - self.entries@.len(),
        {
            self.entries.push(None);
        }
        self.put_entry(slot, Some(Entry {
            id: request,
            group: home,
            prompt: prompt_len,
            ended: None,
            reserved: false,
            rows: 0,
            question: None,
            asked_at: (usize::MAX, usize::MAX),
            function: 0,
            deferred: Vec::new(),
            handoff: None,
            unanswered: None,
            lend_due: false,
        }));
        let _ = self.ids.insert(request, slot);
        self.emit(Output::Admit(Admit { request, params }));
        self.emit(asked);
        proof {
            let r = self.requests.records_spec()[request];
            let c = self.contexts.reqs@[slot as int];
            assert(c.n == 0);
            assert(c.steps@.len() == 0);
            assert(c.rec@ =~= r.prompt@ + r.generated@);
            assert(self.spec_scheduled(request) is None);
            assert(spec_waits(r, c, self.entries@[slot as int].unwrap(), self.spec_scheduled(request)));
            assert(self.spec_link(slot as int, 0));
            lemma_arrived(pre, *self, slot as int, request);
        }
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
        Serving::spec_composed(pre, post)
    }

    fn take(&mut self, input: Input) {
        match input {
            Input::Arrived(arrival) => self.arrive(arrival),
            Input::Listed(listed) => self.listed(listed),
            Input::Lend { request } => self.lend(request),
            Input::Lent(lent) => self.lent(lent),
            Input::Imported(imported) => self.imported(imported),
            Input::Cancelled { request } => self.cancelled(request),
            Input::Preempt { request } => self.preempt(request),
            Input::Resume { request } => self.resume(request),
            Input::Replace { decls, snapshots } => self.replace(decls, snapshots),
            Input::MoveGroup { request, group } => self.move_group(request, group),
            Input::Drain { deadline, lend } => self.drain(deadline, lend),
            Input::Uncordon => self.uncordon(),
            Input::Withdraw => self.withdraw(),
            Input::Invalidate => self.invalidate(),
            Input::Defer { request } => self.defer(request),
            Input::Migrated(migrated) => self.migrated(migrated),
            Input::Tick { now } => self.tick(now),
            Input::Reclaim { block } => self.reclaim(block),
            Input::Nexted(nexted) => self.nexted(nexted),
            Input::Grown(grown) => self.grown(grown),
            Input::Finished(finished) => self.finished(finished),
            Input::Lost(lost) => self.lost(lost),
            Input::Learned(learned) => self.learned(learned),
            Input::Store { block } => self.store(block, false),
            Input::Demote { block } => self.store(block, true),
            Input::Stored(stored) => self.stored(stored),
            Input::Prefetch { group, digests } => self.prefetch(group, digests),
            Input::Loaded(loaded) => self.loaded(loaded),
        }
        // The pending answer launches once every reservation it keeps is placed, whichever
        // input made it so: the pool's placement of its last one, or the end of a request whose
        // reservation the answer then forgets (a cancellation, an eviction, a request that met
        // its stop while a later step of it was reserved), which leaves the rest placed.
        self.try_launch();
        // Past a lending drain's deadline, a request lends with the input that made it idle.
        self.lend_due();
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

/// An answer of the step's decision: each batch's group, and the requests it computes with their
/// tokens, every one a pick of the decision.
pub type Answer<'s> = Vec<(Pick<'s, GroupId>, Vec<(Pick<'s, RequestId>, NonZeroU32)>)>;

impl Serving {
    // NAME-PENDING: `Serving::decide`.
    /// Lends the step's decision to `decide`, the schedule mounted at the scheduler's decision
    /// point: the ready requests and the groups with room, as the candidates of one decision
    /// ([`Scheduler::candidates`]). An answer the scheduler refuses leaves as its fault and
    /// changes nothing; an accepted one reserves its positions and asks the pool to place them,
    /// and its batches launch once every reservation is placed. While an answer waits for its
    /// placements no other decision is lent. The rows set aside from an earlier answer
    /// ([`Input::Defer`]) that the pool placed since form the open answer first, before the
    /// schedule is asked ([`Serving::rejoin`]).
    pub fn decide<F>(&mut self, decide: F)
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
        self.reserve(batches);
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
        self.scheduler.candidates()
    }
}

// Read-only accessors and the executable form of the agreements between the three machines.
impl Serving {
    /// Inputs that answered or reported nothing `Serving` asked for, or that a machine refused.
    pub fn refusals(&self) -> u64 {
        self.refused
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
        self.entries
            .iter()
            .enumerate()
            .filter_map(|(slot, entry)| entry.as_ref().map(|e| (e.id, slot)))
            .collect()
    }

    /// The requests that can be preempted ([`Input::Preempt`]): running, with no step in flight,
    /// no reservation of the pending answer and no row on the device.
    pub fn preemptible(&self) -> Vec<RequestId> {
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

    /// Whether the scheduler drains ([`Input::Drain`]) and holds no request any more.
    pub fn drained(&self) -> bool {
        self.cordoned && self.entries.iter().all(Option::is_none)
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
                let mut expected = record.prompt.clone();
                expected.extend_from_slice(&record.generated);
                if context.rec != expected {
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
            let mut expected = record.prompt.clone();
            expected.extend_from_slice(&record.generated);
            if context.rec != expected {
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
        let rows = planned.iter().chain(self.aside.iter().map(|(_, row, _)| row));
        let mut seen: Vec<RequestId> = Vec::new();
        for row in rows {
            let request = row.row.request;
            if seen.contains(&request) {
                return Err(format!("request {request} has two rows waiting to launch"));
            }
            seen.push(request);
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
