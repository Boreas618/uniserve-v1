//! The transitions of [`Serving`]: each input in terms of the three machines' inputs, and their
//! outputs in terms of the effects the backend performs.

// `verus!` expands a destructuring `let` into explicit field patterns.
#![allow(non_shorthand_field_patterns)]

use core::num::NonZeroU32;

use vstd::prelude::*;

use super::Map;
use super::*;
use crate::decision::{Candidates, Pick};
use crate::scheduler::Work;

verus! {

/// What `Contexts` gave for one input of `Serving`, beyond the effects already queued.
pub(crate) struct Drained {
    /// The reservations picked: `(base, top, reserve)`.
    pub(crate) picked: Vec<(usize, usize, Vec<(usize, usize)>)>,
    /// Whether `Contexts` refused an input.
    pub(crate) refused: bool,
    /// The committed position a commit reached, and whether it ended the record.
    pub(crate) committed: Option<(usize, bool)>,
    /// Whether a shared block was reclaimed.
    pub(crate) reclaimed: bool,
}

impl Serving {
    // -----------------------------------------------------------------------
    // The machines' outputs as effects
    // -----------------------------------------------------------------------

    /// Takes `Requests`' queued outputs: the tokens it committed and the end of a record are what
    /// the request's client is told; `cause` names why a record `Serving` discarded ended.
    /// Returns whether `Requests` refused an input.
    fn drain_requests(&mut self, cause: End) -> (refused: bool)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).entries@.len() == old(self).entries@.len(),
            final(self).contexts == old(self).contexts,
    {
        let mut refused = false;
        let n = self.requests.queued();
        let mut i: usize = 0;
        while i < n
            invariant
                self.wf(),
                self.entries@.len() == old(self).entries@.len(),
                self.contexts == old(self).contexts,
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
                Some(ReqOutput::Rejected { .. }) => {
                    refused = true;
                },
                Some(_) => {},
                None => {},
            }
            i += 1;
        }
        refused
    }

    /// Takes the scheduler's queued outputs: its faults leave as they are, and its launches are
    /// returned in the order it gave them.
    fn drain_scheduler(&mut self) -> (launches: Vec<SchedLaunch>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).entries@.len() == old(self).entries@.len(),
            final(self).contexts == old(self).contexts,
    {
        let mut launches: Vec<SchedLaunch> = Vec::new();
        let n = self.scheduler.queued();
        let mut i: usize = 0;
        while i < n
            invariant
                self.wf(),
                self.entries@.len() == old(self).entries@.len(),
                self.contexts == old(self).contexts,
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
            final(self).entries@.len() == old(self).entries@.len(),
            final(self).contexts.reqs@ == old(self).contexts.reqs@,
            final(self).contexts.max_len == old(self).contexts.max_len,
    {
        let mut drained = Drained { picked: Vec::new(), refused: false, committed: None, reclaimed: false };
        let n = self.contexts.outputs.len();
        let mut i: usize = 0;
        while i < n
            invariant
                self.wf(),
                self.entries@.len() == old(self).entries@.len(),
                self.contexts.reqs@ == old(self).contexts.reqs@,
                self.contexts.max_len == old(self).contexts.max_len,
            decreases n - i,
        {
            match self.contexts.take_output() {
                Some(CtxOutput::Admitted { prefix, mapped, live, .. }) => {
                    self.emit(Output::Map(Map { request: id, slot, group, prefix, blocks: mapped, live }));
                },
                Some(CtxOutput::Picked { base, top, reserve, .. }) => {
                    drained.picked.push((base, top, reserve));
                },
                Some(CtxOutput::Committed { committed_pos, done, published, mapped, released, .. }) => {
                    drained.committed = Some((committed_pos, done));
                    if published.len() > 0 {
                        self.emit(Output::Publish(Publish { request: id, slot, group, blocks: published }));
                    }
                    if mapped.len() > 0 {
                        self.emit(Output::Map(Map {
                            request: id,
                            slot,
                            group,
                            prefix: committed_pos,
                            blocks: mapped,
                            live: Vec::new(),
                        }));
                    }
                    if released.len() > 0 {
                        self.emit(Output::Release(Release { request: id, slot, group, cells: released }));
                    }
                },
                Some(CtxOutput::Withdrawn { released, .. }) => {
                    // A withdrawn step never launched: nothing on the device writes its cells.
                    if released.len() > 0 {
                        self.emit(Output::Release(Release { request: id, slot, group, cells: released }));
                    }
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
                Some(CtxOutput::Preempted { released, .. }) => {
                    if released.len() > 0 {
                        self.emit(Output::Release(Release { request: id, slot, group, cells: released }));
                    }
                },
                Some(CtxOutput::Reclaimed { block, .. }) => {
                    drained.reclaimed = true;
                    self.emit(Output::Reclaim(Reclaim { block, granted: true }));
                },
                Some(CtxOutput::Rejected { .. }) => {
                    drained.refused = true;
                },
                Some(_) => {},
                None => {},
            }
            i += 1;
        }
        drained
    }

    // -----------------------------------------------------------------------
    // Questions
    // -----------------------------------------------------------------------

    /// Asks the model what the request in `slot` computes next, when it runs, has no question
    /// open and no reservation waiting, and its positions computed or in flight changed since it
    /// was last asked.
    fn ask_next(&mut self, slot: usize)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).entries@.len() == old(self).entries@.len(),
            final(self).contexts == old(self).contexts,
    {
        if slot >= self.entries.len() || slot >= self.contexts.reqs.len() {
            return;
        }
        let taken = self.take_entry(slot);
        let mut e = match taken {
            Some(e) => e,
            None => return,
        };
        let runs = match self.contexts.reqs[slot].state {
            RequestState::Running => true,
            _ => false,
        };
        if runs && e.ended.is_none() && !e.reserved && e.question.is_none() {
            let computed = self.contexts.reqs[slot].n;
            let upper = self.contexts.upper_of(slot);
            let in_flight = if upper >= computed { upper - computed } else { 0 };
            if e.asked_at.0 != computed || e.asked_at.1 != in_flight {
                let generated = match self.requests.get(e.id) {
                    Some(record) => record.generated.len(),
                    None => 0,
                };
                let asked = self.question();
                self.emit(Output::Next(Next {
                    asked,
                    request: e.id,
                    view: RequestView { prompt: e.prompt, computed, in_flight, generated },
                }));
                e.question = Some(asked);
                e.asked_at = (computed, in_flight);
            }
        }
        self.put_entry(slot, Some(e));
    }

    // -----------------------------------------------------------------------
    // Arrival
    // -----------------------------------------------------------------------

    fn arrive(&mut self, arrival: Arrival)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
    {
        let Arrival { request, prompt, seed, stop, home, params } = arrival;
        if self.ids.contains_key(&request) || self.requests.get(request).is_some() || prompt.len() == 0
            || prompt.len() >= self.contexts.max_len || home as usize >= self.contexts.shared.len()
        {
            self.emit(Output::Emit(Emit { request, event: Event::End(End::Refused) }));
            return;
        }

        // `Contexts` registers the request in its lowest free slot and admits it, mapping the
        // deepest cached prefix every context reaches.
        let slot = self.contexts.first_free();
        let mut none: Vec<(usize, usize)> = Vec::new();
        let tokens = copy_tokens(&prompt);
        self.contexts.take(CtxInput::AddRequest { home: home as usize, prompt: tokens });
        let _ = self.drain_contexts(request, slot, home, 0, &mut none);
        let waits = slot < self.contexts.reqs.len() && match self.contexts.reqs[slot].state {
            RequestState::Waiting => true,
            _ => false,
        };
        if !waits {
            self.refuse();
            self.emit(Output::Emit(Emit { request, event: Event::End(End::Refused) }));
            return;
        }
        self.contexts.take(CtxInput::Admit { request: slot });
        let _ = self.drain_contexts(request, slot, home, 0, &mut none);
        let runs = slot < self.contexts.reqs.len() && match self.contexts.reqs[slot].state {
            RequestState::Running => true,
            _ => false,
        };
        if !runs {
            self.refuse();
            self.contexts.discard(slot);
            let _ = self.drain_contexts(request, slot, home, 0, &mut none);
            self.contexts.forget(slot);
            let _ = self.drain_contexts(request, slot, home, 0, &mut none);
            self.emit(Output::Emit(Emit { request, event: Event::End(End::Refused) }));
            return;
        }
        let prefix = self.contexts.reqs[slot].n;

        // `Requests` admits and mounts the record, which reaches the cached prefix with no step.
        let prompt_len = prompt.len();
        self.requests.take(ReqInput::Admit { request, prompt, seed, stop });
        let _ = self.drain_requests(End::Refused);
        self.requests.take(ReqInput::Mount { request });
        let _ = self.drain_requests(End::Refused);
        if prefix > 0 {
            self.requests.take(ReqInput::Mapped { request, prefix });
            let _ = self.drain_requests(End::Refused);
        }

        while self.entries.len() <= slot
            invariant
                self.wf(),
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
        }));
        let _ = self.ids.insert(request, slot);
        self.emit(Output::Admit(Admit { request, params }));
        self.ask_next(slot);
    }

    // -----------------------------------------------------------------------
    // The model's answer
    // -----------------------------------------------------------------------

    fn nexted(&mut self, nexted: Nexted)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
    {
        let Nexted { asked, request, forward } = nexted;
        let slot = match self.slot_of(request) {
            Some(slot) => slot,
            None => {
                self.refuse();
                return;
            },
        };
        let mut e = match self.take_entry(slot) {
            Some(e) => e,
            None => return,
        };
        let answers = match e.question {
            Some(q) => q == asked,
            None => false,
        };
        if !answers || e.id != request {
            self.put_entry(slot, Some(e));
            self.refuse();
            return;
        }
        e.question = None;
        if e.ended.is_some() {
            self.put_entry(slot, Some(e));
            return;
        }

        // The positions the model stated, within the step bound, the request's length and, for a
        // prompt not yet issued, the prompt: a step stages prompt tokens or continues from the
        // device, never both.
        let pending: u32 = match forward {
            None => 0,
            Some((function, positions)) => {
                e.function = function;
                let upper = self.contexts.upper_of(slot);
                let room = if upper < self.contexts.max_len { self.contexts.max_len - upper } else { 0 };
                let mut bound = positions as usize;
                if bound > self.contexts.max_bound {
                    bound = self.contexts.max_bound;
                }
                if bound > room {
                    bound = room;
                }
                if upper < e.prompt && bound > e.prompt - upper {
                    bound = e.prompt - upper;
                }
                if bound > u32::MAX as usize {
                    bound = u32::MAX as usize;
                }
                bound as u32
            },
        };
        self.put_entry(slot, Some(e));
        self.scheduler.take(SchedInput::Demand { request, pending });
        let _ = self.drain_scheduler();
    }

    // -----------------------------------------------------------------------
    // The step's decision: reserve, place, launch
    // -----------------------------------------------------------------------

    /// Reserves the positions of an answer of the step's decision, which has the form the
    /// decision's brand gives it. An answer the scheduler refuses, or one that names a request
    /// whose positions cannot be reserved, changes nothing and leaves as a fault.
    pub(crate) fn reserve(&mut self, batches: Vec<Batch>)
        requires
            old(self).wf(),
            old(self).scheduler.spec_batches_formed(batches@),
        ensures
            final(self).wf(),
    {
        if self.pending.is_some() {
            return;
        }
        match self.scheduler.check(&batches) {
            Err(fault) => {
                self.emit(Output::Fault(fault));
                return;
            },
            Ok(()) => {},
        }

        // Every work can be reserved, or none is.
        let mut planned: Vec<Planned> = Vec::new();
        let mut bi: usize = 0;
        while bi < batches.len()
            invariant
                self.wf(),
                self.scheduler == old(self).scheduler,
            decreases batches@.len() - bi,
        {
            let group = batches[bi].group;
            let mut wi: usize = 0;
            while wi < batches[bi].work.len()
                invariant
                    self.wf(),
                    self.scheduler == old(self).scheduler,
                    bi < batches@.len(),
                decreases batches@[bi as int].work@.len() - wi,
            {
                let request = batches[bi].work[wi].request;
                let tokens = batches[bi].work[wi].tokens;
                let refusal = Fault::BeyondPending { request, tokens, pending: 0 };
                let slot = match self.slot_of(request) {
                    Some(slot) => slot,
                    None => {
                        self.emit(Output::Fault(refusal));
                        return;
                    },
                };
                let (function, prompt, free) = match &self.entries[slot] {
                    Some(e) => (e.function, e.prompt, e.ended.is_none() && !e.reserved && e.id == request),
                    None => (0, 0, false),
                };
                let req = &self.contexts.reqs[slot];
                let runs = match req.state {
                    RequestState::Running => true,
                    _ => false,
                };
                let bound = tokens as usize;
                if !free || !runs || req.steps.len() >= self.contexts.max_in_flight || bound == 0
                    || bound > self.contexts.max_bound
                {
                    self.emit(Output::Fault(refusal));
                    return;
                }
                let base = self.contexts.upper_of(slot);
                if base > self.contexts.max_len || bound > self.contexts.max_len - base {
                    self.emit(Output::Fault(refusal));
                    return;
                }
                let top = base + bound;
                let staged = if base < prompt {
                    Some((base, if top < prompt { top } else { prompt }))
                } else {
                    None
                };
                planned.push(Planned {
                    group,
                    row: LaunchRow { request, slot, function, bound, base, staged, samples: top >= prompt },
                });
                wi += 1;
            }
            bi += 1;
        }

        // An answer that computes nothing is the step's whole decision: the scheduler judges it
        // now (its watchdog counts the steps a ready request is passed over).
        if planned.len() == 0 {
            self.scheduler.apply(batches);
            let _ = self.drain_scheduler();
            return;
        }

        // Reserve each work's positions and ask the pool to place them.
        let mut k: usize = 0;
        while k < planned.len()
            invariant
                self.wf(),
            decreases planned@.len() - k,
        {
            let slot = planned[k].row.slot;
            let request = planned[k].row.request;
            let group = planned[k].group;
            let bound = planned[k].row.bound;
            self.contexts.pick(slot, bound);
            let mut none: Vec<(usize, usize)> = Vec::new();
            let mut drained = self.drain_contexts(request, slot, group, 0, &mut none);
            match drained.picked.pop() {
                Some((base, top, reserve)) => {
                    self.emit(Output::Grow(Grow { request, slot, group, base, top, reserve }));
                },
                None => {
                    self.refuse();
                },
            }
            if slot < self.entries.len() {
                match self.take_entry(slot) {
                    Some(mut entry) => {
                        entry.reserved = true;
                        self.put_entry(slot, Some(entry));
                    },
                    None => {},
                }
            }
            k += 1;
        }
        self.pending = Some((batches, planned));
    }

    /// The pool's answer to a reservation.
    fn grown(&mut self, grown: Grown)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
    {
        let Grown { request, slot, through, placed } = grown;
        let reserved = slot < self.entries.len() && slot < self.contexts.reqs.len() && match &self.entries[slot] {
            Some(e) => e.id == request && e.reserved,
            None => false,
        };
        if !reserved {
            self.refuse();
            return;
        }
        let group = match &self.entries[slot] {
            Some(e) => e.group,
            None => 0,
        };
        let mut none: Vec<(usize, usize)> = Vec::new();
        if placed {
            self.contexts.take(CtxInput::Placed { request: slot, through });
            let drained = self.drain_contexts(request, slot, group, 0, &mut none);
            if drained.refused {
                self.refuse();
            }
        } else {
            // The reservation's step is dropped and its positions released; the request stays
            // ready with the positions the model stated.
            let before = self.contexts.reqs[slot].steps.len();
            self.contexts.take(CtxInput::Short { request: slot });
            let _ = self.drain_contexts(request, slot, group, 0, &mut none);
            if slot < self.contexts.reqs.len() && self.contexts.reqs[slot].steps.len() < before {
                self.unreserve(slot);
            } else {
                self.refuse();
            }
        }
        self.try_launch();
    }

    /// The request in `slot` no longer has a reservation in the pending answer.
    fn unreserve(&mut self, slot: usize)
        requires
            old(self).wf(),
            slot < old(self).entries@.len(),
        ensures
            final(self).wf(),
            final(self).entries@.len() == old(self).entries@.len(),
            final(self).contexts == old(self).contexts,
    {
        let request = match self.take_entry(slot) {
            Some(mut entry) => {
                entry.reserved = false;
                let id = entry.id;
                self.put_entry(slot, Some(entry));
                id
            },
            None => return,
        };

        let (batches, planned) = match self.pending.take() {
            Some(p) => p,
            None => return,
        };
        let mut kept_batches: Vec<Batch> = Vec::new();
        let mut batches = reversed(batches);
        while batches.len() > 0
            invariant
                self.wf(),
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
                    self.wf(),
                decreases rest@.len(),
            {
                match rest.pop() {
                    Some(w) => {
                        if w.request != request {
                            work.push(w);
                        }
                    },
                    None => {},
                }
            }
            if work.len() > 0 {
                kept_batches.push(Batch { group, work });
            }
        }
        let mut kept: Vec<Planned> = Vec::new();
        let mut planned = reversed(planned);
        while planned.len() > 0
            invariant
                self.wf(),
            decreases planned@.len(),
        {
            match planned.pop() {
                Some(p) => {
                    if p.row.request != request {
                        kept.push(p);
                    }
                },
                None => {},
            }
        }
        if kept.len() > 0 {
            self.pending = Some((kept_batches, kept));
        }
    }

    /// Launches the pending answer once the pool placed every reservation it holds: the
    /// scheduler launches it, `Requests` records each work's step in flight, and each group's
    /// batch leaves as a [`Launch`].
    fn try_launch(&mut self)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
    {
        let ready = match &self.pending {
            None => false,
            Some((_, planned)) => {
                let mut all = true;
                let mut k: usize = 0;
                while k < planned.len()
                    invariant
                        self.wf(),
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

        // The answer was valid when it was reserved, and nothing since makes it invalid (ends
        // only free groups and steps, and a request reserved is asked no new step); a scheduler
        // that refuses it now withdraws every reservation and launches nothing.
        let valid = self.scheduler.question() < u64::MAX && self.scheduler.formed(&batches)
            && match self.scheduler.check(&batches) {
            Ok(()) => true,
            Err(_) => false,
        };
        if !valid {
            self.refuse();
            let mut k: usize = 0;
            while k < planned.len()
                invariant
                    self.wf(),
                decreases planned@.len() - k,
            {
                let slot = planned[k].row.slot;
                let request = planned[k].row.request;
                let group = planned[k].group;
                if slot < self.contexts.reqs.len() {
                    self.contexts.withdraw(slot);
                    let mut none: Vec<(usize, usize)> = Vec::new();
                    let _ = self.drain_contexts(request, slot, group, 0, &mut none);
                }
                if slot < self.entries.len() {
                    match self.take_entry(slot) {
                        Some(mut entry) => {
                            entry.reserved = false;
                            self.put_entry(slot, Some(entry));
                        },
                        None => {},
                    }
                    self.ask_next(slot);
                }
                k += 1;
            }
            return;
        }

        self.scheduler.apply(batches);
        let launches = self.drain_scheduler();

        // Each work's step is in flight.
        let mut k: usize = 0;
        while k < planned.len()
            invariant
                self.wf(),
            decreases planned@.len() - k,
        {
            let slot = planned[k].row.slot;
            let request = planned[k].row.request;
            self.requests.take(ReqInput::Launch { request, bound: planned[k].row.bound });
            let _ = self.drain_requests(End::Failed);
            if slot < self.entries.len() {
                match self.take_entry(slot) {
                    Some(mut entry) => {
                        entry.reserved = false;
                        if entry.rows < usize::MAX {
                            entry.rows = entry.rows + 1;
                        }
                        self.put_entry(slot, Some(entry));
                    },
                    None => {},
                }
            }
            k += 1;
        }

        // Each group's batch leaves with its rows.
        let mut slots: Vec<usize> = Vec::new();
        let mut planned = planned;
        let mut launches = reversed(launches);
        while launches.len() > 0
            invariant
                self.wf(),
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
                invariant
                    self.wf(),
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
            self.emit(Output::Launch(Launch { launch, rows }));
        }

        // The steps in flight changed: the model is asked for the step after them.
        let mut k: usize = 0;
        while k < slots.len()
            invariant
                self.wf(),
            decreases slots@.len() - k,
        {
            self.ask_next(slots[k]);
            k += 1;
        }
    }

    // -----------------------------------------------------------------------
    // The end of a batch
    // -----------------------------------------------------------------------

    fn finished(&mut self, finished: Finished)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
    {
        let Finished { launch, rows, outcomes } = finished;
        if !self.scheduler.finishes_oldest(launch.step(), launch.group()) {
            // A batch reported out of the order its group ran them in (E2 broken): the core keeps
            // it in flight.
            self.refuse();
            return;
        }
        self.scheduler.take(launch.finished());
        let _ = self.drain_scheduler();

        let mut outcomes = outcomes;
        while outcomes.len() > rows.len()
            invariant
                self.wf(),
            decreases outcomes@.len(),
        {
            let _ = outcomes.pop();
        }
        let mut i: usize = rows.len();
        while i > 0
            invariant
                self.wf(),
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
            self.finish_row(rows[i].request, rows[i].slot, outcome);
        }
    }

    /// One row of a batch that ended: `Contexts` records what the device computed and commits
    /// the step, then `Requests` commits the same positions and records the tokens.
    fn finish_row(&mut self, request: RequestId, slot: usize, outcome: RowOutcome)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
    {
        let ours = slot < self.entries.len() && slot < self.contexts.reqs.len() && match &self.entries[slot] {
            Some(e) => e.id == request,
            None => false,
        };
        if !ours {
            self.refuse();
            return;
        }
        let mut e = match self.take_entry(slot) {
            Some(e) => e,
            None => return,
        };
        if e.rows > 0 {
            e.rows = e.rows - 1;
        }
        if e.ended.is_some() {
            let done = e.rows == 0;
            self.put_entry(slot, Some(e));
            if done {
                self.forget(slot);
            }
            return;
        }
        let group = e.group;
        let rows = e.rows;
        self.put_entry(slot, Some(e));

        let (tokens, named) = match outcome {
            RowOutcome::Failed => {
                self.end(slot, End::Failed);
                return;
            },
            RowOutcome::Done { tokens, named } => (tokens, named),
        };

        // `Contexts`: the oldest step ran with the tokens it committed, and lands.
        let n = self.contexts.reqs[slot].n;
        let mut none: Vec<(usize, usize)> = Vec::new();
        self.contexts.take(CtxInput::Forward { request: slot, tokens: copy_tokens(&tokens) });
        let drained = self.drain_contexts(request, slot, group, rows, &mut none);
        if drained.refused {
            self.end(slot, End::Failed);
            return;
        }
        let snapshots = copy_indices(&self.snapshots);
        self.contexts.take(CtxInput::Commit { request: slot, snapshots });
        let drained = self.drain_contexts(request, slot, group, rows, &mut none);
        let (committed_pos, length) = match drained.committed {
            Some(c) => c,
            None => {
                self.end(slot, End::Failed);
                return;
            },
        };
        if committed_pos <= n {
            self.end(slot, End::Failed);
            return;
        }

        // `Requests`: the same positions commit, and the tokens are recorded.
        self.requests.take(ReqInput::RankFinish { request, rank: 0 });
        let mut refused = self.drain_requests(End::Failed);
        self.requests.take(ReqInput::ContextCommit { request, committed: committed_pos - n });
        refused = self.drain_requests(End::Failed) || refused;
        self.requests.take(ReqInput::RecordCommitTokens { request, tokens, named_outputs: named });
        refused = self.drain_requests(End::Failed) || refused;
        let stopped = match self.requests.get(request) {
            Some(record) => match record.state {
                RecordState::Done => true,
                RecordState::Running => false,
            },
            None => true,
        };
        if refused {
            self.end(slot, End::Failed);
        } else if stopped {
            self.end(slot, End::Stopped);
        } else if length {
            self.end(slot, End::Length);
        } else {
            self.ask_next(slot);
        }
    }

    // -----------------------------------------------------------------------
    // The end of a request
    // -----------------------------------------------------------------------

    /// Ends the request in `slot` in every machine for `cause`; it is forgotten once no launched
    /// row of it is still on the device.
    fn end(&mut self, slot: usize, cause: End)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
    {
        if slot >= self.entries.len() || slot >= self.contexts.reqs.len() {
            return;
        }
        let mut e = match self.take_entry(slot) {
            Some(e) => e,
            None => return,
        };
        if e.ended.is_some() {
            self.put_entry(slot, Some(e));
            return;
        }
        let id = e.id;
        let ends = match self.contexts.reqs[slot].state {
            RequestState::Running | RequestState::Waiting => true,
            _ => false,
        };
        if ends {
            self.contexts.discard(slot);
            let group = e.group;
            let rows = e.rows;
            let _ = self.drain_contexts(id, slot, group, rows, &mut e.deferred);
        }
        let runs = match self.requests.get(id) {
            Some(record) => match record.state {
                RecordState::Running => true,
                RecordState::Done => false,
            },
            None => false,
        };
        if runs {
            self.requests.take(ReqInput::Discard { request: id });
            let _ = self.drain_requests(cause);
        }
        if self.scheduler.pending(id).is_some() {
            self.scheduler.take(SchedInput::Dropped { request: id });
            let _ = self.drain_scheduler();
        }
        let reserved = e.reserved;
        e.ended = Some(cause);
        e.question = None;
        let idle = e.rows == 0;
        self.put_entry(slot, Some(e));
        if reserved {
            self.unreserve(slot);
            self.try_launch();
        }
        if idle {
            self.forget(slot);
        }
    }

    /// The request in `slot` ended and nothing of it runs on the device: what it released is
    /// released, and its slot, record and execution-cache entry are forgotten.
    fn forget(&mut self, slot: usize)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
    {
        if slot >= self.entries.len() || slot >= self.contexts.reqs.len() {
            return;
        }
        let e = match self.take_entry(slot) {
            Some(e) => e,
            None => return,
        };
        if e.ended.is_none() || e.rows > 0 {
            self.put_entry(slot, Some(e));
            return;
        }
        let Entry { id, group, deferred, .. } = e;
        if deferred.len() > 0 {
            self.emit(Output::Release(Release { request: id, slot, group, cells: deferred }));
        }
        let done = match self.contexts.reqs[slot].state {
            RequestState::Done => true,
            _ => false,
        };
        if done {
            self.contexts.forget(slot);
            let mut none: Vec<(usize, usize)> = Vec::new();
            let _ = self.drain_contexts(id, slot, group, 0, &mut none);
        }
        self.requests.take(ReqInput::Forget { request: id });
        let _ = self.drain_requests(End::Failed);
        let _ = self.ids.remove(&id);
        self.emit(Output::Forget(Forget { request: id }));
    }

    fn cancelled(&mut self, request: RequestId)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
    {
        match self.slot_of(request) {
            Some(slot) => self.end(slot, End::Cancelled),
            None => self.refuse(),
        }
    }

    // -----------------------------------------------------------------------
    // Shared blocks
    // -----------------------------------------------------------------------

    fn learned(&mut self, learned: Learned)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
    {
        let Learned { group, blocks } = learned;
        let mut blocks = blocks;
        while blocks.len() > 0
            invariant
                self.wf(),
            decreases blocks@.len(),
        {
            let (block, key) = match blocks.pop() {
                Some(b) => b,
                None => break,
            };
            self.contexts.take(CtxInput::Learned { group: group as usize, block, key });
            let mut none: Vec<(usize, usize)> = Vec::new();
            let drained = self.drain_contexts(0, 0, group, 0, &mut none);
            if drained.refused {
                self.refuse();
            }
        }
    }

    fn reclaim(&mut self, block: usize)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
    {
        self.contexts.take(CtxInput::Reclaim { block });
        let mut none: Vec<(usize, usize)> = Vec::new();
        let drained = self.drain_contexts(0, 0, 0, 0, &mut none);
        if !drained.reclaimed {
            self.emit(Output::Reclaim(Reclaim { block, granted: false }));
        }
    }
}

impl Machine for Serving {
    type Input = Input;
    type Output = Output;

    open spec fn inv(&self) -> bool {
        self.wf()
    }

    /// Every input steps each machine only through its own transitions, so each machine's
    /// invariant holds after it.
    open spec fn spec_step(pre: Self, post: Self, input: Input) -> bool {
        Serving::spec_composed(pre, post)
    }

    fn take(&mut self, input: Input) {
        match input {
            Input::Arrived(arrival) => self.arrive(arrival),
            Input::Cancelled { request } => self.cancelled(request),
            Input::Tick { now } => {
                self.scheduler.take(SchedInput::Tick { now });
                let _ = self.drain_scheduler();
            },
            Input::Reclaim { block } => self.reclaim(block),
            Input::Nexted(nexted) => self.nexted(nexted),
            Input::Grown(grown) => self.grown(grown),
            Input::Finished(finished) => self.finished(finished),
            Input::Learned(learned) => self.learned(learned),
        }
    }

    fn next(&mut self) -> Option<Output> {
        self.outputs.pop_front()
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
    /// placements no other decision is lent.
    pub fn decide<F>(&mut self, decide: F)
    where
        F: for<'s> FnOnce(Candidates<'s, RequestId>, Candidates<'s, GroupId>) -> Answer<'s>,
    {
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
        Ok(())
    }
}
