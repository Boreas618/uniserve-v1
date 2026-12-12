//! Output queue draining, completion queueing, and session completion cleanup for [`BufferPool`].

use vstd::prelude::*;

use crate::collections::FifoQueue;
use crate::storage::{Completion, RequestId};

use super::BufferPool;
#[cfg(verus_keep_ghost)]
use super::invariants::*;
use super::machine::{Output, SpanEvent};
use super::types::*;

verus! {

/// Outbound FIFO queues produced by [`BufferPool`] transitions: queue-pair completions, task
/// start/stop notifications, span events, ledger allocator tokens, and control responses.
pub(crate) struct Outbox {
    /// The completions produced and not yet written to their queue pairs.
    pub(crate) completions: FifoQueue<(QueueId, RequestId, Completion)>,
    /// The tasks to start and the tasks to stop.
    pub(crate) started: FifoQueue<(QueueId, RequestId)>,
    pub(crate) stopped: FifoQueue<(QueueId, RequestId)>,
    /// Handoff span lifecycle events produced by the machine for the backend to emit.
    pub(crate) spans: FifoQueue<SpanEvent>,
    /// The allocators' questions, moves, freed places and refusals, for the backend.
    pub(crate) asked: FifoQueue<Output>,
    /// Control responses queued by the [`crate::Machine`] interface.
    pub(crate) responses_out: FifoQueue<Output>,
}

impl Outbox {
    /// Structural invariant of all six outbound FIFO queues.
    pub(crate) open spec fn wf(&self) -> bool {
        &&& self.completions.wf()
        &&& self.started.wf()
        &&& self.stopped.wf()
        &&& self.spans.wf()
        &&& self.asked.wf()
        &&& self.responses_out.wf()
    }

    pub(crate) fn new() -> (res: Self)
        ensures
            res.wf(),
            res.completions.view() =~= Seq::empty(),
            res.started.view() =~= Seq::empty(),
            res.stopped.view() =~= Seq::empty(),
            res.spans.view() =~= Seq::empty(),
            res.asked.view() =~= Seq::empty(),
            res.responses_out.view() =~= Seq::empty(),
    {
        Self {
            completions: FifoQueue::new(),
            started: FifoQueue::new(),
            stopped: FifoQueue::new(),
            spans: FifoQueue::new(),
            asked: FifoQueue::new(),
            responses_out: FifoQueue::new(),
        }
    }

    /// Monotonic prefix preservation of all five streaming outbound queues with `responses_out` unchanged.
    pub(crate) open spec fn keeps(pre: Self, post: Self) -> bool {
        &&& seq_extends(pre.completions.view(), post.completions.view())
        &&& seq_extends(pre.started.view(), post.started.view())
        &&& seq_extends(pre.stopped.view(), post.stopped.view())
        &&& seq_extends(pre.spans.view(), post.spans.view())
        &&& seq_extends(pre.asked.view(), post.asked.view())
        &&& post.responses_out.view() == pre.responses_out.view()
    }

    /// Monotonic preservation of other sessions' completions and all non-completion output queues.
    pub(crate) open spec fn keeps_of_others(pre: Self, post: Self, client: ClientId) -> bool {
        &&& seq_extends(
            completions_of_others(pre.completions.view(), client),
            post.completions.view(),
        )
        &&& seq_extends(pre.started.view(), post.started.view())
        &&& seq_extends(pre.stopped.view(), post.stopped.view())
        &&& seq_extends(pre.spans.view(), post.spans.view())
        &&& seq_extends(pre.asked.view(), post.asked.view())
        &&& post.responses_out.view() == pre.responses_out.view()
    }

    /// Drops queued completions belonging to closed session `client`, preserving all other
    /// sessions' completions in exact FIFO order (`completions_of_others`).
    pub(crate) fn remove_client_completions(&mut self, client: ClientId)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).completions.view()
                == completions_of_others(old(self).completions.view(), client),
            final(self).started == old(self).started,
            final(self).stopped == old(self).stopped,
            final(self).spans == old(self).spans,
            final(self).asked == old(self).asked,
            final(self).responses_out == old(self).responses_out,
    {
        let ghost all = self.completions.view();
        let mut kept: FifoQueue<(QueueId, RequestId, Completion)> = FifoQueue::new();
        while !self.completions.is_empty()
            invariant
                self.completions.wf(),
                kept.wf(),
                self.completions.view().len() <= all.len(),
                self.completions.view() =~= all.subrange(
                    all.len() - self.completions.view().len(),
                    all.len() as int,
                ),
                kept.view() == completions_of_others(
                    all.subrange(0, all.len() - self.completions.view().len()),
                    client,
                ),
            decreases self.completions.view().len(),
        {
            let ghost done = all.len() - self.completions.view().len();
            if let Some(item) = self.completions.pop_front() {
                let ghost before = all.subrange(0, done);
                let ghost after = all.subrange(0, done + 1);
                proof {
                    assert(item == all[done]);
                    assert(after.drop_last() =~= before);
                    assert(after.last() == item);
                    assert(completions_of_others(after, client) == if item.0.0 != client {
                        completions_of_others(before, client).push(item)
                    } else {
                        completions_of_others(before, client)
                    });
                }
                if item.0.0 != client {
                    kept.push_back(item);
                }
            }
        }
        proof {
            assert(all.subrange(0, all.len() as int) =~= all);
        }
        self.completions = kept;
    }
}

impl BufferPool {
    /// The next completion produced for a queue pair, in order.
    pub fn next_completion(&mut self) -> Option<(QueueId, RequestId, Completion)>
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            keeps_held(*old(self), *final(self)),
            final(self).now_spec() == old(self).now_spec(),
            final(self).num_regions_spec() == old(self).num_regions_spec(),
            final(self).spec_view() == old(self).spec_view(),
    {
        self.outbox.completions.pop_front()
    }

    /// The next task to start, in order.
    pub fn next_started(&mut self) -> Option<(QueueId, RequestId)>
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            keeps_held(*old(self), *final(self)),
            final(self).now_spec() == old(self).now_spec(),
            final(self).num_regions_spec() == old(self).num_regions_spec(),
            final(self).spec_view() == old(self).spec_view(),
    {
        self.outbox.started.pop_front()
    }

    /// The next task to stop (past its deadline, or of a closed session), in order.
    pub fn next_stopped(&mut self) -> Option<(QueueId, RequestId)>
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            keeps_held(*old(self), *final(self)),
            final(self).now_spec() == old(self).now_spec(),
            final(self).num_regions_spec() == old(self).num_regions_spec(),
            final(self).spec_view() == old(self).spec_view(),
    {
        self.outbox.stopped.pop_front()
    }

    /// The next handoff span event produced by the pool, in order.
    pub fn next_span(&mut self) -> Option<SpanEvent>
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            keeps_held(*old(self), *final(self)),
            final(self).now_spec() == old(self).now_spec(),
            final(self).num_regions_spec() == old(self).num_regions_spec(),
            final(self).spec_view() == old(self).spec_view(),
    {
        self.outbox.spans.pop_front()
    }

    /// The next output the arena ledgers send to the backend, in order: a question for an
    /// allocator, a move to carry out, freed pages, or a count of refused answers.
    pub fn next_asked(&mut self) -> Option<Output>
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            keeps_held(*old(self), *final(self)),
            final(self).now_spec() == old(self).now_spec(),
            final(self).num_regions_spec() == old(self).num_regions_spec(),
            final(self).spec_view() == old(self).spec_view(),
    {
        self.outbox.asked.pop_front()
    }

    /// The next control response produced by [`crate::Machine::take`], in order.
    pub fn next_response(&mut self) -> Option<Output>
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            keeps_held(*old(self), *final(self)),
            final(self).now_spec() == old(self).now_spec(),
            final(self).num_regions_spec() == old(self).num_regions_spec(),
            final(self).spec_view() == old(self).spec_view(),
    {
        self.outbox.responses_out.pop_front()
    }

    // -------------------------------------------------------------------------
    // Core request dispatch & shared query helpers
    // -------------------------------------------------------------------------

    pub(crate) fn complete(&mut self, queue: QueueId, request: RequestId, completion: Completion)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self)._ghost_held@ == old(self)._ghost_held@,
            final(self)._ghost_priv@ == old(self)._ghost_priv@,
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@ == old(self).topology.regions@,
            final(self).workload.groups == old(self).workload.groups,
            final(self).workload.owners == old(self).workload.owners,
            final(self).workload.copies == old(self).workload.copies,
            final(self).topology.sessions == old(self).topology.sessions,
            final(self).handoffs.imported_sources == old(self).handoffs.imported_sources,
            final(self).handoffs.imports == old(self).handoffs.imports,
            final(self).handoffs.borrows == old(self).handoffs.borrows,
            final(self).paging.placing == old(self).paging.placing,
            final(self).store.blocks@ == old(self).store.blocks@,
            final(self).outbox.completions.view() == old(self).outbox.completions.view().push((queue, request, completion)),
            final(self).outbox.asked.view() == old(self).outbox.asked.view(),
    {
        // A transfer refused or failed before its task started has no span to end.
        let _ = self.traces_remove((queue, request));
        self.outbox.completions.push_back((queue, request, completion));
    }


}

} // verus!
