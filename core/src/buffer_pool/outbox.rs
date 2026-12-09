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
        self.completions.pop_front()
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
        self.started.pop_front()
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
        self.stopped.pop_front()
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
        self.spans.pop_front()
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
        self.asked.pop_front()
    }

    /// Drops the completions of session `client` not yet written: its queue pairs are gone.
    pub(crate) fn completions_remove_client(&mut self, client: ClientId)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).ghost_held@ == old(self).ghost_held@,
            final(self).ghost_priv@ == old(self).ghost_priv@,
            final(self).ghost_commit@ == old(self).ghost_commit@,
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups == old(self).groups,
            final(self).owners == old(self).owners,
            final(self).copies == old(self).copies,
            final(self).ghost_closing@ == old(self).ghost_closing@,
            final(self).completions.view()
                == completions_of_others(old(self).completions.view(), client),
            final(self).started.view() == old(self).started.view(),
            final(self).stopped.view() == old(self).stopped.view(),
            final(self).spans.view() == old(self).spans.view(),
            final(self).asked.view() == old(self).asked.view(),
            final(self).responses_out.view() == old(self).responses_out.view(),
    {
        let ghost all = self.completions.view();
        let mut kept: FifoQueue<(QueueId, RequestId, Completion)> = FifoQueue::new();
        while !self.completions.is_empty()
            invariant
                self.completions.wf(),
                kept.wf(),
                self.completions.view().len() <= all.len(),
                // `kept` is what the loop dropped down to of the popped prefix of `all`.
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
                proof {
                    assert(all.len() - self.completions.view().len() == done + 1);
                }
            }
        }
        proof {
            assert(all.subrange(0, all.len() as int) =~= all);
        }
        self.completions = kept;
    }

    // -------------------------------------------------------------------------
    // Core request dispatch & shared query helpers
    // -------------------------------------------------------------------------

    pub(crate) fn complete(&mut self, queue: QueueId, request: RequestId, completion: Completion)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).ghost_held@ == old(self).ghost_held@,
            final(self).ghost_priv@ == old(self).ghost_priv@,
            final(self).ghost_commit@ == old(self).ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups == old(self).groups,
            final(self).owners == old(self).owners,
            final(self).copies == old(self).copies,
            final(self).sessions == old(self).sessions,
            final(self).imported_sources == old(self).imported_sources,
            final(self).imports == old(self).imports,
            final(self).blocks@ == old(self).blocks@,
            final(self).completions.view() == old(self).completions.view().push((queue, request, completion)),
            final(self).asked.view() == old(self).asked.view(),
    {
        // A transfer refused or failed before its task started has no span to end.
        let _ = self.traces_remove((queue, request));
        self.completions.push_back((queue, request, completion));
    }


}

} // verus!
