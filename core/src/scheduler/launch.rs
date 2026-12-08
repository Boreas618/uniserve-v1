//! Launch and finish: the batches of an accepted answer queued on their groups, and the
//! oldest batch of a group ended, with the lemmas that keep the invariant across both.

// The scheduler's imports, types and specification.
use super::*;

verus! {

impl Scheduler {
    /// Launches one non-empty batch of an accepted answer to the question of `step` on its group,
    /// which has room for it: the batch joins the group's FIFO queue under `step`, every request
    /// it names consumes the positions the model stated and gains a step in flight pinned to the
    /// group in O(B), and its `Launch` is queued.
    pub(super) fn launch_batch(&mut self, step: u64, batch: Batch)
        requires
            old(self).inv(),
            step < old(self).step,
            batch.work@.len() > 0,
            (batch.group as int) < old(self).running@.len(),
            old(self).running@[batch.group as int] < old(self).budget.queue_depth,
            forall|k: int| 0 <= k < old(self).group_steps@[batch.group as int]@.len() ==>
                #[trigger] old(self).group_steps@[batch.group as int]@[k] < step,
            forall|wi: int| 0 <= wi < batch.work@.len() ==> {
                let id = (#[trigger] batch.work@[wi]).request;
                &&& old(self).spec_req_map().dom().contains(id)
                &&& old(self).spec_req_map()[id].in_flight < old(self).budget.call_window
                &&& match old(self).spec_req_map()[id].group {
                    None => true,
                    Some(rg) => rg == batch.group,
                }
            },
            forall|wi: int, wj: int|
                0 <= wi < batch.work@.len() && 0 <= wj < batch.work@.len() && wi != wj ==>
                    batch.work@[wi].request != batch.work@[wj].request,
        ensures
            final(self).inv(),
            final(self).budget == old(self).budget,
            final(self).stall == old(self).stall,
            final(self).step == old(self).step,
            final(self).refused == old(self).refused,
            final(self).now == old(self).now,
            spec_batch_launched(*old(self), *final(self), step, batch),
    {
        let ghost pre = *old(self);
        let ghost work = batch.work@;
        let ghost group = batch.group;
        let g_idx = batch.group as usize;

        // The group gains the batch: one more in flight, its members' ids and its step queued.
        let next_g_running = self.running[g_idx] + 1;
        self.running.set(g_idx, next_g_running);
        let work_ids = extract_work_ids(&batch.work);
        proof {
            assert(work_ids@ =~= spec_work_ids(work));
        }
        let mut g_q = vec_replace(&mut self.group_batches, g_idx, FifoQueue::new());
        g_q.push_back(work_ids);
        let _ = vec_replace(&mut self.group_batches, g_idx, g_q);
        let mut g_s = vec_replace(&mut self.group_steps, g_idx, FifoQueue::new());
        g_s.push_back(step);
        let _ = vec_replace(&mut self.group_steps, g_idx, g_s);
        let ghost queued = *self;
        proof {
            assert(self.group_batches@[g_idx as int]@.drop_last() =~= old(self).group_batches@[g_idx as int]@);
            assert(self.group_steps@[g_idx as int]@ =~= old(self).group_steps@[g_idx as int]@.push(step));
        }

        // Each request the batch names consumes its statement and gains the step in flight;
        // `done` holds the requests updated so far.
        let ghost mut done: Set<RequestId> = Set::empty();
        let mut wi: usize = 0;
        while wi < batch.work.len()
            invariant
                wi <= work.len(),
                work == batch.work@,
                group == batch.group,
                pre == *old(self),
                pre.inv(),
                forall|k: int| 0 <= k < work.len() ==> {
                    let id = (#[trigger] work[k]).request;
                    &&& pre.spec_req_map().dom().contains(id)
                    &&& pre.spec_req_map()[id].in_flight < pre.budget.call_window
                },
                forall|k: int, l: int|
                    0 <= k < work.len() && 0 <= l < work.len() && k != l ==>
                        work[k].request != work[l].request,
                self.requests.wf(),
                self.spec_req_map().dom() == pre.spec_req_map().dom(),
                self.budget == queued.budget,
                self.stall == queued.stall,
                self.running == queued.running,
                self.group_batches == queued.group_batches,
                self.group_steps == queued.group_steps,
                self.step == queued.step,
                self.refused == queued.refused,
                self.now == queued.now,
                self.outputs == queued.outputs,
                forall|x: RequestId| #[trigger] done.contains(x) <==>
                    exists|pw: int| 0 <= pw < wi && work[pw].request == x,
                forall|id: RequestId| #[trigger] pre.spec_req_map().dom().contains(id) ==>
                    self.spec_req_map()[id] == if done.contains(id) {
                        spec_launched_entry(pre.spec_req_map()[id], group)
                    } else {
                        pre.spec_req_map()[id]
                    },
            decreases work.len() - wi,
        {
            let id = batch.work[wi].request;
            proof {
                // Work names each request once, so this one is not updated yet.
                assert(!done.contains(id)) by {
                    if done.contains(id) {
                        let pw = choose|pw: int| 0 <= pw < wi && work[pw].request == id;
                        assert(work[pw].request == work[wi as int].request);
                    }
                };
                assert(work[wi as int].request == id);
            }
            let idx = match self.index_of(id) {
                Some(idx) => idx,
                None => {
                    proof {
                        assert(false);
                    }
                    0
                },
            };
            let r = *self.requests.val_at(idx);
            proof {
                assert(r == pre.spec_req_map()[id]);
            }
            let new_in_flight = r.in_flight + 1;
            self.set_record(
                idx,
                Request {
                    pending: 0,
                    group: Some(batch.group),
                    in_flight: new_in_flight,
                    idle: r.idle,
                },
            );
            proof {
                assert(self.spec_req_map().dom() =~= pre.spec_req_map().dom());
                let ghost next_done = done.insert(id);
                assert forall|x: RequestId| #[trigger] next_done.contains(x) <==>
                    exists|pw: int| 0 <= pw < wi + 1 && work[pw].request == x
                by {
                    if x == id {
                        assert(work[wi as int].request == x);
                    } else if exists|pw: int| 0 <= pw < wi + 1 && work[pw].request == x {
                        let pw = choose|pw: int| 0 <= pw < wi + 1 && work[pw].request == x;
                        assert(pw != wi as int);
                        assert(done.contains(x));
                    }
                };
                done = next_done;
            }
            wi += 1;
        }

        proof {
            // Every request the batch names is updated, and only those.
            assert forall|id: RequestId| #[trigger] pre.spec_req_map().dom().contains(id) implies
                self.spec_req_map()[id] == if spec_work_mentions(work, id) {
                    spec_launched_entry(pre.spec_req_map()[id], group)
                } else {
                    pre.spec_req_map()[id]
                }
            by {
                if spec_work_mentions(work, id) {
                    let pw = choose|pw: int| 0 <= pw < work.len() && work[pw].request == id;
                    assert(done.contains(id));
                } else {
                    assert(!done.contains(id));
                }
            };
        }
        self.outputs.push_back(Output::Launch(Launch { step, batch }));
        proof {
            lemma_launch_batch_inv(pre, *self, step, group, work);
            reveal(spec_batch_launched);
        }
    }

    /// Launches every non-empty batch of a pre-validated answer to the question of `step`: each
    /// joins its group's queue under `step`, and each request it names consumes its stated step.
    pub(super) fn launch_valid(&mut self, step: u64, mut batches: Vec<Batch>)
        requires
            old(self).inv(),
            old(self).spec_batches_valid(batches@),
            old(self).steps_below(step),
            step < old(self).step,
        ensures
            final(self).inv(),
            final(self).budget == old(self).budget,
            final(self).stall == old(self).stall,
            final(self).step == old(self).step,
            final(self).refused == old(self).refused,
            final(self).now == old(self).now,
            final(self).group_batches@.len() == old(self).group_batches@.len(),
            final(self).group_steps@.len() == old(self).group_steps@.len(),
            forall|g: int| 0 <= g < old(self).running@.len() && !spec_batches_launch_group(batches@, g as GroupId) ==> {
                &&& final(self).group_batches@[g] == old(self).group_batches@[g]
                &&& final(self).group_steps@[g] == old(self).group_steps@[g]
            },
            forall|bi: int| 0 <= bi < batches@.len() && batches@[bi].work@.len() > 0 ==> {
                let g = batches@[bi].group as int;
                &&& final(self).group_batches@[g]@.len() == old(self).group_batches@[g]@.len() + 1
                &&& final(self).group_batches@[g]@.drop_last() == old(self).group_batches@[g]@
                &&& final(self).group_batches@[g]@.last()@ == spec_work_ids(batches@[bi].work@)
                &&& final(self).group_steps@[g]@ == old(self).group_steps@[g]@.push(step)
            },
            final(self).running@.len() == old(self).running@.len(),
            forall|g: int| 0 <= g < old(self).running@.len() ==>
                final(self).running@[g] == (
                    if spec_batches_launch_group(batches@, g as GroupId) {
                        (old(self).running@[g] + 1) as u32
                    } else {
                        old(self).running@[g]
                    }
                ),
            final(self).spec_req_map().dom() == old(self).spec_req_map().dom(),
            forall|id: RequestId| #[trigger] old(self).spec_req_map().dom().contains(id) ==> {
                let old_r = old(self).spec_req_map()[id];
                let new_r = final(self).spec_req_map()[id];
                &&& new_r.idle == old_r.idle
                &&& if spec_batches_mention(batches@, id) {
                    exists|bi: int, wi: int|
                        0 <= bi < batches@.len()
                        && 0 <= wi < batches@[bi].work@.len()
                        && batches@[bi].work@[wi].request == id
                        && new_r.pending == 0
                        && new_r.group == Some(batches@[bi].group)
                        && new_r.in_flight == old_r.in_flight + 1
                } else {
                    new_r.pending == old_r.pending
                        && new_r.group == old_r.group
                        && new_r.in_flight == old_r.in_flight
                }
            },
            final(self).outputs.view() =~= old(self).outputs.view() + spec_launch_outputs(step, batches@),
    {
        let ghost orig = *old(self);
        let ghost orig_batches = batches@;

        let n_batches = batches.len();
        let mut bi: usize = 0;
        proof {
            lemma_answer_prefix_start(orig, orig_batches, step);
        }
        // The batches launch in the answer's order; `spec_answer_prefix` states what the first
        // `bi` of them have done.
        while bi < n_batches
            invariant
                bi <= n_batches,
                n_batches == orig_batches.len(),
                batches@.len() == n_batches,
                forall|k: int| bi <= k < n_batches ==> batches@[k] == orig_batches[k],
                orig == *old(self),
                self.inv(),
                self.budget == orig.budget,
                self.stall == orig.stall,
                self.step == orig.step,
                self.refused == orig.refused,
                self.now == orig.now,
                spec_answer_prefix(orig, *self, orig_batches, bi as int, step),
            decreases n_batches - bi,
        {
            let batch = vec_replace(
                &mut batches,
                bi,
                Batch {
                    group: 0,
                    work: Vec::new(),
                },
            );
            proof {
                assert(batch == orig_batches[bi as int]);
            }
            if batch.work.is_empty() {
                proof {
                    lemma_answer_prefix_skip(orig, *self, orig_batches, bi as int, step);
                }
                bi += 1;
                continue;
            }

            let ghost before = *self;
            proof {
                lemma_answer_batch_fits(orig, before, orig_batches, bi as int, step);
            }
            self.launch_batch(step, batch);
            proof {
                lemma_answer_batch_launched(orig, before, *self, orig_batches, bi as int, step);
            }
            bi += 1;
        }
        proof {
            lemma_answer_prefix_done(orig, *self, orig_batches, step);
        }
    }

    /// Ends the oldest in-flight batch of `group` in O(B): pops its FIFO queue entry and its step
    /// in amortized O(1), then visits only the B members of the finished batch to decrement their
    /// in-flight counts and clear a request's group once none is left.
    pub(super) fn finish_head(&mut self, group: GroupId)
        requires
            old(self).inv(),
            (group as int) < old(self).running@.len(),
            old(self).running@[group as int] > 0,
        ensures
            final(self).inv(),
            final(self).budget == old(self).budget,
            final(self).stall == old(self).stall,
            final(self).step == old(self).step,
            final(self).refused == old(self).refused,
            final(self).now == old(self).now,
            final(self).outputs == old(self).outputs,
            final(self).running@ == old(self).running@.update(group as int, (old(self).running@[group as int] - 1) as u32),
            final(self).group_batches@.len() == old(self).group_batches@.len(),
            final(self).group_steps@.len() == old(self).group_steps@.len(),
            forall|g2: int| 0 <= g2 < old(self).group_batches@.len() && g2 != group as int ==> {
                &&& final(self).group_batches@[g2] == old(self).group_batches@[g2]
                &&& final(self).group_steps@[g2] == old(self).group_steps@[g2]
            },
            final(self).group_batches@[group as int]@
                == old(self).group_batches@[group as int]@.subrange(1, old(self).group_batches@[group as int]@.len() as int),
            final(self).group_steps@[group as int]@
                == old(self).group_steps@[group as int]@.subrange(1, old(self).group_steps@[group as int]@.len() as int),
            final(self).spec_req_map().dom() == old(self).spec_req_map().dom(),
            forall|id: RequestId| #[trigger] old(self).spec_req_map().dom().contains(id) ==>
                final(self).spec_req_map()[id]
                    == spec_finish_entry(id, old(self).spec_req_map()[id], group, old(self).group_batches@[group as int]@[0]@),
    {
        let ghost pre = *old(self);
        let g_idx = group as usize;
        let next_running = self.running[g_idx] - 1;
        self.running.set(g_idx, next_running);

        let mut g_q = vec_replace(&mut self.group_batches, g_idx, FifoQueue::new());
        let done_batch = match g_q.pop_front() {
            Some(b) => b,
            None => {
                proof {
                    assert(false);
                }
                Vec::new()
            },
        };
        let _ = vec_replace(&mut self.group_batches, g_idx, g_q);

        let mut g_s = vec_replace(&mut self.group_steps, g_idx, FifoQueue::new());
        let _ = g_s.pop_front();
        let _ = vec_replace(&mut self.group_steps, g_idx, g_s);

        let ghost mid = *self;
        let b_len = done_batch.len();
        let ghost mut done: Set<RequestId> = Set::empty();
        let mut k: usize = 0;
        while k < b_len
            invariant
                k <= b_len,
                b_len == done_batch@.len(),
                pre == *old(self),
                pre.inv(),
                (group as int) < pre.running@.len(),
                pre.running@[group as int] > 0,
                done_batch == pre.group_batches@[group as int]@[0],
                spec_members_distinct(done_batch@),
                self.requests.wf(),
                self.spec_req_map().dom() == pre.spec_req_map().dom(),
                self.budget == mid.budget,
                self.stall == mid.stall,
                self.running == mid.running,
                self.group_batches == mid.group_batches,
                self.group_steps == mid.group_steps,
                self.step == mid.step,
                self.refused == mid.refused,
                self.now == mid.now,
                self.outputs == mid.outputs,
                forall|x: RequestId| #[trigger] done.contains(x) <==>
                    exists|j: int| 0 <= j < k && done_batch@[j] == x,
                forall|id: RequestId| #[trigger] pre.spec_req_map().dom().contains(id) ==>
                    self.spec_req_map()[id] == if done.contains(id) {
                        spec_finish_entry(id, pre.spec_req_map()[id], group, done_batch@)
                    } else {
                        pre.spec_req_map()[id]
                    },
            decreases b_len - k,
        {
            let id = done_batch[k];
            proof {
                // Every member of a queued batch is active and appears once in `done_batch`.
                assert(pre.group_batches@[group as int]@[0]@[k as int] == id);
                assert(pre.spec_req_map().dom().contains(id));
                assert(!done.contains(id)) by {
                    if done.contains(id) {
                        let j = choose|j: int| 0 <= j < k && done_batch@[j] == id;
                        assert(done_batch@[j] == done_batch@[k as int]);
                    }
                };
            }
            let idx = match self.index_of(id) {
                Some(idx) => idx,
                None => {
                    proof {
                        assert(false);
                    }
                    0
                },
            };
            let r = *self.requests.val_at(idx);
            proof {
                assert(r == pre.spec_req_map()[id]);
                assert(spec_vec_contains(done_batch@, id));
                lemma_queue_count_pop(pre.group_batches@[group as int]@, id);
                assert(spec_queue_count(pre.group_batches@[group as int]@, id) >= 1);
                // C3 isolation: a request present in `group`'s queue is pinned to `group` with `in_flight >= 1`.
                assert(r.group == Some(group));
                assert(r.in_flight >= 1);
            }
            let updated = if r.in_flight <= 1 {
                Request { pending: r.pending, group: None, in_flight: 0, idle: r.idle }
            } else {
                Request { pending: r.pending, group: Some(group), in_flight: r.in_flight - 1, idle: r.idle }
            };
            self.set_record(idx, updated);
            proof {
                assert(self.spec_req_map().dom() =~= pre.spec_req_map().dom());
                let ghost next_done = done.insert(id);
                assert forall|x: RequestId| #[trigger] next_done.contains(x) <==>
                    exists|j: int| 0 <= j < k + 1 && done_batch@[j] == x
                by {
                    if x == id {
                        assert(done_batch@[k as int] == x);
                    } else if exists|j: int| 0 <= j < k + 1 && done_batch@[j] == x {
                        let j = choose|j: int| 0 <= j < k + 1 && done_batch@[j] == x;
                        assert(j != k as int);
                        assert(done.contains(x));
                    }
                };
                done = next_done;
            }
            k += 1;
        }

        proof {
            let old_q = pre.group_batches@[group as int]@;
            let new_q = self.group_batches@[group as int]@;
            assert(new_q =~= old_q.subrange(1, old_q.len() as int));
            assert(self.group_steps@[group as int]@
                =~= pre.group_steps@[group as int]@.subrange(1, pre.group_steps@[group as int]@.len() as int));
            assert forall|g2: int| 0 <= g2 < pre.group_batches@.len() && g2 != group as int implies {
                &&& self.group_batches@[g2] == pre.group_batches@[g2]
                &&& self.group_steps@[g2] == pre.group_steps@[g2]
            } by {};

            // Every request in the table now agrees with `spec_finish_entry`.
            assert forall|id: RequestId| #[trigger] pre.spec_req_map().dom().contains(id) implies
                self.spec_req_map()[id] == spec_finish_entry(id, pre.spec_req_map()[id], group, done_batch@)
            by {
                if spec_vec_contains(done_batch@, id) {
                    let j = choose|j: int| 0 <= j < done_batch@.len() && done_batch@[j] == id;
                    assert(done.contains(id));
                } else {
                    assert(!done.contains(id));
                }
            };

            // Every remaining queued batch has active, distinct members.
            assert forall|g: int, bi: int, wi: int|
                0 <= g < self.group_batches@.len()
                && 0 <= bi < self.group_batches@[g]@.len()
                && 0 <= wi < self.group_batches@[g]@[bi]@.len()
                implies self.spec_req_map().dom().contains(#[trigger] self.group_batches@[g]@[bi]@[wi])
            by {
                if g == group as int {
                    assert(self.group_batches@[g]@[bi] == pre.group_batches@[g]@[bi + 1]);
                    assert(pre.spec_req_map().dom().contains(pre.group_batches@[g]@[bi + 1]@[wi]));
                } else {
                    assert(pre.spec_req_map().dom().contains(pre.group_batches@[g]@[bi]@[wi]));
                }
            };
            assert forall|g: int, bi: int|
                0 <= g < self.group_batches@.len() && 0 <= bi < self.group_batches@[g]@.len()
                implies spec_members_distinct(#[trigger] self.group_batches@[g]@[bi]@)
            by {
                if g == group as int {
                    assert(self.group_batches@[g]@[bi] == pre.group_batches@[g]@[bi + 1]);
                }
            };

            // Every request's steps in flight still match its count of queued batches.
            assert forall|id: RequestId| #[trigger] self.spec_req_map().dom().contains(id) implies {
                let r = self.spec_req_map()[id];
                &&& r.in_flight <= self.budget.call_window
                &&& match r.group {
                    Some(g) => {
                        &&& (g as int) < self.running@.len()
                        &&& r.in_flight >= 1
                        &&& r.in_flight <= self.running@[g as int]
                        &&& r.in_flight as nat == spec_queue_count(self.group_batches@[g as int]@, id)
                        &&& forall|g2: int| 0 <= g2 < self.running@.len() && g2 != g as int ==>
                            spec_queue_count(self.group_batches@[g2]@, id) == 0
                    }
                    None => {
                        &&& r.in_flight == 0
                        &&& forall|g2: int| 0 <= g2 < self.running@.len() ==>
                            spec_queue_count(self.group_batches@[g2]@, id) == 0
                    }
                }
            } by {
                lemma_finish_entry_inv(
                    id,
                    pre.spec_req_map()[id],
                    pre.running@,
                    self.running@,
                    pre.group_batches@,
                    self.group_batches@,
                    group,
                    self.budget.call_window,
                );
            };

            // The group's steps still ascend and lie below the next question.
            assert forall|g: int, idx: int| 0 <= g < self.group_steps@.len() && 0 <= idx < self.group_steps@[g]@.len()
                implies #[trigger] self.group_steps@[g]@[idx] < self.step
            by {
                if g == group as int {
                    assert(self.group_steps@[g]@[idx] == pre.group_steps@[g]@[idx + 1]);
                }
            };
            assert forall|g: int, a: int, b: int|
                0 <= g < self.group_steps@.len() && 0 <= a < b < self.group_steps@[g]@.len() implies
                    self.group_steps@[g]@[a] < self.group_steps@[g]@[b]
            by {
                if g == group as int {
                    assert(self.group_steps@[g]@[a] == pre.group_steps@[g]@[a + 1]);
                    assert(self.group_steps@[g]@[b] == pre.group_steps@[g]@[b + 1]);
                }
            };
        }
    }
}

/// A request's record once the oldest batch of `group`, naming `done_batch`, ended.
pub(super) open spec fn spec_finish_entry(id: RequestId, r: Request, group: GroupId, done_batch: Seq<RequestId>) -> Request {
    if r.group == Some(group) && spec_vec_contains(done_batch, id) {
        if r.in_flight <= 1 {
            Request { pending: r.pending, group: None, in_flight: 0, idle: r.idle }
        } else {
            Request { pending: r.pending, group: Some(group), in_flight: (r.in_flight - 1) as u32, idle: r.idle }
        }
    } else {
        r
    }
}

/// Whether a batch's work names request `id`.
pub open spec fn spec_work_mentions(work: Seq<Work>, id: RequestId) -> bool {
    exists|wi: int| 0 <= wi < work.len() && work[wi].request == id
}

/// A request's entry once a batch naming it launches on `group`: the launch consumes the
/// positions the model stated, and the request gains a step in flight pinned to the group.
pub(super) open spec fn spec_launched_entry(r: Request, group: GroupId) -> Request {
    Request { pending: 0, group: Some(group), in_flight: (r.in_flight + 1) as u32, idle: r.idle }
}

/// A batch's queue entry names exactly the requests its work names.
pub(super) proof fn lemma_work_ids_contains(work: Seq<Work>, id: RequestId)
    ensures
        spec_vec_contains(spec_work_ids(work), id) <==> spec_work_mentions(work, id),
{
    let ids = spec_work_ids(work);
    if spec_vec_contains(ids, id) {
        let k = choose|k: int| 0 <= k < ids.len() && ids[k] == id;
        assert(work[k].request == id);
    }
    if spec_work_mentions(work, id) {
        let wi = choose|wi: int| 0 <= wi < work.len() && work[wi].request == id;
        assert(ids[wi] == id);
    }
}

/// A queue that gained one batch names a request once more exactly when that batch names it.
pub(super) proof fn lemma_queue_count_push(pre: Seq<Vec<RequestId>>, post: Seq<Vec<RequestId>>, id: RequestId)
    requires
        post.len() == pre.len() + 1,
        post.drop_last() == pre,
    ensures
        spec_queue_count(post, id)
            == spec_queue_count(pre, id) + if spec_vec_contains(post.last()@, id) { 1nat } else { 0nat },
{
    assert(post.len() > 0);
}

/// A batch launched on `group` under `step` keeps the scheduler's invariant: the group gains one
/// batch below its depth and the step joins its queue above every step there and below the next
/// question's; every request the batch names gains one step in flight on the group, whose queue
/// names it once more, and every other request keeps its entry and its counts.
pub(super) proof fn lemma_launch_batch_inv(pre: Scheduler, post: Scheduler, step: u64, group: GroupId, work: Seq<Work>)
    requires
        pre.inv(),
        step < pre.step,
        work.len() > 0,
        (group as int) < pre.running@.len(),
        pre.running@[group as int] < pre.budget.queue_depth,
        forall|k: int| 0 <= k < pre.group_steps@[group as int]@.len() ==>
            #[trigger] pre.group_steps@[group as int]@[k] < step,
        forall|wi: int| 0 <= wi < work.len() ==> {
            let id = (#[trigger] work[wi]).request;
            &&& pre.spec_req_map().dom().contains(id)
            &&& pre.spec_req_map()[id].in_flight < pre.budget.call_window
            &&& match pre.spec_req_map()[id].group {
                None => true,
                Some(rg) => rg == group,
            }
        },
        forall|wi: int, wj: int|
            0 <= wi < work.len() && 0 <= wj < work.len() && wi != wj ==>
                work[wi].request != work[wj].request,
        post.outputs.wf(),
        post.requests.wf(),
        post.budget == pre.budget,
        post.step == pre.step,
        post.running@ == pre.running@.update(group as int, (pre.running@[group as int] + 1) as u32),
        post.group_batches@.len() == pre.group_batches@.len(),
        post.group_steps@.len() == pre.group_steps@.len(),
        post.group_batches@[group as int].wf(),
        post.group_steps@[group as int].wf(),
        forall|g: int| 0 <= g < pre.group_batches@.len() && g != group as int ==> {
            &&& post.group_batches@[g] == pre.group_batches@[g]
            &&& post.group_steps@[g] == pre.group_steps@[g]
        },
        post.group_batches@[group as int]@.len() == pre.group_batches@[group as int]@.len() + 1,
        post.group_batches@[group as int]@.drop_last() == pre.group_batches@[group as int]@,
        post.group_batches@[group as int]@.last()@ == spec_work_ids(work),
        post.group_steps@[group as int]@ == pre.group_steps@[group as int]@.push(step),
        post.spec_req_map().dom() == pre.spec_req_map().dom(),
        forall|id: RequestId| #[trigger] pre.spec_req_map().dom().contains(id) ==>
            post.spec_req_map()[id] == if spec_work_mentions(work, id) {
                spec_launched_entry(pre.spec_req_map()[id], group)
            } else {
                pre.spec_req_map()[id]
            },
    ensures
        post.inv(),
{
    let gi = group as int;
    let pq = pre.group_batches@[gi]@;
    let nq = post.group_batches@[gi]@;

    // Each group's depth, queue and steps.
    assert forall|g: int| 0 <= g < post.running@.len() implies {
        &&& post.running@[g] <= post.budget.queue_depth
        &&& post.group_batches@[g].wf()
        &&& post.group_steps@[g].wf()
        &&& post.group_batches@[g]@.len() == post.running@[g] as nat
        &&& post.group_steps@[g]@.len() == post.running@[g] as nat
    } by {
        if g != gi {
            assert(post.group_batches@[g] == pre.group_batches@[g]);
            assert(post.group_steps@[g] == pre.group_steps@[g]);
        }
    };
    assert forall|g: int, a: int, b: int|
        0 <= g < post.group_steps@.len() && 0 <= a < b < post.group_steps@[g]@.len() implies
            post.group_steps@[g]@[a] < post.group_steps@[g]@[b]
    by {
        if g == gi {
            assert(post.group_steps@[g]@[a] == pre.group_steps@[g]@[a]);
            if b < pre.group_steps@[g]@.len() {
                assert(post.group_steps@[g]@[b] == pre.group_steps@[g]@[b]);
            } else {
                assert(post.group_steps@[g]@[b] == step);
            }
        } else {
            assert(post.group_steps@[g] == pre.group_steps@[g]);
        }
    };
    assert forall|g: int, k: int| 0 <= g < post.group_steps@.len() && 0 <= k < post.group_steps@[g]@.len()
        implies #[trigger] post.group_steps@[g]@[k] < post.step
    by {
        if g == gi {
            if k < pre.group_steps@[g]@.len() {
                assert(post.group_steps@[g]@[k] == pre.group_steps@[g]@[k]);
            }
        } else {
            assert(post.group_steps@[g] == pre.group_steps@[g]);
        }
    };
    assert(post.steps_below(post.step));

    // Every queued request is active, and every queued batch has distinct members.
    assert forall|g: int, qbi: int, qwi: int|
        0 <= g < post.group_batches@.len()
        && 0 <= qbi < post.group_batches@[g]@.len()
        && 0 <= qwi < post.group_batches@[g]@[qbi]@.len()
        implies post.spec_req_map().dom().contains(#[trigger] post.group_batches@[g]@[qbi]@[qwi])
    by {
        if g == gi {
            if qbi == pq.len() {
                assert(nq[qbi] == nq.last());
                assert(nq[qbi]@[qwi] == work[qwi].request);
            } else {
                assert(nq[qbi] == nq.drop_last()[qbi]);
                assert(pre.group_batches@[g]@[qbi]@[qwi] == post.group_batches@[g]@[qbi]@[qwi]);
            }
        } else {
            assert(post.group_batches@[g] == pre.group_batches@[g]);
            assert(pre.group_batches@[g]@[qbi]@[qwi] == post.group_batches@[g]@[qbi]@[qwi]);
        }
    };
    assert forall|g: int, qbi: int|
        0 <= g < post.group_batches@.len() && 0 <= qbi < post.group_batches@[g]@.len()
        implies spec_members_distinct(#[trigger] post.group_batches@[g]@[qbi]@)
    by {
        if g == gi {
            if qbi == pq.len() {
                assert(nq[qbi] == nq.last());
                assert forall|a: int, b: int|
                    0 <= a < nq[qbi]@.len() && 0 <= b < nq[qbi]@.len() && a != b implies
                        nq[qbi]@[a] != nq[qbi]@[b]
                by {
                    assert(nq[qbi]@[a] == work[a].request);
                    assert(nq[qbi]@[b] == work[b].request);
                };
            } else {
                assert(nq[qbi] == nq.drop_last()[qbi]);
            }
        } else {
            assert(post.group_batches@[g] == pre.group_batches@[g]);
        }
    };

    // Every request's steps in flight are its count of queued batches on its one group.
    assert forall|id: RequestId| #[trigger] post.spec_req_map().dom().contains(id) implies {
        let r = post.spec_req_map()[id];
        &&& r.in_flight <= post.budget.call_window
        &&& match r.group {
            Some(g) => {
                &&& (g as int) < post.running@.len()
                &&& r.in_flight >= 1
                &&& r.in_flight <= post.running@[g as int]
                &&& r.in_flight as nat == spec_queue_count(post.group_batches@[g as int]@, id)
                &&& forall|g2: int| 0 <= g2 < post.running@.len() && g2 != g as int ==>
                    spec_queue_count(post.group_batches@[g2]@, id) == 0
            }
            None => {
                &&& r.in_flight == 0
                &&& forall|g2: int| 0 <= g2 < post.running@.len() ==>
                    spec_queue_count(post.group_batches@[g2]@, id) == 0
            }
        }
    } by {
        let pr = pre.spec_req_map()[id];
        lemma_work_ids_contains(work, id);
        lemma_queue_count_push(pq, nq, id);
        assert forall|g2: int| 0 <= g2 < post.running@.len() && g2 != gi implies
            spec_queue_count(post.group_batches@[g2]@, id) == spec_queue_count(pre.group_batches@[g2]@, id)
        by {
            assert(post.group_batches@[g2] == pre.group_batches@[g2]);
        };
        if spec_work_mentions(work, id) {
            let wi = choose|wi: int| 0 <= wi < work.len() && work[wi].request == id;
            assert(work[wi].request == id);
            assert(post.spec_req_map()[id] == spec_launched_entry(pr, group));
            lemma_queue_count_le_len(nq, id);
        } else {
            assert(post.spec_req_map()[id] == pr);
        }
    };
    assert(post.spec_inv());
}

/// What launching one batch did: `post` is `pre` with `batch` launched under `step` on its group.
/// Opaque, so that a caller carries it whole; `lemma_answer_batch_launched` opens it.
#[verifier::opaque]
pub(super) open spec fn spec_batch_launched(pre: Scheduler, post: Scheduler, step: u64, batch: Batch) -> bool {
    let g = batch.group as int;
    &&& post.running@ == pre.running@.update(g, (pre.running@[g] + 1) as u32)
    &&& post.group_batches@.len() == pre.group_batches@.len()
    &&& post.group_steps@.len() == pre.group_steps@.len()
    &&& forall|g2: int| 0 <= g2 < pre.group_batches@.len() && g2 != g ==> {
        &&& post.group_batches@[g2] == pre.group_batches@[g2]
        &&& post.group_steps@[g2] == pre.group_steps@[g2]
    }
    &&& post.group_batches@[g]@.len() == pre.group_batches@[g]@.len() + 1
    &&& post.group_batches@[g]@.drop_last() == pre.group_batches@[g]@
    &&& post.group_batches@[g]@.last()@ == spec_work_ids(batch.work@)
    &&& post.group_steps@[g]@ == pre.group_steps@[g]@.push(step)
    &&& post.spec_req_map().dom() == pre.spec_req_map().dom()
    &&& forall|id: RequestId| #[trigger] pre.spec_req_map().dom().contains(id) ==>
        post.spec_req_map()[id] == if spec_work_mentions(batch.work@, id) {
            spec_launched_entry(pre.spec_req_map()[id], batch.group)
        } else {
            pre.spec_req_map()[id]
        }
    &&& post.outputs.view() =~= pre.outputs.view().push(Output::Launch(Launch { step, batch }))
}

/// The state `cur` that the accepted answer `batches` to the question of `step` leaves once its
/// first `n` batches launched from `orig`: every group those batches name gained its batch under
/// `step` and every other group is as it was; every request they name consumed its statement and
/// runs one more step, on its batch's group; their `Launch`es are queued in order. Opaque, so
/// that the answer loop carries it whole; the `lemma_answer_*` lemmas open it.
#[verifier::opaque]
pub(super) open spec fn spec_answer_prefix(orig: Scheduler, cur: Scheduler, batches: Seq<Batch>, n: int, step: u64) -> bool {
    let prefix = batches.subrange(0, n);
    &&& 0 <= n <= batches.len()
    &&& orig.inv()
    &&& orig.spec_batches_valid(batches)
    &&& orig.steps_below(step)
    &&& step < orig.step
    &&& cur.running@.len() == orig.running@.len()
    &&& cur.group_batches@.len() == orig.running@.len()
    &&& cur.group_steps@.len() == orig.running@.len()
    &&& cur.spec_req_map().dom() == orig.spec_req_map().dom()
    &&& forall|g: int| 0 <= g < orig.running@.len() ==>
        cur.running@[g] == (
            if spec_batches_launch_group(prefix, g as GroupId) {
                (orig.running@[g] + 1) as u32
            } else {
                orig.running@[g]
            }
        )
    &&& forall|id: RequestId| #[trigger] orig.spec_req_map().dom().contains(id) ==> {
        let old_r = orig.spec_req_map()[id];
        let cur_r = cur.spec_req_map()[id];
        &&& cur_r.idle == old_r.idle
        &&& if spec_batches_mention(prefix, id) {
            exists|pb: int, pw: int|
                0 <= pb < n
                && 0 <= pw < batches[pb].work@.len()
                && batches[pb].work@[pw].request == id
                && cur_r.pending == 0
                && cur_r.group == Some(batches[pb].group)
                && cur_r.in_flight == old_r.in_flight + 1
        } else {
            cur_r.pending == old_r.pending
                && cur_r.group == old_r.group
                && cur_r.in_flight == old_r.in_flight
        }
    }
    &&& cur.outputs.view() =~= orig.outputs.view() + spec_launch_outputs(step, prefix)
    &&& forall|g: int| 0 <= g < orig.running@.len() && !spec_batches_launch_group(prefix, g as GroupId) ==> {
        &&& cur.group_batches@[g] == orig.group_batches@[g]
        &&& cur.group_steps@[g] == orig.group_steps@[g]
    }
    &&& forall|pb: int| 0 <= pb < n && batches[pb].work@.len() > 0 ==> {
        let g = batches[pb].group as int;
        &&& cur.group_batches@[g]@.len() == orig.group_batches@[g]@.len() + 1
        &&& cur.group_batches@[g]@.drop_last() == orig.group_batches@[g]@
        &&& cur.group_batches@[g]@.last()@ == spec_work_ids(batches[pb].work@)
        &&& cur.group_steps@[g]@ == orig.group_steps@[g]@.push(step)
    }
}

/// No batch of an accepted answer has launched yet.
pub(super) proof fn lemma_answer_prefix_start(orig: Scheduler, batches: Seq<Batch>, step: u64)
    requires
        orig.inv(),
        orig.spec_batches_valid(batches),
        orig.steps_below(step),
        step < orig.step,
    ensures
        spec_answer_prefix(orig, orig, batches, 0, step),
{
    reveal(spec_answer_prefix);
    let prefix = batches.subrange(0, 0);
    assert(prefix =~= Seq::<Batch>::empty());
    assert(spec_launch_outputs(step, prefix) =~= Seq::<Output>::empty());
    assert(orig.outputs.view() + spec_launch_outputs(step, prefix) =~= orig.outputs.view());
    assert forall|g: int| 0 <= g < orig.running@.len() implies
        !#[trigger] spec_batches_launch_group(prefix, g as GroupId)
    by {};
    assert forall|id: RequestId| #[trigger] orig.spec_req_map().dom().contains(id) implies
        !spec_batches_mention(prefix, id)
    by {};
}

/// An empty batch of an accepted answer launches nothing.
pub(super) proof fn lemma_answer_prefix_skip(orig: Scheduler, cur: Scheduler, batches: Seq<Batch>, n: int, step: u64)
    requires
        spec_answer_prefix(orig, cur, batches, n, step),
        0 <= n < batches.len(),
        batches[n].work@.len() == 0,
    ensures
        spec_answer_prefix(orig, cur, batches, n + 1, step),
{
    reveal(spec_answer_prefix);
    let prev = batches.subrange(0, n);
    let next = batches.subrange(0, n + 1);
    assert(next.drop_last() =~= prev);
    assert(next.last() == batches[n]);
    assert(spec_launch_outputs(step, next) =~= spec_launch_outputs(step, prev));
    assert forall|g: int| 0 <= g < orig.running@.len() implies
        #[trigger] spec_batches_launch_group(next, g as GroupId)
            == spec_batches_launch_group(prev, g as GroupId)
    by {
        if spec_batches_launch_group(next, g as GroupId) {
            let pb = choose|pb: int|
                0 <= pb < next.len() && next[pb].group == g as GroupId && next[pb].work@.len() > 0;
            assert(pb != n);
            assert(prev[pb] == next[pb]);
        }
        if spec_batches_launch_group(prev, g as GroupId) {
            let pb = choose|pb: int|
                0 <= pb < prev.len() && prev[pb].group == g as GroupId && prev[pb].work@.len() > 0;
            assert(next[pb] == prev[pb]);
        }
    };
    assert forall|id: RequestId| #[trigger] orig.spec_req_map().dom().contains(id) implies
        spec_batches_mention(next, id) == spec_batches_mention(prev, id)
    by {
        if spec_batches_mention(next, id) {
            let (pb, pw) = choose|pb: int, pw: int|
                0 <= pb < next.len() && 0 <= pw < next[pb].work@.len() && next[pb].work@[pw].request == id;
            assert(pb != n);
            assert(prev[pb] == next[pb]);
        }
        if spec_batches_mention(prev, id) {
            let (pb, pw) = choose|pb: int, pw: int|
                0 <= pb < prev.len() && 0 <= pw < prev[pb].work@.len() && prev[pb].work@[pw].request == id;
            assert(next[pb] == prev[pb]);
        }
    };
}

/// Before the `n`-th batch of an accepted answer launches, the state its earlier batches left
/// still admits it: its group launched none of them and has room, the group's steps lie below
/// `step`, and every request it names is as the answer found it (an answer names each group and
/// each request once).
pub(super) proof fn lemma_answer_batch_fits(orig: Scheduler, cur: Scheduler, batches: Seq<Batch>, n: int, step: u64)
    requires
        spec_answer_prefix(orig, cur, batches, n, step),
        cur.inv(),
        0 <= n < batches.len(),
        batches[n].work@.len() > 0,
        cur.budget == orig.budget,
        cur.step == orig.step,
    ensures
        step < cur.step,
        (batches[n].group as int) < cur.running@.len(),
        cur.running@[batches[n].group as int] < cur.budget.queue_depth,
        forall|k: int| 0 <= k < cur.group_steps@[batches[n].group as int]@.len() ==>
            #[trigger] cur.group_steps@[batches[n].group as int]@[k] < step,
        forall|wi: int| 0 <= wi < batches[n].work@.len() ==> {
            let id = (#[trigger] batches[n].work@[wi]).request;
            &&& cur.spec_req_map().dom().contains(id)
            &&& cur.spec_req_map()[id].in_flight < cur.budget.call_window
            &&& match cur.spec_req_map()[id].group {
                None => true,
                Some(rg) => rg == batches[n].group,
            }
        },
        forall|wi: int, wj: int|
            0 <= wi < batches[n].work@.len() && 0 <= wj < batches[n].work@.len() && wi != wj ==>
                batches[n].work@[wi].request != batches[n].work@[wj].request,
{
    reveal(spec_answer_prefix);
    let prefix = batches.subrange(0, n);
    let b = batches[n];
    let gi = b.group as int;
    assert(!spec_batches_launch_group(prefix, b.group)) by {
        if spec_batches_launch_group(prefix, b.group) {
            let pb = choose|pb: int|
                0 <= pb < prefix.len() && prefix[pb].group == b.group && prefix[pb].work@.len() > 0;
            assert(batches[pb].group == batches[n].group);
            assert(pb != n);
        }
    };
    assert(orig.spec_group_free(batches[n].group));
    assert(cur.running@[gi] == orig.running@[gi]);
    assert(cur.group_steps@[gi] == orig.group_steps@[gi]);
    assert forall|k: int| 0 <= k < cur.group_steps@[gi]@.len() implies
        #[trigger] cur.group_steps@[gi]@[k] < step
    by {
        assert(cur.group_steps@[gi]@[k] == orig.group_steps@[gi]@[k]);
    };
    assert forall|wi: int| 0 <= wi < b.work@.len() implies {
        let id = (#[trigger] b.work@[wi]).request;
        &&& cur.spec_req_map().dom().contains(id)
        &&& cur.spec_req_map()[id].in_flight < cur.budget.call_window
        &&& match cur.spec_req_map()[id].group {
            None => true,
            Some(rg) => rg == b.group,
        }
    } by {
        let id = b.work@[wi].request;
        assert(batches[n].work@[wi].request == id);
        assert(!spec_batches_mention(prefix, id)) by {
            if spec_batches_mention(prefix, id) {
                let (pb, pw) = choose|pb: int, pw: int|
                    0 <= pb < prefix.len() && 0 <= pw < prefix[pb].work@.len() && prefix[pb].work@[pw].request == id;
                assert(batches[pb].work@[pw].request == batches[n].work@[wi].request);
                assert(pb != n);
            }
        };
        assert(orig.spec_req_map().dom().contains(id));
        assert(cur.spec_req_map()[id].in_flight == orig.spec_req_map()[id].in_flight);
        assert(cur.spec_req_map()[id].group == orig.spec_req_map()[id].group);
    };
    assert forall|wi: int, wj: int|
        0 <= wi < b.work@.len() && 0 <= wj < b.work@.len() && wi != wj implies
            b.work@[wi].request != b.work@[wj].request
    by {
        assert(batches[n].work@[wi] == b.work@[wi]);
        assert(batches[n].work@[wj] == b.work@[wj]);
    };
}

/// Launching the `n`-th batch of an accepted answer extends what its earlier batches did by the
/// batch: its group, its requests and its `Launch`.
pub(super) proof fn lemma_answer_batch_launched(
    orig: Scheduler,
    before: Scheduler,
    after: Scheduler,
    batches: Seq<Batch>,
    n: int,
    step: u64,
)
    requires
        spec_answer_prefix(orig, before, batches, n, step),
        0 <= n < batches.len(),
        batches[n].work@.len() > 0,
        spec_batch_launched(before, after, step, batches[n]),
    ensures
        spec_answer_prefix(orig, after, batches, n + 1, step),
{
    reveal(spec_answer_prefix);
    reveal(spec_batch_launched);
    let prev = batches.subrange(0, n);
    let next = batches.subrange(0, n + 1);
    let b = batches[n];
    let gi = b.group as int;
    assert(next.drop_last() =~= prev);
    assert(next.last() == b);
    assert(next[n] == b);

    // The batch's group launched no earlier batch: an answer names each group once.
    assert(!spec_batches_launch_group(prev, b.group)) by {
        if spec_batches_launch_group(prev, b.group) {
            let pb = choose|pb: int|
                0 <= pb < prev.len() && prev[pb].group == b.group && prev[pb].work@.len() > 0;
            assert(batches[pb].group == batches[n].group);
            assert(pb != n);
        }
    };

    assert(spec_launch_outputs(step, next)
        =~= spec_launch_outputs(step, prev).push(Output::Launch(Launch { step, batch: b })));
    assert(after.outputs.view() =~= orig.outputs.view() + spec_launch_outputs(step, next));

    // The requests the batch names are the ones it adds to the answer's mentions.
    assert forall|id: RequestId| #[trigger] orig.spec_req_map().dom().contains(id) implies {
        let old_r = orig.spec_req_map()[id];
        let cur_r = after.spec_req_map()[id];
        &&& cur_r.idle == old_r.idle
        &&& if spec_batches_mention(next, id) {
            exists|pb: int, pw: int|
                0 <= pb < n + 1
                && 0 <= pw < batches[pb].work@.len()
                && batches[pb].work@[pw].request == id
                && cur_r.pending == 0
                && cur_r.group == Some(batches[pb].group)
                && cur_r.in_flight == old_r.in_flight + 1
        } else {
            cur_r.pending == old_r.pending
                && cur_r.group == old_r.group
                && cur_r.in_flight == old_r.in_flight
        }
    } by {
        assert(before.spec_req_map().dom().contains(id));
        if spec_batches_mention(prev, id) {
            let (pb, pw) = choose|pb: int, pw: int|
                0 <= pb < n
                && 0 <= pw < batches[pb].work@.len()
                && batches[pb].work@[pw].request == id
                && before.spec_req_map()[id].pending == 0
                && before.spec_req_map()[id].group == Some(batches[pb].group)
                && before.spec_req_map()[id].in_flight == orig.spec_req_map()[id].in_flight + 1;
            assert(!spec_work_mentions(b.work@, id)) by {
                if spec_work_mentions(b.work@, id) {
                    let wi = choose|wi: int| 0 <= wi < b.work@.len() && b.work@[wi].request == id;
                    assert(batches[pb].work@[pw].request == batches[n].work@[wi].request);
                    assert(pb != n);
                }
            };
            assert(after.spec_req_map()[id] == before.spec_req_map()[id]);
            assert(next[pb].work@[pw].request == id);
        } else if spec_work_mentions(b.work@, id) {
            let wi = choose|wi: int| 0 <= wi < b.work@.len() && b.work@[wi].request == id;
            assert(next[n].work@[wi].request == id);
            assert(batches[n].work@[wi].request == id);
            assert(after.spec_req_map()[id] == spec_launched_entry(before.spec_req_map()[id], b.group));
        } else {
            assert(!spec_batches_mention(next, id)) by {
                if spec_batches_mention(next, id) {
                    let (pb, pw) = choose|pb: int, pw: int|
                        0 <= pb < next.len() && 0 <= pw < next[pb].work@.len() && next[pb].work@[pw].request == id;
                    if pb < n {
                        assert(prev[pb] == next[pb]);
                    } else {
                        assert(b.work@[pw].request == id);
                    }
                }
            };
            assert(after.spec_req_map()[id] == before.spec_req_map()[id]);
        }
    };

    // The batch's group is the one it adds to the answer's launched groups.
    assert forall|g: int| 0 <= g < orig.running@.len() implies
        #[trigger] spec_batches_launch_group(next, g as GroupId)
            == (g == gi || spec_batches_launch_group(prev, g as GroupId))
    by {
        if spec_batches_launch_group(next, g as GroupId) && g != gi {
            let pb = choose|pb: int|
                0 <= pb < next.len() && next[pb].group == g as GroupId && next[pb].work@.len() > 0;
            assert(pb != n);
            assert(prev[pb] == next[pb]);
        }
        if spec_batches_launch_group(prev, g as GroupId) {
            let pb = choose|pb: int|
                0 <= pb < prev.len() && prev[pb].group == g as GroupId && prev[pb].work@.len() > 0;
            assert(next[pb] == prev[pb]);
        }
    };
    assert forall|g: int| 0 <= g < orig.running@.len() implies
        after.running@[g] == (
            if spec_batches_launch_group(next, g as GroupId) {
                (orig.running@[g] + 1) as u32
            } else {
                orig.running@[g]
            }
        )
    by {
        assert(spec_batches_launch_group(next, g as GroupId)
            == (g == gi || spec_batches_launch_group(prev, g as GroupId)));
    };
    assert forall|g: int| 0 <= g < orig.running@.len() && !spec_batches_launch_group(next, g as GroupId) implies {
        &&& after.group_batches@[g] == orig.group_batches@[g]
        &&& after.group_steps@[g] == orig.group_steps@[g]
    } by {
        assert(spec_batches_launch_group(next, g as GroupId)
            == (g == gi || spec_batches_launch_group(prev, g as GroupId)));
    };
    assert forall|pb: int| 0 <= pb < n + 1 && batches[pb].work@.len() > 0 implies {
        let g = batches[pb].group as int;
        &&& after.group_batches@[g]@.len() == orig.group_batches@[g]@.len() + 1
        &&& after.group_batches@[g]@.drop_last() == orig.group_batches@[g]@
        &&& after.group_batches@[g]@.last()@ == spec_work_ids(batches[pb].work@)
        &&& after.group_steps@[g]@ == orig.group_steps@[g]@.push(step)
    } by {
        if pb < n {
            assert(batches[pb].group != batches[n].group);
        }
    };
}

/// Once every batch of an accepted answer launched, the scheduler is the answer's launch.
pub(super) proof fn lemma_answer_prefix_done(orig: Scheduler, cur: Scheduler, batches: Seq<Batch>, step: u64)
    requires
        spec_answer_prefix(orig, cur, batches, batches.len() as int, step),
    ensures
        cur.group_batches@.len() == orig.group_batches@.len(),
        cur.group_steps@.len() == orig.group_steps@.len(),
        forall|g: int| 0 <= g < orig.running@.len() && !spec_batches_launch_group(batches, g as GroupId) ==> {
            &&& cur.group_batches@[g] == orig.group_batches@[g]
            &&& cur.group_steps@[g] == orig.group_steps@[g]
        },
        forall|bi: int| 0 <= bi < batches.len() && batches[bi].work@.len() > 0 ==> {
            let g = batches[bi].group as int;
            &&& cur.group_batches@[g]@.len() == orig.group_batches@[g]@.len() + 1
            &&& cur.group_batches@[g]@.drop_last() == orig.group_batches@[g]@
            &&& cur.group_batches@[g]@.last()@ == spec_work_ids(batches[bi].work@)
            &&& cur.group_steps@[g]@ == orig.group_steps@[g]@.push(step)
        },
        cur.running@.len() == orig.running@.len(),
        forall|g: int| 0 <= g < orig.running@.len() ==>
            cur.running@[g] == (
                if spec_batches_launch_group(batches, g as GroupId) {
                    (orig.running@[g] + 1) as u32
                } else {
                    orig.running@[g]
                }
            ),
        cur.spec_req_map().dom() == orig.spec_req_map().dom(),
        forall|id: RequestId| #[trigger] orig.spec_req_map().dom().contains(id) ==> {
            let old_r = orig.spec_req_map()[id];
            let new_r = cur.spec_req_map()[id];
            &&& new_r.idle == old_r.idle
            &&& if spec_batches_mention(batches, id) {
                exists|bi: int, wi: int|
                    0 <= bi < batches.len()
                    && 0 <= wi < batches[bi].work@.len()
                    && batches[bi].work@[wi].request == id
                    && new_r.pending == 0
                    && new_r.group == Some(batches[bi].group)
                    && new_r.in_flight == old_r.in_flight + 1
            } else {
                new_r.pending == old_r.pending
                    && new_r.group == old_r.group
                    && new_r.in_flight == old_r.in_flight
            }
        },
        cur.outputs.view() =~= orig.outputs.view() + spec_launch_outputs(step, batches),
{
    reveal(spec_answer_prefix);
    assert(batches.subrange(0, batches.len() as int) =~= batches);
}

/// After the oldest batch of `group` ends, a request's steps in flight match its count of
/// queued batches again.
pub(super) proof fn lemma_finish_entry_inv(
    id: RequestId,
    old_r: Request,
    old_running: Seq<u32>,
    new_running: Seq<u32>,
    old_queues: Seq<FifoQueue<Vec<RequestId>>>,
    new_queues: Seq<FifoQueue<Vec<RequestId>>>,
    group: GroupId,
    call_window: u32,
)
    requires
        (group as int) < old_running.len(),
        old_running[group as int] >= 1,
        new_running =~= old_running.update(group as int, (old_running[group as int] - 1) as u32),
        old_queues.len() == old_running.len(),
        new_queues.len() == old_running.len(),
        forall|g: int| 0 <= g < old_running.len() ==> old_queues[g]@.len() == old_running[g] as nat,
        forall|g: int| 0 <= g < old_running.len() && g != group as int ==> new_queues[g] == old_queues[g],
        new_queues[group as int]@ =~= old_queues[group as int]@.subrange(1, old_queues[group as int]@.len() as int),
        old_r.in_flight <= call_window,
        match old_r.group {
            Some(g) => {
                &&& (g as int) < old_running.len()
                &&& old_r.in_flight >= 1
                &&& old_r.in_flight <= old_running[g as int]
                &&& old_r.in_flight as nat == spec_queue_count(old_queues[g as int]@, id)
                &&& forall|g2: int| 0 <= g2 < old_running.len() && g2 != g as int ==>
                    spec_queue_count(old_queues[g2]@, id) == 0
            }
            None => {
                &&& old_r.in_flight == 0
                &&& forall|g2: int| 0 <= g2 < old_running.len() ==>
                    spec_queue_count(old_queues[g2]@, id) == 0
            }
        },
    ensures
        ({
            let r = spec_finish_entry(id, old_r, group, old_queues[group as int]@[0]@);
            &&& r.in_flight <= call_window
            &&& match r.group {
                Some(g) => {
                    &&& (g as int) < new_running.len()
                    &&& r.in_flight >= 1
                    &&& r.in_flight <= new_running[g as int]
                    &&& r.in_flight as nat == spec_queue_count(new_queues[g as int]@, id)
                    &&& forall|g2: int| 0 <= g2 < new_running.len() && g2 != g as int ==>
                        spec_queue_count(new_queues[g2]@, id) == 0
                }
                None => {
                    &&& r.in_flight == 0
                    &&& forall|g2: int| 0 <= g2 < new_running.len() ==>
                        spec_queue_count(new_queues[g2]@, id) == 0
                }
            }
        }),
{
    let done_batch = old_queues[group as int]@[0]@;
    let r = spec_finish_entry(id, old_r, group, done_batch);
    lemma_queue_count_pop(old_queues[group as int]@, id);
    assert(new_queues[group as int]@ =~= old_queues[group as int]@.subrange(1, old_queues[group as int]@.len() as int));
    if old_r.group == Some(group) && spec_vec_contains(done_batch, id) {
        assert(old_r.in_flight as nat == 1 + spec_queue_count(new_queues[group as int]@, id));
        if old_r.in_flight <= 1 {
            assert(spec_queue_count(new_queues[group as int]@, id) == 0);
            assert forall|g2: int| 0 <= g2 < new_running.len() implies
                spec_queue_count(new_queues[g2]@, id) == 0
            by {
                if g2 != group as int {
                    assert(new_queues[g2] == old_queues[g2]);
                }
            };
        } else {
            lemma_queue_count_le_len(new_queues[group as int]@, id);
            assert(r.in_flight as nat == spec_queue_count(new_queues[group as int]@, id));
            assert(r.in_flight <= new_running[group as int]);
            assert forall|g2: int| 0 <= g2 < new_running.len() && g2 != group as int implies
                spec_queue_count(new_queues[g2]@, id) == 0
            by {
                assert(new_queues[g2] == old_queues[g2]);
            };
        }
    } else {
        assert(r == old_r);
        match old_r.group {
            Some(g) => {
                if g == group {
                    assert(!spec_vec_contains(done_batch, id));
                    assert(spec_queue_count(new_queues[group as int]@, id) == old_r.in_flight as nat);
                    lemma_queue_count_le_len(new_queues[group as int]@, id);
                    assert(old_r.in_flight <= new_running[group as int]);
                } else {
                    assert(new_queues[g as int] == old_queues[g as int]);
                    assert(new_running[g as int] == old_running[g as int]);
                    assert(spec_queue_count(old_queues[group as int]@, id) == 0);
                    assert(spec_queue_count(new_queues[group as int]@, id) == 0);
                }
                assert forall|g2: int| 0 <= g2 < new_running.len() && g2 != g as int implies
                    spec_queue_count(new_queues[g2]@, id) == 0
                by {
                    if g2 != group as int {
                        assert(new_queues[g2] == old_queues[g2]);
                    }
                };
            }
            None => {
                assert(spec_queue_count(old_queues[group as int]@, id) == 0);
                assert(spec_queue_count(new_queues[group as int]@, id) == 0);
                assert forall|g2: int| 0 <= g2 < new_running.len() implies
                    spec_queue_count(new_queues[g2]@, id) == 0
                by {
                    if g2 != group as int {
                        assert(new_queues[g2] == old_queues[g2]);
                    }
                };
            }
        }
    }
}

} // verus!
