//! One rank's numbered jobs: the party of the executor that runs on the rank's worker thread.
//!
//! A rank launches the group's numbered jobs (its batches, and the numbers it only takes) in the
//! order the group handed them, each with its first turn, and a job ends with its last turn or,
//! once failed, when the device has passed what it issued. A job of several turns therefore ends
//! after jobs launched behind it. What the rank reports ended is the largest number below every
//! job it launched that is still open: every job up to it has ended on this rank, whichever order
//! they ended in (`KvExecutor.tla`'s `DeviceEnd(r, b, d)`).

// The executor's imports and types.
use super::*;

verus! {

/// Whether `open` ascends strictly.
pub open spec fn spec_ascending(open: Seq<BatchSeq>) -> bool {
    forall|i: int, j: int| 0 <= i < j < open.len() ==> open[i] < open[j]
}

/// Removing an element of a strictly ascending sequence keeps it ascending and removes exactly
/// that element.
proof fn lemma_remove_ascending(s: Seq<BatchSeq>, i: int)
    requires
        spec_ascending(s),
        0 <= i < s.len(),
    ensures
        spec_ascending(s.remove(i)),
        s.remove(i).len() == s.len() - 1,
        forall|k: int| 0 <= k < s.remove(i).len() ==>
            #[trigger] s.remove(i)[k] == if k < i { s[k] } else { s[k + 1] },
        forall|n: BatchSeq| s.remove(i).contains(n) <==> (s.contains(n) && n != s[i]),
{
    let r = s.remove(i);
    assert forall|k: int| 0 <= k < r.len() implies #[trigger] r[k] == if k < i { s[k] } else {
        s[k + 1]
    } by {};
    assert forall|a: int, b: int| 0 <= a < b < r.len() implies r[a] < r[b] by {
        let sa = if a < i { a } else { a + 1 };
        let sb = if b < i { b } else { b + 1 };
        assert(r[a] == s[sa] && r[b] == s[sb] && sa < sb);
    };
    assert forall|n: BatchSeq| r.contains(n) <==> (s.contains(n) && n != s[i]) by {
        if r.contains(n) {
            let k = choose|k: int| 0 <= k < r.len() && r[k] == n;
            let sk = if k < i { k } else { k + 1 };
            assert(s[sk] == n && sk != i);
            assert(s[sk] != s[i]) by {
                if sk < i {
                    assert(s[sk] < s[i]);
                } else {
                    assert(s[i] < s[sk]);
                }
            };
        }
        if s.contains(n) && n != s[i] {
            let j = choose|j: int| 0 <= j < s.len() && s[j] == n;
            assert(j != i);
            let rj = if j < i { j } else { j - 1 };
            assert(r[rj] == n);
        }
    };
}

/// The index of `seq` in `open`, if `open` holds it.
fn position_of(open: &Vec<BatchSeq>, seq: BatchSeq) -> (res: Option<usize>)
    ensures
        match res {
            Some(i) => i < open@.len() && open@[i as int] == seq,
            None => !open@.contains(seq),
        },
{
    let mut i: usize = 0;
    while i < open.len()
        invariant
            0 <= i <= open@.len(),
            forall|k: int| 0 <= k < i ==> open@[k] != seq,
        decreases open@.len() - i,
    {
        if open[i] == seq {
            return Some(i);
        }
        i += 1;
    }
    None
}

/// The numbered jobs of one rank (module documentation).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Rank {
    /// The number of the last job the rank launched: the stamp of a release it applies.
    launched: BatchSeq,
    /// The jobs the rank launched that have not ended, ascending (as many as the group's
    /// pipeline holds at once).
    open: Vec<BatchSeq>,
    /// The number the rank last stated ended: every job it launched up to it has ended.
    ended: BatchSeq,
}

impl Rank {
    /// The number of the last job the rank launched.
    pub closed spec fn launched_view(&self) -> BatchSeq {
        self.launched
    }

    /// The jobs the rank launched that have not ended, ascending.
    pub closed spec fn open_view(&self) -> Seq<BatchSeq> {
        self.open@
    }

    /// The number the rank last stated ended (`KvExecutor.tla`'s `done`).
    pub closed spec fn ended_view(&self) -> BatchSeq {
        self.ended
    }

    /// The rank's invariant: its open jobs ascend and lie above the number it stated ended and
    /// at or below the last it launched.
    pub open spec fn wf(&self) -> bool {
        &&& spec_ascending(self.open_view())
        &&& self.ended_view() <= self.launched_view()
        &&& forall|i: int| 0 <= i < self.open_view().len() ==>
            self.ended_view() < #[trigger] self.open_view()[i] <= self.launched_view()
    }

    /// A launch of job `seq`, accepted only above the last the rank launched: a group hands its
    /// ranks its numbers in rising order. A refused launch changes nothing, so the job's end is
    /// refused too, and what the rank states ended never covers a job it did not count.
    pub open spec fn spec_launch(pre: Rank, post: Rank, seq: BatchSeq, accepted: bool) -> bool {
        if seq > pre.launched_view() {
            &&& accepted
            &&& post.launched_view() == seq
            &&& post.open_view() == pre.open_view().push(seq)
            &&& post.ended_view() == pre.ended_view()
        } else {
            !accepted && post == pre
        }
    }

    /// The end of open job `seq` (`KvExecutor.tla`'s `DeviceEnd(r, b, d)`): it leaves the open
    /// jobs, and the rank states ended the number below every job still open, or the last it
    /// launched when none is. The end of a job that is not open changes nothing.
    pub open spec fn spec_end(pre: Rank, post: Rank, seq: BatchSeq, through: Option<BatchSeq>) -> bool {
        match through {
            Some(t) => {
                &&& pre.open_view().contains(seq)
                &&& forall|n: BatchSeq| post.open_view().contains(n) <==>
                    (pre.open_view().contains(n) && n != seq)
                &&& post.launched_view() == pre.launched_view()
                &&& post.ended_view() == t
                &&& t >= pre.ended_view()
                &&& t == if post.open_view().len() == 0 {
                    post.launched_view()
                } else {
                    (post.open_view()[0] - 1) as BatchSeq
                }
            }
            None => !pre.open_view().contains(seq) && post == pre,
        }
    }

    /// A rank that launched nothing.
    pub fn new() -> (res: Self)
        ensures
            res.wf(),
            res.launched_view() == 0,
            res.open_view() == Seq::<BatchSeq>::empty(),
            res.ended_view() == 0,
    {
        Self {
            launched: 0,
            open: Vec::new(),
            ended: 0,
        }
    }

    /// The number of the last job the rank launched: the stamp of a release it applies now.
    pub fn launched(&self) -> (res: BatchSeq)
        ensures
            res == self.launched_view(),
    {
        self.launched
    }

    /// The number the rank last stated ended.
    pub fn ended(&self) -> (res: BatchSeq)
        ensures
            res == self.ended_view(),
    {
        self.ended
    }

    /// Launches job `seq` ([`Rank::spec_launch`]); `false` when it is not above the last.
    pub fn launch(&mut self, seq: BatchSeq) -> (accepted: bool)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            Self::spec_launch(*old(self), *final(self), seq, accepted),
    {
        if seq <= self.launched {
            return false;
        }

        self.open.push(seq);
        self.launched = seq;
        proof {
            let pre = old(self).open@;
            assert forall|i: int, j: int| 0 <= i < j < self.open@.len() implies
                self.open@[i] < self.open@[j] by {
                if j == pre.len() {
                    assert(pre[i] <= old(self).launched);
                } else {
                    assert(self.open@[i] == pre[i] && self.open@[j] == pre[j]);
                }
            };
            assert forall|i: int| 0 <= i < self.open@.len() implies
                self.ended < #[trigger] self.open@[i] <= self.launched by {
                if i < pre.len() {
                    assert(self.open@[i] == pre[i]);
                }
            };
        }
        true
    }

    /// Ends open job `seq` ([`Rank::spec_end`]) and returns the number every job the rank
    /// launched up to has ended; `None` for a job that is not open.
    pub fn end(&mut self, seq: BatchSeq) -> (through: Option<BatchSeq>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            Self::spec_end(*old(self), *final(self), seq, through),
    {
        let index = match position_of(&self.open, seq) {
            Some(index) => index,
            None => return None,
        };

        proof {
            lemma_remove_ascending(self.open@, index as int);
        }
        self.open.remove(index);

        // Numbers start at 1 and every open job lies above `ended`, so the first is at least 1.
        let through = if self.open.len() == 0 {
            self.launched
        } else {
            self.open[0] - 1
        };
        self.ended = through;
        proof {
            let pre = old(self).open@;
            let post = self.open@;
            assert(pre.contains(seq));
            if post.len() > 0 {
                assert(pre.contains(post[0]));
                let j = choose|j: int| 0 <= j < pre.len() && pre[j] == post[0];
                assert(old(self).ended < pre[j]);
                assert forall|i: int| 0 <= i < post.len() implies
                    self.ended < #[trigger] post[i] <= self.launched by {
                    assert(pre.contains(post[i]));
                    let k = choose|k: int| 0 <= k < pre.len() && pre[k] == post[i];
                    assert(pre[k] <= old(self).launched);
                    if i > 0 {
                        assert(post[0] < post[i]);
                    }
                };
            }
        }
        Some(through)
    }
}

impl Default for Rank {
    fn default() -> (res: Self)
        ensures
            res.wf(),
            res.launched_view() == 0,
            res.ended_view() == 0,
    {
        Self::new()
    }
}

} // verus!
