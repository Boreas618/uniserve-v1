//! The group's completed word: the party of the executor that runs under the lock its registers
//! are written under.
//!
//! Each reporter (a rank of this process, or a process holding other ranks of the group, which
//! reports the word of its own ranks) states the number up to which its jobs ended; the word is
//! the smallest over the reporters, and only rises (`KvExecutor.tla`'s `Report`). A request
//! stamped at or below it no longer names anything a batch of the group can still address.

// The executor's imports and types.
use super::*;

verus! {

/// The smallest number of non-empty `s`.
pub open spec fn spec_min(s: Seq<BatchSeq>) -> BatchSeq
    decreases s.len(),
{
    if s.len() <= 1 {
        s[0]
    } else {
        let rest = spec_min(s.drop_last());
        if s.last() < rest {
            s.last()
        } else {
            rest
        }
    }
}

/// The smallest number of a non-empty sequence lies at or below each of its numbers.
pub proof fn lemma_min_below(s: Seq<BatchSeq>)
    requires
        s.len() >= 1,
    ensures
        forall|i: int| 0 <= i < s.len() ==> spec_min(s) <= #[trigger] s[i],
    decreases s.len(),
{
    if s.len() > 1 {
        lemma_min_below(s.drop_last());
        assert forall|i: int| 0 <= i < s.len() implies spec_min(s) <= #[trigger] s[i] by {
            if i < s.len() - 1 {
                assert(s.drop_last()[i] == s[i]);
            }
        };
    }
}

/// The smallest number of non-empty `ended` ([`spec_min`]).
fn smallest(ended: &Vec<BatchSeq>) -> (res: BatchSeq)
    requires
        ended@.len() >= 1,
    ensures
        res == spec_min(ended@),
{
    let mut acc = ended[0];
    let mut k: usize = 1;
    proof {
        assert(ended@.subrange(0, 1)[0] == ended@[0]);
    }
    while k < ended.len()
        invariant
            1 <= k <= ended@.len(),
            acc == spec_min(ended@.subrange(0, k as int)),
        decreases ended@.len() - k,
    {
        proof {
            let next = ended@.subrange(0, k + 1);
            assert(next.drop_last() =~= ended@.subrange(0, k as int));
            assert(next.last() == ended@[k as int]);
        }
        if ended[k] < acc {
            acc = ended[k];
        }
        k += 1;
    }
    proof {
        assert(ended@.subrange(0, ended@.len() as int) =~= ended@);
    }
    acc
}

/// The completed word of one worker group (module documentation).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Word {
    /// Per reporter, the number it last stated ended. Each only rises.
    ended: Vec<BatchSeq>,
    /// The group's word: never above any reporter's number, and only rising.
    word: BatchSeq,
}

impl Word {
    /// Per reporter, the number it last stated ended (`KvExecutor.tla`'s `ended`).
    pub closed spec fn ended_view(&self) -> Seq<BatchSeq> {
        self.ended@
    }

    /// The group's word.
    pub closed spec fn word_view(&self) -> BatchSeq {
        self.word
    }

    /// The word's invariant: at least one reporter, and the word at or below each one's number.
    pub open spec fn wf(&self) -> bool {
        &&& self.ended_view().len() >= 1
        &&& forall|r: int| 0 <= r < self.ended_view().len() ==>
            self.word_view() <= #[trigger] self.ended_view()[r]
    }

    /// `KvExecutor.tla`'s `Report(r)`: reporter `reporter` states its jobs ended up to `seq`; its
    /// number rises to it, and the word to the smallest over the reporters when that is higher.
    /// `res` tells whether the reporter's number rose, and the word it rose to. A reporter the
    /// word does not count changes nothing.
    pub open spec fn spec_report(
        pre: Word,
        post: Word,
        reporter: usize,
        seq: BatchSeq,
        res: (bool, Option<BatchSeq>),
    ) -> bool {
        if reporter >= pre.ended_view().len() {
            post == pre && res == (false, None::<BatchSeq>)
        } else {
            let before = pre.ended_view()[reporter as int];
            let after = if seq > before { seq } else { before };
            let level = spec_min(post.ended_view());
            &&& post.ended_view() == pre.ended_view().update(reporter as int, after)
            &&& res.0 == (seq > before)
            &&& if level > pre.word_view() {
                post.word_view() == level && res.1 == Some(level)
            } else {
                post.word_view() == pre.word_view() && res.1.is_none()
            }
        }
    }

    /// The word of `reporters` reporters (at least one), none of which ended anything.
    pub fn new(reporters: usize) -> (res: Self)
        requires
            reporters >= 1,
        ensures
            res.wf(),
            res.word_view() == 0,
            res.ended_view().len() == reporters,
            forall|r: int| 0 <= r < reporters ==> #[trigger] res.ended_view()[r] == 0,
    {
        let mut ended: Vec<BatchSeq> = Vec::with_capacity(reporters);
        while ended.len() < reporters
            invariant
                ended@.len() <= reporters,
                forall|r: int| 0 <= r < ended@.len() ==> #[trigger] ended@[r] == 0,
            decreases reporters - ended@.len(),
        {
            ended.push(0);
        }
        Self { ended, word: 0 }
    }

    /// How many reporters the word counts.
    pub fn reporters(&self) -> (res: usize)
        ensures
            res == self.ended_view().len(),
    {
        self.ended.len()
    }

    /// The group's word.
    pub fn word(&self) -> (res: BatchSeq)
        ensures
            res == self.word_view(),
    {
        self.word
    }

    /// Reporter `reporter` states its jobs ended up to `seq` ([`Word::spec_report`]): returns
    /// whether its number rose, and the word it raised.
    pub fn report(&mut self, reporter: usize, seq: BatchSeq) -> (res: (bool, Option<BatchSeq>))
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            Self::spec_report(*old(self), *final(self), reporter, seq, res),
    {
        if reporter >= self.ended.len() {
            return (false, None);
        }

        let before = self.ended[reporter];
        let rose = seq > before;
        if rose {
            self.ended.set(reporter, seq);
        }
        proof {
            let after = if seq > before { seq } else { before };
            assert(self.ended@ =~= old(self).ended@.update(reporter as int, after));
            lemma_min_below(self.ended@);
        }

        let level = smallest(&self.ended);
        if level > self.word {
            self.word = level;
            return (rose, Some(level));
        }
        (rose, None)
    }
}

} // verus!
