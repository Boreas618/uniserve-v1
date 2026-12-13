//! The executor: the job, stamp and completed-word protocol of a worker group (`KvExecutor.tla`,
//! guarantees A1–A4 to the buffer pool and X1–X4 of its own), as the parties that run it.
//!
//! The scheduler hands every rank of a group the same table jobs in one order (maps of a unit at
//! a table position, and stamps of released positions) and the same batches in the order of
//! their numbers. A rank applies the table jobs in their order and launches the batches in
//! theirs, and interleaves the two as it finds time: it launches a batch once it applied the
//! table job the batch reads the tables behind, and it applies a release once it launched the
//! last batch handed before the release. A released position is therefore stamped with the last
//! batch that rank launched before it applied the release, which every batch that could read the
//! position on that rank lies at or below; a stamped release reaches the buffer pool with the
//! largest such batch across the group's ranks, and the group's completed word rises to the
//! smallest batch every rank reported ended. The pool frees a stamped unit only once the word
//! reaches its stamp, after every batch that could read it ended on every rank.
//!
//! Each party keeps only its own facts, where it runs, so the protocol costs the serving path no
//! thread it does not already have and no state that grows with the jobs handed:
//!
//! - [`Sequencer`]: the group's batch numbers, under the lock that orders the group's jobs.
//! - [`Rank`]: one rank's numbered jobs, on the rank's worker thread: the last it launched (the
//!   stamp of a release it applies), those still open, and the number up to which every one it
//!   launched ended. A job of several turns ends after jobs launched behind it, so a rank's jobs
//!   end in any order; what it reports is the largest number below every job still open.
//! - [`merge`]: a release's stamp over the ranks, the largest.
//! - [`Watermark`]: the group's completed word, the smallest ended number over its reporters, under
//!   the lock its registers are written under.
//!
//! What they run together is the ghost composition [`Group`] (`executor/group.rs`): its table
//! jobs, the ranks' device tables and the entries each running batch reads exist only in the
//! proof.
//! Verus proves every one of its actions, 1-to-1 with `KvExecutor.tla`'s, from the parties'
//! own verified transitions, and that each keeps the composition's invariant, which implies X3;
//! the pool's take of a stamped release keeps X1–X4 (`executor/safety.rs`). The parties are
//! verified in place with zero `assume`, `admit`, or `external_body`.

use vstd::prelude::*;

mod group;
mod rank;
mod safety;
#[cfg(test)]
mod tests;
mod word;

// Globs: the specification items are erased outside Verus.
pub use group::*;
pub use rank::*;
pub use safety::*;
pub use word::*;

verus! {

/// TableRow index in a worker group's device block table.
pub type TableRow = u32;

/// Unit index in the group's buffer pool region.
pub type Unit = u32;

/// Monotonic batch sequence number handed to a worker group (starts at 1; 0 names no batch).
pub type BatchSeq = u64;

/// The batch numbers of one worker group (`KvExecutor.tla`'s `nbatch`): the scheduler node draws
/// each batch's number here under the lock that orders the group's jobs, and a process whose
/// ranks take numbers the scheduler node drew follows them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Sequencer {
    last: BatchSeq,
}

impl Sequencer {
    /// The number of the last batch handed.
    pub closed spec fn last_view(&self) -> BatchSeq {
        self.last
    }

    /// `KvExecutor.tla`'s `Batch`: the next batch takes the number after the last, or none once
    /// the numbers are spent, which changes nothing.
    pub open spec fn spec_hand(pre: Sequencer, post: Sequencer, res: Option<BatchSeq>) -> bool {
        if pre.last_view() == u64::MAX {
            res.is_none() && post == pre
        } else {
            &&& res == Some((pre.last_view() + 1) as BatchSeq)
            &&& post.last_view() == pre.last_view() + 1
        }
    }

    /// No batch handed yet.
    pub fn new() -> (res: Self)
        ensures
            res.last_view() == 0,
    {
        Self { last: 0 }
    }

    /// The number of the last batch handed.
    pub fn last(&self) -> (res: BatchSeq)
        ensures
            res == self.last_view(),
    {
        self.last
    }

    /// Numbers the next batch: one above the last, so a group's numbers rise in the order its
    /// batches are handed. `None` once the numbers are spent.
    pub fn hand(&mut self) -> (res: Option<BatchSeq>)
        ensures
            Self::spec_hand(*old(self), *final(self), res),
    {
        if self.last == u64::MAX {
            return None;
        }

        self.last = self.last + 1;
        Some(self.last)
    }

    /// Follows a number `seq` another process drew for the group: the last rises to it, and a
    /// number at or below the last changes nothing.
    pub fn follow(&mut self, seq: BatchSeq)
        ensures
            final(self).last_view() == if seq > old(self).last_view() {
                seq
            } else {
                old(self).last_view()
            },
    {
        if seq > self.last {
            self.last = seq;
        }
    }
}

impl Default for Sequencer {
    fn default() -> (res: Self)
        ensures
            res.last_view() == 0,
    {
        Self::new()
    }
}

/// The larger of two stamps of one release (`KvExecutor.tla`'s `Submit`, which states the stamp
/// over the ranks as their largest): folding the stamps of every rank of the group through it
/// gives the release the stamp of the rank that launched the most before applying it.
pub open spec fn spec_merge(stamp: BatchSeq, other: BatchSeq) -> BatchSeq {
    if stamp >= other {
        stamp
    } else {
        other
    }
}

/// The larger of two stamps of one release ([`spec_merge`]).
pub fn merge(stamp: BatchSeq, other: BatchSeq) -> (res: BatchSeq)
    ensures
        res == spec_merge(stamp, other),
{
    if stamp >= other {
        stamp
    } else {
        other
    }
}

} // verus!
