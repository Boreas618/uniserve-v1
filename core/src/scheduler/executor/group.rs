//! The executor of one worker group as one machine: the ghost composition of its parties.
//!
//! [`Group`] holds the parties' states ([`Sequencer`], one [`Rank`] per rank, the [`Word`]) beside
//! what exists only in the proof: the job log every rank takes in one order, how far each rank
//! has taken it, and the entries each running batch reads (`KvExecutor.tla`'s `jobs`, `at` and
//! `running`). A rank's device table is the log replayed up to how far the rank took it
//! ([`spec_replay_table`]). Every action is one of `KvExecutor.tla`'s, made of the transition its
//! party runs, so the composition states no transition the parties do not prove; every action
//! keeps [`spec_group_inv`], which implies X3 (`Completed`: the word lies below every batch still
//! running on every rank).

// The executor's imports and types.
use super::*;

verus! {

/// One job handed to every rank of a group, as the composition's job log names it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Job {
    /// Map `unit` into every rank's device table at `position` (A1).
    Map { position: Position, unit: Unit },
    /// Remove `position` from every rank's device table and stamp its release with the rank's last
    /// launched batch (A2).
    Stamp { position: Position, unit: Unit },
    /// Launch batch `seq`, reading the entries in each rank's table (A4).
    Batch { seq: BatchSeq },
}

/// The batches among `jobs[..k]`.
pub open spec fn spec_batches_before(jobs: Seq<Job>, k: int) -> int
    decreases k,
{
    if k <= 0 {
        0
    } else {
        let prev = spec_batches_before(jobs, k - 1);
        match jobs[k - 1] {
            Job::Batch { .. } => prev + 1,
            _ => prev,
        }
    }
}

/// The device table a rank holds once it applied `jobs[..k]` to an empty one.
pub open spec fn spec_replay_table(jobs: Seq<Job>, k: int) -> Map<Position, Unit>
    decreases k,
{
    if k <= 0 {
        Map::empty()
    } else {
        let prev = spec_replay_table(jobs, k - 1);
        match jobs[k - 1] {
            Job::Map { position, unit } => prev.insert(position, unit),
            Job::Stamp { position, .. } => prev.remove(position),
            Job::Batch { .. } => prev,
        }
    }
}

pub proof fn lemma_batches_before_mono(jobs: Seq<Job>, a: int, b: int)
    requires
        0 <= a <= b <= jobs.len(),
    ensures
        spec_batches_before(jobs, a) <= spec_batches_before(jobs, b),
    decreases b - a,
{
    if a < b {
        lemma_batches_before_mono(jobs, a, b - 1);
    }
}

pub proof fn lemma_batches_before_push(jobs: Seq<Job>, job: Job, k: int)
    requires
        0 <= k <= jobs.len(),
    ensures
        spec_batches_before(jobs.push(job), k) == spec_batches_before(jobs, k),
    decreases k,
{
    if k > 0 {
        lemma_batches_before_push(jobs, job, k - 1);
        assert(jobs.push(job)[k - 1] == jobs[k - 1]);
    }
}

pub proof fn lemma_replay_table_push(jobs: Seq<Job>, job: Job, k: int)
    requires
        0 <= k <= jobs.len(),
    ensures
        spec_replay_table(jobs.push(job), k) =~= spec_replay_table(jobs, k),
    decreases k,
{
    if k > 0 {
        lemma_replay_table_push(jobs, job, k - 1);
        assert(jobs.push(job)[k - 1] == jobs[k - 1]);
    }
}

/// The executor of one worker group as one machine (module documentation).
pub ghost struct Group {
    /// The group's batch numbers.
    pub sequencer: Sequencer,
    /// Every job handed to the group, in the order every rank takes them.
    pub jobs: Seq<Job>,
    /// Per rank, the jobs it has taken.
    pub at: Seq<int>,
    /// Per rank, its numbered jobs.
    pub ranks: Seq<Rank>,
    /// Per rank, the entries each of its open batches read when it launched, by number.
    pub reads: Seq<Map<BatchSeq, Map<Position, Unit>>>,
    /// The group's completed word, with one reporter per rank.
    pub word: Word,
}

/// Rank `r`'s device table: the log replayed up to how far the rank took it.
pub open spec fn spec_table(g: Group, r: int) -> Map<Position, Unit> {
    spec_replay_table(g.jobs, g.at[r])
}

/// What one rank's state agrees on with the log and the word:
/// - its numbered jobs are well formed, and it has taken no job beyond the log;
/// - the last batch it launched is the last batch among the jobs it took;
/// - the word counts it at or below what it stated ended;
/// - its open batches are those it read entries for, each read from the table it held when it
///   took the batch's job.
pub open spec fn spec_rank_inv(g: Group, r: int) -> bool {
    let rank = g.ranks[r];
    let reads = g.reads[r];
    &&& rank.wf()
    &&& 0 <= g.at[r] <= g.jobs.len()
    &&& rank.launched_view() as int == spec_batches_before(g.jobs, g.at[r])
    &&& g.word.ended_view()[r] <= rank.ended_view()
    &&& forall|n: BatchSeq| reads.dom().contains(n) <==> rank.open_view().contains(n)
    &&& forall|n: BatchSeq| #[trigger] reads.dom().contains(n) ==>
        exists|bj: int|
            0 <= bj < g.at[r]
            && g.jobs[bj] == (Job::Batch { seq: n })
            && reads[n] == spec_replay_table(g.jobs, bj)
}

/// The composition's inductive invariant: the parties' sizes agree, the sequencer states the
/// batches handed, each batch job carries the number after the batches before it, and every
/// rank agrees with the log and the word ([`spec_rank_inv`]).
pub open spec fn spec_group_inv(g: Group) -> bool {
    &&& g.ranks.len() >= 1
    &&& g.at.len() == g.ranks.len()
    &&& g.reads.len() == g.ranks.len()
    &&& g.word.wf()
    &&& g.word.ended_view().len() == g.ranks.len()
    &&& g.sequencer.last_view() as int == spec_batches_before(g.jobs, g.jobs.len() as int)
    &&& forall|ji: int| 0 <= ji < g.jobs.len() ==>
        match #[trigger] g.jobs[ji] {
            Job::Batch { seq } => seq as int == spec_batches_before(g.jobs, ji) + 1,
            _ => true,
        }
    &&& forall|r: int| 0 <= r < g.ranks.len() ==> #[trigger] spec_rank_inv(g, r)
}

/// X3 (`Completed` in `ExecutorSafety.tla`): the word lies below every batch still running on
/// every rank.
pub open spec fn spec_completed(g: Group) -> bool {
    forall|r: int, n: BatchSeq|
        0 <= r < g.ranks.len() && #[trigger] g.reads[r].dom().contains(n) ==>
            n > g.word.word_view()
}

/// `Init` of `KvExecutor.tla`: nothing handed, every rank fresh, the word of one reporter per
/// rank at 0.
pub open spec fn spec_group_init(g: Group, ranks: nat) -> bool {
    &&& ranks >= 1
    &&& g.sequencer.last_view() == 0
    &&& g.jobs == Seq::<Job>::empty()
    &&& g.at.len() == ranks && g.ranks.len() == ranks && g.reads.len() == ranks
    &&& g.word.wf() && g.word.word_view() == 0 && g.word.ended_view().len() == ranks
    &&& forall|r: int| 0 <= r < ranks ==> {
        &&& g.at[r] == 0
        &&& (#[trigger] g.ranks[r]).wf()
        &&& g.ranks[r].launched_view() == 0
        &&& g.ranks[r].open_view() == Seq::<BatchSeq>::empty()
        &&& g.ranks[r].ended_view() == 0
        &&& g.reads[r] == Map::<BatchSeq, Map<Position, Unit>>::empty()
        &&& g.word.ended_view()[r] == 0
    }
}

/// Nothing of the ranks changes.
pub open spec fn spec_ranks_same(pre: Group, post: Group) -> bool {
    &&& post.at == pre.at
    &&& post.ranks == pre.ranks
    &&& post.reads == pre.reads
}

/// Only rank `r`'s state changes, besides what the action states of it.
pub open spec fn spec_others_same(pre: Group, post: Group, r: int) -> bool {
    &&& post.ranks.len() == pre.ranks.len()
    &&& post.at.len() == pre.at.len()
    &&& post.reads.len() == pre.reads.len()
    &&& forall|o: int| 0 <= o < pre.ranks.len() && o != r ==> {
        &&& #[trigger] post.ranks[o] == pre.ranks[o]
        &&& post.at[o] == pre.at[o]
        &&& post.reads[o] == pre.reads[o]
    }
}

/// `Allocate(p, u)`'s half of the executor: the map of `unit` at `position` is handed.
pub open spec fn spec_hand_map(pre: Group, post: Group, position: Position, unit: Unit) -> bool {
    &&& post.jobs == pre.jobs.push(Job::Map { position, unit })
    &&& post.sequencer == pre.sequencer
    &&& post.word == pre.word
    &&& spec_ranks_same(pre, post)
}

/// `Release(p)`'s half of the executor: the stamp of `position`, holding `unit`, is handed.
pub open spec fn spec_hand_release(pre: Group, post: Group, position: Position, unit: Unit) -> bool {
    &&& post.jobs == pre.jobs.push(Job::Stamp { position, unit })
    &&& post.sequencer == pre.sequencer
    &&& post.word == pre.word
    &&& spec_ranks_same(pre, post)
}

/// `Batch`: the sequencer draws the next number ([`Sequencer::hand`]), and the batch it numbers
/// is handed; spent numbers hand nothing.
pub open spec fn spec_hand_batch(pre: Group, post: Group, res: Option<BatchSeq>) -> bool {
    &&& Sequencer::spec_hand(pre.sequencer, post.sequencer, res)
    &&& match res {
        Some(seq) => post.jobs == pre.jobs.push(Job::Batch { seq }),
        None => post.jobs == pre.jobs,
    }
    &&& post.word == pre.word
    &&& spec_ranks_same(pre, post)
}

/// `Step(r)`: rank `r` takes its next job. A batch's job launches it ([`Rank::launch`]) reading
/// the rank's table; a map or a stamp changes the table, which is the log replayed one job
/// further, and a stamp takes the rank's last launched batch ([`lemma_stamp`]).
pub open spec fn spec_step(pre: Group, post: Group, r: int) -> bool {
    &&& 0 <= r < pre.ranks.len()
    &&& pre.at[r] < pre.jobs.len()
    &&& post.jobs == pre.jobs
    &&& post.sequencer == pre.sequencer
    &&& post.word == pre.word
    &&& spec_others_same(pre, post, r)
    &&& post.at[r] == pre.at[r] + 1
    &&& match pre.jobs[pre.at[r]] {
        Job::Batch { seq } => {
            &&& Rank::spec_launch(pre.ranks[r], post.ranks[r], seq, true)
            &&& post.reads[r] == pre.reads[r].insert(seq, spec_table(pre, r))
        }
        _ => post.ranks[r] == pre.ranks[r] && post.reads[r] == pre.reads[r],
    }
}

/// `DeviceEnd(r, b, d)`: rank `r`'s open batch `seq` ends ([`Rank::end`]), and the rank states
/// `through` ended.
pub open spec fn spec_device_end(pre: Group, post: Group, r: int, seq: BatchSeq, through: BatchSeq) -> bool {
    &&& 0 <= r < pre.ranks.len()
    &&& Rank::spec_end(pre.ranks[r], post.ranks[r], seq, Some(through))
    &&& post.ranks[r].wf()
    &&& post.reads[r] == pre.reads[r].remove(seq)
    &&& post.at[r] == pre.at[r]
    &&& post.jobs == pre.jobs
    &&& post.sequencer == pre.sequencer
    &&& post.word == pre.word
    &&& spec_others_same(pre, post, r)
}

/// `Report(r)`: rank `r` reports `seq`, at most what it stated ended (a report that arrives late,
/// or a process's word over its ranks, states less), and the word takes it ([`Word::report`]).
pub open spec fn spec_report(
    pre: Group,
    post: Group,
    r: usize,
    seq: BatchSeq,
    res: (bool, Option<BatchSeq>),
) -> bool {
    &&& r < pre.ranks.len()
    &&& seq <= pre.ranks[r as int].ended_view()
    &&& Word::spec_report(pre.word, post.word, r, seq, res)
    &&& post.word.wf()
    &&& post.jobs == pre.jobs
    &&& post.sequencer == pre.sequencer
    &&& spec_ranks_same(pre, post)
}

/// The initial composition satisfies the invariant.
pub proof fn lemma_init(g: Group, ranks: nat)
    requires
        spec_group_init(g, ranks),
    ensures
        spec_group_inv(g),
{
    assert forall|r: int| 0 <= r < g.ranks.len() implies #[trigger] spec_rank_inv(g, r) by {
        assert(g.ranks[r].wf());
        assert forall|n: BatchSeq| g.reads[r].dom().contains(n) <==> g.ranks[r].open_view().contains(n) by {
            assert(g.reads[r] == Map::<BatchSeq, Map<Position, Unit>>::empty());
            assert(g.ranks[r].open_view() == Seq::<BatchSeq>::empty());
        };
    };
}

/// Every rank of the composition stamps a release with the last batch it launched, which is the
/// number of batches handed before the stamp's job: every rank applying the same stamp job
/// stamps it alike, so the stamp merged over the ranks ([`merge`]) is that number.
pub proof fn lemma_stamp(g: Group, r: int)
    requires
        spec_group_inv(g),
        0 <= r < g.ranks.len(),
    ensures
        g.ranks[r].launched_view() as int == spec_batches_before(g.jobs, g.at[r]),
{
    assert(spec_rank_inv(g, r));
}

/// X3 (`Completed`): the invariant implies the word lies below every running batch.
pub proof fn lemma_completed(g: Group)
    requires
        spec_group_inv(g),
    ensures
        spec_completed(g),
{
    assert forall|r: int, n: BatchSeq|
        0 <= r < g.ranks.len() && #[trigger] g.reads[r].dom().contains(n) implies
            n > g.word.word_view() by {
        assert(spec_rank_inv(g, r));
        let rank = g.ranks[r];
        assert(rank.open_view().contains(n));
        let i = choose|i: int| 0 <= i < rank.open_view().len() && rank.open_view()[i] == n;
        assert(rank.ended_view() < rank.open_view()[i]);
        assert(g.word.word_view() <= g.word.ended_view()[r]);
    };
}

/// A job handed (a map, a stamp, or a numbered batch) keeps every rank's agreement with the log.
proof fn lemma_handed(pre: Group, post: Group, job: Job)
    requires
        spec_group_inv(pre),
        post.jobs == pre.jobs.push(job),
        post.word == pre.word,
        spec_ranks_same(pre, post),
        match job {
            Job::Batch { seq } => seq as int == spec_batches_before(pre.jobs, pre.jobs.len() as int) + 1,
            _ => true,
        },
        post.sequencer.last_view() as int == spec_batches_before(post.jobs, post.jobs.len() as int),
    ensures
        spec_group_inv(post),
{
    let n = pre.jobs.len() as int;
    lemma_batches_before_push(pre.jobs, job, n);
    assert forall|ji: int| 0 <= ji < post.jobs.len() implies
        match #[trigger] post.jobs[ji] {
            Job::Batch { seq } => seq as int == spec_batches_before(post.jobs, ji) + 1,
            _ => true,
        } by {
        if ji < n {
            assert(post.jobs[ji] == pre.jobs[ji]);
            lemma_batches_before_push(pre.jobs, job, ji);
        }
    };
    assert forall|r: int| 0 <= r < post.ranks.len() implies #[trigger] spec_rank_inv(post, r) by {
        assert(spec_rank_inv(pre, r));
        let at = pre.at[r];
        lemma_batches_before_push(pre.jobs, job, at);
        assert forall|s: BatchSeq| #[trigger] post.reads[r].dom().contains(s) implies
            exists|bj: int|
                0 <= bj < post.at[r]
                && post.jobs[bj] == (Job::Batch { seq: s })
                && post.reads[r][s] == spec_replay_table(post.jobs, bj) by {
            let bj = choose|bj: int|
                0 <= bj < pre.at[r]
                && pre.jobs[bj] == (Job::Batch { seq: s })
                && pre.reads[r][s] == spec_replay_table(pre.jobs, bj);
            lemma_replay_table_push(pre.jobs, job, bj);
            assert(post.jobs[bj] == pre.jobs[bj]);
        };
    };
}

/// `Allocate`'s map handed keeps the invariant.
pub proof fn lemma_hand_map(pre: Group, post: Group, position: Position, unit: Unit)
    requires
        spec_group_inv(pre),
        spec_hand_map(pre, post, position, unit),
    ensures
        spec_group_inv(post),
{
    lemma_batches_before_push(pre.jobs, Job::Map { position, unit }, pre.jobs.len() as int);
    lemma_handed(pre, post, Job::Map { position, unit });
}

/// `Release`'s stamp handed keeps the invariant.
pub proof fn lemma_hand_release(pre: Group, post: Group, position: Position, unit: Unit)
    requires
        spec_group_inv(pre),
        spec_hand_release(pre, post, position, unit),
    ensures
        spec_group_inv(post),
{
    lemma_batches_before_push(pre.jobs, Job::Stamp { position, unit }, pre.jobs.len() as int);
    lemma_handed(pre, post, Job::Stamp { position, unit });
}

/// `Batch` keeps the invariant.
pub proof fn lemma_hand_batch(pre: Group, post: Group, res: Option<BatchSeq>)
    requires
        spec_group_inv(pre),
        spec_hand_batch(pre, post, res),
    ensures
        spec_group_inv(post),
{
    if let Some(seq) = res {
        let job = Job::Batch { seq };
        let n = pre.jobs.len() as int;
        lemma_batches_before_push(pre.jobs, job, n);
        assert(post.jobs[n] == job);
        assert(post.jobs.len() == n + 1);
        assert(spec_batches_before(post.jobs, n + 1) == spec_batches_before(post.jobs, n) + 1);
        lemma_handed(pre, post, job);
    } else {
        assert(post == pre);
    }
}

/// `Step(r)` keeps the invariant.
pub proof fn lemma_step(pre: Group, post: Group, r: int)
    requires
        spec_group_inv(pre),
        spec_step(pre, post, r),
    ensures
        spec_group_inv(post),
{
    let at = pre.at[r];
    let job = pre.jobs[at];
    assert(spec_rank_inv(pre, r));
    assert(spec_batches_before(pre.jobs, at + 1) == spec_batches_before(pre.jobs, at) + match job {
        Job::Batch { .. } => 1int,
        _ => 0int,
    });
    assert(spec_rank_inv(post, r)) by {
        let rank = post.ranks[r];
        match job {
            Job::Batch { seq } => {
                assert(rank.wf()) by {
                    let pre_rank = pre.ranks[r];
                    let open = rank.open_view();
                    assert(open == pre_rank.open_view().push(seq));
                    assert forall|i: int, j: int| 0 <= i < j < open.len() implies open[i] < open[j] by {
                        if j == open.len() - 1 {
                            assert(open[i] == pre_rank.open_view()[i]);
                        } else {
                            assert(open[i] == pre_rank.open_view()[i] && open[j] == pre_rank.open_view()[j]);
                        }
                    };
                    assert forall|i: int| 0 <= i < open.len() implies
                        rank.ended_view() < #[trigger] open[i] <= rank.launched_view() by {
                        if i < open.len() - 1 {
                            assert(open[i] == pre_rank.open_view()[i]);
                        }
                    };
                };
                assert forall|n: BatchSeq| post.reads[r].dom().contains(n) <==> rank.open_view().contains(n) by {
                    let open = rank.open_view();
                    let pre_open = pre.ranks[r].open_view();
                    if pre_open.contains(n) {
                        let i = choose|i: int| 0 <= i < pre_open.len() && pre_open[i] == n;
                        assert(open[i] == n);
                    }
                    if open.contains(n) && n != seq {
                        let i = choose|i: int| 0 <= i < open.len() && open[i] == n;
                        assert(i < pre_open.len());
                        assert(pre_open[i] == n);
                    }
                    if n == seq {
                        assert(open[open.len() - 1] == seq);
                    }
                };
                assert forall|n: BatchSeq| #[trigger] post.reads[r].dom().contains(n) implies
                    exists|bj: int|
                        0 <= bj < post.at[r]
                        && post.jobs[bj] == (Job::Batch { seq: n })
                        && post.reads[r][n] == spec_replay_table(post.jobs, bj) by {
                    if n == seq {
                        assert(post.reads[r][n] == spec_replay_table(pre.jobs, at));
                    } else {
                        assert(pre.reads[r].dom().contains(n));
                    }
                };
            }
            _ => {
                assert forall|n: BatchSeq| #[trigger] post.reads[r].dom().contains(n) implies
                    exists|bj: int|
                        0 <= bj < post.at[r]
                        && post.jobs[bj] == (Job::Batch { seq: n })
                        && post.reads[r][n] == spec_replay_table(post.jobs, bj) by {
                    assert(pre.reads[r].dom().contains(n));
                };
            }
        }
    };
    assert forall|o: int| 0 <= o < post.ranks.len() implies #[trigger] spec_rank_inv(post, o) by {
        if o != r {
            assert(spec_rank_inv(pre, o));
        }
    };
}

/// `DeviceEnd(r, b, d)` keeps the invariant.
pub proof fn lemma_device_end(pre: Group, post: Group, r: int, seq: BatchSeq, through: BatchSeq)
    requires
        spec_group_inv(pre),
        spec_device_end(pre, post, r, seq, through),
    ensures
        spec_group_inv(post),
{
    assert(spec_rank_inv(pre, r));
    assert(spec_rank_inv(post, r)) by {
        assert forall|n: BatchSeq| #[trigger] post.reads[r].dom().contains(n) implies
            exists|bj: int|
                0 <= bj < post.at[r]
                && post.jobs[bj] == (Job::Batch { seq: n })
                && post.reads[r][n] == spec_replay_table(post.jobs, bj) by {
            assert(pre.reads[r].dom().contains(n));
        };
    };
    assert forall|o: int| 0 <= o < post.ranks.len() implies #[trigger] spec_rank_inv(post, o) by {
        if o != r {
            assert(spec_rank_inv(pre, o));
        }
    };
}

/// `Report(r)` keeps the invariant, and the word only rises (`Rising`).
pub proof fn lemma_report(pre: Group, post: Group, r: usize, seq: BatchSeq, res: (bool, Option<BatchSeq>))
    requires
        spec_group_inv(pre),
        spec_report(pre, post, r, seq, res),
    ensures
        spec_group_inv(post),
        post.word.word_view() >= pre.word.word_view(),
{
    assert forall|o: int| 0 <= o < post.ranks.len() implies #[trigger] spec_rank_inv(post, o) by {
        assert(spec_rank_inv(pre, o));
        if o == r as int {
            assert(pre.word.ended_view()[o] <= pre.ranks[o].ended_view());
        } else {
            assert(post.word.ended_view()[o] == pre.word.ended_view()[o]);
        }
        assert forall|n: BatchSeq| #[trigger] post.reads[o].dom().contains(n) implies
            exists|bj: int|
                0 <= bj < post.at[o]
                && post.jobs[bj] == (Job::Batch { seq: n })
                && post.reads[o][n] == spec_replay_table(post.jobs, bj) by {
            assert(pre.reads[o].dom().contains(n));
        };
    };
}

} // verus!
