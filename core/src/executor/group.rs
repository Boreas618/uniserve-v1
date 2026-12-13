//! The executor of one worker group as one machine: the ghost composition of its parties.
//!
//! [`Group`] holds the parties' states ([`Sequencer`], one [`Rank`] per rank, the [`Watermark`]) beside
//! what exists only in the proof: the table jobs every rank applies in one order, the table job
//! each batch handed reads the tables behind, how far each rank has applied the table jobs, the
//! stamp each rank gave each release, where each rank stood among the table jobs when it launched
//! each batch, and the entries each running batch reads (`KvExecutor.tla`'s `tables`, `needs`,
//! `applied`, `stamps`, `readAt` and `running`). A rank's device table is the table jobs replayed
//! up to how far the rank applied them ([`spec_replay_table`]).
//!
//! A rank applies the table jobs in the order handed and launches the batches in the order of
//! their numbers, and it interleaves the two as it finds time, under two conditions: it launches
//! a batch once it applied the table job the batch reads the tables behind, and it applies a
//! release once it launched the last batch handed before the release. Every action is one of
//! `KvExecutor.tla`'s, made of the transition its party runs, so the composition states no
//! transition the parties do not prove; every action keeps [`spec_group_inv`], which implies X3
//! (`Completed`: the word lies below every batch still running on every rank), that a release's
//! stamp on a rank is at or above every batch the rank launched before it applied the release,
//! and that every batch handed before a release was launched before the rank applied it.

// The executor's imports and types.
use super::*;

verus! {

/// One table job handed to every rank of a group, as the composition's table log names it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TableJob {
    /// Map `unit` into every rank's device table at `position` (A1).
    Map { position: Position, unit: Unit },
    /// Remove `position` from every rank's device table and stamp its release with the rank's last
    /// launched batch (A2), once the rank launched `after`, the last batch handed before it.
    Stamp { position: Position, unit: Unit, after: BatchSeq },
}

/// The device table a rank holds once it applied `tables[..k]` to an empty one.
pub open spec fn spec_replay_table(tables: Seq<TableJob>, k: int) -> Map<Position, Unit>
    decreases k,
{
    if k <= 0 {
        Map::empty()
    } else {
        let prev = spec_replay_table(tables, k - 1);
        match tables[k - 1] {
            TableJob::Map { position, unit } => prev.insert(position, unit),
            TableJob::Stamp { position, .. } => prev.remove(position),
        }
    }
}

pub proof fn lemma_replay_table_push(tables: Seq<TableJob>, job: TableJob, k: int)
    requires
        0 <= k <= tables.len(),
    ensures
        spec_replay_table(tables.push(job), k) =~= spec_replay_table(tables, k),
    decreases k,
{
    if k > 0 {
        lemma_replay_table_push(tables, job, k - 1);
        assert(tables.push(job)[k - 1] == tables[k - 1]);
    }
}

/// The executor of one worker group as one machine (module documentation).
pub ghost struct Group {
    /// The group's batch numbers.
    pub sequencer: Sequencer,
    /// Every table job handed to the group, in the order every rank applies them.
    pub tables: Seq<TableJob>,
    /// Per batch handed, at its number less one, how many of the table jobs it reads the tables
    /// behind.
    pub needs: Seq<int>,
    /// Per rank, the table jobs it has applied.
    pub applied: Seq<int>,
    /// Per rank, by a release's index among the table jobs, the stamp the rank gave it.
    pub stamps: Seq<Map<int, BatchSeq>>,
    /// Per rank, by the number of a batch it launched, the table jobs it had applied then.
    pub read_at: Seq<Map<BatchSeq, int>>,
    /// Per rank, its numbered jobs.
    pub ranks: Seq<Rank>,
    /// Per rank, the entries each of its open batches read when it launched, by number.
    pub reads: Seq<Map<BatchSeq, Map<Position, Unit>>>,
    /// The group's completed word, with one reporter per rank.
    pub word: Watermark,
}

/// Rank `r`'s device table: the table jobs replayed up to how far the rank applied them.
pub open spec fn spec_table(g: Group, r: int) -> Map<Position, Unit> {
    spec_replay_table(g.tables, g.applied[r])
}

/// What rank `r` states of the batches it launched: they are the batches numbered up to its
/// last, each launched once the rank applied the table job the batch reads the tables behind,
/// and each open batch read the table the rank held then.
pub open spec fn spec_launched_inv(g: Group, r: int) -> bool {
    let rank = g.ranks[r];
    let read_at = g.read_at[r];
    &&& forall|n: BatchSeq| #[trigger]
        read_at.dom().contains(n) <==> 1 <= n <= rank.launched_view()
    &&& forall|n: BatchSeq| #[trigger]
        read_at.dom().contains(n) ==> g.needs[n - 1] <= read_at[n] <= g.applied[r]
    &&& forall|n: BatchSeq| #[trigger]
        g.reads[r].dom().contains(n) ==> read_at.dom().contains(n) && g.reads[r][n]
            == spec_replay_table(g.tables, read_at[n])
}

/// What rank `r` states of the releases it applied: each took a stamp between the last batch
/// handed before it and the last the rank launched; a batch the rank launched before it applied
/// the release lies at or below that stamp; and a batch it launched after was handed after the
/// release.
pub open spec fn spec_stamped_inv(g: Group, r: int) -> bool {
    let rank = g.ranks[r];
    let stamps = g.stamps[r];
    let read_at = g.read_at[r];
    &&& forall|ji: int|
        0 <= ji < g.applied[r] ==> match #[trigger] g.tables[ji] {
            TableJob::Stamp { after, .. } => stamps.dom().contains(ji) && after <= stamps[ji]
                <= rank.launched_view(),
            _ => true,
        }
    &&& forall|ji: int, n: BatchSeq|
        #![trigger g.tables[ji], read_at.dom().contains(n)]
        0 <= ji < g.applied[r] && read_at.dom().contains(n) ==> match g.tables[ji] {
            TableJob::Stamp { after, .. } => if read_at[n] <= ji {
                n <= stamps[ji]
            } else {
                n > after
            },
            _ => true,
        }
}

/// What one rank's state agrees on with the table jobs, the batches handed and the word:
/// - its numbered jobs are well formed, it has applied no table job beyond those handed and
///   launched no batch beyond those handed;
/// - the word counts it at or below what it stated ended;
/// - its open batches are those it read entries for;
/// - what it states of the batches it launched ([`spec_launched_inv`]) and of the releases it
///   applied ([`spec_stamped_inv`]).
pub open spec fn spec_rank_inv(g: Group, r: int) -> bool {
    let rank = g.ranks[r];
    let reads = g.reads[r];
    &&& rank.wf()
    &&& 0 <= g.applied[r] <= g.tables.len()
    &&& rank.launched_view() <= g.sequencer.last_view()
    &&& g.word.ended_view()[r] <= rank.ended_view()
    &&& forall|n: BatchSeq| reads.dom().contains(n) <==> rank.open_view().contains(n)
    &&& spec_launched_inv(g, r)
    &&& spec_stamped_inv(g, r)
}

/// The composition's inductive invariant: the parties' sizes agree, every batch handed reads
/// the tables behind table jobs handed, and every rank agrees with the table jobs, the batches
/// handed and the word ([`spec_rank_inv`]).
pub open spec fn spec_group_inv(g: Group) -> bool {
    &&& g.ranks.len() >= 1
    &&& g.applied.len() == g.ranks.len()
    &&& g.stamps.len() == g.ranks.len()
    &&& g.read_at.len() == g.ranks.len()
    &&& g.reads.len() == g.ranks.len()
    &&& g.word.wf()
    &&& g.word.ended_view().len() == g.ranks.len()
    &&& g.needs.len() == g.sequencer.last_view()
    &&& forall|i: int| 0 <= i < g.needs.len() ==> 0 <= #[trigger] g.needs[i] <= g.tables.len()
    &&& forall|r: int| 0 <= r < g.ranks.len() ==> #[trigger] spec_rank_inv(g, r)
}

/// X3 (`Completed` in `ExecutorSafety.tla`): the word lies below every batch still running on
/// every rank.
pub open spec fn spec_completed(g: Group) -> bool {
    forall|r: int, n: BatchSeq|
        0 <= r < g.ranks.len() && #[trigger] g.reads[r].dom().contains(n) ==> n
            > g.word.word_view()
}

/// `Init` of `KvExecutor.tla`: nothing handed, every rank fresh, the word of one reporter per
/// rank at 0.
pub open spec fn spec_group_init(g: Group, ranks: nat) -> bool {
    &&& ranks >= 1
    &&& g.sequencer.last_view() == 0
    &&& g.tables == Seq::<TableJob>::empty()
    &&& g.needs == Seq::<int>::empty()
    &&& g.applied.len() == ranks && g.stamps.len() == ranks && g.read_at.len() == ranks
    &&& g.ranks.len() == ranks && g.reads.len() == ranks
    &&& g.word.wf() && g.word.word_view() == 0 && g.word.ended_view().len() == ranks
    &&& forall|r: int|
        0 <= r < ranks ==> {
            &&& g.applied[r] == 0
            &&& g.stamps[r] == Map::<int, BatchSeq>::empty()
            &&& g.read_at[r] == Map::<BatchSeq, int>::empty()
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
    &&& post.applied == pre.applied
    &&& post.stamps == pre.stamps
    &&& post.read_at == pre.read_at
    &&& post.ranks == pre.ranks
    &&& post.reads == pre.reads
}

/// Only rank `r`'s state changes, besides what the action states of it.
pub open spec fn spec_others_same(pre: Group, post: Group, r: int) -> bool {
    &&& post.ranks.len() == pre.ranks.len()
    &&& post.applied.len() == pre.applied.len()
    &&& post.stamps.len() == pre.stamps.len()
    &&& post.read_at.len() == pre.read_at.len()
    &&& post.reads.len() == pre.reads.len()
    &&& forall|o: int|
        0 <= o < pre.ranks.len() && o != r ==> {
            &&& #[trigger] post.ranks[o] == pre.ranks[o]
            &&& post.applied[o] == pre.applied[o]
            &&& post.stamps[o] == pre.stamps[o]
            &&& post.read_at[o] == pre.read_at[o]
            &&& post.reads[o] == pre.reads[o]
        }
}

/// `Allocate(p, u)`'s half of the executor: the map of `unit` at `position` is handed.
pub open spec fn spec_hand_map(pre: Group, post: Group, position: Position, unit: Unit) -> bool {
    &&& post.tables == pre.tables.push(TableJob::Map { position, unit })
    &&& post.needs == pre.needs
    &&& post.sequencer == pre.sequencer
    &&& post.word == pre.word
    &&& spec_ranks_same(pre, post)
}

/// `Release(p)`'s half of the executor: the stamp of `position`, holding `unit`, is handed
/// behind the last batch handed.
pub open spec fn spec_hand_release(pre: Group, post: Group, position: Position, unit: Unit) -> bool {
    &&& post.tables == pre.tables.push(
        TableJob::Stamp { position, unit, after: pre.sequencer.last_view() },
    )
    &&& post.needs == pre.needs
    &&& post.sequencer == pre.sequencer
    &&& post.word == pre.word
    &&& spec_ranks_same(pre, post)
}

/// `Batch`: the sequencer draws the next number ([`Sequencer::hand`]), and the batch it numbers
/// is handed with `need`, how many of the table jobs handed it reads the tables behind; spent
/// numbers hand nothing.
pub open spec fn spec_hand_batch(pre: Group, post: Group, res: Option<BatchSeq>, need: int) -> bool {
    &&& Sequencer::spec_hand(pre.sequencer, post.sequencer, res)
    &&& match res {
        Some(_) => 0 <= need <= pre.tables.len() && post.needs == pre.needs.push(need),
        None => post.needs == pre.needs,
    }
    &&& post.tables == pre.tables
    &&& post.word == pre.word
    &&& spec_ranks_same(pre, post)
}

/// `Apply(r)`: rank `r` applies its next table job, which changes its table: the table jobs
/// replayed one further. A release is applied once the rank launched the last batch handed
/// before it, and takes the rank's last launched batch as its stamp ([`Rank::launched`]).
pub open spec fn spec_apply(pre: Group, post: Group, r: int) -> bool {
    &&& 0 <= r < pre.ranks.len()
    &&& pre.applied[r] < pre.tables.len()
    &&& post.tables == pre.tables
    &&& post.needs == pre.needs
    &&& post.sequencer == pre.sequencer
    &&& post.word == pre.word
    &&& spec_others_same(pre, post, r)
    &&& post.applied[r] == pre.applied[r] + 1
    &&& post.ranks[r] == pre.ranks[r]
    &&& post.reads[r] == pre.reads[r]
    &&& post.read_at[r] == pre.read_at[r]
    &&& match pre.tables[pre.applied[r]] {
        TableJob::Stamp { after, .. } => {
            &&& pre.ranks[r].launched_view() >= after
            &&& post.stamps[r] == pre.stamps[r].insert(
                pre.applied[r],
                pre.ranks[r].launched_view(),
            )
        },
        _ => post.stamps[r] == pre.stamps[r],
    }
}

/// `Launch(r)`: rank `r` launches the batch after the last it launched ([`Rank::launch`]), once
/// it applied the table job the batch reads the tables behind, reading its table.
pub open spec fn spec_launch(pre: Group, post: Group, r: int) -> bool {
    let seq = pre.ranks[r].launched_view() + 1;
    &&& 0 <= r < pre.ranks.len()
    &&& seq <= pre.sequencer.last_view()
    &&& pre.applied[r] >= pre.needs[seq - 1]
    &&& post.tables == pre.tables
    &&& post.needs == pre.needs
    &&& post.sequencer == pre.sequencer
    &&& post.word == pre.word
    &&& spec_others_same(pre, post, r)
    &&& post.applied[r] == pre.applied[r]
    &&& post.stamps[r] == pre.stamps[r]
    &&& Rank::spec_launch(pre.ranks[r], post.ranks[r], seq as BatchSeq, true)
    &&& post.reads[r] == pre.reads[r].insert(seq as BatchSeq, spec_table(pre, r))
    &&& post.read_at[r] == pre.read_at[r].insert(seq as BatchSeq, pre.applied[r])
}

/// `DeviceEnd(r, b, d)`: rank `r`'s open batch `seq` ends ([`Rank::end`]), and the rank states
/// `through` ended.
pub open spec fn spec_device_end(pre: Group, post: Group, r: int, seq: BatchSeq, through: BatchSeq) -> bool {
    &&& 0 <= r < pre.ranks.len()
    &&& Rank::spec_end(pre.ranks[r], post.ranks[r], seq, Some(through))
    &&& post.ranks[r].wf()
    &&& post.reads[r] == pre.reads[r].remove(seq)
    &&& post.applied[r] == pre.applied[r]
    &&& post.stamps[r] == pre.stamps[r]
    &&& post.read_at[r] == pre.read_at[r]
    &&& post.tables == pre.tables
    &&& post.needs == pre.needs
    &&& post.sequencer == pre.sequencer
    &&& post.word == pre.word
    &&& spec_others_same(pre, post, r)
}

/// `Report(r)`: rank `r` reports `seq`, at most what it stated ended (a report that arrives late,
/// or a process's word over its ranks, states less), and the word takes it ([`Watermark::report`]).
pub open spec fn spec_report(
    pre: Group,
    post: Group,
    r: usize,
    seq: BatchSeq,
    res: (bool, Option<BatchSeq>),
) -> bool {
    &&& r < pre.ranks.len()
    &&& seq <= pre.ranks[r as int].ended_view()
    &&& Watermark::spec_report(pre.word, post.word, r, seq, res)
    &&& post.word.wf()
    &&& post.tables == pre.tables
    &&& post.needs == pre.needs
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
        assert forall|n: BatchSeq|
            g.reads[r].dom().contains(n) <==> g.ranks[r].open_view().contains(n) by {
            assert(g.reads[r] == Map::<BatchSeq, Map<Position, Unit>>::empty());
            assert(g.ranks[r].open_view() == Seq::<BatchSeq>::empty());
        };
        assert(g.read_at[r] == Map::<BatchSeq, int>::empty());
        assert(spec_launched_inv(g, r));
        assert(spec_stamped_inv(g, r));
    };
}

/// A release rank `r` applied took, as its stamp, a batch between the last handed before the
/// release and the last the rank launched: the release merged over the ranks ([`merge`]) is
/// stamped at or above every batch handed before it.
pub proof fn lemma_stamp(g: Group, r: int, ji: int, position: Position, unit: Unit, after: BatchSeq)
    requires
        spec_group_inv(g),
        0 <= r < g.ranks.len(),
        0 <= ji < g.applied[r],
        g.tables[ji] == (TableJob::Stamp { position, unit, after }),
    ensures
        g.stamps[r].dom().contains(ji),
        after <= g.stamps[r][ji] <= g.ranks[r].launched_view(),
{
    assert(spec_rank_inv(g, r));
    assert(spec_stamped_inv(g, r));
}

/// X3 (`Completed`): the invariant implies the word lies below every running batch.
pub proof fn lemma_completed(g: Group)
    requires
        spec_group_inv(g),
    ensures
        spec_completed(g),
{
    assert forall|r: int, n: BatchSeq|
        0 <= r < g.ranks.len() && #[trigger] g.reads[r].dom().contains(n) implies n
        > g.word.word_view() by {
        assert(spec_rank_inv(g, r));
        let rank = g.ranks[r];
        assert(rank.open_view().contains(n));
        let i = choose|i: int| 0 <= i < rank.open_view().len() && rank.open_view()[i] == n;
        assert(rank.ended_view() < rank.open_view()[i]);
        assert(g.word.word_view() <= g.word.ended_view()[r]);
    };
}

/// A table job handed keeps every rank's agreement: no rank applied it yet.
proof fn lemma_handed(pre: Group, post: Group, job: TableJob)
    requires
        spec_group_inv(pre),
        post.tables == pre.tables.push(job),
        post.needs == pre.needs,
        post.sequencer == pre.sequencer,
        post.word == pre.word,
        spec_ranks_same(pre, post),
    ensures
        spec_group_inv(post),
{
    assert forall|i: int| 0 <= i < post.needs.len() implies 0 <= #[trigger] post.needs[i]
        <= post.tables.len() by {
        assert(0 <= pre.needs[i] <= pre.tables.len());
    };
    assert forall|r: int| 0 <= r < post.ranks.len() implies #[trigger] spec_rank_inv(post, r) by {
        assert(spec_rank_inv(pre, r));
        assert(spec_launched_inv(pre, r));
        assert(spec_stamped_inv(pre, r));
        assert(spec_launched_inv(post, r)) by {
            assert forall|n: BatchSeq| #[trigger]
                post.reads[r].dom().contains(n) implies post.read_at[r].dom().contains(n)
                && post.reads[r][n] == spec_replay_table(post.tables, post.read_at[r][n]) by {
                assert(pre.reads[r].dom().contains(n));
                assert(pre.read_at[r].dom().contains(n));
                lemma_replay_table_push(pre.tables, job, pre.read_at[r][n]);
            };
        };
        assert(spec_stamped_inv(post, r)) by {
            assert forall|ji: int| 0 <= ji < post.applied[r] implies post.tables[ji]
                == pre.tables[ji] by {};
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
    lemma_handed(pre, post, TableJob::Map { position, unit });
}

/// `Release`'s stamp handed keeps the invariant.
pub proof fn lemma_hand_release(pre: Group, post: Group, position: Position, unit: Unit)
    requires
        spec_group_inv(pre),
        spec_hand_release(pre, post, position, unit),
    ensures
        spec_group_inv(post),
{
    lemma_handed(
        pre,
        post,
        TableJob::Stamp { position, unit, after: pre.sequencer.last_view() },
    );
}

/// `Batch` keeps the invariant.
pub proof fn lemma_hand_batch(pre: Group, post: Group, res: Option<BatchSeq>, need: int)
    requires
        spec_group_inv(pre),
        spec_hand_batch(pre, post, res, need),
    ensures
        spec_group_inv(post),
{
    assert forall|i: int| 0 <= i < post.needs.len() implies 0 <= #[trigger] post.needs[i]
        <= post.tables.len() by {
        if i < pre.needs.len() {
            assert(post.needs[i] == pre.needs[i]);
        }
    };
    assert forall|r: int| 0 <= r < post.ranks.len() implies #[trigger] spec_rank_inv(post, r) by {
        assert(spec_rank_inv(pre, r));
        assert(spec_launched_inv(pre, r));
        assert(spec_stamped_inv(pre, r));
        assert(spec_launched_inv(post, r)) by {
            assert forall|n: BatchSeq| #[trigger]
                post.read_at[r].dom().contains(n) implies post.needs[n - 1] <= post.read_at[r][n]
                <= post.applied[r] by {
                assert(pre.read_at[r].dom().contains(n));
                assert(1 <= n <= pre.ranks[r].launched_view());
                assert(post.needs[n - 1] == pre.needs[n - 1]);
            };
        };
        assert(spec_stamped_inv(post, r));
    };
}

/// `Apply(r)` keeps the invariant.
pub proof fn lemma_apply(pre: Group, post: Group, r: int)
    requires
        spec_group_inv(pre),
        spec_apply(pre, post, r),
    ensures
        spec_group_inv(post),
{
    let at = pre.applied[r];
    assert(spec_rank_inv(pre, r));
    assert(spec_launched_inv(pre, r));
    assert(spec_stamped_inv(pre, r));
    assert(spec_rank_inv(post, r)) by {
        assert(spec_launched_inv(post, r));
        assert(spec_stamped_inv(post, r)) by {
            let rank = post.ranks[r];
            let stamps = post.stamps[r];
            let read_at = post.read_at[r];
            assert forall|ji: int| 0 <= ji < post.applied[r] implies match #[trigger] post.tables[ji] {
                TableJob::Stamp { after, .. } => stamps.dom().contains(ji) && after <= stamps[ji]
                    <= rank.launched_view(),
                _ => true,
            } by {
                if ji < at {
                    assert(match pre.tables[ji] {
                        TableJob::Stamp { after, .. } => pre.stamps[r].dom().contains(ji) && after
                            <= pre.stamps[r][ji] <= pre.ranks[r].launched_view(),
                        _ => true,
                    });
                }
            };
            assert forall|ji: int, n: BatchSeq|
                #![trigger post.tables[ji], read_at.dom().contains(n)]
                0 <= ji < post.applied[r] && read_at.dom().contains(n) implies match post.tables[ji] {
                    TableJob::Stamp { after, .. } => if read_at[n] <= ji {
                        n <= stamps[ji]
                    } else {
                        n > after
                    },
                    _ => true,
                } by {
                if ji < at {
                    assert(pre.read_at[r].dom().contains(n));
                    assert(match pre.tables[ji] {
                        TableJob::Stamp { after, .. } => if pre.read_at[r][n] <= ji {
                            n <= pre.stamps[r][ji]
                        } else {
                            n > after
                        },
                        _ => true,
                    });
                } else {
                    // The release applied now: every batch the rank launched read before it,
                    // and lies at or below the rank's last launched batch, its stamp.
                    assert(pre.read_at[r].dom().contains(n));
                    assert(1 <= n <= pre.ranks[r].launched_view());
                    assert(pre.read_at[r][n] <= at);
                }
            };
        };
    };
    assert forall|o: int| 0 <= o < post.ranks.len() implies #[trigger] spec_rank_inv(post, o) by {
        if o != r {
            assert(spec_rank_inv(pre, o));
            assert(spec_launched_inv(pre, o));
            assert(spec_stamped_inv(pre, o));
            assert(spec_launched_inv(post, o));
            assert(spec_stamped_inv(post, o));
        }
    };
}

/// `Launch(r)` keeps the invariant.
pub proof fn lemma_launch(pre: Group, post: Group, r: int)
    requires
        spec_group_inv(pre),
        spec_launch(pre, post, r),
    ensures
        spec_group_inv(post),
{
    let at = pre.applied[r];
    let seq = (pre.ranks[r].launched_view() + 1) as BatchSeq;
    assert(spec_rank_inv(pre, r));
    assert(spec_launched_inv(pre, r));
    assert(spec_stamped_inv(pre, r));
    assert(spec_rank_inv(post, r)) by {
        let rank = post.ranks[r];
        let pre_rank = pre.ranks[r];
        let open = rank.open_view();
        let pre_open = pre_rank.open_view();
        assert(open == pre_open.push(seq));
        assert(rank.wf()) by {
            assert forall|i: int, j: int| 0 <= i < j < open.len() implies open[i] < open[j] by {
                if j == open.len() - 1 {
                    assert(open[i] == pre_open[i]);
                } else {
                    assert(open[i] == pre_open[i] && open[j] == pre_open[j]);
                }
            };
            assert forall|i: int| 0 <= i < open.len() implies rank.ended_view() < #[trigger] open[i]
                <= rank.launched_view() by {
                if i < open.len() - 1 {
                    assert(open[i] == pre_open[i]);
                }
            };
        };
        assert forall|n: BatchSeq| post.reads[r].dom().contains(n) <==> open.contains(n) by {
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
        assert(spec_launched_inv(post, r)) by {
            let read_at = post.read_at[r];
            assert forall|n: BatchSeq| #[trigger]
                read_at.dom().contains(n) <==> 1 <= n <= rank.launched_view() by {
                if n != seq {
                    assert(pre.read_at[r].dom().contains(n) <==> 1 <= n
                        <= pre_rank.launched_view());
                }
            };
            assert forall|n: BatchSeq| #[trigger]
                read_at.dom().contains(n) implies post.needs[n - 1] <= read_at[n]
                <= post.applied[r] by {
                if n != seq {
                    assert(pre.read_at[r].dom().contains(n));
                }
            };
            assert forall|n: BatchSeq| #[trigger]
                post.reads[r].dom().contains(n) implies read_at.dom().contains(n)
                && post.reads[r][n] == spec_replay_table(post.tables, read_at[n]) by {
                if n != seq {
                    assert(pre.reads[r].dom().contains(n));
                    assert(pre.read_at[r].dom().contains(n));
                }
            };
        };
        assert(spec_stamped_inv(post, r)) by {
            let stamps = post.stamps[r];
            let read_at = post.read_at[r];
            assert forall|ji: int| 0 <= ji < post.applied[r] implies match #[trigger] post.tables[ji] {
                TableJob::Stamp { after, .. } => stamps.dom().contains(ji) && after <= stamps[ji]
                    <= rank.launched_view(),
                _ => true,
            } by {
                assert(match pre.tables[ji] {
                    TableJob::Stamp { after, .. } => pre.stamps[r].dom().contains(ji) && after
                        <= pre.stamps[r][ji] <= pre_rank.launched_view(),
                    _ => true,
                });
            };
            assert forall|ji: int, n: BatchSeq|
                #![trigger post.tables[ji], read_at.dom().contains(n)]
                0 <= ji < post.applied[r] && read_at.dom().contains(n) implies match post.tables[ji] {
                    TableJob::Stamp { after, .. } => if read_at[n] <= ji {
                        n <= stamps[ji]
                    } else {
                        n > after
                    },
                    _ => true,
                } by {
                if n != seq {
                    assert(pre.read_at[r].dom().contains(n));
                    assert(match pre.tables[ji] {
                        TableJob::Stamp { after, .. } => if pre.read_at[r][n] <= ji {
                            n <= pre.stamps[r][ji]
                        } else {
                            n > after
                        },
                        _ => true,
                    });
                } else {
                    // The batch launched now reads behind every release the rank applied, each
                    // applied once the rank launched the last batch handed before it.
                    assert(read_at[n] == at);
                    assert(match pre.tables[ji] {
                        TableJob::Stamp { after, .. } => pre.stamps[r].dom().contains(ji) && after
                            <= pre.stamps[r][ji] <= pre_rank.launched_view(),
                        _ => true,
                    });
                }
            };
        };
    };
    assert forall|o: int| 0 <= o < post.ranks.len() implies #[trigger] spec_rank_inv(post, o) by {
        if o != r {
            assert(spec_rank_inv(pre, o));
            assert(spec_launched_inv(pre, o));
            assert(spec_stamped_inv(pre, o));
            assert(spec_launched_inv(post, o));
            assert(spec_stamped_inv(post, o));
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
    assert(spec_launched_inv(pre, r));
    assert(spec_stamped_inv(pre, r));
    assert(spec_rank_inv(post, r)) by {
        assert(spec_launched_inv(post, r)) by {
            assert forall|n: BatchSeq| #[trigger]
                post.reads[r].dom().contains(n) implies post.read_at[r].dom().contains(n)
                && post.reads[r][n] == spec_replay_table(post.tables, post.read_at[r][n]) by {
                assert(pre.reads[r].dom().contains(n));
            };
        };
        assert(spec_stamped_inv(post, r));
    };
    assert forall|o: int| 0 <= o < post.ranks.len() implies #[trigger] spec_rank_inv(post, o) by {
        if o != r {
            assert(spec_rank_inv(pre, o));
            assert(spec_launched_inv(pre, o));
            assert(spec_stamped_inv(pre, o));
            assert(spec_launched_inv(post, o));
            assert(spec_stamped_inv(post, o));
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
        assert(spec_launched_inv(pre, o));
        assert(spec_stamped_inv(pre, o));
        if o == r as int {
            assert(pre.word.ended_view()[o] <= pre.ranks[o].ended_view());
        } else {
            assert(post.word.ended_view()[o] == pre.word.ended_view()[o]);
        }
        assert(spec_launched_inv(post, o));
        assert(spec_stamped_inv(post, o));
    };
}

} // verus!
