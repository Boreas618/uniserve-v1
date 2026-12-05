//! The executor's safety theorems over its composition: X1 (`Mapped`), X2 (`Stamped`), X3
//! (`Completed` and `Rising`) and X4 (`Isolated`) of `KvExecutor.tla`, stated of the group and
//! of the buffer pool's view of the stamped releases it hands on.

// The executor's imports, types and specification.
use super::*;

verus! {

/// The composition beside the buffer pool's state that `KvExecutor.tla` couples it with.
pub ghost struct PoolGroup {
    pub group: Group,
    /// The pool's free units (`free`).
    pub free: Set<Unit>,
    /// The pool's entry of each position (`owner`).
    pub owner: Map<Position, Unit>,
    /// The positions whose release was handed and not yet taken by the pool.
    pub releasing: Set<Position>,
    /// The stamped releases submitted to the pool: `(position, unit, stamp, index of the stamp's
    /// job in the log)`.
    pub pending: Set<(Position, Unit, BatchSeq, int)>,
}

/// X1 (`Mapped`, A1): every rank's table maps a position only to the unit the pool owns for it.
pub open spec fn spec_x1_mapped(s: PoolGroup) -> bool {
    forall|r: int, p: Position|
        0 <= r < s.group.ranks.len() && #[trigger] spec_table(s.group, r).dom().contains(p) ==>
            s.owner.dom().contains(p) && s.owner[p] == spec_table(s.group, r)[p]
}

/// X2 (`Stamped`, A2): a submitted release's stamp is at or above every running batch, on any
/// rank, that reads the entry it names.
pub open spec fn spec_x2_stamped(s: PoolGroup) -> bool {
    forall|q: (Position, Unit, BatchSeq, int), r: int, n: BatchSeq|
        #![trigger s.pending.contains(q), s.group.reads[r].dom().contains(n)]
        s.pending.contains(q)
        && 0 <= r < s.group.ranks.len()
        && s.group.reads[r].dom().contains(n)
        && s.group.reads[r][n].dom().contains(q.0)
        && s.group.reads[r][n][q.0] == q.1 ==>
            n <= q.2
}

/// X4 (`Isolated`, A4): every running batch on every rank reads only units that are not free
/// and that the pool owns for the positions it reads them at.
pub open spec fn spec_x4_isolated(s: PoolGroup) -> bool {
    forall|r: int, n: BatchSeq, p: Position|
        0 <= r < s.group.ranks.len()
        && s.group.reads[r].dom().contains(n)
        && #[trigger] s.group.reads[r][n].dom().contains(p) ==> {
            let u = s.group.reads[r][n][p];
            !s.free.contains(u) && s.owner.dom().contains(p) && s.owner[p] == u
        }
}

/// The pool-coupled invariant of `KvExecutor.tla`.
pub open spec fn spec_pool_inv(s: PoolGroup) -> bool {
    let jobs = s.group.jobs;
    &&& spec_group_inv(s.group)
    // The pool's free and owned units are disjoint, and no unit is owned twice.
    &&& forall|p: Position| s.owner.dom().contains(p) ==> !s.free.contains(s.owner[p])
    &&& forall|p1: Position, p2: Position|
        s.owner.dom().contains(p1) && s.owner.dom().contains(p2) && p1 != p2 ==>
            s.owner[p1] != s.owner[p2]
    // Releasing positions are owned.
    &&& forall|p: Position| s.releasing.contains(p) ==> s.owner.dom().contains(p)
    // Every submitted release came from a stamp job every rank passed, of an owned releasing
    // position, stamped with the batches before its job, and no map of the position follows it.
    &&& forall|q: (Position, Unit, BatchSeq, int)| s.pending.contains(q) ==> {
        let (p, u, st, ji) = q;
        &&& 0 <= ji < jobs.len()
        &&& s.releasing.contains(p)
        &&& s.owner.dom().contains(p) && s.owner[p] == u
        &&& st as int == spec_batches_before(jobs, ji)
        &&& jobs[ji] == (Job::Stamp { position: p, unit: u })
        &&& forall|r: int| 0 <= r < s.group.ranks.len() ==> s.group.at[r] > ji
        &&& forall|j: int| ji < j < jobs.len() ==>
            match #[trigger] jobs[j] {
                Job::Map { position, .. } => position != p,
                _ => true,
            }
    }
    &&& spec_x1_mapped(s)
    &&& spec_x2_stamped(s)
    &&& spec_completed(s.group)
    &&& spec_x4_isolated(s)
}

/// If `jobs[ji]` stamps `p` and no map of `p` follows it before `k`, the table replayed to `k`
/// does not map `p`.
proof fn lemma_replay_absent_after_stamp(jobs: Seq<Job>, ji: int, k: int, p: Position)
    requires
        0 <= ji < k <= jobs.len(),
        match jobs[ji] {
            Job::Stamp { position, .. } => position == p,
            _ => false,
        },
        forall|j: int| ji < j < k ==>
            match #[trigger] jobs[j] {
                Job::Map { position, .. } => position != p,
                _ => true,
            },
    ensures
        !spec_replay_table(jobs, k).dom().contains(p),
    decreases k - ji,
{
    if k > ji + 1 {
        lemma_replay_absent_after_stamp(jobs, ji, k - 1, p);
    }
}

/// The pool's take of a stamped release `q` once the word reached its stamp (`Take(q)`, R3)
/// keeps X1 to X4: every rank removed the entry and no map of it followed (X1), and any batch
/// still reading it would lie at or below the stamp (X2) and above the word (X3) at once (X4).
pub proof fn lemma_take(pre: PoolGroup, post: PoolGroup, q: (Position, Unit, BatchSeq, int))
    requires
        spec_pool_inv(pre),
        pre.pending.contains(q),
        pre.group.word.word_view() >= q.2,
        post.group == pre.group,
        post.pending =~= pre.pending.remove(q),
        post.owner =~= pre.owner.remove(q.0),
        post.free =~= pre.free.insert(q.1),
        post.releasing =~= pre.releasing.remove(q.0),
    ensures
        spec_x1_mapped(post),
        spec_x2_stamped(post),
        spec_completed(post.group),
        spec_x4_isolated(post),
{
    let (p, u, st, ji) = q;
    let g = pre.group;
    let jobs = g.jobs;
    assert(spec_x1_mapped(post)) by {
        assert forall|r: int, pos: Position|
            0 <= r < g.ranks.len() && #[trigger] spec_table(g, r).dom().contains(pos) implies
                post.owner.dom().contains(pos) && post.owner[pos] == spec_table(g, r)[pos] by {
            if pos == p {
                assert(spec_rank_inv(g, r));
                lemma_replay_absent_after_stamp(jobs, ji, g.at[r], p);
                assert(false);
            }
        };
    };
    assert(spec_x4_isolated(post)) by {
        assert forall|r: int, n: BatchSeq, pos: Position|
            0 <= r < g.ranks.len()
            && g.reads[r].dom().contains(n)
            && #[trigger] g.reads[r][n].dom().contains(pos) implies {
                let unit = g.reads[r][n][pos];
                !post.free.contains(unit) && post.owner.dom().contains(pos) && post.owner[pos] == unit
            } by {
            let unit = g.reads[r][n][pos];
            assert(pre.owner.dom().contains(pos) && pre.owner[pos] == unit);
            if pos == p {
                // A batch reading the released entry lies at or below its stamp (X2) and above
                // the word (X3), which reached the stamp.
                assert(n <= st);
                assert(n > g.word.word_view());
                assert(false);
            } else {
                assert(unit != u);
            }
        };
    };
}

/// A rank taking stamp job `ji` (its next job) stamps the release with the batches before it
/// ([`lemma_stamp`]), which is at or above every running batch, on any rank, that reads the
/// released entry, provided no map of the position follows the stamp: X2 for the release the
/// stamps merge into.
pub proof fn lemma_stamped(g: Group, ji: int, p: Position, u: Unit)
    requires
        spec_group_inv(g),
        0 <= ji < g.jobs.len(),
        g.jobs[ji] == (Job::Stamp { position: p, unit: u }),
        forall|j: int| ji < j < g.jobs.len() ==>
            match #[trigger] g.jobs[j] {
                Job::Map { position, .. } => position != p,
                _ => true,
            },
    ensures
        forall|r: int, n: BatchSeq|
            0 <= r < g.ranks.len()
            && #[trigger] g.reads[r].dom().contains(n)
            && g.reads[r][n].dom().contains(p)
            && g.reads[r][n][p] == u ==>
                n <= spec_batches_before(g.jobs, ji),
{
    let jobs = g.jobs;
    assert forall|r: int, n: BatchSeq|
        0 <= r < g.ranks.len()
        && #[trigger] g.reads[r].dom().contains(n)
        && g.reads[r][n].dom().contains(p)
        && g.reads[r][n][p] == u implies n <= spec_batches_before(jobs, ji) by {
        assert(spec_rank_inv(g, r));
        let bj = choose|bj: int|
            0 <= bj < g.at[r]
            && jobs[bj] == (Job::Batch { seq: n })
            && g.reads[r][n] == spec_replay_table(jobs, bj);
        if bj > ji {
            lemma_replay_absent_after_stamp(jobs, ji, bj, p);
            assert(false);
        } else {
            assert(bj != ji);
            assert(n as int == spec_batches_before(jobs, bj) + 1);
            assert(spec_batches_before(jobs, bj + 1) == spec_batches_before(jobs, bj) + 1);
            lemma_batches_before_mono(jobs, bj + 1, ji);
        }
    };
}

} // verus!
