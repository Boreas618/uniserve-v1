//! The executor's safety theorems: X1 (`Mapped`), X2 (`Stamped`), X3 (`Completed` and `Rising`)
//! and X4 (`Isolated`) of `KvExecutor.tla`, stated of the executor's state and of the buffer
//! pool's view of the stamped releases it hands on.

// The executor's imports, types and specification.
use super::*;

verus! {

/// Unconditional X3 (`Completed`): `Executor::inv` implies every running batch on every rank
/// has sequence number strictly greater than `word`.
pub proof fn lemma_exec_inv_implies_x3_completed(e: Executor)
    requires
        e.inv(),
    ensures
        e.spec_x3_completed(),
{
    assert forall|r: int, k: int|
        0 <= r < e.spec_rank_count()
        && 0 <= k < e.spec_rank_running(r).len()
        implies e.spec_rank_running(r)[k].0 > e.spec_word()
    by {
        assert(e.spec_rank_wf(r));
        let rk = e.ranks@[r];
        assert(e.word <= rk.ended);
        assert(rk.ended <= rk.done);
        assert(rk.done < rk.running.view()[k].0);
    };
}

/// Unconditional X3 (`Rising`): every step of `Executor` leaves `word` monotonically non-decreasing.
pub proof fn lemma_exec_step_implies_x3_rising(pre: Executor, post: Executor, input: ExecutorInput)
    requires
        pre.inv(),
        Executor::spec_exec_next(pre, post, input),
    ensures
        post.spec_word() >= pre.spec_word(),
{
}

/// Full `KvExecutor.tla` pool-coupled ghost state proving X1 (`Mapped`), X2 (`Stamped`),
/// X3 (`Completed` & `Rising`), and X4 (`Isolated`) across all executor + buffer-pool steps.
pub ghost struct PoolExecState {
    pub exec: Executor,
    /// Pool's currently free units (`free`).
    pub free: Set<Unit>,
    /// Pool's current position ownership (`owner`).
    pub owner: Map<Position, Unit>,
    /// Positions whose release was handed to the executor and not yet taken by the pool.
    pub releasing: Set<Position>,
    /// Pending stamped releases submitted to the pool `(position, unit, stamp, job_index)`.
    pub pending: Set<(Position, Unit, BatchSeq, int)>,
    /// Stamp job indices already submitted to `pending`.
    pub sent_jobs: Set<int>,
}

/// X1 (`Mapped` in `ExecutorSafety.tla`, A1): every rank's table maps a position only to the
/// unit the pool currently owns for that position.
pub open spec fn spec_x1_mapped(s: PoolExecState) -> bool {
    forall|r: int, p: Position|
        0 <= r < s.exec.spec_rank_count()
        && #[trigger] s.exec.spec_rank_table(r).dom().contains(p) ==>
            s.owner.dom().contains(p) && s.owner[p] == s.exec.spec_rank_table(r)[p]
}

/// X2 (`Stamped` in `ExecutorSafety.tla`, A2): every submitted stamped release's stamp is
/// `>=` every running batch on any rank that addresses `(q.p, q.u)`.
pub open spec fn spec_x2_stamped(s: PoolExecState) -> bool {
    forall|q: (Position, Unit, BatchSeq, int), r: int, k: int|
        s.pending.contains(q)
        && 0 <= r < s.exec.spec_rank_count()
        && 0 <= k < s.exec.spec_rank_running(r).len()
        && s.exec.spec_rank_running(r)[k].1.dom().contains(q.0)
        && s.exec.spec_rank_running(r)[k].1[q.0] == q.1 ==>
            s.exec.spec_rank_running(r)[k].0 <= q.2
}

/// X4 (`Isolated` in `ExecutorSafety.tla`, A4): every running batch on every rank reads/writes
/// only units that are NOT free and that the pool currently owns for those exact positions.
pub open spec fn spec_x4_isolated(s: PoolExecState) -> bool {
    forall|r: int, k: int, p: Position|
        0 <= r < s.exec.spec_rank_count()
        && 0 <= k < s.exec.spec_rank_running(r).len()
        && s.exec.spec_rank_running(r)[k].1.dom().contains(p) ==> {
            let u = s.exec.spec_rank_running(r)[k].1[p];
            !s.free.contains(u) && s.owner.dom().contains(p) && s.owner[p] == u
        }
}

/// Combined inductive invariant for the pool-coupled `KvExecutor.tla` protocol.
pub open spec fn spec_pool_exec_inv(s: PoolExecState) -> bool {
    let jobs = s.exec.spec_jobs();
    &&& s.exec.inv()
    // Disjointness of pool free units and owned units.
    &&& forall|p: Position| s.owner.dom().contains(p) ==> !s.free.contains(s.owner[p])
    &&& forall|p1: Position, p2: Position|
        s.owner.dom().contains(p1) && s.owner.dom().contains(p2) && p1 != p2 ==>
            s.owner[p1] != s.owner[p2]
    // Releasing positions are owned.
    &&& forall|p: Position| s.releasing.contains(p) ==> s.owner.dom().contains(p)
    // Replaying the full job log matches `owner` minus positions currently `releasing`.
    &&& forall|p: Position| spec_replay_table(jobs, jobs.len() as int).dom().contains(p) <==>
        (s.owner.dom().contains(p) && !s.releasing.contains(p))
    &&& forall|p: Position| spec_replay_table(jobs, jobs.len() as int).dom().contains(p) ==>
        spec_replay_table(jobs, jobs.len() as int)[p] == s.owner[p]
    // Every `pending` release came from a `Stamp` job `ji` already passed by every rank,
    // with `p in releasing`, `owner[p] == u`, `stamp == spec_batches_before(jobs, ji)`,
    // and NO `Map` job for `p` appears after `ji` in `jobs`.
    &&& forall|q: (Position, Unit, BatchSeq, int)| s.pending.contains(q) ==> {
        let (p, u, st, ji) = q;
        &&& 0 <= ji < jobs.len()
        &&& s.releasing.contains(p)
        &&& s.owner.dom().contains(p) && s.owner[p] == u
        &&& st as int == spec_batches_before(jobs, ji)
        &&& (exists|id: StampId| jobs[ji] == (ExecutorJob::Stamp { id, position: p, unit: u }))
        &&& forall|r: int| 0 <= r < s.exec.spec_rank_count() ==> s.exec.spec_rank_at(r) > ji
        &&& forall|j: int| ji < j < jobs.len() ==>
            match #[trigger] jobs[j] {
                ExecutorJob::Map { position,.. } => position != p,
                _ => true,
            }
    }
    // Safety properties carried inductively.
    &&& spec_x1_mapped(s)
    &&& spec_x2_stamped(s)
    &&& s.exec.spec_x3_completed()
    &&& spec_x4_isolated(s)
}

/// Replay helper: if `jobs[ji]` stamps `p` and no `Map { position: p,.. }` occurs in `(ji, k)`,
/// then `p` is absent from `spec_replay_table(jobs, k)`.
proof fn lemma_replay_absent_after_stamp(
    jobs: Seq<ExecutorJob>,
    ji: int,
    k: int,
    p: Position,
)
    requires
        0 <= ji < k <= jobs.len(),
        match jobs[ji] {
            ExecutorJob::Stamp { position,.. } => position == p,
            _ => false,
        },
        forall|j: int| ji < j < k ==>
            match #[trigger] jobs[j] {
                ExecutorJob::Map { position,.. } => position != p,
                _ => true,
            },
    ensures
        !spec_replay_table(jobs, k).dom().contains(p),
    decreases k - ji,
{
    if k == ji + 1 {
        assert(!spec_replay_table(jobs, ji + 1).dom().contains(p));
    } else {
        lemma_replay_table_push_step(jobs, ji, k - 1, p);
        lemma_replay_absent_after_stamp(jobs, ji, k - 1, p);
    }
}

proof fn lemma_replay_table_push_step(jobs: Seq<ExecutorJob>, ji: int, k: int, p: Position)
    requires
        0 <= ji < k < jobs.len(),
        match jobs[k] {
            ExecutorJob::Map { position,.. } => position != p,
            _ => true,
        },
    ensures
        !spec_replay_table(jobs, k).dom().contains(p) ==>
            !spec_replay_table(jobs, k + 1).dom().contains(p),
{
}

/// Key safety theorem of `KvExecutor.tla`: when the pool executes `Take(q)` after `word >= q.s`,
/// X1 (`Mapped`), X2 (`Stamped`), X3 (`Completed`), and X4 (`Isolated`) are ALL preserved!
pub proof fn lemma_exec_pool_take_preserves_safety(
    pre: PoolExecState,
    post: PoolExecState,
    q: (Position, Unit, BatchSeq, int),
)
    requires
        spec_pool_exec_inv(pre),
        pre.pending.contains(q),
        pre.exec.spec_word() >= q.2,
        post.exec == pre.exec,
        post.pending =~= pre.pending.remove(q),
        post.owner =~= pre.owner.remove(q.0),
        post.free =~= pre.free.insert(q.1),
        post.releasing =~= pre.releasing.remove(q.0),
        post.sent_jobs =~= pre.sent_jobs,
    ensures
        spec_x1_mapped(post),
        spec_x2_stamped(post),
        post.exec.spec_x3_completed(),
        spec_x4_isolated(post),
{
    let (p, u, st, ji) = q;
    let jobs = pre.exec.spec_jobs();
    // 1. Prove X1 (`Mapped`): no rank currently maps `p`, because every rank passed `ji`
    //    (where `p` was removed) and no `Map` for `p` appeared after `ji`.
    assert(spec_x1_mapped(post)) by {
        assert forall|r: int, pos: Position|
            0 <= r < post.exec.spec_rank_count()
            && post.exec.spec_rank_table(r).dom().contains(pos)
            implies post.owner.dom().contains(pos) && post.owner[pos] == post.exec.spec_rank_table(r)[pos]
        by {
            if pos == p {
                assert(pre.exec.spec_rank_wf(r));
                assert(pre.pending.contains(q));
                let at_r = pre.exec.spec_rank_at(r);
                assert(ji < at_r <= jobs.len());
                lemma_replay_absent_after_stamp(jobs, ji, at_r, p);
                assert(pre.exec.spec_rank_table(r) =~= spec_replay_table(jobs, at_r));
                assert(false);
            } else {
                assert(pre.exec.spec_rank_table(r).dom().contains(pos));
                assert(pre.owner.dom().contains(pos) && pre.owner[pos] == pre.exec.spec_rank_table(r)[pos]);
            }
        };
    };
    // 2. Prove X2 (`Stamped`): `post.pending` is a subset of `pre.pending` and `exec` is unchanged.
    assert(spec_x2_stamped(post));
    // 3. Prove X3 (`Completed`): `exec` is unchanged.
    assert(post.exec.spec_x3_completed());
    // 4. Prove X4 (`Isolated`): NO running batch on ANY rank reads `(p, u)` or uses `u`, because
    //    by X2 any batch reading `(p, u)` has `seq <= st`, while by X3 every running batch has
    //    `seq > word >= st`, contradiction! And by owner injectivity no other position maps to `u`.
    assert(spec_x4_isolated(post)) by {
        assert forall|r: int, k: int, pos: Position|
            0 <= r < post.exec.spec_rank_count()
            && 0 <= k < post.exec.spec_rank_running(r).len()
            && post.exec.spec_rank_running(r)[k].1.dom().contains(pos)
            implies {
                let unit = post.exec.spec_rank_running(r)[k].1[pos];
                !post.free.contains(unit) && post.owner.dom().contains(pos) && post.owner[pos] == unit
            }
        by {
            let b = pre.exec.spec_rank_running(r)[k];
            let unit = b.1[pos];
            // By `pre` X4, `pre.owner[pos] == unit` and `!pre.free.contains(unit)`.
            assert(pre.owner.dom().contains(pos) && pre.owner[pos] == unit);
            assert(!pre.free.contains(unit));
            if pos == p {
                // Then `unit == pre.owner[p] == u`, so `b` reads `(p, u)`.
                // By X2: `b.0 <= st`. By X3: `b.0 > word >= st`. Contradiction!
                assert(unit == u);
                assert(b.0 <= st);
                assert(b.0 > pre.exec.spec_word());
                assert(false);
            } else {
                // `pos != p`, so by owner injectivity `unit == pre.owner[pos] != pre.owner[p] == u`.
                assert(unit != u);
                assert(!post.free.contains(unit));
                assert(post.owner.dom().contains(pos) && post.owner[pos] == unit);
            }
        };
    };
}

/// Proves that `RankStep` stamping a release job at `ji` produces a stamp `s == spec_batches_before(jobs, ji)`
/// that satisfies X2 (`Stamped`) against every currently running batch on every rank!
pub proof fn lemma_exec_stamp_satisfies_x2(
    e: Executor,
    ji: int,
    p: Position,
    u: Unit,
)
    requires
        e.inv(),
        0 <= ji < e.spec_jobs().len(),
        exists|id: StampId| e.spec_jobs()[ji] == (ExecutorJob::Stamp { id, position: p, unit: u }),
        forall|j: int| ji < j < e.spec_jobs().len() ==>
            match #[trigger] e.spec_jobs()[j] {
                ExecutorJob::Map { position,.. } => position != p,
                _ => true,
            },
    ensures
        forall|r: int, k: int|
            0 <= r < e.spec_rank_count()
            && 0 <= k < e.spec_rank_running(r).len()
            && e.spec_rank_running(r)[k].1.dom().contains(p)
            && e.spec_rank_running(r)[k].1[p] == u ==>
                e.spec_rank_running(r)[k].0 <= spec_batches_before(e.spec_jobs(), ji),
{
    let jobs = e.spec_jobs();
    assert forall|r: int, k: int|
        0 <= r < e.spec_rank_count()
        && 0 <= k < e.spec_rank_running(r).len()
        && e.spec_rank_running(r)[k].1.dom().contains(p)
        && e.spec_rank_running(r)[k].1[p] == u
        implies e.spec_rank_running(r)[k].0 <= spec_batches_before(jobs, ji)
    by {
        assert(e.spec_rank_wf(r));
        let rk = e.ranks@[r];
        let rv = rk.running.view();
        let b = rv[k];
        assert(rv[k] == b);
        let bj = choose|bj: int|
            0 <= bj < rk.at as int
            && jobs[bj] == (ExecutorJob::Batch { seq: b.0 })
            && spec_table_map(b.1@) == spec_replay_table(jobs, bj);
        if bj > ji {
            lemma_replay_absent_after_stamp(jobs, ji, bj, p);
            assert(!spec_table_map(b.1@).dom().contains(p));
            assert(false);
        } else {
            // `bj < ji` (cannot equal `ji` since `jobs[ji]` is `Stamp` and `jobs[bj]` is `Batch`).
            assert(bj < ji);
            assert(b.0 as int == spec_batches_before(jobs, bj) + 1);
            assert(spec_batches_before(jobs, bj + 1) == spec_batches_before(jobs, bj) + 1);
            lemma_batches_before_mono(jobs, bj + 1, ji);
            assert(b.0 as int <= spec_batches_before(jobs, ji));
        }
    };
}

} // verus!
