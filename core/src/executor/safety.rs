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
    /// job among the table jobs)`.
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

/// Whether `job` is the release of `position`, holding `unit`.
pub open spec fn spec_stamps(job: TableJob, p: Position, u: Unit) -> bool {
    match job {
        TableJob::Stamp { position, unit, .. } => position == p && unit == u,
        _ => false,
    }
}

/// The pool-coupled invariant of `KvExecutor.tla`.
pub open spec fn spec_pool_inv(s: PoolGroup) -> bool {
    let tables = s.group.tables;
    &&& spec_group_inv(s.group)
    // The pool's free and owned units are disjoint, and no unit is owned twice.
    &&& forall|p: Position| s.owner.dom().contains(p) ==> !s.free.contains(s.owner[p])
    &&& forall|p1: Position, p2: Position|
        s.owner.dom().contains(p1) && s.owner.dom().contains(p2) && p1 != p2 ==>
            s.owner[p1] != s.owner[p2]
    // Releasing positions are owned.
    &&& forall|p: Position| s.releasing.contains(p) ==> s.owner.dom().contains(p)
    // Every submitted release came from a stamp job every rank applied, of an owned releasing
    // position, stamped at or above the stamp every rank gave it (their largest), and no map of
    // the position follows it.
    &&& forall|q: (Position, Unit, BatchSeq, int)| s.pending.contains(q) ==> {
        let (p, u, st, ji) = q;
        &&& 0 <= ji < tables.len()
        &&& s.releasing.contains(p)
        &&& s.owner.dom().contains(p) && s.owner[p] == u
        &&& spec_stamps(tables[ji], p, u)
        &&& forall|r: int| 0 <= r < s.group.ranks.len() ==> s.group.applied[r] > ji
            && s.group.stamps[r][ji] <= st
        &&& forall|j: int| ji < j < tables.len() ==>
            match #[trigger] tables[j] {
                TableJob::Map { position, .. } => position != p,
                _ => true,
            }
    }
    &&& spec_x1_mapped(s)
    &&& spec_x2_stamped(s)
    &&& spec_completed(s.group)
    &&& spec_x4_isolated(s)
}

/// If `tables[ji]` stamps `p` and no map of `p` follows it before `k`, the table replayed to
/// `k` does not map `p`.
proof fn lemma_replay_absent_after_stamp(tables: Seq<TableJob>, ji: int, k: int, p: Position)
    requires
        0 <= ji < k <= tables.len(),
        match tables[ji] {
            TableJob::Stamp { position, .. } => position == p,
            _ => false,
        },
        forall|j: int| ji < j < k ==>
            match #[trigger] tables[j] {
                TableJob::Map { position, .. } => position != p,
                _ => true,
            },
    ensures
        !spec_replay_table(tables, k).dom().contains(p),
    decreases k - ji,
{
    if k > ji + 1 {
        lemma_replay_absent_after_stamp(tables, ji, k - 1, p);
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
    let tables = g.tables;
    assert(spec_x1_mapped(post)) by {
        assert forall|r: int, pos: Position|
            0 <= r < g.ranks.len() && #[trigger] spec_table(g, r).dom().contains(pos) implies
                post.owner.dom().contains(pos) && post.owner[pos] == spec_table(g, r)[pos] by {
            if pos == p {
                assert(spec_rank_inv(g, r));
                lemma_replay_absent_after_stamp(tables, ji, g.applied[r], p);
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

/// A rank that applied stamp job `ji` stamped the release at or above every batch still running
/// on it that reads the released entry, provided no map of the position follows the stamp: such
/// a batch read its table before the rank applied the release, when the rank had launched it
/// already ([`spec_stamped_inv`]). The release's stamp over the ranks ([`merge`]) is their
/// largest, so X2 holds of the release the stamps merge into.
pub proof fn lemma_stamped(g: Group, r: int, ji: int, p: Position, u: Unit)
    requires
        spec_group_inv(g),
        0 <= r < g.ranks.len(),
        0 <= ji < g.applied[r],
        spec_stamps(g.tables[ji], p, u),
        forall|j: int| ji < j < g.tables.len() ==>
            match #[trigger] g.tables[j] {
                TableJob::Map { position, .. } => position != p,
                _ => true,
            },
    ensures
        forall|n: BatchSeq|
            #[trigger] g.reads[r].dom().contains(n)
            && g.reads[r][n].dom().contains(p)
            && g.reads[r][n][p] == u ==>
                n <= g.stamps[r][ji],
{
    let tables = g.tables;
    assert(spec_rank_inv(g, r));
    assert(spec_launched_inv(g, r));
    assert(spec_stamped_inv(g, r));
    assert forall|n: BatchSeq|
        #[trigger] g.reads[r].dom().contains(n)
        && g.reads[r][n].dom().contains(p)
        && g.reads[r][n][p] == u implies n <= g.stamps[r][ji] by {
        assert(g.read_at[r].dom().contains(n));
        let at = g.read_at[r][n];
        assert(g.reads[r][n] == spec_replay_table(tables, at));
        if at > ji {
            // A batch that read behind the release finds no entry of the position.
            assert(at <= g.applied[r] <= tables.len());
            lemma_replay_absent_after_stamp(tables, ji, at, p);
            assert(false);
        } else {
            assert(match tables[ji] {
                TableJob::Stamp { after, .. } => if g.read_at[r][n] <= ji {
                    n <= g.stamps[r][ji]
                } else {
                    n > after
                },
                _ => true,
            });
        }
    };
}

} // verus!
