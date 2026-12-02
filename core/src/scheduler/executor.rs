//! The executor: the job, stamp and completed-word protocol of a worker group
//! (`KvExecutor.tla`, guarantees A1–A4 to the buffer pool and X1–X4 of its own).
//!
//! The scheduler hands every rank of a group the same ordered jobs: maps of a unit at a table
//! position, the group's batches, and stamps of released positions. Each rank applies them in
//! order, so a released position is stamped with the last batch that rank launched before the
//! release; a stamped release reaches the buffer pool with the largest such batch across the
//! group's ranks, and the group's completed word rises to the smallest batch every rank reported
//! ended. The pool frees a stamped unit only once the word reaches its stamp, after every batch
//! that could read it ended on every rank.
//!
//! Verified in place by Verus against `KvExecutor.tla` (`tools/verification/scheduler/model/`)
//! with zero `assume`, `admit`, or `external_body`.

// The scheduler's imports, `vstd`'s prelude among them, and its types.
use super::*;

verus! {

/// Position index in a worker group's device block table.
pub type Position = u32;

/// Unit index in the group's buffer pool region.
pub type Unit = u32;

/// Monotonic batch sequence number handed to a worker group (starts at 1).
pub type BatchSeq = u64;

/// Unique identifier for one stamp job handed through the worker ranks.
pub type StampId = u64;

/// One ordered job handed by the scheduler to every rank of a worker group (`KvExecutor.tla`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExecutorJob {
    /// Map `unit` into every rank's device table at `position` (A1).
    Map { position: Position, unit: Unit },
    /// Remove `position` from every rank's device table and stamp it with the rank's last launched
    /// batch (A2).
    Stamp {
        id: StampId,
        position: Position,
        unit: Unit,
    },
    /// Launch batch `seq` reading the entries currently in each rank's table (A4).
    Batch { seq: BatchSeq },
}

/// Inputs reaching [`Executor`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ExecutorInput {
    /// Hand a map job for a newly allocated/pinned `(position, unit)`.
    Map { position: Position, unit: Unit },
    /// Hand a stamp job to unmap and release `position` (holding `unit`).
    Release { position: Position, unit: Unit },
    /// Hand the next batch job to every rank.
    HandBatch,
    /// Rank `rank` applies its next ordered job.
    RankStep { rank: u32 },
    /// Rank `rank`'s device stream finishes its earliest running batch.
    DeviceEnd { rank: u32 },
    /// Rank `rank` reports its awaited batch number, advancing the group's `completed` word (A3).
    ReportEnded { rank: u32 },
}

/// Outputs emitted by [`Executor`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ExecutorOutput {
    /// Submit a stamped release to the buffer pool with the maximum stamp across all ranks.
    SubmitStamped {
        id: StampId,
        position: Position,
        unit: Unit,
        stamp: BatchSeq,
    },
    /// The group's monotonic `completed` word rose to `word`.
    WordAdvanced { word: BatchSeq },
}

/// Sorted unique-key device block table (`Position -> Unit`).
spec fn table_sorted(entries: Seq<(Position, Unit)>) -> bool {
    forall|i: int, j: int|
        0 <= i < j < entries.len() ==> entries[i].0 < entries[j].0
}

/// Abstract map view of a rank's device block table.
pub open spec fn spec_table_map(entries: Seq<(Position, Unit)>) -> Map<Position, Unit> {
    Map::new(
        entries.map_values(|p: (Position, Unit)| p.0).to_set(),
        |p: Position| {
            let i = choose|i: int| 0 <= i < entries.len() && entries[i].0 == p;
            entries[i].1
        },
    )
}

proof fn lemma_table_map_at(entries: Seq<(Position, Unit)>, idx: int)
    requires
        table_sorted(entries),
        0 <= idx < entries.len(),
    ensures
        spec_table_map(entries).dom().contains(entries[idx].0),
        spec_table_map(entries)[entries[idx].0] == entries[idx].1,
{
    let p = entries[idx].0;
    assert(entries.map_values(|e: (Position, Unit)| e.0)[idx] == p);
    assert(spec_table_map(entries).dom().contains(p));
    let chosen = choose|i: int| 0 <= i < entries.len() && entries[i].0 == p;
    if chosen < idx {
        assert(entries[chosen].0 < entries[idx].0);
    } else if chosen > idx {
        assert(entries[idx].0 < entries[chosen].0);
    }
    assert(chosen == idx);
}

proof fn lemma_table_dom_index(entries: Seq<(Position, Unit)>, pos: Position)
    requires
        spec_table_map(entries).dom().contains(pos),
    ensures
        exists|i: int| 0 <= i < entries.len() && entries[i].0 == pos,
{
    let ks = entries.map_values(|e: (Position, Unit)| e.0);
    let i = choose|i: int| 0 <= i < ks.len() && ks[i] == pos;
    assert(entries[i].0 == pos);
}

proof fn lemma_table_set_map(
    old_e: Seq<(Position, Unit)>,
    new_e: Seq<(Position, Unit)>,
    idx: int,
    pos: Position,
    unit: Unit,
)
    requires
        table_sorted(old_e),
        0 <= idx < old_e.len(),
        old_e[idx].0 == pos,
        new_e =~= old_e.update(idx, (pos, unit)),
    ensures
        table_sorted(new_e),
        spec_table_map(new_e) =~= spec_table_map(old_e).insert(pos, unit),
{
    let target = spec_table_map(old_e).insert(pos, unit);
    assert(table_sorted(new_e));
    assert forall|k: Position| spec_table_map(new_e).dom().contains(k) <==> target.dom().contains(k) by {
        if target.dom().contains(k) {
            if k == pos {
                lemma_table_map_at(new_e, idx);
            } else {
                lemma_table_dom_index(old_e, k);
                let j = choose|j: int| 0 <= j < old_e.len() && old_e[j].0 == k;
                lemma_table_map_at(new_e, j);
            }
        }
        if spec_table_map(new_e).dom().contains(k) {
            lemma_table_dom_index(new_e, k);
            let j = choose|j: int| 0 <= j < new_e.len() && new_e[j].0 == k;
            lemma_table_map_at(old_e, j);
        }
    };
    assert forall|k: Position| spec_table_map(new_e).dom().contains(k) implies
        spec_table_map(new_e)[k] == target[k]
    by {
        lemma_table_dom_index(new_e, k);
        let j = choose|j: int| 0 <= j < new_e.len() && new_e[j].0 == k;
        lemma_table_map_at(new_e, j);
        lemma_table_map_at(old_e, j);
    };
}

/// Inserting `(pos, unit)` at its sorted index `ins` keeps the table sorted.
proof fn lemma_table_insert_sorted(
    old_e: Seq<(Position, Unit)>,
    new_e: Seq<(Position, Unit)>,
    ins: int,
    pos: Position,
    unit: Unit,
)
    requires
        table_sorted(old_e),
        0 <= ins <= old_e.len(),
        forall|i: int| 0 <= i < ins ==> old_e[i].0 < pos,
        forall|i: int| ins <= i < old_e.len() ==> pos < old_e[i].0,
        new_e =~= old_e.insert(ins, (pos, unit)),
    ensures
        table_sorted(new_e),
{
    assert forall|a: int, b: int| 0 <= a < b < new_e.len() implies new_e[a].0 < new_e[b].0 by {
        if b < ins {
            assert(new_e[a] == old_e[a]);
            assert(new_e[b] == old_e[b]);
        } else if a > ins {
            assert(new_e[a] == old_e[a - 1]);
            assert(new_e[b] == old_e[b - 1]);
        } else if b == ins {
            assert(new_e[a] == old_e[a]);
        } else if a == ins {
            assert(new_e[b] == old_e[b - 1]);
        } else {
            assert(new_e[a] == old_e[a]);
            assert(new_e[b] == old_e[b - 1]);
            assert(old_e[a].0 < pos);
            assert(pos < old_e[b - 1].0);
        }
    };
}

/// Inserting `(pos, unit)` at index `ins` of a table that stays sorted inserts `pos -> unit`
/// into its map view.
///
/// Both tables' order and map view are hidden: every fact the proof uses about them comes from
/// [`lemma_table_map_at`] and [`lemma_table_dom_index`] at the indices named below. Unfolded,
/// the quadratic order quantifier of both tables and the `choose` of each map view instantiate
/// against every index term of the query, a search whose cost depends on the queries the solver
/// ran before it in the module.
proof fn lemma_table_insert_map(
    old_e: Seq<(Position, Unit)>,
    new_e: Seq<(Position, Unit)>,
    ins: int,
    pos: Position,
    unit: Unit,
)
    requires
        table_sorted(old_e),
        table_sorted(new_e),
        0 <= ins <= old_e.len(),
        new_e =~= old_e.insert(ins, (pos, unit)),
    ensures
        spec_table_map(new_e) =~= spec_table_map(old_e).insert(pos, unit),
{
    hide(table_sorted);
    hide(spec_table_map);
    let n = old_e.len();
    let old_m = spec_table_map(old_e);
    let new_m = spec_table_map(new_e);
    let target = old_m.insert(pos, unit);
    lemma_table_map_at(new_e, ins);
    assert forall|k: Position| new_m.dom().contains(k) <==> target.dom().contains(k) by {
        if k != pos {
            if old_m.dom().contains(k) {
                lemma_table_dom_index(old_e, k);
                let j = choose|j: int| 0 <= j < n && old_e[j].0 == k;
                // Entry `j` of `old_e` is entry `j` of `new_e` below `ins` and `j + 1` from it on.
                let nj = if j < ins { j } else { j + 1 };
                assert(new_e[nj] == old_e[j]);
                lemma_table_map_at(new_e, nj);
            }
            if new_m.dom().contains(k) {
                lemma_table_dom_index(new_e, k);
                let j = choose|j: int| 0 <= j < n + 1 && new_e[j].0 == k;
                // `new_e[ins]` holds `pos`, so `j` maps back to `j` or `j - 1` of `old_e`.
                let oj = if j < ins { j } else { j - 1 };
                assert(new_e[j] == old_e[oj]);
                lemma_table_map_at(old_e, oj);
            }
        }
    };
    assert forall|k: Position| new_m.dom().contains(k) implies new_m[k] == target[k] by {
        if k != pos {
            lemma_table_dom_index(new_e, k);
            let j = choose|j: int| 0 <= j < n + 1 && new_e[j].0 == k;
            let oj = if j < ins { j } else { j - 1 };
            assert(new_e[j] == old_e[oj]);
            lemma_table_map_at(new_e, j);
            lemma_table_map_at(old_e, oj);
        }
    };
    assert(new_m =~= target);
}

fn table_search(entries: &Vec<(Position, Unit)>, pos: Position) -> (res: Result<usize, usize>)
    requires
        table_sorted(entries@),
    ensures
        match res {
            Ok(idx) => idx < entries@.len() && entries@[idx as int].0 == pos,
            Err(ins) => {
                &&& ins <= entries@.len()
                &&& forall|i: int| 0 <= i < ins ==> entries@[i].0 < pos
                &&& forall|i: int| ins <= i < entries@.len() ==> pos < entries@[i].0
                &&& !spec_table_map(entries@).dom().contains(pos)
            }
        }
{
    let mut lo: usize = 0;
    let mut hi: usize = entries.len();
    while lo < hi
        invariant
            lo <= hi <= entries@.len(),
            table_sorted(entries@),
            forall|i: int| 0 <= i < lo ==> entries@[i].0 < pos,
            forall|i: int| hi <= i < entries@.len() ==> pos < entries@[i].0,
        decreases hi - lo,
    {
        let mid = lo + (hi - lo) / 2;
        let k = entries[mid].0;
        if k < pos {
            lo = mid + 1;
        } else if k > pos {
            hi = mid;
        } else {
            return Ok(mid);
        }
    }
    proof {
        assert forall|i: int| 0 <= i < entries@.len() implies entries@[i].0 != pos by {
            if i < lo {
                assert(entries@[i].0 < pos);
            } else {
                assert(pos < entries@[i].0);
            }
        };
    }
    Err(lo)
}

fn clone_table(src: &Vec<(Position, Unit)>) -> (res: Vec<(Position, Unit)>)
    ensures
        res@ =~= src@,
{
    let n = src.len();
    let mut out: Vec<(Position, Unit)> = Vec::with_capacity(n);
    let mut i: usize = 0;
    while i < n
        invariant
            i <= n,
            n == src@.len(),
            out@.len() == i,
            forall|k: int| 0 <= k < i ==> out@[k] == src@[k],
        decreases n - i,
    {
        out.push(src[i]);
        i += 1;
    }
    out
}

fn table_insert(entries: &mut Vec<(Position, Unit)>, pos: Position, unit: Unit)
    requires
        table_sorted(old(entries)@),
    ensures
        table_sorted(final(entries)@),
        spec_table_map(final(entries)@) =~= spec_table_map(old(entries)@).insert(pos, unit),
{
    match table_search(entries, pos) {
        Ok(idx) => {
            entries.set(idx, (pos, unit));
            proof {
                lemma_table_set_map(old(entries)@, entries@, idx as int, pos, unit);
            }
        }
        Err(ins) => {
            entries.insert(ins, (pos, unit));
            proof {
                lemma_table_insert_sorted(old(entries)@, entries@, ins as int, pos, unit);
                lemma_table_insert_map(old(entries)@, entries@, ins as int, pos, unit);
            }
        }
    }
}

fn table_remove(entries: &mut Vec<(Position, Unit)>, pos: Position)
    requires
        table_sorted(old(entries)@),
    ensures
        table_sorted(final(entries)@),
        spec_table_map(final(entries)@) =~= spec_table_map(old(entries)@).remove(pos),
{
    if let Ok(idx) = table_search(entries, pos) {
        let _ = entries.remove(idx);
        proof {
            let n = old(entries)@.len();
            assert(table_sorted(entries@)) by {
                assert forall|a: int, b: int| 0 <= a < b < entries@.len() implies
                    entries@[a].0 < entries@[b].0
                by {
                    let oa = if a < idx as int { a } else { a + 1 };
                    let ob = if b < idx as int { b } else { b + 1 };
                    assert(entries@[a] == old(entries)@[oa]);
                    assert(entries@[b] == old(entries)@[ob]);
                };
            };
            assert forall|k: Position|
                spec_table_map(entries@).dom().contains(k) <==>
                    spec_table_map(old(entries)@).remove(pos).dom().contains(k)
            by {
                if spec_table_map(entries@).dom().contains(k) {
                    let j = choose|j: int| 0 <= j < entries@.len() && entries@[j].0 == k;
                    let oj = if j < idx as int { j } else { j + 1 };
                    assert(old(entries)@[oj].0 == k);
                    if oj < idx as int {
                        assert(old(entries)@[oj].0 < old(entries)@[idx as int].0);
                    } else {
                        assert(old(entries)@[idx as int].0 < old(entries)@[oj].0);
                    }
                    lemma_table_map_at(old(entries)@, oj);
                }
                if spec_table_map(old(entries)@).remove(pos).dom().contains(k) {
                    let oj = choose|oj: int| 0 <= oj < n && old(entries)@[oj].0 == k;
                    assert(oj != idx as int);
                    let j = if oj < idx as int { oj } else { oj - 1 };
                    lemma_table_map_at(entries@, j);
                }
            };
            assert forall|k: Position| spec_table_map(entries@).dom().contains(k) implies
                spec_table_map(entries@)[k] == spec_table_map(old(entries)@).remove(pos)[k]
            by {
                let j = choose|j: int| 0 <= j < entries@.len() && entries@[j].0 == k;
                let oj = if j < idx as int { j } else { j + 1 };
                lemma_table_map_at(entries@, j);
                lemma_table_map_at(old(entries)@, oj);
            };
        }
    } else {
        proof {
            assert(spec_table_map(old(entries)@).remove(pos) =~= spec_table_map(old(entries)@));
        }
    }
}

/// Verified FIFO queue of in-flight batches on one rank's device stream with indexed inspection
/// for [`Executor::check`].
#[derive(Clone, Debug, PartialEq, Eq)]
struct RunningQueue {
    slots: Vec<Option<(BatchSeq, Vec<(Position, Unit)>)>>,
    head: usize,
}

impl RunningQueue {
    closed spec fn wf(&self) -> bool {
        &&& self.head <= self.slots@.len()
        &&& forall|i: int| 0 <= i < self.head ==> self.slots@[i].is_none()
        &&& forall|i: int| self.head <= i < self.slots@.len() ==> self.slots@[i].is_some()
    }

    closed spec fn view(&self) -> Seq<(BatchSeq, Vec<(Position, Unit)>)> {
        if self.head <= self.slots@.len() {
            Seq::new(
                (self.slots@.len() - self.head) as nat,
                |i: int| self.slots@[self.head as int + i].unwrap(),
            )
        } else {
            Seq::empty()
        }
    }

    fn new() -> (res: Self)
        ensures
            res.wf(),
            res.view() =~= Seq::empty(),
    {
        Self {
            slots: Vec::new(),
            head: 0,
        }
    }

    fn push_back(&mut self, value: (BatchSeq, Vec<(Position, Unit)>))
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).view() =~= old(self).view().push(value),
    {
        self.slots.push(Some(value));
        proof {
            let old_v = old(self).view();
            let new_v = final(self).view();
            assert(new_v.len() == old_v.len() + 1);
            assert forall|i: int| 0 <= i < new_v.len() implies new_v[i] == old_v.push(value)[i] by {
                if i < old_v.len() {
                    assert(final(self).slots@[final(self).head as int + i]
                        == old(self).slots@[old(self).head as int + i]);
                } else {
                    assert(final(self).slots@[final(self).head as int + i] == Some(value));
                }
            };
        }
    }

    fn pop_front(&mut self) -> (res: Option<(BatchSeq, Vec<(Position, Unit)>)>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            old(self).view().len() == 0 ==> res.is_none() && final(self).view() =~= Seq::empty(),
            old(self).view().len() > 0 ==> res == Some(old(self).view()[0])
                && final(self).view() =~= old(self).view().subrange(1, old(self).view().len() as int),
    {
        if self.head == self.slots.len() {
            self.slots.clear();
            self.head = 0;
            return None;
        }
        let idx = self.head;
        let taken = self.slots[idx].take();
        self.head = idx + 1;
        let ghost post_seq = old(self).view().subrange(1, old(self).view().len() as int);
        proof {
            assert(taken == Some(old(self).view()[0]));
            assert(self.view() =~= post_seq);
        }
        if self.head == self.slots.len() {
            self.slots.clear();
            self.head = 0;
            proof {
                assert(self.view() =~= post_seq);
            }
        }
        taken
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct RankState {
    at: usize,
    table: Vec<(Position, Unit)>,
    launched: BatchSeq,
    running: RunningQueue,
    done: BatchSeq,
    ended: BatchSeq,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct StampEntry {
    id: StampId,
    position: Position,
    unit: Unit,
    /// Per-rank recorded stamp (`len == ranks.len()`).
    rank_stamps: Vec<Option<BatchSeq>>,
    /// Number of ranks that have applied this stamp job so far.
    collected: usize,
}

/// Number of `Batch` jobs strictly before index `k` in `jobs` (equals the `seq` of the last
/// `Batch` job in `jobs[..k]`, or `0` if none).
pub open spec fn spec_batches_before(jobs: Seq<ExecutorJob>, k: int) -> int
    decreases k,
{
    if k <= 0 {
        0
    } else {
        let prev = spec_batches_before(jobs, k - 1);
        match jobs[k - 1] {
            ExecutorJob::Batch {.. } => prev + 1,
            _ => prev,
        }
    }
}

/// Exact table state obtained by replaying `jobs[..k]` from an empty table.
pub open spec fn spec_replay_table(jobs: Seq<ExecutorJob>, k: int) -> Map<Position, Unit>
    decreases k,
{
    if k <= 0 {
        Map::empty()
    } else {
        let prev = spec_replay_table(jobs, k - 1);
        match jobs[k - 1] {
            ExecutorJob::Map { position, unit } => prev.insert(position, unit),
            ExecutorJob::Stamp { position,.. } => prev.remove(position),
            ExecutorJob::Batch {.. } => prev,
        }
    }
}

proof fn lemma_batches_before_mono(jobs: Seq<ExecutorJob>, a: int, b: int)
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

proof fn lemma_batches_before_push(jobs: Seq<ExecutorJob>, job: ExecutorJob, k: int)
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

proof fn lemma_replay_table_push(jobs: Seq<ExecutorJob>, job: ExecutorJob, k: int)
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

/// Count of `Some(_)` entries in `s[..k]`.
spec fn count_some(s: Seq<Option<BatchSeq>>, k: int) -> int
    decreases k,
{
    if k <= 0 {
        0
    } else {
        count_some(s, k - 1) + if s[k - 1].is_some() { 1int } else { 0int }
    }
}

proof fn lemma_count_some_all_none(s: Seq<Option<BatchSeq>>, k: int)
    requires
        0 <= k <= s.len(),
        forall|i: int| 0 <= i < k ==> s[i].is_none(),
    ensures
        count_some(s, k) == 0,
    decreases k,
{
    if k > 0 {
        lemma_count_some_all_none(s, k - 1);
    }
}

proof fn lemma_count_some_bound(s: Seq<Option<BatchSeq>>, k: int)
    requires
        0 <= k <= s.len(),
    ensures
        0 <= count_some(s, k) <= k,
        count_some(s, k) == k <==> (forall|i: int| 0 <= i < k ==> s[i].is_some()),
    decreases k,
{
    if k > 0 {
        lemma_count_some_bound(s, k - 1);
    }
}

proof fn lemma_count_some_set(s: Seq<Option<BatchSeq>>, idx: int, val: BatchSeq, k: int)
    requires
        0 <= idx < s.len(),
        0 <= k <= s.len(),
        s[idx].is_none(),
    ensures
        count_some(s.update(idx, Some(val)), k)
            == count_some(s, k) + if idx < k { 1int } else { 0int },
    decreases k,
{
    if k > 0 {
        lemma_count_some_set(s, idx, val, k - 1);
    }
}

/// Minimum `ended` across `ranks[..k]`.
spec fn min_ended(ranks: Seq<RankState>, k: int) -> BatchSeq
    recommends
        1 <= k <= ranks.len(),
    decreases k,
{
    if k <= 1 {
        ranks[0].ended
    } else {
        let prev = min_ended(ranks, k - 1);
        if ranks[k - 1].ended < prev {
            ranks[k - 1].ended
        } else {
            prev
        }
    }
}

proof fn lemma_min_ended_props(ranks: Seq<RankState>, k: int)
    requires
        1 <= k <= ranks.len(),
    ensures
        forall|r: int| 0 <= r < k ==> min_ended(ranks, k) <= ranks[r].ended,
        exists|r: int| 0 <= r < k && min_ended(ranks, k) == ranks[r].ended,
    decreases k,
{
    if k == 1 {
        assert(0 <= 0 < k && min_ended(ranks, k) == ranks[0].ended);
    } else {
        lemma_min_ended_props(ranks, k - 1);
        if ranks[k - 1].ended < min_ended(ranks, k - 1) {
            assert(0 <= k - 1 < k && min_ended(ranks, k) == ranks[k - 1].ended);
        } else {
            let r = choose|r: int| 0 <= r < k - 1 && min_ended(ranks, k - 1) == ranks[r].ended;
            assert(0 <= r < k && min_ended(ranks, k) == ranks[r].ended);
        }
    }
}

/// Maximum stamp across `stamps[..k]` (when all slots are `Some`).
spec fn max_rank_stamp(stamps: Seq<Option<BatchSeq>>, k: int) -> BatchSeq
    decreases k,
{
    if k <= 0 {
        0
    } else {
        let prev = max_rank_stamp(stamps, k - 1);
        let cur = match stamps[k - 1] {
            Some(v) => v,
            None => 0,
        };
        if cur > prev { cur } else { prev }
    }
}

proof fn lemma_max_rank_stamp_const(stamps: Seq<Option<BatchSeq>>, k: int, val: BatchSeq)
    requires
        1 <= k <= stamps.len(),
        forall|r: int| 0 <= r < k ==> stamps[r] == Some(val),
    ensures
        max_rank_stamp(stamps, k) == val,
    decreases k,
{
    assert(stamps[k - 1] == Some(val));
    if k == 1 {
        assert(max_rank_stamp(stamps, 0) == 0);
    } else {
        lemma_max_rank_stamp_const(stamps, k - 1, val);
    }
}

/// Pure, deterministic executor ordering & stamping machine (`KvExecutor.tla`, A1–A4 / X1–X4).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Executor {
    jobs: Vec<ExecutorJob>,
    nbatch: BatchSeq,
    next_stamp_id: StampId,
    ranks: Vec<RankState>,
    /// Per-stamp-job collected rank stamps.
    stamps: Vec<StampEntry>,
    word: BatchSeq,
    outputs: FifoQueue<ExecutorOutput>,
}

impl Executor {
    pub closed spec fn spec_jobs(&self) -> Seq<ExecutorJob> {
        self.jobs@
    }

    pub closed spec fn spec_nbatch(&self) -> BatchSeq {
        self.nbatch
    }

    pub closed spec fn spec_next_stamp_id(&self) -> StampId {
        self.next_stamp_id
    }

    pub closed spec fn spec_rank_count(&self) -> int {
        self.ranks@.len() as int
    }

    pub closed spec fn spec_word(&self) -> BatchSeq {
        self.word
    }

    pub closed spec fn spec_outputs(&self) -> Seq<ExecutorOutput> {
        self.outputs.view()
    }

    pub closed spec fn spec_rank_at(&self, r: int) -> int {
        self.ranks@[r].at as int
    }

    pub closed spec fn spec_rank_table(&self, r: int) -> Map<Position, Unit> {
        spec_table_map(self.ranks@[r].table@)
    }

    pub closed spec fn spec_rank_launched(&self, r: int) -> BatchSeq {
        self.ranks@[r].launched
    }

    pub closed spec fn spec_rank_done(&self, r: int) -> BatchSeq {
        self.ranks@[r].done
    }

    pub closed spec fn spec_rank_ended(&self, r: int) -> BatchSeq {
        self.ranks@[r].ended
    }

    pub closed spec fn spec_rank_running(&self, r: int) -> Seq<(BatchSeq, Map<Position, Unit>)> {
        self.ranks@[r].running.view().map_values(|b: (BatchSeq, Vec<(Position, Unit)>)| (b.0, spec_table_map(b.1@)))
    }

    /// Job-log well-formedness:
    /// - `nbatch == spec_batches_before(jobs, jobs.len())`,
    /// - every `Batch { seq }` job at index `ji` has `seq == spec_batches_before(jobs, ji) + 1`,
    /// - every `Stamp { id,.. }` job has `1 <= id < next_stamp_id` and pairwise distinct `id`.
    closed spec fn spec_jobs_wf(&self) -> bool {
        &&& self.nbatch as int == spec_batches_before(self.jobs@, self.jobs@.len() as int)
        &&& self.next_stamp_id >= 1
        &&& forall|ji: int| 0 <= ji < self.jobs@.len() ==>
            match #[trigger] self.jobs@[ji] {
                ExecutorJob::Batch { seq } => seq as int == spec_batches_before(self.jobs@, ji) + 1,
                ExecutorJob::Stamp { id,.. } => 1 <= id < self.next_stamp_id,
                ExecutorJob::Map {.. } => true,
            }
        &&& forall|j1: int, j2: int|
            0 <= j1 < self.jobs@.len() && 0 <= j2 < self.jobs@.len() && j1 != j2 ==>
                match (#[trigger] self.jobs@[j1], #[trigger] self.jobs@[j2]) {
                    (ExecutorJob::Stamp { id: id1,.. }, ExecutorJob::Stamp { id: id2,.. }) => id1 != id2,
                    _ => true,
                }
    }

    /// Per-rank well-formedness:
    /// - `at <= jobs.len()`, `ended <= done <= launched <= nbatch`,
    /// - `launched == spec_batches_before(jobs, at)` and `table == spec_replay_table(jobs, at)`,
    /// - `running` stream is strictly ascending in `(done, launched]`, and each running batch
    ///   `(seq, snap)` originated from the exact `Batch { seq }` job at some index `ji < at`
    ///   with `snap == spec_replay_table(jobs, ji)`.
    closed spec fn spec_rank_wf(&self, r: int) -> bool {
        let rk = self.ranks@[r];
        let rv = rk.running.view();
        &&& rk.at <= self.jobs@.len()
        &&& table_sorted(rk.table@)
        &&& spec_table_map(rk.table@) == spec_replay_table(self.jobs@, rk.at as int)
        &&& rk.launched as int == spec_batches_before(self.jobs@, rk.at as int)
        &&& rk.ended <= rk.done <= rk.launched <= self.nbatch
        &&& rk.running.wf()
        &&& forall|k: int| 0 <= k < rv.len() ==> {
            &&& table_sorted((#[trigger] rv[k]).1@)
            &&& rk.done < rv[k].0 <= rk.launched
            &&& exists|ji: int|
                0 <= ji < rk.at as int
                && self.jobs@[ji] == (ExecutorJob::Batch { seq: rv[k].0 })
                && spec_table_map(rv[k].1@) == spec_replay_table(self.jobs@, ji)
        }
        &&& forall|k1: int, k2: int| 0 <= k1 < k2 < rv.len() ==> rv[k1].0 < rv[k2].0
    }

    /// Pending stamp-collection table well-formedness:
    /// every entry matches a `Stamp` job at index `ji`, with `rank_stamps[r]` holding
    /// `Some(spec_batches_before(jobs, ji))` iff rank `r` has already passed `ji`.
    closed spec fn spec_stamps_wf(&self) -> bool {
        &&& forall|si: int, sj: int|
            0 <= si < self.stamps@.len() && 0 <= sj < self.stamps@.len() && si != sj ==>
                self.stamps@[si].id != self.stamps@[sj].id
        &&& forall|si: int| 0 <= si < self.stamps@.len() ==> {
            let e = #[trigger] self.stamps@[si];
            &&& e.rank_stamps@.len() == self.ranks@.len()
            &&& e.collected as int == count_some(e.rank_stamps@, e.rank_stamps@.len() as int)
            &&& e.collected < self.ranks@.len()
            &&& exists|ji: int|
                0 <= ji < self.jobs@.len()
                && self.jobs@[ji] == (ExecutorJob::Stamp {
                    id: e.id,
                    position: e.position,
                    unit: e.unit,
                })
                && (forall|r: int| 0 <= r < self.ranks@.len() ==>
                    if self.ranks@[r].at > ji {
                        e.rank_stamps@[r] == Some(spec_batches_before(self.jobs@, ji) as BatchSeq)
                    } else {
                        e.rank_stamps@[r].is_none()
                    })
        }
        // Every `Stamp` job not yet passed by all ranks is present in `self.stamps`.
        &&& forall|ji: int| 0 <= ji < self.jobs@.len() ==>
            match #[trigger] self.jobs@[ji] {
                ExecutorJob::Stamp { id, position, unit } =>
                    (exists|r: int| 0 <= r < self.ranks@.len() && self.ranks@[r].at <= ji) ==>
                        exists|si: int|
                            0 <= si < self.stamps@.len()
                            && self.stamps@[si].id == id
                            && self.stamps@[si].position == position
                            && self.stamps@[si].unit == unit,
                _ => true,
            }
    }

    /// Inductive invariant of [`Executor`], unconditionally implying X3 (`Completed`).
    pub closed spec fn spec_inv(&self) -> bool {
        &&& self.ranks@.len() >= 1
        &&& self.ranks@.len() <= u32::MAX as int
        &&& self.outputs.wf()
        &&& self.spec_jobs_wf()
        &&& forall|r: int| 0 <= r < self.ranks@.len() ==> self.spec_rank_wf(r)
        &&& self.spec_stamps_wf()
        &&& forall|r: int| 0 <= r < self.ranks@.len() ==> self.word <= self.ranks@[r].ended
    }

    /// Minimum `ended` batch sequence across all ranks.
    pub closed spec fn spec_min_ended(&self) -> BatchSeq {
        min_ended(self.ranks@, self.ranks@.len() as int)
    }

    /// Whether rank `r`'s full observable state is identical between `pre` and `post`.
    pub open spec fn spec_rank_unchanged(pre: Executor, post: Executor, r: int) -> bool {
        &&& post.spec_rank_at(r) == pre.spec_rank_at(r)
        &&& post.spec_rank_table(r) == pre.spec_rank_table(r)
        &&& post.spec_rank_launched(r) == pre.spec_rank_launched(r)
        &&& post.spec_rank_running(r) == pre.spec_rank_running(r)
        &&& post.spec_rank_done(r) == pre.spec_rank_done(r)
        &&& post.spec_rank_ended(r) == pre.spec_rank_ended(r)
    }

    /// Whether all ranks' observable states are identical between `pre` and `post`.
    pub open spec fn spec_all_ranks_unchanged(pre: Executor, post: Executor) -> bool {
        &&& post.spec_rank_count() == pre.spec_rank_count()
        &&& forall|r: int| 0 <= r < pre.spec_rank_count() ==> Self::spec_rank_unchanged(pre, post, r)
    }

    /// X3 (`Completed` in `ExecutorSafety.tla`): `word` is strictly below every batch still
    /// running on every rank's stream.
    pub open spec fn spec_x3_completed(&self) -> bool {
        forall|r: int, k: int|
            0 <= r < self.spec_rank_count()
            && 0 <= k < self.spec_rank_running(r).len() ==>
                self.spec_rank_running(r)[k].0 > self.spec_word()
    }

    /// Initial state predicate (`Init` of `KvExecutor.tla`).
    pub open spec fn spec_init(e: Executor, num_ranks: u32) -> bool {
        &&& e.spec_rank_count() == num_ranks as int
        &&& e.spec_jobs() == Seq::empty()
        &&& e.spec_nbatch() == 0
        &&& e.spec_next_stamp_id() == 1
        &&& e.spec_word() == 0
        &&& e.spec_outputs() == Seq::empty()
        &&& forall|r: int| 0 <= r < num_ranks as int ==> {
            &&& e.spec_rank_at(r) == 0
            &&& e.spec_rank_table(r) == Map::empty()
            &&& e.spec_rank_launched(r) == 0
            &&& e.spec_rank_running(r) == Seq::empty()
            &&& e.spec_rank_done(r) == 0
            &&& e.spec_rank_ended(r) == 0
        }
    }

    /// TLA+ action: `Map` (`Allocate` job handoff in `KvExecutor.tla`).
    pub open spec fn spec_map(
        pre: Executor,
        post: Executor,
        position: Position,
        unit: Unit,
    ) -> bool {
        &&& post.spec_jobs() == pre.spec_jobs().push(ExecutorJob::Map { position, unit })
        &&& post.spec_nbatch() == pre.spec_nbatch()
        &&& post.spec_next_stamp_id() == pre.spec_next_stamp_id()
        &&& post.spec_word() == pre.spec_word()
        &&& post.spec_outputs() == pre.spec_outputs()
        &&& Self::spec_all_ranks_unchanged(pre, post)
    }

    /// TLA+ action: `Release` (stamp job handoff in `KvExecutor.tla`; stutters if `next_stamp_id == u64::MAX`).
    pub open spec fn spec_release(
        pre: Executor,
        post: Executor,
        position: Position,
        unit: Unit,
    ) -> bool {
        if pre.spec_next_stamp_id() == u64::MAX {
            post == pre
        } else {
            let id = pre.spec_next_stamp_id();
            &&& post.spec_jobs() == pre.spec_jobs().push(ExecutorJob::Stamp { id, position, unit })
            &&& post.spec_nbatch() == pre.spec_nbatch()
            &&& post.spec_next_stamp_id() == id + 1
            &&& post.spec_word() == pre.spec_word()
            &&& post.spec_outputs() == pre.spec_outputs()
            &&& Self::spec_all_ranks_unchanged(pre, post)
        }
    }

    /// TLA+ action: `HandBatch` (`Batch` in `KvExecutor.tla`; stutters if `nbatch == u64::MAX`).
    pub open spec fn spec_hand_batch(pre: Executor, post: Executor) -> bool {
        if pre.spec_nbatch() == u64::MAX {
            post == pre
        } else {
            let seq = (pre.spec_nbatch() + 1) as BatchSeq;
            &&& post.spec_nbatch() == seq
            &&& post.spec_jobs() == pre.spec_jobs().push(ExecutorJob::Batch { seq })
            &&& post.spec_next_stamp_id() == pre.spec_next_stamp_id()
            &&& post.spec_word() == pre.spec_word()
            &&& post.spec_outputs() == pre.spec_outputs()
            &&& Self::spec_all_ranks_unchanged(pre, post)
        }
    }

    /// TLA+ action: `RankStep(rank)` (`Step(r)` + atomic `Submit(i)` when final rank stamps).
    pub open spec fn spec_rank_step(pre: Executor, post: Executor, rank: u32) -> bool {
        let r = rank as int;
        if r >= pre.spec_rank_count() || pre.spec_rank_at(r) >= pre.spec_jobs().len() {
            post == pre
        } else {
            let ji = pre.spec_rank_at(r);
            let job = pre.spec_jobs()[ji];
            &&& post.spec_jobs() == pre.spec_jobs()
            &&& post.spec_nbatch() == pre.spec_nbatch()
            &&& post.spec_next_stamp_id() == pre.spec_next_stamp_id()
            &&& post.spec_word() == pre.spec_word()
            &&& post.spec_rank_count() == pre.spec_rank_count()
            &&& post.spec_rank_at(r) == ji + 1
            &&& post.spec_rank_done(r) == pre.spec_rank_done(r)
            &&& post.spec_rank_ended(r) == pre.spec_rank_ended(r)
            &&& forall|other: int| 0 <= other < pre.spec_rank_count() && other != r ==>
                Self::spec_rank_unchanged(pre, post, other)
            &&& match job {
                ExecutorJob::Map { position, unit } => {
                    &&& post.spec_rank_table(r) == pre.spec_rank_table(r).insert(position, unit)
                    &&& post.spec_rank_launched(r) == pre.spec_rank_launched(r)
                    &&& post.spec_rank_running(r) == pre.spec_rank_running(r)
                    &&& post.spec_outputs() == pre.spec_outputs()
                }
                ExecutorJob::Batch { seq } => {
                    &&& post.spec_rank_table(r) == pre.spec_rank_table(r)
                    &&& post.spec_rank_launched(r) == seq
                    &&& post.spec_rank_running(r) == pre.spec_rank_running(r).push((seq, pre.spec_rank_table(r)))
                    &&& post.spec_outputs() == pre.spec_outputs()
                }
                ExecutorJob::Stamp { id, position, unit } => {
                    &&& post.spec_rank_table(r) == pre.spec_rank_table(r).remove(position)
                    &&& post.spec_rank_launched(r) == pre.spec_rank_launched(r)
                    &&& post.spec_rank_running(r) == pre.spec_rank_running(r)
                    &&& (post.spec_outputs() == pre.spec_outputs()
                        || post.spec_outputs() == pre.spec_outputs().push(ExecutorOutput::SubmitStamped {
                            id,
                            position,
                            unit,
                            stamp: spec_batches_before(pre.spec_jobs(), ji) as BatchSeq,
                        }))
                }
            }
        }
    }

    /// TLA+ action: `DeviceEnd(rank)` (`DeviceEnd(r)` in `KvExecutor.tla`).
    pub open spec fn spec_device_end(pre: Executor, post: Executor, rank: u32) -> bool {
        let r = rank as int;
        if r >= pre.spec_rank_count() || pre.spec_rank_running(r).len() == 0 {
            &&& post.spec_jobs() == pre.spec_jobs()
            &&& post.spec_nbatch() == pre.spec_nbatch()
            &&& post.spec_next_stamp_id() == pre.spec_next_stamp_id()
            &&& post.spec_word() == pre.spec_word()
            &&& post.spec_outputs() == pre.spec_outputs()
            &&& Self::spec_all_ranks_unchanged(pre, post)
        } else {
            &&& post.spec_jobs() == pre.spec_jobs()
            &&& post.spec_nbatch() == pre.spec_nbatch()
            &&& post.spec_next_stamp_id() == pre.spec_next_stamp_id()
            &&& post.spec_word() == pre.spec_word()
            &&& post.spec_outputs() == pre.spec_outputs()
            &&& post.spec_rank_count() == pre.spec_rank_count()
            &&& post.spec_rank_at(r) == pre.spec_rank_at(r)
            &&& post.spec_rank_table(r) == pre.spec_rank_table(r)
            &&& post.spec_rank_launched(r) == pre.spec_rank_launched(r)
            &&& post.spec_rank_ended(r) == pre.spec_rank_ended(r)
            &&& post.spec_rank_done(r) == pre.spec_rank_running(r)[0].0
            &&& post.spec_rank_running(r) == pre.spec_rank_running(r).subrange(1, pre.spec_rank_running(r).len() as int)
            &&& forall|other: int| 0 <= other < pre.spec_rank_count() && other != r ==>
                Self::spec_rank_unchanged(pre, post, other)
        }
    }

    /// TLA+ action: `ReportEnded(rank)` (`Report(r)` in `KvExecutor.tla`, advancing `word` monotonically).
    pub open spec fn spec_report_ended(pre: Executor, post: Executor, rank: u32) -> bool {
        let r = rank as int;
        if r >= pre.spec_rank_count() {
            post == pre
        } else {
            let new_ended = if pre.spec_rank_done(r) > pre.spec_rank_ended(r) {
                pre.spec_rank_done(r)
            } else {
                pre.spec_rank_ended(r)
            };
            &&& post.spec_jobs() == pre.spec_jobs()
            &&& post.spec_nbatch() == pre.spec_nbatch()
            &&& post.spec_next_stamp_id() == pre.spec_next_stamp_id()
            &&& post.spec_rank_count() == pre.spec_rank_count()
            &&& post.spec_rank_at(r) == pre.spec_rank_at(r)
            &&& post.spec_rank_table(r) == pre.spec_rank_table(r)
            &&& post.spec_rank_launched(r) == pre.spec_rank_launched(r)
            &&& post.spec_rank_running(r) == pre.spec_rank_running(r)
            &&& post.spec_rank_done(r) == pre.spec_rank_done(r)
            &&& post.spec_rank_ended(r) == new_ended
            &&& forall|other: int| 0 <= other < pre.spec_rank_count() && other != r ==>
                Self::spec_rank_unchanged(pre, post, other)
            &&& {
                let level = post.spec_min_ended();
                if level > pre.spec_word() {
                    post.spec_word() == level
                    && post.spec_outputs() == pre.spec_outputs().push(ExecutorOutput::WordAdvanced { word: level })
                } else {
                    post.spec_word() == pre.spec_word()
                    && post.spec_outputs() == pre.spec_outputs()
                }
            }
        }
    }

    /// Next-state relation of [`Executor`] matching `KvExecutor.tla`.
    pub open spec fn spec_exec_next(pre: Executor, post: Executor, input: ExecutorInput) -> bool {
        match input {
            ExecutorInput::Map { position, unit } => Self::spec_map(pre, post, position, unit),
            ExecutorInput::Release { position, unit } => Self::spec_release(pre, post, position, unit),
            ExecutorInput::HandBatch => Self::spec_hand_batch(pre, post),
            ExecutorInput::RankStep { rank } => Self::spec_rank_step(pre, post, rank),
            ExecutorInput::DeviceEnd { rank } => Self::spec_device_end(pre, post, rank),
            ExecutorInput::ReportEnded { rank } => Self::spec_report_ended(pre, post, rank),
        }
    }

    /// Creates an executor protocol machine for `num_ranks >= 1` ranks.
    ///
    /// # Panics
    ///
    /// Panics if `num_ranks == 0`.
    pub fn new(num_ranks: u32) -> (res: Self)
        requires
            num_ranks >= 1,
        ensures
            res.inv(),
            Self::spec_init(res, num_ranks),
    {
        if num_ranks == 0 {
            vstd::pervasive::unreached()
        }
        let n = num_ranks as usize;
        let mut ranks: Vec<RankState> = Vec::with_capacity(n);
        let mut i: usize = 0;
        while i < n
            invariant
                i <= n,
                n == num_ranks as usize,
                ranks@.len() == i,
                forall|r: int| 0 <= r < i ==> {
                    &&& ranks@[r].at == 0
                    &&& ranks@[r].table@.len() == 0
                    &&& table_sorted(ranks@[r].table@)
                    &&& spec_table_map(ranks@[r].table@) =~= Map::empty()
                    &&& ranks@[r].launched == 0
                    &&& ranks@[r].running.wf()
                    &&& ranks@[r].running.view() =~= Seq::empty()
                    &&& ranks@[r].done == 0
                    &&& ranks@[r].ended == 0
                },
            decreases n - i,
        {
            ranks.push(RankState {
                at: 0,
                table: Vec::new(),
                launched: 0,
                running: RunningQueue::new(),
                done: 0,
                ended: 0,
            });
            i += 1;
        }
        let res = Self {
            jobs: Vec::new(),
            nbatch: 0,
            next_stamp_id: 1,
            ranks,
            stamps: Vec::new(),
            word: 0,
            outputs: FifoQueue::new(),
        };
        proof {
            assert forall|r: int| 0 <= r < n implies res.spec_rank_running(r) =~= Seq::empty() by {};
        }
        res
    }

    /// Number of ranks managed by this executor group.
    pub fn rank_count(&self) -> (res: u32)
        requires
            self.inv(),
        ensures
            res as int == self.spec_rank_count(),
    {
        self.ranks.len() as u32
    }

    /// Current monotonic `completed` word of the group.
    pub fn completed_word(&self) -> (res: BatchSeq)
        ensures
            res == self.spec_word(),
    {
        self.word
    }

    /// Last batch number handed to the group.
    pub fn last_batch(&self) -> (res: BatchSeq)
        ensures
            res == self.spec_nbatch(),
    {
        self.nbatch
    }
}

impl Executor {
    fn handle_map(&mut self, position: Position, unit: Unit)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            Self::spec_map(*old(self), *final(self), position, unit),
    {
        let job = ExecutorJob::Map { position, unit };
        self.jobs.push(job);
                proof {
                    let old_len = old(self).jobs@.len() as int;
                    lemma_batches_before_push(old(self).jobs@, job, old_len);
                    assert(spec_batches_before(self.jobs@, old_len + 1) == old(self).nbatch as int);
                    assert forall|ji: int| 0 <= ji < old_len implies
                        spec_batches_before(self.jobs@, ji) == spec_batches_before(old(self).jobs@, ji)
                    by {
                        lemma_batches_before_push(old(self).jobs@, job, ji);
                    };
                    assert forall|r: int| 0 <= r < self.ranks@.len() implies self.spec_rank_wf(r) by {
                        assert(old(self).spec_rank_wf(r));
                        let rk = self.ranks@[r];
                        lemma_batches_before_push(old(self).jobs@, job, rk.at as int);
                        lemma_replay_table_push(old(self).jobs@, job, rk.at as int);
                        let rv = rk.running.view();
                        assert forall|k: int| 0 <= k < rv.len() implies
                            exists|ji: int|
                                0 <= ji < rk.at as int
                                && self.jobs@[ji] == (ExecutorJob::Batch { seq: (#[trigger] rv[k]).0 })
                                && spec_table_map(rv[k].1@) == spec_replay_table(self.jobs@, ji)
                        by {
                            let ji = choose|ji: int|
                                0 <= ji < rk.at as int
                                && old(self).jobs@[ji] == (ExecutorJob::Batch { seq: rv[k].0 })
                                && spec_table_map(rv[k].1@) == spec_replay_table(old(self).jobs@, ji);
                            lemma_replay_table_push(old(self).jobs@, job, ji);
                            assert(self.jobs@[ji] == old(self).jobs@[ji]);
                        };
                    };
                    assert(self.spec_stamps_wf()) by {
                        assert forall|si: int| 0 <= si < self.stamps@.len() implies {
                            let e = #[trigger] self.stamps@[si];
                            exists|ji: int|
                                0 <= ji < self.jobs@.len()
                                && self.jobs@[ji] == (ExecutorJob::Stamp {
                                    id: e.id,
                                    position: e.position,
                                    unit: e.unit,
                                })
                                && (forall|r: int| 0 <= r < self.ranks@.len() ==>
                                    if self.ranks@[r].at > ji {
                                        e.rank_stamps@[r] == Some(spec_batches_before(self.jobs@, ji) as BatchSeq)
                                    } else {
                                        e.rank_stamps@[r].is_none()
                                    })
                        } by {
                            let e = self.stamps@[si];
                            let ji = choose|ji: int|
                                0 <= ji < old_len
                                && old(self).jobs@[ji] == (ExecutorJob::Stamp {
                                    id: e.id,
                                    position: e.position,
                                    unit: e.unit,
                                })
                                && (forall|r: int| 0 <= r < self.ranks@.len() ==>
                                    if self.ranks@[r].at > ji {
                                        e.rank_stamps@[r] == Some(spec_batches_before(old(self).jobs@, ji) as BatchSeq)
                                    } else {
                                        e.rank_stamps@[r].is_none()
                                    });
                            lemma_batches_before_push(old(self).jobs@, job, ji);
                            assert(self.jobs@[ji] == old(self).jobs@[ji]);
                        };
                    };
                }
    }

    fn handle_release(&mut self, position: Position, unit: Unit)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            Self::spec_release(*old(self), *final(self), position, unit),
    {
        if self.next_stamp_id == u64::MAX {
            return;
        }
                let id = self.next_stamp_id;
                self.next_stamp_id = id + 1;

                let n_ranks = self.ranks.len();
                let mut rank_stamps: Vec<Option<BatchSeq>> = Vec::with_capacity(n_ranks);
                let mut i: usize = 0;
                while i < n_ranks
                    invariant
                        i <= n_ranks,
                        n_ranks == self.ranks@.len(),
                        rank_stamps@.len() == i,
                        forall|k: int| 0 <= k < i ==> rank_stamps@[k].is_none(),
                    decreases n_ranks - i,
                {
                    rank_stamps.push(None);
                    i += 1;
                }

                self.stamps.push(StampEntry {
                    id,
                    position,
                    unit,
                    rank_stamps,
                    collected: 0,
                });
                let job = ExecutorJob::Stamp { id, position, unit };
                self.jobs.push(job);
                proof {
                    let old_len = old(self).jobs@.len() as int;
                    lemma_batches_before_push(old(self).jobs@, job, old_len);
                    assert(spec_batches_before(self.jobs@, old_len + 1) == old(self).nbatch as int);
                    assert forall|ji: int| 0 <= ji < old_len implies
                        spec_batches_before(self.jobs@, ji) == spec_batches_before(old(self).jobs@, ji)
                    by {
                        lemma_batches_before_push(old(self).jobs@, job, ji);
                    };
                    assert forall|r: int| 0 <= r < self.ranks@.len() implies self.spec_rank_wf(r) by {
                        assert(old(self).spec_rank_wf(r));
                        let rk = self.ranks@[r];
                        lemma_batches_before_push(old(self).jobs@, job, rk.at as int);
                        lemma_replay_table_push(old(self).jobs@, job, rk.at as int);
                        let rv = rk.running.view();
                        assert forall|k: int| 0 <= k < rv.len() implies
                            exists|ji: int|
                                0 <= ji < rk.at as int
                                && self.jobs@[ji] == (ExecutorJob::Batch { seq: (#[trigger] rv[k]).0 })
                                && spec_table_map(rv[k].1@) == spec_replay_table(self.jobs@, ji)
                        by {
                            let ji = choose|ji: int|
                                0 <= ji < rk.at as int
                                && old(self).jobs@[ji] == (ExecutorJob::Batch { seq: rv[k].0 })
                                && spec_table_map(rv[k].1@) == spec_replay_table(old(self).jobs@, ji);
                            lemma_replay_table_push(old(self).jobs@, job, ji);
                            assert(self.jobs@[ji] == old(self).jobs@[ji]);
                        };
                    };
                    let new_si = old(self).stamps@.len() as int;
                    lemma_count_some_all_none(self.stamps@[new_si].rank_stamps@, n_ranks as int);
                    assert(self.spec_stamps_wf()) by {
                        assert forall|si: int, sj: int|
                            0 <= si < self.stamps@.len() && 0 <= sj < self.stamps@.len() && si != sj
                            implies self.stamps@[si].id != self.stamps@[sj].id
                        by {
                            if si == new_si {
                                let ej = old(self).stamps@[sj];
                                let ji = choose|ji: int| 0 <= ji < old_len
                                    && old(self).jobs@[ji] == (ExecutorJob::Stamp {
                                        id: ej.id, position: ej.position, unit: ej.unit,
                                    });
                                assert(ej.id < id);
                            } else if sj == new_si {
                                let ei = old(self).stamps@[si];
                                let ji = choose|ji: int| 0 <= ji < old_len
                                    && old(self).jobs@[ji] == (ExecutorJob::Stamp {
                                        id: ei.id, position: ei.position, unit: ei.unit,
                                    });
                                assert(ei.id < id);
                            }
                        };
                        assert forall|si: int| 0 <= si < self.stamps@.len() implies {
                            let e = #[trigger] self.stamps@[si];
                            &&& e.rank_stamps@.len() == self.ranks@.len()
                            &&& e.collected as int == count_some(e.rank_stamps@, e.rank_stamps@.len() as int)
                            &&& e.collected < self.ranks@.len()
                            &&& exists|ji: int|
                                0 <= ji < self.jobs@.len()
                                && self.jobs@[ji] == (ExecutorJob::Stamp {
                                    id: e.id, position: e.position, unit: e.unit,
                                })
                                && (forall|r: int| 0 <= r < self.ranks@.len() ==>
                                    if self.ranks@[r].at > ji {
                                        e.rank_stamps@[r] == Some(spec_batches_before(self.jobs@, ji) as BatchSeq)
                                    } else {
                                        e.rank_stamps@[r].is_none()
                                    })
                        } by {
                            if si == new_si {
                                assert(self.jobs@[old_len] == job);
                                assert forall|r: int| 0 <= r < self.ranks@.len() implies self.ranks@[r].at <= old_len by {
                                    assert(old(self).spec_rank_wf(r));
                                };
                            } else {
                                let e = old(self).stamps@[si];
                                let ji = choose|ji: int|
                                    0 <= ji < old_len
                                    && old(self).jobs@[ji] == (ExecutorJob::Stamp {
                                        id: e.id, position: e.position, unit: e.unit,
                                    })
                                    && (forall|r: int| 0 <= r < self.ranks@.len() ==>
                                        if self.ranks@[r].at > ji {
                                            e.rank_stamps@[r] == Some(spec_batches_before(old(self).jobs@, ji) as BatchSeq)
                                        } else {
                                            e.rank_stamps@[r].is_none()
                                        });
                                lemma_batches_before_push(old(self).jobs@, job, ji);
                                assert(self.jobs@[ji] == old(self).jobs@[ji]);
                            }
                        };
                        assert forall|ji: int| 0 <= ji < self.jobs@.len() implies
                            match #[trigger] self.jobs@[ji] {
                                ExecutorJob::Stamp { id: sid, position: sp, unit: su } =>
                                    (exists|r: int| 0 <= r < self.ranks@.len() && self.ranks@[r].at <= ji) ==>
                                        exists|si: int|
                                            0 <= si < self.stamps@.len()
                                            && self.stamps@[si].id == sid
                                            && self.stamps@[si].position == sp
                                            && self.stamps@[si].unit == su,
                                _ => true,
                            }
                        by {
                            if ji == old_len {
                                assert(self.stamps@[new_si].id == id
                                    && self.stamps@[new_si].position == position
                                    && self.stamps@[new_si].unit == unit);
                            } else {
                                assert(self.jobs@[ji] == old(self).jobs@[ji]);
                                if let ExecutorJob::Stamp { id: sid, position: sp, unit: su } = old(self).jobs@[ji] {
                                    if exists|r: int| 0 <= r < self.ranks@.len() && self.ranks@[r].at <= ji {
                                        let r = choose|r: int| 0 <= r < self.ranks@.len() && self.ranks@[r].at <= ji;
                                        assert(old(self).ranks@[r].at <= ji);
                                        let old_si = choose|old_si: int|
                                            0 <= old_si < old(self).stamps@.len()
                                            && old(self).stamps@[old_si].id == sid
                                            && old(self).stamps@[old_si].position == sp
                                            && old(self).stamps@[old_si].unit == su;
                                        assert(0 <= old_si < self.stamps@.len()
                                            && self.stamps@[old_si] == old(self).stamps@[old_si]);
                                    }
                                }
                            }
                        };
                    };
                }
    }

    fn handle_hand_batch(&mut self)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            Self::spec_hand_batch(*old(self), *final(self)),
    {
        if self.nbatch == u64::MAX {
            return;
        }
                let seq = self.nbatch + 1;
                self.nbatch = seq;
                let job = ExecutorJob::Batch { seq };
                self.jobs.push(job);
                proof {
                    let old_len = old(self).jobs@.len() as int;
                    lemma_batches_before_push(old(self).jobs@, job, old_len);
                    assert(spec_batches_before(self.jobs@, old_len) == old(self).nbatch as int);
                    assert(spec_batches_before(self.jobs@, old_len + 1) == seq as int);
                    assert forall|ji: int| 0 <= ji < old_len implies
                        spec_batches_before(self.jobs@, ji) == spec_batches_before(old(self).jobs@, ji)
                    by {
                        lemma_batches_before_push(old(self).jobs@, job, ji);
                    };
                    assert forall|r: int| 0 <= r < self.ranks@.len() implies self.spec_rank_wf(r) by {
                        assert(old(self).spec_rank_wf(r));
                        let rk = self.ranks@[r];
                        lemma_batches_before_push(old(self).jobs@, job, rk.at as int);
                        lemma_replay_table_push(old(self).jobs@, job, rk.at as int);
                        let rv = rk.running.view();
                        assert forall|k: int| 0 <= k < rv.len() implies
                            exists|ji: int|
                                0 <= ji < rk.at as int
                                && self.jobs@[ji] == (ExecutorJob::Batch { seq: (#[trigger] rv[k]).0 })
                                && spec_table_map(rv[k].1@) == spec_replay_table(self.jobs@, ji)
                        by {
                            let ji = choose|ji: int|
                                0 <= ji < rk.at as int
                                && old(self).jobs@[ji] == (ExecutorJob::Batch { seq: rv[k].0 })
                                && spec_table_map(rv[k].1@) == spec_replay_table(old(self).jobs@, ji);
                            lemma_replay_table_push(old(self).jobs@, job, ji);
                            assert(self.jobs@[ji] == old(self).jobs@[ji]);
                        };
                    };
                    assert(self.spec_stamps_wf()) by {
                        assert forall|si: int| 0 <= si < self.stamps@.len() implies {
                            let e = #[trigger] self.stamps@[si];
                            exists|ji: int|
                                0 <= ji < self.jobs@.len()
                                && self.jobs@[ji] == (ExecutorJob::Stamp {
                                    id: e.id, position: e.position, unit: e.unit,
                                })
                                && (forall|r: int| 0 <= r < self.ranks@.len() ==>
                                    if self.ranks@[r].at > ji {
                                        e.rank_stamps@[r] == Some(spec_batches_before(self.jobs@, ji) as BatchSeq)
                                    } else {
                                        e.rank_stamps@[r].is_none()
                                    })
                        } by {
                            let e = self.stamps@[si];
                            let ji = choose|ji: int|
                                0 <= ji < old_len
                                && old(self).jobs@[ji] == (ExecutorJob::Stamp {
                                    id: e.id, position: e.position, unit: e.unit,
                                })
                                && (forall|r: int| 0 <= r < self.ranks@.len() ==>
                                    if self.ranks@[r].at > ji {
                                        e.rank_stamps@[r] == Some(spec_batches_before(old(self).jobs@, ji) as BatchSeq)
                                    } else {
                                        e.rank_stamps@[r].is_none()
                                    });
                            lemma_batches_before_push(old(self).jobs@, job, ji);
                            assert(self.jobs@[ji] == old(self).jobs@[ji]);
                        };
                    };
                }
    }

    fn handle_rank_step_map(&mut self, Ghost(rank): Ghost<u32>, r_idx: usize, at: usize, position: Position, unit: Unit)
        requires
            old(self).inv(),
            r_idx == rank as usize,
            r_idx < old(self).ranks@.len(),
            at == old(self).ranks@[r_idx as int].at,
            at < old(self).jobs@.len(),
            at < usize::MAX,
            old(self).jobs@[at as int] == (ExecutorJob::Map { position, unit }),
        ensures
            final(self).inv(),
            Self::spec_rank_step(*old(self), *final(self), rank),
    {
        proof {
            assert(old(self).spec_rank_wf(r_idx as int));
        }
        let mut rk = vec_replace(
            &mut self.ranks,
            r_idx,
            RankState {
                at: 0,
                table: Vec::new(),
                launched: 0,
                running: RunningQueue::new(),
                done: 0,
                ended: 0,
            },
        );
        rk.at = at + 1;
        table_insert(&mut rk.table, position, unit);
        self.ranks.set(r_idx, rk);
        proof {
            assert forall|r: int| 0 <= r < self.ranks@.len() implies self.spec_rank_wf(r) by {
                if r != r_idx as int {
                    assert(old(self).spec_rank_wf(r));
                }
            };
            assert(self.spec_stamps_wf()) by {
                assert forall|si: int| 0 <= si < self.stamps@.len() implies {
                    let e = #[trigger] self.stamps@[si];
                    exists|ji: int|
                        0 <= ji < self.jobs@.len()
                        && self.jobs@[ji] == (ExecutorJob::Stamp {
                            id: e.id, position: e.position, unit: e.unit,
                        })
                        && (forall|r: int| 0 <= r < self.ranks@.len() ==>
                            if self.ranks@[r].at > ji {
                                e.rank_stamps@[r] == Some(spec_batches_before(self.jobs@, ji) as BatchSeq)
                            } else {
                                e.rank_stamps@[r].is_none()
                            })
                } by {
                    let e = self.stamps@[si];
                    let ji = choose|ji: int|
                        0 <= ji < self.jobs@.len()
                        && self.jobs@[ji] == (ExecutorJob::Stamp {
                            id: e.id, position: e.position, unit: e.unit,
                        })
                        && (forall|r: int| 0 <= r < old(self).ranks@.len() ==>
                            if old(self).ranks@[r].at > ji {
                                e.rank_stamps@[r] == Some(spec_batches_before(self.jobs@, ji) as BatchSeq)
                            } else {
                                e.rank_stamps@[r].is_none()
                            });
                    assert(ji != at as int);
                };
            };
        }
    }

    fn handle_rank_step_batch(&mut self, Ghost(rank): Ghost<u32>, r_idx: usize, at: usize, seq: BatchSeq)
        requires
            old(self).inv(),
            r_idx == rank as usize,
            r_idx < old(self).ranks@.len(),
            at == old(self).ranks@[r_idx as int].at,
            at < old(self).jobs@.len(),
            at < usize::MAX,
            old(self).jobs@[at as int] == (ExecutorJob::Batch { seq }),
        ensures
            final(self).inv(),
            Self::spec_rank_step(*old(self), *final(self), rank),
    {
        proof {
            assert(old(self).spec_rank_wf(r_idx as int));
        }
        let mut rk = vec_replace(
            &mut self.ranks,
            r_idx,
            RankState {
                at: 0,
                table: Vec::new(),
                launched: 0,
                running: RunningQueue::new(),
                done: 0,
                ended: 0,
            },
        );
        rk.at = at + 1;
        let snap = clone_table(&rk.table);
        proof {
            assert(seq as int == spec_batches_before(self.jobs@, at as int) + 1);
            assert(seq as int == spec_batches_before(self.jobs@, (at + 1) as int));
            assert(rk.launched < seq);
            lemma_batches_before_mono(self.jobs@, (at + 1) as int, self.jobs@.len() as int);
            assert(seq <= self.nbatch);
            assert(snap@ =~= rk.table@);
        }
        rk.launched = seq;
        rk.running.push_back((seq, snap));
        self.ranks.set(r_idx, rk);
        proof {
            assert(self.spec_rank_running(r_idx as int)
                =~= old(self).spec_rank_running(r_idx as int).push((seq, old(self).spec_rank_table(r_idx as int))));
            assert forall|r: int| 0 <= r < self.ranks@.len() implies self.spec_rank_wf(r) by {
                if r != r_idx as int {
                    assert(old(self).spec_rank_wf(r));
                }
            };
            assert(self.spec_stamps_wf()) by {
                assert forall|si: int| 0 <= si < self.stamps@.len() implies {
                    let e = #[trigger] self.stamps@[si];
                    exists|ji: int|
                        0 <= ji < self.jobs@.len()
                        && self.jobs@[ji] == (ExecutorJob::Stamp {
                            id: e.id, position: e.position, unit: e.unit,
                        })
                        && (forall|r: int| 0 <= r < self.ranks@.len() ==>
                            if self.ranks@[r].at > ji {
                                e.rank_stamps@[r] == Some(spec_batches_before(self.jobs@, ji) as BatchSeq)
                            } else {
                                e.rank_stamps@[r].is_none()
                            })
                } by {
                    let e = self.stamps@[si];
                    let ji = choose|ji: int|
                        0 <= ji < self.jobs@.len()
                        && self.jobs@[ji] == (ExecutorJob::Stamp {
                            id: e.id, position: e.position, unit: e.unit,
                        })
                        && (forall|r: int| 0 <= r < old(self).ranks@.len() ==>
                            if old(self).ranks@[r].at > ji {
                                e.rank_stamps@[r] == Some(spec_batches_before(self.jobs@, ji) as BatchSeq)
                            } else {
                                e.rank_stamps@[r].is_none()
                            });
                    assert(ji != at as int);
                };
            };
        }
    }

    fn find_stamp_idx(&self, id: StampId) -> (res: Option<usize>)
        ensures
            match res {
                Some(idx) => idx < self.stamps@.len() && self.stamps@[idx as int].id == id,
                None => forall|k: int| 0 <= k < self.stamps@.len() ==> self.stamps@[k].id != id,
            },
    {
        let mut si: usize = 0;
        while si < self.stamps.len()
            invariant
                si <= self.stamps@.len(),
                forall|k: int| 0 <= k < si ==> self.stamps@[k].id != id,
            decreases self.stamps@.len() - si,
        {
            if self.stamps[si].id == id {
                return Some(si);
            }
            si += 1;
        }
        None
    }

    fn compute_max_stamp(rank_stamps: &Vec<Option<BatchSeq>>) -> (res: BatchSeq)
        ensures
            res == max_rank_stamp(rank_stamps@, rank_stamps@.len() as int),
    {
        let n_rs = rank_stamps.len();
        let mut max_s: BatchSeq = 0;
        let mut ri: usize = 0;
        while ri < n_rs
            invariant
                ri <= n_rs,
                n_rs == rank_stamps@.len(),
                max_s == max_rank_stamp(rank_stamps@, ri as int),
            decreases n_rs - ri,
        {
            if let Some(s) = rank_stamps[ri] {
                if s > max_s {
                    max_s = s;
                }
            }
            ri += 1;
        }
        max_s
    }

    /// The `Stamp` job at `at` is the only job of the log that carries stamp `id`, because
    /// `spec_jobs_wf` keeps stamp ids pairwise distinct across the job log.
    proof fn lemma_stamp_job_unique(pre: Self, at: int, id: StampId, position: Position, unit: Unit)
        requires
            pre.spec_jobs_wf(),
            0 <= at < pre.jobs@.len(),
            pre.jobs@[at] == (ExecutorJob::Stamp { id, position, unit }),
        ensures
            forall|ji: int| 0 <= ji < pre.jobs@.len() ==>
                match #[trigger] pre.jobs@[ji] {
                    ExecutorJob::Stamp { id: other,.. } => other == id ==> ji == at,
                    _ => true,
                },
    {
        assert forall|ji: int| 0 <= ji < pre.jobs@.len() implies
            match #[trigger] pre.jobs@[ji] {
                ExecutorJob::Stamp { id: other,.. } => other == id ==> ji == at,
                _ => true,
            }
        by {
            if ji != at {
                assert(match (pre.jobs@[ji], pre.jobs@[at]) {
                    (ExecutorJob::Stamp { id: id1,.. }, ExecutorJob::Stamp { id: id2,.. }) => id1 != id2,
                    _ => true,
                });
            }
        };
    }

    /// Applying the `Stamp` job at `at` on rank `r_idx` (recording its stamp in the pending entry
    /// `idx`, which is `removed` once every rank has applied the job) preserves `spec_stamps_wf`.
    ///
    /// The proof uses one fact of `spec_jobs_wf`: no other job carries stamp `id`. Its definition
    /// is hidden and that fact is supplied by [`Self::lemma_stamp_job_unique`] instead, because the
    /// pairwise stamp-id quantifier of `spec_jobs_wf` is instantiated for every pair of job terms
    /// and the three nested-quantifier conjuncts proved here create many such terms.
    #[verifier::spinoff_prover]
    proof fn lemma_stamp_step_preserves_stamps_wf(
        pre: Self,
        post: Self,
        r_idx: int,
        at: int,
        id: StampId,
        position: Position,
        unit: Unit,
        idx: int,
        removed: bool,
    )
        requires
            pre.inv(),
            0 <= r_idx < pre.ranks@.len(),
            at == pre.ranks@[r_idx].at,
            0 <= at < pre.jobs@.len(),
            pre.jobs@[at] == (ExecutorJob::Stamp { id, position, unit }),
            post.jobs@ == pre.jobs@,
            post.ranks@.len() == pre.ranks@.len(),
            post.ranks@[r_idx].at == at + 1,
            forall|r: int| 0 <= r < pre.ranks@.len() && r != r_idx ==> post.ranks@[r] == pre.ranks@[r],
            0 <= idx < pre.stamps@.len(),
            pre.stamps@[idx].id == id,
            if removed {
                &&& post.stamps@ =~= pre.stamps@.remove(idx)
                &&& forall|r: int| 0 <= r < post.ranks@.len() ==> post.ranks@[r].at > at
            } else {
                &&& post.stamps@.len() == pre.stamps@.len()
                &&& forall|k: int| 0 <= k < post.stamps@.len() && k != idx ==> post.stamps@[k] == pre.stamps@[k]
                &&& post.stamps@[idx].id == id
                &&& post.stamps@[idx].position == position
                &&& post.stamps@[idx].unit == unit
                &&& post.stamps@[idx].rank_stamps@ =~= pre.stamps@[idx].rank_stamps@.update(
                    r_idx,
                    Some(spec_batches_before(pre.jobs@, at) as BatchSeq),
                )
                &&& post.stamps@[idx].collected as int == count_some(
                    post.stamps@[idx].rank_stamps@,
                    post.stamps@[idx].rank_stamps@.len() as int,
                )
                &&& post.stamps@[idx].collected < post.ranks@.len()
            },
        ensures
            post.spec_stamps_wf(),
    {
        hide(Executor::spec_jobs_wf);
        Self::lemma_stamp_job_unique(pre, at, id, position, unit);

        assert forall|si: int, sj: int|
            0 <= si < post.stamps@.len() && 0 <= sj < post.stamps@.len() && si != sj
            implies post.stamps@[si].id != post.stamps@[sj].id
        by {
            if removed {
                let osi = if si < idx { si } else { si + 1 };
                let osj = if sj < idx { sj } else { sj + 1 };
                assert(post.stamps@[si] == pre.stamps@[osi]);
                assert(post.stamps@[sj] == pre.stamps@[osj]);
                assert(osi != osj);
            } else {
                assert(post.stamps@[si].id == pre.stamps@[si].id);
                assert(post.stamps@[sj].id == pre.stamps@[sj].id);
            }
        };
        assert forall|k: int| 0 <= k < post.stamps@.len() implies {
            let e = #[trigger] post.stamps@[k];
            &&& e.rank_stamps@.len() == post.ranks@.len()
            &&& e.collected as int == count_some(e.rank_stamps@, e.rank_stamps@.len() as int)
            &&& e.collected < post.ranks@.len()
            &&& exists|ji: int|
                0 <= ji < post.jobs@.len()
                && post.jobs@[ji] == (ExecutorJob::Stamp {
                    id: e.id, position: e.position, unit: e.unit,
                })
                && (forall|r: int| 0 <= r < post.ranks@.len() ==>
                    if post.ranks@[r].at > ji {
                        e.rank_stamps@[r] == Some(spec_batches_before(post.jobs@, ji) as BatchSeq)
                    } else {
                        e.rank_stamps@[r].is_none()
                    })
        } by {
            let e = post.stamps@[k];
            if !removed && k == idx {
                let pre_e = pre.stamps@[idx];
                assert(pre.jobs@[at] == (ExecutorJob::Stamp { id: pre_e.id, position: pre_e.position, unit: pre_e.unit }));
                let ji = choose|ji: int|
                    0 <= ji < pre.jobs@.len()
                    && pre.jobs@[ji] == (ExecutorJob::Stamp {
                        id: pre_e.id, position: pre_e.position, unit: pre_e.unit,
                    })
                    && (forall|r: int| 0 <= r < pre.ranks@.len() ==>
                        if pre.ranks@[r].at > ji {
                            pre_e.rank_stamps@[r] == Some(spec_batches_before(pre.jobs@, ji) as BatchSeq)
                        } else {
                            pre_e.rank_stamps@[r].is_none()
                        });
                assert(ji == at);
                assert(post.jobs@[at] == (ExecutorJob::Stamp {
                    id: e.id, position: e.position, unit: e.unit,
                }));
            } else {
                let old_k = if removed {
                    if k < idx { k } else { k + 1 }
                } else {
                    k
                };
                assert(pre.stamps@[old_k] == e);
                assert(old_k != idx);
                assert(e.id != id);
                let ji = choose|ji: int|
                    0 <= ji < pre.jobs@.len()
                    && pre.jobs@[ji] == (ExecutorJob::Stamp {
                        id: e.id, position: e.position, unit: e.unit,
                    })
                    && (forall|r: int| 0 <= r < pre.ranks@.len() ==>
                        if pre.ranks@[r].at > ji {
                            e.rank_stamps@[r] == Some(spec_batches_before(pre.jobs@, ji) as BatchSeq)
                        } else {
                            e.rank_stamps@[r].is_none()
                        });
                assert(ji != at);
            }
        };
        assert forall|ji: int| 0 <= ji < post.jobs@.len() implies
            match #[trigger] post.jobs@[ji] {
                ExecutorJob::Stamp { id: sid, position: sp, unit: su } =>
                    (exists|r: int| 0 <= r < post.ranks@.len() && post.ranks@[r].at <= ji) ==>
                        exists|k: int|
                            0 <= k < post.stamps@.len()
                            && post.stamps@[k].id == sid
                            && post.stamps@[k].position == sp
                            && post.stamps@[k].unit == su,
                _ => true,
            }
        by {
            if let ExecutorJob::Stamp { id: sid, position: sp, unit: su } = post.jobs@[ji] {
                if exists|r: int| 0 <= r < post.ranks@.len() && post.ranks@[r].at <= ji {
                    let r = choose|r: int| 0 <= r < post.ranks@.len() && post.ranks@[r].at <= ji;
                    assert(pre.ranks@[r].at <= ji);
                    let old_k = choose|old_k: int|
                        0 <= old_k < pre.stamps@.len()
                        && pre.stamps@[old_k].id == sid
                        && pre.stamps@[old_k].position == sp
                        && pre.stamps@[old_k].unit == su;
                    if sid == id {
                        assert(ji == at);
                        assert(!removed);
                        assert(old_k == idx);
                        assert(post.stamps@[idx].id == sid
                            && post.stamps@[idx].position == sp
                            && post.stamps@[idx].unit == su);
                    } else {
                        assert(old_k != idx);
                        if !removed {
                            assert(post.stamps@[old_k] == pre.stamps@[old_k]);
                        } else {
                            let new_k = if old_k < idx { old_k } else { old_k - 1 };
                            assert(post.stamps@[new_k] == pre.stamps@[old_k]);
                        }
                    }
                }
            }
        };
    }

    fn handle_rank_step_stamp(
        &mut self,
        Ghost(rank): Ghost<u32>,
        r_idx: usize,
        at: usize,
        id: StampId,
        position: Position,
        Ghost(unit): Ghost<Unit>,
    )
        requires
            old(self).inv(),
            r_idx == rank as usize,
            r_idx < old(self).ranks@.len(),
            at == old(self).ranks@[r_idx as int].at,
            at < old(self).jobs@.len(),
            at < usize::MAX,
            old(self).jobs@[at as int] == (ExecutorJob::Stamp { id, position, unit }),
        ensures
            final(self).inv(),
            Self::spec_rank_step(*old(self), *final(self), rank),
    {
        proof {
            assert(old(self).spec_rank_wf(r_idx as int));
        }
        let mut rk = vec_replace(
            &mut self.ranks,
            r_idx,
            RankState {
                at: 0,
                table: Vec::new(),
                launched: 0,
                running: RunningQueue::new(),
                done: 0,
                ended: 0,
            },
        );
        rk.at = at + 1;
        table_remove(&mut rk.table, position);
        let launched = rk.launched;
        self.ranks.set(r_idx, rk);

        let found = self.find_stamp_idx(id);
        let Some(idx) = found else {
            proof {
                assert(0 <= (r_idx as int) && (r_idx as int) < old(self).ranks@.len()
                    && old(self).ranks@[r_idx as int].at <= at);
                assert(old(self).jobs@[at as int] == (ExecutorJob::Stamp { id, position, unit }));
                let k = choose|k: int|
                    0 <= k < old(self).stamps@.len()
                    && old(self).stamps@[k].id == id
                    && old(self).stamps@[k].position == position
                    && old(self).stamps@[k].unit == unit;
                assert(self.stamps@[k].id == id);
                assert(self.stamps@[k].id != id);
                assert(false);
            }
            return;
        };

        let mut entry = vec_replace(
            &mut self.stamps,
            idx,
            StampEntry {
                id: 0,
                position: 0,
                unit: 0,
                rank_stamps: Vec::new(),
                collected: 0,
            },
        );
        proof {
            let ji = choose|ji: int|
                0 <= ji < self.jobs@.len()
                && self.jobs@[ji] == (ExecutorJob::Stamp {
                    id: entry.id,
                    position: entry.position,
                    unit: entry.unit,
                })
                && (forall|r: int| 0 <= r < old(self).ranks@.len() ==>
                    if old(self).ranks@[r].at > ji {
                        entry.rank_stamps@[r] == Some(spec_batches_before(self.jobs@, ji) as BatchSeq)
                    } else {
                        entry.rank_stamps@[r].is_none()
                    });
            assert(ji == at as int);
            assert(entry.position == position && entry.unit == unit);
            assert(entry.rank_stamps@[r_idx as int].is_none());
            assert(launched as int == spec_batches_before(self.jobs@, at as int));
            lemma_count_some_set(
                entry.rank_stamps@,
                r_idx as int,
                launched,
                entry.rank_stamps@.len() as int,
            );
        }
        entry.rank_stamps.set(r_idx, Some(launched));
        entry.collected += 1;

        let ghost removed: bool;
        if entry.collected == self.ranks.len() {
            let max_s = Self::compute_max_stamp(&entry.rank_stamps);
            proof {
                let n_rs = entry.rank_stamps@.len() as int;
                lemma_count_some_bound(entry.rank_stamps@, n_rs);
                assert forall|r: int| 0 <= r < n_rs implies
                    entry.rank_stamps@[r] == Some(launched)
                by {
                    assert(entry.rank_stamps@[r].is_some());
                };
                lemma_max_rank_stamp_const(entry.rank_stamps@, n_rs, launched);
                assert(max_s == launched);
                assert(max_s as int == spec_batches_before(self.jobs@, at as int));
                assert forall|r: int| 0 <= r < self.ranks@.len() implies
                    self.ranks@[r].at > at
                by {
                    if r != r_idx as int {
                        assert(entry.rank_stamps@[r].is_some());
                        assert(old(self).ranks@[r].at > at);
                    }
                };
            }
            let _ = self.stamps.remove(idx);
            self.outputs.push_back(ExecutorOutput::SubmitStamped {
                id,
                position: entry.position,
                unit: entry.unit,
                stamp: max_s,
            });
            proof { removed = true; }
        } else {
            self.stamps.set(idx, entry);
            proof { removed = false; }
        }

        proof {
            assert forall|r: int| 0 <= r < self.ranks@.len() implies self.spec_rank_wf(r) by {
                if r != r_idx as int {
                    assert(old(self).spec_rank_wf(r));
                }
            };
            Self::lemma_stamp_step_preserves_stamps_wf(
                *old(self),
                *self,
                r_idx as int,
                at as int,
                id,
                position,
                unit,
                idx as int,
                removed,
            );
        }
    }

    fn handle_rank_step(&mut self, rank: u32)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            Self::spec_rank_step(*old(self), *final(self), rank),
    {
        let r_idx = rank as usize;
        if r_idx >= self.ranks.len() {
            return;
        }
        let at = self.ranks[r_idx].at;
        if at >= self.jobs.len() {
            return;
        }
        match self.jobs[at] {
            ExecutorJob::Map { position, unit } =>
                self.handle_rank_step_map(Ghost(rank), r_idx, at, position, unit),
            ExecutorJob::Batch { seq } =>
                self.handle_rank_step_batch(Ghost(rank), r_idx, at, seq),
            ExecutorJob::Stamp { id, position, unit: _unit } =>
                self.handle_rank_step_stamp(Ghost(rank), r_idx, at, id, position, Ghost(_unit)),
        }
    }

    fn handle_device_end(&mut self, rank: u32)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            Self::spec_device_end(*old(self), *final(self), rank),
    {
        let r_idx = rank as usize;
        if r_idx >= self.ranks.len() {
            return;
        }
                proof {
                    assert(old(self).spec_rank_wf(r_idx as int));
                }
                let mut rk = vec_replace(
                    &mut self.ranks,
                    r_idx,
                    RankState {
                        at: 0,
                        table: Vec::new(),
                        launched: 0,
                        running: RunningQueue::new(),
                        done: 0,
                        ended: 0,
                    },
                );
                if let Some((seq, _)) = rk.running.pop_front() {
                    rk.done = seq;
                }
                self.ranks.set(r_idx, rk);
                proof {
                    assert forall|r: int| 0 <= r < self.ranks@.len() implies self.spec_rank_wf(r) by {
                        if r != r_idx as int {
                            assert(old(self).spec_rank_wf(r));
                        }
                    };
                    if old(self).spec_rank_running(r_idx as int).len() > 0 {
                        assert(self.spec_rank_running(r_idx as int)
                            =~= old(self).spec_rank_running(r_idx as int)
.subrange(1, old(self).spec_rank_running(r_idx as int).len() as int));
                    } else {
                        assert(self.spec_rank_running(r_idx as int)
                            =~= old(self).spec_rank_running(r_idx as int));
                    }
                }
    }

    fn handle_report_ended(&mut self, rank: u32)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            Self::spec_report_ended(*old(self), *final(self), rank),
    {
        let r_idx = rank as usize;
        if r_idx >= self.ranks.len() {
            return;
        }
                proof {
                    assert(old(self).spec_rank_wf(r_idx as int));
                }
                let done_val = self.ranks[r_idx].done;
                let ended_val = self.ranks[r_idx].ended;
                if done_val > ended_val {
                    let mut rk = vec_replace(
                        &mut self.ranks,
                        r_idx,
                        RankState {
                            at: 0,
                            table: Vec::new(),
                            launched: 0,
                            running: RunningQueue::new(),
                            done: 0,
                            ended: 0,
                        },
                    );
                    rk.ended = done_val;
                    self.ranks.set(r_idx, rk);
                }

                let n = self.ranks.len();
                let mut level = self.ranks[0].ended;
                let mut i: usize = 1;
                while i < n
                    invariant
                        1 <= i <= n,
                        n == self.ranks@.len(),
                        level == min_ended(self.ranks@, i as int),
                    decreases n - i,
                {
                    let e = self.ranks[i].ended;
                    if e < level {
                        level = e;
                    }
                    i += 1;
                }

                proof {
                    lemma_min_ended_props(self.ranks@, n as int);
                }

                if level > self.word {
                    self.word = level;
                    self.outputs
.push_back(ExecutorOutput::WordAdvanced { word: self.word });
                }
                proof {
                    assert forall|r: int| 0 <= r < self.ranks@.len() implies self.spec_rank_wf(r) by {
                        assert(old(self).spec_rank_wf(r));
                        assert(self.ranks@[r].at == old(self).ranks@[r].at);
                        assert(self.ranks@[r].table == old(self).ranks@[r].table);
                        assert(self.ranks@[r].launched == old(self).ranks@[r].launched);
                        assert(self.ranks@[r].running == old(self).ranks@[r].running);
                        assert(self.ranks@[r].done == old(self).ranks@[r].done);
                        assert(self.ranks@[r].ended <= self.ranks@[r].done);
                    };
                }
    }
}

impl Machine for Executor {
    type Input = ExecutorInput;
    type Output = ExecutorOutput;

    open spec fn inv(&self) -> bool {
        self.spec_inv()
    }

    open spec fn spec_step(pre: Self, post: Self, input: Self::Input) -> bool {
        Self::spec_exec_next(pre, post, input)
    }

    fn take(&mut self, input: ExecutorInput) {
        match input {
            ExecutorInput::Map { position, unit } => self.handle_map(position, unit),
            ExecutorInput::Release { position, unit } => self.handle_release(position, unit),
            ExecutorInput::HandBatch => self.handle_hand_batch(),
            ExecutorInput::RankStep { rank } => self.handle_rank_step(rank),
            ExecutorInput::DeviceEnd { rank } => self.handle_device_end(rank),
            ExecutorInput::ReportEnded { rank } => self.handle_report_ended(rank),
        }
    }

    fn next(&mut self) -> Option<ExecutorOutput> {
        let out = self.outputs.pop_front();
        proof {
            assert forall|r: int| 0 <= r < self.ranks@.len() implies self.spec_rank_wf(r) by {
                assert(old(self).spec_rank_wf(r));
            };
        }
        out
    }
}

// ---------------------------------------------------------------------------
// Executor safety theorems: X1 (Mapped), X2 (Stamped), X3 (Completed & Rising), X4 (Isolated)
// ---------------------------------------------------------------------------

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

impl Executor {
    /// Verifies `KvExecutor.tla` guarantees: monotonic `completed` word never exceeds any rank's
    /// awaited batch `done`, and running batches are strictly ascending per rank.
    ///
    /// # Errors
    ///
    /// Describes the first invariant violation detected.
    pub fn check(&self) -> Result<(), String> {
        for (idx, r) in self.ranks.iter().enumerate() {
            if self.word > r.done {
                return Err(format!(
                    "completed word {} exceeds rank {idx} done {} (A3)",
                    self.word, r.done
                ));
            }
            if r.ended > r.done || r.done > r.launched {
                return Err(format!(
                    "rank {idx} ordering violated: ended={} done={} launched={}",
                    r.ended, r.done, r.launched
                ));
            }
            let mut prev = r.done;
            for slot in &r.running.slots[r.running.head..] {
                if let Some((seq, _)) = slot {
                    if *seq <= prev {
                        return Err(format!("rank {idx} stream batches out of order"));
                    }
                    prev = *seq;
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::harness;
    use crate::machine::drain;

    #[test]
    fn executor_stamps_max_across_ranks_and_advances_completed_word_by_min() {
        let mut exec = Executor::new(2);
        exec.take(ExecutorInput::Map {
            position: 0,
            unit: 7,
        });
        exec.take(ExecutorInput::HandBatch);
        exec.take(ExecutorInput::Release {
            position: 0,
            unit: 7,
        });
        // Rank 0 applies map, batch 1, stamp (stamp=1).
        for _ in 0..3 {
            exec.take(ExecutorInput::RankStep { rank: 0 });
        }
        assert!(drain(&mut exec).is_empty());
        // Rank 1 applies map, batch 1, stamp (stamp=1) -> submits stamped release with stamp 1.
        for _ in 0..3 {
            exec.take(ExecutorInput::RankStep { rank: 1 });
        }
        assert_eq!(
            drain(&mut exec),
            vec![ExecutorOutput::SubmitStamped {
                id: 1,
                position: 0,
                unit: 7,
                stamp: 1,
            }]
        );
        // Only rank 0 finishes -> completed word stays 0.
        exec.take(ExecutorInput::DeviceEnd { rank: 0 });
        exec.take(ExecutorInput::ReportEnded { rank: 0 });
        assert!(drain(&mut exec).is_empty());
        assert_eq!(exec.completed_word(), 0);
        // Rank 1 finishes -> completed word rises to 1.
        exec.take(ExecutorInput::DeviceEnd { rank: 1 });
        exec.take(ExecutorInput::ReportEnded { rank: 1 });
        assert_eq!(
            drain(&mut exec),
            vec![ExecutorOutput::WordAdvanced { word: 1 }]
        );
        assert_eq!(exec.completed_word(), 1);
        assert!(exec.check().is_ok());

        // Exhaustive small enumeration via shared harness.
        let mut start = Executor::new(2);
        start.take(ExecutorInput::Map {
            position: 0,
            unit: 1,
        });
        start.take(ExecutorInput::HandBatch);
        start.take(ExecutorInput::Release {
            position: 0,
            unit: 1,
        });
        let alphabet = vec![
            ExecutorInput::RankStep { rank: 0 },
            ExecutorInput::RankStep { rank: 1 },
            ExecutorInput::DeviceEnd { rank: 0 },
            ExecutorInput::DeviceEnd { rank: 1 },
            ExecutorInput::ReportEnded { rank: 0 },
            ExecutorInput::ReportEnded { rank: 1 },
        ];
        let report = harness::enumerate(
            start,
            6,
            Clone::clone,
            |s, _| s.clone(),
            |s| {
                format!(
                    "{}|{:?}|{:?}|{:?}",
                    s.word,
                    s.ranks.iter().map(|r| r.at).collect::<Vec<_>>(),
                    s.ranks.iter().map(|r| r.done).collect::<Vec<_>>(),
                    s.ranks.iter().map(|r| r.ended).collect::<Vec<_>>()
                )
            },
            |_| alphabet.clone(),
            Executor::check,
            |_| {},
        )
        .unwrap();
        assert!(report.states > 10 && report.transitions > 60);
    }
}
