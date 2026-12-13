//! Structural, reference-count, and P1/P2 role-isolation invariants for [`super::BufferPool`].

use vstd::prelude::*;

use crate::collections::DenseMap;
#[cfg(verus_keep_ghost)]
use crate::collections::{
    FifoQueue, lemma_seq_sum_at, lemma_seq_sum_concat, lemma_seq_sum_eq, lemma_seq_sum_ext,
    lemma_seq_sum_insert, lemma_seq_sum_pos, lemma_seq_sum_push, lemma_seq_sum_remove,
    lemma_seq_sum_reverse, lemma_seq_sum_swap_remove, lemma_seq_sum_update, lemma_seq_sum_zero,
    seq_sum,
};
#[cfg(verus_keep_ghost)]
use crate::key::Key;
use crate::storage::GroupId;
#[cfg(verus_keep_ghost)]
use crate::storage::{Completion, OwnerId, RequestId};

#[cfg(verus_keep_ghost)]
use super::BufferPool;
#[cfg(verus_keep_ghost)]
use super::maintenance;
#[cfg(verus_keep_ghost)]
use super::pages::{HeldEnd, Placing};
#[cfg(verus_keep_ghost)]
use super::proofs::memories_indices_wf;
use super::region::Region;
#[cfg(verus_keep_ghost)]
use super::region::Run;
use super::types::*;

verus! {

/// Every owner's per-class block table has strictly ascending positions (`table_sorted`).
pub(crate) open spec fn owner_tables_wf(owners: Map<(ClientId, OwnerId), Owner>) -> bool {
    forall|o: (ClientId, OwnerId), cls: int|
        #![trigger owners[o].tables@[cls]]
        owners.dom().contains(o) && 0 <= cls < owners[o].tables@.len()
            ==> table_sorted(owners[o].tables@[cls]@)
}

/// P8 pair predicate: two fill copies never target overlapping memories of the same block.
pub(crate) open spec fn copy_fill_disjoint_pair(c1: Copy, c2: Copy) -> bool {
    !(c1.fill && c2.fill && c1.write == c2.write && c1.memory.meets_spec(c2.memory))
}

/// P8 intra-task fill disjointness: no two fill copies in one task overlap on `(write, memory)`.
pub(crate) open spec fn copy_list_fill_disjoint(list: Seq<Copy>) -> bool {
    forall|i: int, j: int|
        #![trigger list[i], list[j]]
        0 <= i < j < list.len() ==> copy_fill_disjoint_pair(list[i], list[j])
}

/// P8 cross-task and intra-task fill disjointness across all in-flight copies.
pub(crate) open spec fn copies_fill_disjoint(
    copies: Map<(QueueId, RequestId), Vec<Copy>>,
) -> bool {
    &&& forall|k: (QueueId, RequestId)|
        #![trigger copies[k]]
        copies.dom().contains(k) ==> copy_list_fill_disjoint(copies[k]@)
    &&& forall|k1: (QueueId, RequestId), k2: (QueueId, RequestId), i1: int, i2: int|
        #![trigger copies[k1]@[i1], copies[k2]@[i2]]
        copies.dom().contains(k1)
            && copies.dom().contains(k2)
            && k1 != k2
            && 0 <= i1 < copies[k1]@.len()
            && 0 <= i2 < copies[k2]@.len()
        ==> copy_fill_disjoint_pair(copies[k1]@[i1], copies[k2]@[i2])
}

/// Whether any in-flight copy in `copies` fills a memory overlapping `memory` of `block_id`.
pub(crate) open spec fn copies_has_fill(
    copies: Map<(QueueId, RequestId), Vec<Copy>>,
    block_id: BlockId,
    memory: Memories,
) -> bool {
    exists|k: (QueueId, RequestId), j: int|
        #![trigger copies[k]@[j]]
        copies.dom().contains(k)
            && 0 <= j < copies[k]@.len()
            && copies[k]@[j].fill
            && copies[k]@[j].write == block_id
            && copies[k]@[j].memory.meets_spec(memory)
}

/// Concrete P5 trial-visibility check for `maker` seen by `client`.
pub(crate) open spec fn spec_visible_client(
    sessions: Map<ClientId, u64>,
    maker: Option<u64>,
    client: ClientId,
) -> bool {
    match maker {
        None => true,
        Some(m) => sessions.dom().contains(client) && sessions[client] == m,
    }
}

/// Concrete P5 visibility stamp of a copy created by `client`.
pub(crate) open spec fn spec_made_by_client(
    sessions: Map<ClientId, u64>,
    trial: Map<u64, bool>,
    client: ClientId,
) -> Option<u64> {
    if !sessions.dom().contains(client) {
        None
    } else {
        let epoch = sessions[client];
        if trial.dom().contains(epoch) && !trial[epoch] {
            None
        } else {
            Some(epoch)
        }
    }
}

/// Pairwise disjointness of runs across distinct live blocks in the arena (P3).
pub(crate) open spec fn blocks_disjoint(blocks: Seq<Option<Block>>) -> bool {
    forall|b1: int, b2: int, k1: int, k2: int|
        #![trigger blocks[b1].unwrap().runs@[k1], blocks[b2].unwrap().runs@[k2]]
        0 <= b1 < blocks.len()
            && 0 <= b2 < blocks.len()
            && b1 != b2
            && blocks[b1].is_some()
            && blocks[b2].is_some()
            && 0 <= k1 < blocks[b1].unwrap().runs@.len()
            && 0 <= k2 < blocks[b2].unwrap().runs@.len()
            && blocks[b1].unwrap().runs@[k1].region == blocks[b2].unwrap().runs@[k2].region
        ==> blocks[b1].unwrap().runs@[k1].unit_set().disjoint(
            blocks[b2].unwrap().runs@[k2].unit_set(),
        )
}

/// The free list `free` names exactly the empty slots of the block table `blocks`, each once.
/// A slot joins the list when the pool reclaims its block and leaves it when the pool reuses
/// it for a new block, from the end of the list; no other step empties or fills a slot.
#[verifier::opaque]
pub(crate) open spec fn free_blocks_wf(free: Seq<BlockId>, blocks: Seq<Option<Block>>) -> bool {
    &&& forall|i: int|
        0 <= i < free.len() ==> {
            &&& ((#[trigger] free[i]) as int) < blocks.len()
            &&& blocks[free[i] as int].is_none()
        }
    &&& forall|i: int, j: int|
        #![trigger free[i], free[j]]
        0 <= i < j < free.len() ==> free[i] != free[j]
    &&& forall|b: BlockId|
        (b as int) < blocks.len() && (#[trigger] blocks[b as int]).is_none() ==> free.contains(b)
}

/// A step that leaves every slot of the block table holding a block or empty as it was keeps
/// the free list exact.
pub(crate) proof fn lemma_free_blocks_same_slots(
    free: Seq<BlockId>,
    pre: Seq<Option<Block>>,
    post: Seq<Option<Block>>,
)
    requires
        free_blocks_wf(free, pre),
        post.len() == pre.len(),
        forall|b: int| 0 <= b < pre.len() ==> (#[trigger] post[b]).is_some() == pre[b].is_some(),
    ensures
        free_blocks_wf(free, post),
{
    reveal(free_blocks_wf);
    assert forall|i: int| 0 <= i < free.len() implies {
        &&& ((#[trigger] free[i]) as int) < post.len()
        &&& post[free[i] as int].is_none()
    } by {
        assert(pre[free[i] as int].is_none());
    };
    assert forall|b: BlockId|
        (b as int) < post.len() && (#[trigger] post[b as int]).is_none() implies free.contains(b)
    by {
        assert(pre[b as int].is_none());
    };
}

/// Reclaiming the block of slot `id` and pushing `id` on the free list keeps the list exact.
pub(crate) proof fn lemma_free_blocks_reclaim(free: Seq<BlockId>, pre: Seq<Option<Block>>, id: BlockId)
    requires
        free_blocks_wf(free, pre),
        (id as int) < pre.len(),
        pre[id as int].is_some(),
    ensures
        free_blocks_wf(free.push(id), pre.update(id as int, None)),
{
    reveal(free_blocks_wf);
    let post = pre.update(id as int, None);
    let next = free.push(id);
    assert forall|i: int| 0 <= i < next.len() implies {
        &&& ((#[trigger] next[i]) as int) < post.len()
        &&& post[next[i] as int].is_none()
    } by {
        if i < free.len() {
            assert(next[i] == free[i]);
            assert(pre[free[i] as int].is_none());
        }
    };
    assert forall|i: int, j: int|
        #![trigger next[i], next[j]]
        0 <= i < j < next.len() implies next[i] != next[j]
    by {
        assert(next[i] == free[i]);
        if j < free.len() {
            assert(next[j] == free[j]);
        } else {
            assert(pre[free[i] as int].is_none());
        }
    };
    assert forall|b: BlockId|
        (b as int) < post.len() && (#[trigger] post[b as int]).is_none() implies next.contains(b)
    by {
        if b == id {
            assert(next[free.len() as int] == id);
        } else {
            assert(pre[b as int].is_none());
            let i = choose|i: int| 0 <= i < free.len() && free[i] == b;
            assert(next[i] == free[i]);
        }
    };
}

/// The last slot of a non-empty exact free list is empty; filling it with `block` and popping it
/// keeps the list exact.
pub(crate) proof fn lemma_free_blocks_reuse(free: Seq<BlockId>, pre: Seq<Option<Block>>, block: Block)
    requires
        free_blocks_wf(free, pre),
        free.len() > 0,
    ensures
        (free.last() as int) < pre.len(),
        pre[free.last() as int].is_none(),
        free_blocks_wf(free.drop_last(), pre.update(free.last() as int, Some(block))),
{
    reveal(free_blocks_wf);
    let id = free.last();
    let last = free.len() - 1;
    let post = pre.update(id as int, Some(block));
    let rest = free.drop_last();
    assert(free[last] == id);
    assert forall|i: int| 0 <= i < rest.len() implies {
        &&& ((#[trigger] rest[i]) as int) < post.len()
        &&& post[rest[i] as int].is_none()
    } by {
        assert(rest[i] == free[i]);
        assert(free[i] != free[last]);
        assert(pre[free[i] as int].is_none());
    };
    assert forall|i: int, j: int|
        #![trigger rest[i], rest[j]]
        0 <= i < j < rest.len() implies rest[i] != rest[j]
    by {
        assert(rest[i] == free[i] && rest[j] == free[j]);
    };
    assert forall|b: BlockId|
        (b as int) < post.len() && (#[trigger] post[b as int]).is_none() implies rest.contains(b)
    by {
        assert(b != id);
        assert(pre[b as int].is_none());
        let i = choose|i: int| 0 <= i < free.len() && free[i] == b;
        assert(i != last);
        assert(rest[i] == free[i]);
    };
}

/// With an empty free list the block table has no empty slot, so a block appended to it keeps
/// the list exact.
pub(crate) proof fn lemma_free_blocks_append(free: Seq<BlockId>, pre: Seq<Option<Block>>, block: Block)
    requires
        free_blocks_wf(free, pre),
        free.len() == 0,
    ensures
        free_blocks_wf(free, pre.push(Some(block))),
{
    reveal(free_blocks_wf);
    let post = pre.push(Some(block));
    assert forall|b: BlockId|
        (b as int) < post.len() && (#[trigger] post[b as int]).is_none() implies free.contains(b)
    by {
        assert((b as int) < pre.len());
        assert(pre[b as int] == post[b as int]);
    };
}

/// `pre` is a prefix of `post`: what `pre` holds stays, in order, with anything new after it.
pub open spec fn seq_extends<T>(pre: Seq<T>, post: Seq<T>) -> bool {
    &&& pre.len() <= post.len()
    &&& forall|i: int| 0 <= i < pre.len() ==> #[trigger] post[i] == pre[i]
}

/// Prefix extension is transitive.
pub proof fn lemma_seq_extends_trans<T>(a: Seq<T>, b: Seq<T>, c: Seq<T>)
    requires
        seq_extends(a, b),
        seq_extends(b, c),
    ensures
        seq_extends(a, c),
{
    assert forall|i: int| 0 <= i < a.len() implies #[trigger] c[i] == a[i] by {
        assert(b[i] == a[i]);
        assert(c[i] == b[i]);
    };
}

/// Pointwise equality of `ghost_held`, `ghost_priv`, and `ghost_commit` between `pre` and `post`.
pub open(crate) spec fn keeps_held(pre: BufferPool, post: BufferPool) -> bool {
    &&& held_eq(post._ghost_held@, pre._ghost_held@)
    &&& held_eq(post._ghost_priv@, pre._ghost_priv@)
    &&& held_eq(post._ghost_commit@, pre._ghost_commit@)
    &&& post._ghost_closing@ == pre._ghost_closing@
}

/// `keeps_held` is transitive across sequential steps.
pub(crate) proof fn lemma_keeps_held_trans(a: BufferPool, b: BufferPool, c: BufferPool)
    requires
        keeps_held(a, b),
        keeps_held(b, c),
    ensures
        keeps_held(a, c),
{
    assert forall|bid: BlockId| #[trigger] held_at(c._ghost_held@, bid) == held_at(a._ghost_held@, bid) by {
        assert(held_at(b._ghost_held@, bid) == held_at(a._ghost_held@, bid));
    };
    assert forall|bid: BlockId| #[trigger] held_at(c._ghost_priv@, bid) == held_at(a._ghost_priv@, bid) by {
        assert(held_at(b._ghost_priv@, bid) == held_at(a._ghost_priv@, bid));
    };
    assert forall|bid: BlockId| #[trigger] held_at(c._ghost_commit@, bid) == held_at(a._ghost_commit@, bid) by {
        assert(held_at(b._ghost_commit@, bid) == held_at(a._ghost_commit@, bid));
    };
}

/// Preserves block liveness, non-empty validity, backing storage, and private-owner placement
/// for every block carrying an in-flight `ghost_commit` token in `post`.
pub open(crate) spec fn keeps_pending_commits(pre: BufferPool, post: BufferPool) -> bool {
    &&& forall|b: BlockId|
        #[trigger] held_at(post._ghost_commit@, b) >= 1
            && (b as int) < pre.store.blocks@.len()
            && pre.store.blocks@[b as int].is_some()
        ==> {
            &&& (b as int) < post.store.blocks@.len()
            &&& post.store.blocks@[b as int].is_some()
            &&& (pre.store.blocks@[b as int].unwrap().valid.nonempty_spec()
                ==> post.store.blocks@[b as int].unwrap().valid.nonempty_spec())
            &&& (pre.store.blocks@[b as int].unwrap().has_storage_spec()
                ==> post.store.blocks@[b as int].unwrap().has_storage_spec())
        }
    &&& forall|client: ClientId, owner: OwnerId, class: u8, at: u32, b: BlockId|
        #![trigger owner_priv_at_ok(post.workload.owners.vals_spec(), post.workload.owners.map_view(), client, owner, class, at, b)]
        held_at(post._ghost_commit@, b) >= 1
            && owner_priv_at_ok(pre.workload.owners.vals_spec(), pre.workload.owners.map_view(), client, owner, class, at, b)
        ==> owner_priv_at_ok(post.workload.owners.vals_spec(), post.workload.owners.map_view(), client, owner, class, at, b)
}

/// What every handler does to the pool's outputs: the completions, the tasks to start and to
/// stop, and the span events already queued stay queued in the same order with any new ones
/// after them, and no control response is queued (only [`crate::Machine::take`] queues those,
/// one per control input).
pub open(crate) spec fn keeps_outputs(pre: BufferPool, post: BufferPool) -> bool {
    &&& super::outbox::Outbox::keeps(pre.outbox, post.outbox)
    &&& post._ghost_closing@ == pre._ghost_closing@
}

/// `keeps_outputs` is transitive across sequential steps.
pub(crate) proof fn lemma_keeps_outputs_trans(a: BufferPool, b: BufferPool, c: BufferPool)
    requires
        keeps_outputs(a, b),
        keeps_outputs(b, c),
    ensures
        keeps_outputs(a, c),
{
    lemma_seq_extends_trans(
        a.outbox.completions.view(),
        b.outbox.completions.view(),
        c.outbox.completions.view(),
    );
    lemma_seq_extends_trans(
        a.outbox.started.view(),
        b.outbox.started.view(),
        c.outbox.started.view(),
    );
    lemma_seq_extends_trans(
        a.outbox.stopped.view(),
        b.outbox.stopped.view(),
        c.outbox.stopped.view(),
    );
    lemma_seq_extends_trans(a.outbox.spans.view(), b.outbox.spans.view(), c.outbox.spans.view());
    lemma_seq_extends_trans(a.outbox.asked.view(), b.outbox.asked.view(), c.outbox.asked.view());
}

/// The completions in `queue` of every session but `client`, in order.
pub open spec fn completions_of_others(
    queue: Seq<(QueueId, RequestId, Completion)>,
    client: ClientId,
) -> Seq<(QueueId, RequestId, Completion)>
    decreases queue.len(),
{
    if queue.len() == 0 {
        queue
    } else {
        let others = completions_of_others(queue.drop_last(), client);
        if queue.last().0.0 != client {
            others.push(queue.last())
        } else {
            others
        }
    }
}

/// Dropping a session's completions from two queues one after the other drops them from each.
pub proof fn lemma_others_append(
    a: Seq<(QueueId, RequestId, Completion)>,
    b: Seq<(QueueId, RequestId, Completion)>,
    client: ClientId,
)
    ensures
        completions_of_others(a + b, client)
            == completions_of_others(a, client) + completions_of_others(b, client),
    decreases b.len(),
{
    if b.len() == 0 {
        assert(a + b =~= a);
        assert(completions_of_others(a, client) + completions_of_others(b, client)
            =~= completions_of_others(a, client));
    } else {
        lemma_others_append(a, b.drop_last(), client);
        assert((a + b).drop_last() =~= a + b.drop_last());
        assert((a + b).last() == b.last());
        let left = completions_of_others(a, client);
        let right = completions_of_others(b.drop_last(), client);
        if b.last().0.0 != client {
            assert(left + right.push(b.last()) =~= (left + right).push(b.last()));
        }
    }
}

/// What closing session `client` does to the pool's outputs: the completions of every other
/// session already queued stay queued in the same order (the closed session's undelivered
/// completions go with its queue pairs), the tasks to start and to stop and the span events
/// already queued stay queued in order, anything new comes after them, and no control response
/// is queued.
pub open(crate) spec fn keeps_outputs_of_others(
    pre: BufferPool,
    post: BufferPool,
    client: ClientId,
) -> bool {
    super::outbox::Outbox::keeps_of_others(pre.outbox, post.outbox, client)
}

/// Composing a session close (`keeps_outputs_of_others`) with a subsequent step that preserves
/// all outputs (`keeps_outputs`) still preserves every other session's outputs.
pub(crate) proof fn lemma_keeps_outputs_of_others_trans(
    a: BufferPool,
    b: BufferPool,
    c: BufferPool,
    client: ClientId,
)
    requires
        keeps_outputs_of_others(a, b, client),
        keeps_outputs(b, c),
    ensures
        keeps_outputs_of_others(a, c, client),
{
    lemma_seq_extends_trans(
        completions_of_others(a.outbox.completions.view(), client),
        b.outbox.completions.view(),
        c.outbox.completions.view(),
    );
    lemma_seq_extends_trans(
        a.outbox.started.view(),
        b.outbox.started.view(),
        c.outbox.started.view(),
    );
    lemma_seq_extends_trans(
        a.outbox.stopped.view(),
        b.outbox.stopped.view(),
        c.outbox.stopped.view(),
    );
    lemma_seq_extends_trans(a.outbox.spans.view(), b.outbox.spans.view(), c.outbox.spans.view());
    lemma_seq_extends_trans(a.outbox.asked.view(), b.outbox.asked.view(), c.outbox.asked.view());
}

/// Dropping a session's completions from a queue keeps the order of the others: a queue that
/// extends another drops to a queue that extends the other's drop.
pub proof fn lemma_others_extend(
    pre: Seq<(QueueId, RequestId, Completion)>,
    post: Seq<(QueueId, RequestId, Completion)>,
    client: ClientId,
)
    requires
        seq_extends(pre, post),
    ensures
        seq_extends(completions_of_others(pre, client), completions_of_others(post, client)),
{
    let rest = post.subrange(pre.len() as int, post.len() as int);
    assert(post =~= pre + rest);
    lemma_others_append(pre, rest, client);
}

/// Termination weight of one deferred work item.
pub(crate) open spec fn deferred_work_weight(work: Deferred) -> nat {
    match work {
        Deferred::Release { .. } => 1,
        Deferred::Commit { rest, .. } => 1 + rest@.len(),
        Deferred::Seal { rest, .. } => 1 + rest@.len(),
        Deferred::Lend { rest, .. } => 1 + rest@.len(),
        Deferred::Finish { rest, .. } => 1 + rest@.len(),
        Deferred::Replicate { rest, .. } => 1 + rest@.len(),
    }
}

/// Termination weight of one group's deferred queue.
pub(crate) open spec fn deferred_list_weight(list: Seq<(u64, Deferred)>) -> nat
    decreases list.len(),
{
    if list.len() == 0 {
        0
    } else {
        deferred_list_weight(list.drop_last()) + deferred_work_weight(list.last().1)
    }
}

/// Termination weight of a list of due `(client, work)` items.
pub(crate) open spec fn due_list_weight(due: Seq<(ClientId, Deferred)>) -> nat
    decreases due.len(),
{
    if due.len() == 0 {
        0
    } else {
        due_list_weight(due.drop_last()) + deferred_work_weight(due.last().1)
    }
}

/// Total deferred weight across all groups in `groups`.
pub(crate) open spec fn groups_deferred_weight(groups: Seq<Group>) -> nat
    decreases groups.len(),
{
    if groups.len() == 0 {
        0
    } else {
        groups_deferred_weight(groups.drop_last()) + deferred_list_weight(groups.last().deferred@)
    }
}

pub(crate) proof fn lemma_deferred_list_weight_insert(
    s: Seq<(u64, Deferred)>,
    at: int,
    item: (u64, Deferred),
)
    requires
        0 <= at <= s.len(),
    ensures
        deferred_list_weight(s.insert(at, item))
            == deferred_list_weight(s) + deferred_work_weight(item.1),
    decreases s.len(),
{
    let ins = s.insert(at, item);
    if at == s.len() {
        assert(ins.drop_last() =~= s);
        assert(ins.last() == item);
    } else {
        assert(ins.last() == s.last());
        assert(ins.drop_last() =~= s.drop_last().insert(at, item));
        lemma_deferred_list_weight_insert(s.drop_last(), at, item);
    }
}

pub(crate) proof fn lemma_deferred_list_weight_remove(s: Seq<(u64, Deferred)>, at: int)
    requires
        0 <= at < s.len(),
    ensures
        deferred_list_weight(s)
            == deferred_list_weight(s.remove(at)) + deferred_work_weight(s[at].1),
    decreases s.len(),
{
    let rem = s.remove(at);
    if at == s.len() - 1 {
        assert(rem =~= s.drop_last());
    } else {
        assert(rem.last() == s.last());
        assert(rem.drop_last() =~= s.drop_last().remove(at));
        lemma_deferred_list_weight_remove(s.drop_last(), at);
    }
}

pub(crate) proof fn lemma_groups_weight_update(
    groups: Seq<Group>,
    idx: int,
    new_group: Group,
)
    requires
        0 <= idx < groups.len(),
    ensures
        groups_deferred_weight(groups.update(idx, new_group))
            + deferred_list_weight(groups[idx].deferred@)
            == groups_deferred_weight(groups) + deferred_list_weight(new_group.deferred@),
    decreases groups.len(),
{
    let upd = groups.update(idx, new_group);
    if idx == groups.len() - 1 {
        assert(upd.drop_last() =~= groups.drop_last());
        assert(upd.last() == new_group);
    } else {
        assert(upd.last() == groups.last());
        assert(upd.drop_last() =~= groups.drop_last().update(idx, new_group));
        lemma_groups_weight_update(groups.drop_last(), idx, new_group);
    }
}

// ============================================================================
// Exact 8-table principal reference counting (`principal_refs`) and `ghost_held`
// ============================================================================

/// Weight function counting occurrences of `bid` in a `Seq<BlockId>`.
pub(crate) open spec fn f_bid_count(bid: BlockId) -> spec_fn(BlockId) -> nat {
    |x: BlockId| if x == bid { 1nat } else { 0nat }
}

/// Number of occurrences of `bid` in `s`.
pub(crate) open spec fn bid_seq_count(s: Seq<BlockId>, bid: BlockId) -> nat {
    seq_sum(s, f_bid_count(bid))
}

/// Weight function counting occurrences of `bid` in device cache tuples.
pub(crate) open spec fn f_device_refs(bid: BlockId) -> spec_fn((BlockId, Option<u64>)) -> nat {
    |p: (BlockId, Option<u64>)| if p.0 == bid { 1nat } else { 0nat }
}

/// References to `bid` held by one cache `Entry` (device copies + optional host copy).
pub(crate) open spec fn entry_refs(e: Entry, bid: BlockId) -> nat {
    seq_sum(e.device@, f_device_refs(bid))
        + match e.host {
            Some((hid, _, _)) if hid == bid => 1nat,
            _ => 0nat,
        }
}

/// Weight function for cache table entries.
pub(crate) open spec fn f_entry_refs(bid: BlockId) -> spec_fn(Entry) -> nat {
    |e: Entry| entry_refs(e, bid)
}

/// Weight function counting references to `bid` in one sorted owner table.
pub(crate) open spec fn f_held_refs(bid: BlockId) -> spec_fn((u32, Held)) -> nat {
    |p: (u32, Held)| if p.1.block_id_spec() == bid { 1nat } else { 0nat }
}

/// References to `bid` held by one sorted owner table `Vec<(u32, Held)>`.
pub(crate) open spec fn owner_table_refs(t: Seq<(u32, Held)>, bid: BlockId) -> nat {
    seq_sum(t, f_held_refs(bid))
}

/// Weight function summing `owner_table_refs` across an owner's class tables.
pub(crate) open spec fn f_owner_table_refs(bid: BlockId) -> spec_fn(Vec<(u32, Held)>) -> nat {
    |t: Vec<(u32, Held)>| owner_table_refs(t@, bid)
}

/// References to `bid` held by one `Owner` (its slot + all its class tables).
pub(crate) open spec fn owner_refs(o: Owner, bid: BlockId) -> nat {
    (if o.slot == bid { 1nat } else { 0nat })
        + seq_sum(o.tables@, f_owner_table_refs(bid))
}

/// Weight function for owners table entries.
pub(crate) open spec fn f_owner_refs(bid: BlockId) -> spec_fn(Owner) -> nat {
    |o: Owner| owner_refs(o, bid)
}

/// References to `bid` held by one `Deferred` work item.
pub(crate) open spec fn deferred_refs(w: Deferred, bid: BlockId) -> nat {
    match w {
        Deferred::Release { blocks } => bid_seq_count(blocks@, bid),
        Deferred::Commit { block, .. } | Deferred::Seal { block, .. } => {
            if block == bid { 1nat } else { 0nat }
        },
        Deferred::Replicate { block, .. } => if block == bid { 1nat } else { 0nat },
        Deferred::Lend { .. } | Deferred::Finish { .. } => 0nat,
    }
}

/// Weight function for `(stamp, Deferred)` pairs inside a group's deferred queue.
pub(crate) open spec fn f_deferred_pair_refs(bid: BlockId) -> spec_fn((u64, Deferred)) -> nat {
    |p: (u64, Deferred)| deferred_refs(p.1, bid)
}

/// Weight function for `(ClientId, Deferred)` pairs inside `settle_loop`'s `due` queue.
pub(crate) open spec fn f_due_pair_refs(bid: BlockId) -> spec_fn((ClientId, Deferred)) -> nat {
    |p: (ClientId, Deferred)| deferred_refs(p.1, bid)
}

/// Waiting commit weight function for `(ClientId, Deferred)` pairs inside `settle_loop`'s `due` queue.
pub(crate) open spec fn f_due_pair_commit_refs(bid: BlockId) -> spec_fn((ClientId, Deferred)) -> nat {
    |p: (ClientId, Deferred)| deferred_commit_refs(p.1, bid)
}

/// References to `bid` held by one `Group`'s deferred queue.
pub(crate) open spec fn group_refs(g: Group, bid: BlockId) -> nat {
    seq_sum(g.deferred@, f_deferred_pair_refs(bid))
}

/// Weight function for groups table entries.
pub(crate) open spec fn f_group_refs(bid: BlockId) -> spec_fn(Group) -> nat {
    |g: Group| group_refs(g, bid)
}

/// Weight function for `holds` / `borrows` block lists.
pub(crate) open spec fn f_vec_bid_refs(bid: BlockId) -> spec_fn(Vec<BlockId>) -> nat {
    |v: Vec<BlockId>| bid_seq_count(v@, bid)
}

/// Weight function for `(BlockId, u8, u32, u32)` entries inside a `Placing` record.
pub(crate) open spec fn f_placing_block_refs(bid: BlockId) -> spec_fn((BlockId, u8, u32, u32)) -> nat {
    |x: (BlockId, u8, u32, u32)| if x.0 == bid { 1nat } else { 0nat }
}

/// References to `bid` held by one `Placing` record.
pub(crate) open spec fn placing_refs(p: Placing, bid: BlockId) -> nat {
    seq_sum(p.blocks@, f_placing_block_refs(bid))
}

/// Weight function for placing table entries.
pub(crate) open spec fn f_placing_refs(bid: BlockId) -> spec_fn(Placing) -> nat {
    |p: Placing| placing_refs(p, bid)
}

/// References to `bid` held by one `Copy` (its `reads` + its `write`).
pub(crate) open spec fn copy_refs(c: Copy, bid: BlockId) -> nat {
    bid_seq_count(c.reads@, bid) + (if c.write == bid { 1nat } else { 0nat })
}

/// Weight function for `Copy` items inside a copy list.
pub(crate) open spec fn f_copy_refs(bid: BlockId) -> spec_fn(Copy) -> nat {
    |c: Copy| copy_refs(c, bid)
}

/// References to `bid` held by a task's copy list `Seq<Copy>`.
pub(crate) open spec fn copy_list_refs(cs: Seq<Copy>, bid: BlockId) -> nat {
    seq_sum(cs, f_copy_refs(bid))
}

/// Weight function for copies table entries.
pub(crate) open spec fn f_copy_list_refs(bid: BlockId) -> spec_fn(Vec<Copy>) -> nat {
    |cs: Vec<Copy>| copy_list_refs(cs@, bid)
}

/// Total references to `bid` across all 8 principal tables (matching `blocks_scan`).
pub(crate) open spec fn principal_refs_fields(
    cache: Seq<Entry>,
    owners: Seq<Owner>,
    groups: Seq<Group>,
    holds: Seq<Vec<BlockId>>,
    borrows: Seq<Vec<BlockId>>,
    placing: Seq<Placing>,
    copies: Seq<Vec<Copy>>,
    imported: Seq<BlockId>,
    bid: BlockId,
) -> nat {
    seq_sum(cache, f_entry_refs(bid))
        + seq_sum(owners, f_owner_refs(bid))
        + seq_sum(groups, f_group_refs(bid))
        + seq_sum(holds, f_vec_bid_refs(bid))
        + seq_sum(borrows, f_vec_bid_refs(bid))
        + seq_sum(placing, f_placing_refs(bid))
        + seq_sum(copies, f_copy_list_refs(bid))
        + seq_sum(imported, f_bid_count(bid))
}

/// Empty temporary ghost reference map (0 for every `BlockId`).
pub(crate) open spec fn held_empty() -> spec_fn(BlockId) -> nat {
    |_bid: BlockId| 0nat
}

/// Temporary in-flight ghost reference count for `bid`.
pub(crate) open spec fn held_at(m: spec_fn(BlockId) -> nat, bid: BlockId) -> nat {
    m(bid)
}

/// Pointwise equality of two `ghost_held` maps.
pub(crate) open spec fn held_eq(
    a: spec_fn(BlockId) -> nat,
    b: spec_fn(BlockId) -> nat,
) -> bool {
    forall|bid: BlockId| #[trigger] held_at(a, bid) == held_at(b, bid)
}

/// Whether `ghost_held` holds zero references for every `BlockId` (quiescent public state).
pub(crate) open spec fn ghost_held_empty_map(m: spec_fn(BlockId) -> nat) -> bool {
    forall|bid: BlockId| #[trigger] held_at(m, bid) == 0
}

/// Total ghost map adding `delta(bid)` to every `bid`.
pub(crate) open spec fn held_map_add(
    m: spec_fn(BlockId) -> nat,
    delta: spec_fn(BlockId) -> nat,
) -> spec_fn(BlockId) -> nat {
    |bid: BlockId| held_at(m, bid) + delta(bid)
}

/// Total ghost map subtracting `delta(bid)` from every `bid` (clamped at 0).
pub(crate) open spec fn held_map_sub(
    m: spec_fn(BlockId) -> nat,
    delta: spec_fn(BlockId) -> nat,
) -> spec_fn(BlockId) -> nat {
    |bid: BlockId|
        if held_at(m, bid) >= delta(bid) {
            (held_at(m, bid) - delta(bid)) as nat
        } else {
            0nat
        }
}

/// Ghost map incrementing one `BlockId`'s temporary ref count by `n`.
pub(crate) open spec fn held_inc(
    m: spec_fn(BlockId) -> nat,
    id: BlockId,
    n: nat,
) -> spec_fn(BlockId) -> nat {
    |bid: BlockId| if bid == id { held_at(m, bid) + n } else { held_at(m, bid) }
}

/// Ghost map decrementing one `BlockId`'s temporary ref count by `n`.
pub(crate) open spec fn held_dec(
    m: spec_fn(BlockId) -> nat,
    id: BlockId,
    n: nat,
) -> spec_fn(BlockId) -> nat {
    |bid: BlockId|
        if bid == id {
            if held_at(m, bid) >= n {
                (held_at(m, bid) - n) as nat
            } else {
                0nat
            }
        } else {
            held_at(m, bid)
        }
}

/// Exact refcount conservation for one `bid`: live blocks satisfy `refs > 0` and
/// `refs < u32::MAX ==> principal_refs + ghost_held == refs` (sticky `u32::MAX` saturation),
/// while freed and out-of-bounds blocks satisfy `principal_refs + ghost_held == 0`.
pub(crate) open spec fn block_refs_ok_fields(
    blocks: Seq<Option<Block>>,
    ghost_held: spec_fn(BlockId) -> nat,
    cache: Seq<Entry>,
    owners: Seq<Owner>,
    groups: Seq<Group>,
    holds: Seq<Vec<BlockId>>,
    borrows: Seq<Vec<BlockId>>,
    placing: Seq<Placing>,
    copies: Seq<Vec<Copy>>,
    imported: Seq<BlockId>,
    bid: BlockId,
) -> bool {
    let total = principal_refs_fields(
        cache, owners, groups, holds, borrows, placing, copies, imported, bid,
    ) + held_at(ghost_held, bid);
    if (bid as int) < blocks.len() {
        match blocks[bid as int] {
            Some(b) => b.refs > 0 && (b.refs < u32::MAX ==> total == b.refs as nat),
            None => total == 0,
        }
    } else {
        total == 0
    }
}

/// Whether `runs` contains unit `(region, u)`.
pub(crate) open spec fn runs_hold_unit(runs: Seq<Run>, region: u8, u: int) -> bool {
    exists|k: int|
        0 <= k < runs.len()
            && (#[trigger] runs[k]).region == region
            && runs[k].unit_set().contains(u)
}

/// P3 full conservation (modulo an in-flight `pending` run slice during alloc/reclaim):
/// every non-free member unit of every region belongs either to a live block or to `pending`.
pub(crate) open spec fn regions_covered_except(
    regions: Seq<Region>,
    blocks: Seq<Option<Block>>,
    pending: Seq<Run>,
) -> bool {
    forall|r: int, u: int|
        0 <= r < regions.len()
            && (#[trigger] regions[r].member_set().contains(u))
            && !regions[r].free_set().contains(u)
        ==> (
            runs_hold_unit(pending, r as u8, u)
            || exists|bid: int|
                0 <= bid < blocks.len()
                    && (#[trigger] blocks[bid]).is_some()
                    && runs_hold_unit(blocks[bid].unwrap().runs@, r as u8, u)
        )
}

/// P3 full conservation: every non-free member unit of every region is held by a live block
/// (`free ∪ held == member`, which together with `free ∩ held == ∅` gives exact P7 `free + held == cap`).
pub(crate) open spec fn regions_covered(
    regions: Seq<Region>,
    blocks: Seq<Option<Block>>,
) -> bool {
    regions_covered_except(regions, blocks, Seq::empty())
}

/// Updating non-run fields of live blocks preserves `regions_covered`.
pub(crate) proof fn lemma_regions_covered_same_runs(
    regions: Seq<Region>,
    old_blocks: Seq<Option<Block>>,
    new_blocks: Seq<Option<Block>>,
)
    requires
        regions_covered(regions, old_blocks),
        new_blocks.len() == old_blocks.len(),
        forall|bid: int| 0 <= bid < old_blocks.len() && old_blocks[bid].is_some() ==> {
            &&& new_blocks[bid].is_some()
            &&& new_blocks[bid].unwrap().runs@ == old_blocks[bid].unwrap().runs@
        },
    ensures
        regions_covered(regions, new_blocks),
{
    assert forall|r: int, u: int|
        0 <= r < regions.len()
            && (#[trigger] regions[r].member_set().contains(u))
            && !regions[r].free_set().contains(u)
        implies (
            runs_hold_unit(Seq::empty(), r as u8, u)
            || exists|bid: int|
                0 <= bid < new_blocks.len()
                    && (#[trigger] new_blocks[bid]).is_some()
                    && runs_hold_unit(new_blocks[bid].unwrap().runs@, r as u8, u)
        )
    by {
        assert(!runs_hold_unit(Seq::empty(), r as u8, u));
        let bid = choose|bid: int|
            0 <= bid < old_blocks.len()
                && (#[trigger] old_blocks[bid]).is_some()
                && runs_hold_unit(old_blocks[bid].unwrap().runs@, r as u8, u);
        assert(new_blocks[bid].is_some());
        assert(new_blocks[bid].unwrap().runs@ == old_blocks[bid].unwrap().runs@);
    };
}

/// Mutating one region `r_idx` while preserving `span` and `free ∪ outside` preserves `regions_covered`.
pub(crate) proof fn lemma_regions_covered_same_nonfree(
    old_regions: Seq<Region>,
    new_regions: Seq<Region>,
    blocks: Seq<Option<Block>>,
    r_idx: int,
)
    requires
        regions_covered(old_regions, blocks),
        new_regions.len() == old_regions.len(),
        0 <= r_idx < old_regions.len(),
        forall|i: int| 0 <= i < old_regions.len() && i != r_idx ==> new_regions[i] == old_regions[i],
        new_regions[r_idx].span_spec() == old_regions[r_idx].span_spec(),
        new_regions[r_idx].free_set().union(new_regions[r_idx].outside_set())
            =~= old_regions[r_idx].free_set().union(old_regions[r_idx].outside_set()),
    ensures
        regions_covered(new_regions, blocks),
{
    assert forall|r: int, u: int|
        0 <= r < new_regions.len()
            && (#[trigger] new_regions[r].member_set().contains(u))
            && !new_regions[r].free_set().contains(u)
        implies (
            runs_hold_unit(Seq::empty(), r as u8, u)
            || exists|bid: int|
                0 <= bid < blocks.len()
                    && (#[trigger] blocks[bid]).is_some()
                    && runs_hold_unit(blocks[bid].unwrap().runs@, r as u8, u)
        )
    by {
        if r == r_idx {
            assert(new_regions[r].span_set().contains(u));
            assert(!new_regions[r].outside_set().contains(u));
            assert(!new_regions[r].free_set().union(new_regions[r].outside_set()).contains(u));
            assert(!old_regions[r].free_set().union(old_regions[r].outside_set()).contains(u));
            assert(old_regions[r].member_set().contains(u));
            assert(!old_regions[r].free_set().contains(u));
        } else {
            assert(old_regions[r] == new_regions[r]);
            assert(old_regions[r].member_set().contains(u));
            assert(!old_regions[r].free_set().contains(u));
        }
    };
}

/// Global 8-table refcount conservation across every `BlockId`.
pub(crate) open spec fn refs_balanced_fields(
    blocks: Seq<Option<Block>>,
    ghost_held: spec_fn(BlockId) -> nat,
    cache: Seq<Entry>,
    owners: Seq<Owner>,
    groups: Seq<Group>,
    holds: Seq<Vec<BlockId>>,
    borrows: Seq<Vec<BlockId>>,
    placing: Seq<Placing>,
    copies: Seq<Vec<Copy>>,
    imported: Seq<BlockId>,
) -> bool {
    forall|bid: BlockId|
        #[trigger] block_refs_ok_fields(
            blocks, ghost_held, cache, owners, groups, holds, borrows, placing, copies, imported, bid,
        )
}

// -----------------------------------------------------------------------------
// P1 (Isolation) and P2 (Integrity) sub-counts and role exclusivity predicates
// -----------------------------------------------------------------------------

/// Device cache references to `bid` in one cache `Entry`.
pub(crate) open spec fn entry_device_refs(e: Entry, bid: BlockId) -> nat {
    seq_sum(e.device@, f_device_refs(bid))
}

/// Weight function for device cache references across `self.store.cache`.
pub(crate) open spec fn f_entry_device_refs(bid: BlockId) -> spec_fn(Entry) -> nat {
    |e: Entry| entry_device_refs(e, bid)
}

/// Host cache reference to `bid` in one cache `Entry`.
pub(crate) open spec fn entry_host_refs(e: Entry, bid: BlockId) -> nat {
    match e.host {
        Some((hid, _, _)) => if hid == bid { 1nat } else { 0nat },
        None => 0nat,
    }
}

/// Weight function for host cache references across `self.store.cache`.
pub(crate) open spec fn f_entry_host_refs(bid: BlockId) -> spec_fn(Entry) -> nat {
    |e: Entry| entry_host_refs(e, bid)
}

/// Weight function for owner slot references across `self.workload.owners`.
pub(crate) open spec fn f_owner_slot_refs(bid: BlockId) -> spec_fn(Owner) -> nat {
    |o: Owner| if o.slot == bid { 1nat } else { 0nat }
}

/// Weight function for `Held::Private(bid)` entries in one owner table.
pub(crate) open spec fn f_held_priv_refs(bid: BlockId) -> spec_fn((u32, Held)) -> nat {
    |e: (u32, Held)| match e.1 {
        Held::Private(b) => if b == bid { 1nat } else { 0nat },
        Held::Shared(_) => 0nat,
    }
}

/// Private references to `bid` in one owner table.
pub(crate) open spec fn owner_table_priv_refs(t: Seq<(u32, Held)>, bid: BlockId) -> nat {
    seq_sum(t, f_held_priv_refs(bid))
}

/// Weight function for per-class private references inside an `Owner`.
pub(crate) open spec fn f_owner_table_priv_refs(bid: BlockId) -> spec_fn(Vec<(u32, Held)>) -> nat {
    |t: Vec<(u32, Held)>| owner_table_priv_refs(t@, bid)
}

/// Private table references to `bid` in one `Owner`.
pub(crate) open spec fn owner_priv_refs(o: Owner, bid: BlockId) -> nat {
    seq_sum(o.tables@, f_owner_table_priv_refs(bid))
}

/// Weight function for private table references across `self.workload.owners`.
pub(crate) open spec fn f_owner_priv_refs(bid: BlockId) -> spec_fn(Owner) -> nat {
    |o: Owner| owner_priv_refs(o, bid)
}

/// Weight function for `Held::Shared(bid)` entries in one owner table.
pub(crate) open spec fn f_held_shared_refs(bid: BlockId) -> spec_fn((u32, Held)) -> nat {
    |e: (u32, Held)| match e.1 {
        Held::Shared(b) => if b == bid { 1nat } else { 0nat },
        Held::Private(_) => 0nat,
    }
}

/// Shared (pinned) references to `bid` in one owner table.
pub(crate) open spec fn owner_table_shared_refs(t: Seq<(u32, Held)>, bid: BlockId) -> nat {
    seq_sum(t, f_held_shared_refs(bid))
}

/// Weight function for per-class shared references inside an `Owner`.
pub(crate) open spec fn f_owner_table_shared_refs(bid: BlockId) -> spec_fn(Vec<(u32, Held)>) -> nat {
    |t: Vec<(u32, Held)>| owner_table_shared_refs(t@, bid)
}

/// Shared (pinned) table references to `bid` in one `Owner`.
pub(crate) open spec fn owner_shared_refs(o: Owner, bid: BlockId) -> nat {
    seq_sum(o.tables@, f_owner_table_shared_refs(bid))
}

/// Weight function for shared table references across `self.workload.owners`.
pub(crate) open spec fn f_owner_shared_refs(bid: BlockId) -> spec_fn(Owner) -> nat {
    |o: Owner| owner_shared_refs(o, bid)
}

/// Deferred commit reference to `bid` in one `Deferred` work item.
pub(crate) open spec fn deferred_commit_refs(d: Deferred, bid: BlockId) -> nat {
    match d {
        Deferred::Commit { block, .. } | Deferred::Seal { block, .. } => {
            if block == bid { 1nat } else { 0nat }
        },
        _ => 0nat,
    }
}

/// Weight function for `(stamp, Deferred)` pairs counting waiting commits for `bid`.
pub(crate) open spec fn f_deferred_pair_commit_refs(bid: BlockId) -> spec_fn((u64, Deferred)) -> nat {
    |p: (u64, Deferred)| deferred_commit_refs(p.1, bid)
}

/// Waiting commit references to `bid` in one `Group`.
pub(crate) open spec fn group_commit_refs(g: Group, bid: BlockId) -> nat {
    seq_sum(g.deferred@, f_deferred_pair_commit_refs(bid))
}

/// Weight function for waiting commit references across `self.workload.groups`.
pub(crate) open spec fn f_group_commit_refs(bid: BlockId) -> spec_fn(Group) -> nat {
    |g: Group| group_commit_refs(g, bid)
}

/// Whether `c` writes a dedicated private destination block (neither fill, nor Put, nor Restore).
pub(crate) open spec fn copy_is_priv_write(c: Copy) -> bool {
    !c.fill && !(c.to is Slot) && match c.to {
        Target::Entry { remote: true, .. } => false,
        _ => true,
    }
}

/// Private destination write reference to `bid` in one `Copy`.
pub(crate) open spec fn copy_priv_write_refs(c: Copy, bid: BlockId) -> nat {
    if copy_is_priv_write(c) && c.write == bid { 1nat } else { 0nat }
}

/// Weight function for private destination writes inside a copy list.
pub(crate) open spec fn f_copy_priv_write_refs(bid: BlockId) -> spec_fn(Copy) -> nat {
    |c: Copy| copy_priv_write_refs(c, bid)
}

/// Private destination write references to `bid` across a copy list.
pub(crate) open spec fn copy_list_priv_write_refs(cs: Seq<Copy>, bid: BlockId) -> nat {
    seq_sum(cs, f_copy_priv_write_refs(bid))
}

/// Weight function for private destination writes across `self.workload.copies`.
pub(crate) open spec fn f_copy_list_priv_write_refs(bid: BlockId) -> spec_fn(Vec<Copy>) -> nat {
    |cs: Vec<Copy>| copy_list_priv_write_refs(cs@, bid)
}

/// Whether `c` is a non-fill `Restore` writing an owner's slot block.
pub(crate) open spec fn copy_is_slot_write(c: Copy) -> bool {
    !c.fill && (c.to is Slot)
}

/// Slot destination write reference to `bid` in one `Copy`.
pub(crate) open spec fn copy_slot_write_refs(c: Copy, bid: BlockId) -> nat {
    if copy_is_slot_write(c) && c.write == bid { 1nat } else { 0nat }
}

/// Weight function for slot destination writes inside a copy list.
pub(crate) open spec fn f_copy_slot_write_refs(bid: BlockId) -> spec_fn(Copy) -> nat {
    |c: Copy| copy_slot_write_refs(c, bid)
}

/// Slot destination write references to `bid` across a copy list.
pub(crate) open spec fn copy_list_slot_write_refs(cs: Seq<Copy>, bid: BlockId) -> nat {
    seq_sum(cs, f_copy_slot_write_refs(bid))
}

/// Weight function for slot destination writes across `self.workload.copies`.
pub(crate) open spec fn f_copy_list_slot_write_refs(bid: BlockId) -> spec_fn(Vec<Copy>) -> nat {
    |cs: Vec<Copy>| copy_list_slot_write_refs(cs@, bid)
}

/// Whether `c` is a worker-driven copy (`Clone`, `Load`, `Store`, `Save`, or `Restore`),
/// as opposed to a background task (`Import`, `Put`, `Prefetch`, `Replicate`).
pub(crate) open spec fn is_worker_copy(c: Copy) -> bool {
    c.deadline.is_none() && match c.to {
        Target::Owner { .. } | Target::Entry { remote: false, .. } | Target::Slot { .. } => true,
        _ => false,
    }
}

/// Worker-copy source read references to `bid` in one `Copy`.
pub(crate) open spec fn copy_worker_read_refs(c: Copy, bid: BlockId) -> nat {
    if is_worker_copy(c) { bid_seq_count(c.reads@, bid) } else { 0nat }
}

/// Weight function for worker-copy read references inside a copy list.
pub(crate) open spec fn f_copy_worker_read_refs(bid: BlockId) -> spec_fn(Copy) -> nat {
    |c: Copy| copy_worker_read_refs(c, bid)
}

/// Worker-copy read references to `bid` across a copy list.
pub(crate) open spec fn copy_list_worker_read_refs(cs: Seq<Copy>, bid: BlockId) -> nat {
    seq_sum(cs, f_copy_worker_read_refs(bid))
}

/// Weight function for worker-copy read references across `self.workload.copies`.
pub(crate) open spec fn f_copy_list_worker_read_refs(bid: BlockId) -> spec_fn(Vec<Copy>) -> nat {
    |cs: Vec<Copy>| copy_list_worker_read_refs(cs@, bid)
}

/// Remote-store (`Put`) target write reference to `bid` in one `Copy`.
pub(crate) open spec fn copy_put_write_refs(c: Copy, bid: BlockId) -> nat {
    match c.to {
        Target::Entry { remote: true, .. } if c.write == bid => 1nat,
        _ => 0nat,
    }
}

/// Weight function for `Put` target writes inside a copy list.
pub(crate) open spec fn f_copy_put_write_refs(bid: BlockId) -> spec_fn(Copy) -> nat {
    |c: Copy| copy_put_write_refs(c, bid)
}

/// `Put` target write references to `bid` across a copy list.
pub(crate) open spec fn copy_list_put_write_refs(cs: Seq<Copy>, bid: BlockId) -> nat {
    seq_sum(cs, f_copy_put_write_refs(bid))
}

/// Weight function for `Put` target writes across `self.workload.copies`.
pub(crate) open spec fn f_copy_list_put_write_refs(bid: BlockId) -> spec_fn(Vec<Copy>) -> nat {
    |cs: Vec<Copy>| copy_list_put_write_refs(cs@, bid)
}

/// Fill destination write reference to `bid` in one `Copy`.
pub(crate) open spec fn copy_fill_write_refs(c: Copy, bid: BlockId) -> nat {
    if c.fill && c.write == bid { 1nat } else { 0nat }
}

/// Weight function for fill destination writes inside a copy list.
pub(crate) open spec fn f_copy_fill_write_refs(bid: BlockId) -> spec_fn(Copy) -> nat {
    |c: Copy| copy_fill_write_refs(c, bid)
}

/// Fill destination write references to `bid` across a copy list.
pub(crate) open spec fn copy_list_fill_write_refs(cs: Seq<Copy>, bid: BlockId) -> nat {
    seq_sum(cs, f_copy_fill_write_refs(bid))
}

/// Weight function for fill destination writes across `self.workload.copies`.
pub(crate) open spec fn f_copy_list_fill_write_refs(bid: BlockId) -> spec_fn(Vec<Copy>) -> nat {
    |cs: Vec<Copy>| copy_list_fill_write_refs(cs@, bid)
}

/// Decomposes total `cache`, `owners`, `groups`, and `copies` principal refcounts into their P1/P2
/// role sub-counts for `bid`.
pub(crate) proof fn lemma_subcounts_from_principal_refs(
    cache: Seq<Entry>,
    owners: Seq<Owner>,
    groups: Seq<Group>,
    copies: Seq<Vec<Copy>>,
    bid: BlockId,
)
    ensures
        seq_sum(cache, f_entry_device_refs(bid)) + seq_sum(cache, f_entry_host_refs(bid))
            == seq_sum(cache, f_entry_refs(bid)),
        seq_sum(owners, f_owner_slot_refs(bid)) + seq_sum(owners, f_owner_priv_refs(bid))
            + seq_sum(owners, f_owner_shared_refs(bid))
            == seq_sum(owners, f_owner_refs(bid)),
        seq_sum(groups, f_group_commit_refs(bid)) <= seq_sum(groups, f_group_refs(bid)),
        seq_sum(copies, f_copy_list_priv_write_refs(bid))
            + seq_sum(copies, f_copy_list_slot_write_refs(bid))
            <= seq_sum(copies, f_copy_list_refs(bid)),
        seq_sum(copies, f_copy_list_worker_read_refs(bid))
            <= seq_sum(copies, f_copy_list_refs(bid)),
        seq_sum(copies, f_copy_list_put_write_refs(bid))
            <= seq_sum(copies, f_copy_list_refs(bid)),
        seq_sum(copies, f_copy_list_fill_write_refs(bid))
            <= seq_sum(copies, f_copy_list_refs(bid)),
{
    crate::collections::lemma_seq_sum_add(
        cache,
        f_entry_device_refs(bid),
        f_entry_host_refs(bid),
        f_entry_refs(bid),
    );
    assert forall|i: int| 0 <= i < owners.len() implies
        f_owner_slot_refs(bid)(owners[i]) + f_owner_priv_refs(bid)(owners[i])
            + f_owner_shared_refs(bid)(owners[i])
            == f_owner_refs(bid)(owners[i])
    by {
        let o = owners[i];
        assert forall|c: int| 0 <= c < o.tables@.len() implies
            f_owner_table_priv_refs(bid)(o.tables@[c]) + f_owner_table_shared_refs(bid)(o.tables@[c])
                == f_owner_table_refs(bid)(o.tables@[c])
        by {
            crate::collections::lemma_seq_sum_add(
                o.tables@[c]@,
                f_held_priv_refs(bid),
                f_held_shared_refs(bid),
                f_held_refs(bid),
            );
        };
        crate::collections::lemma_seq_sum_add(
            o.tables@,
            f_owner_table_priv_refs(bid),
            f_owner_table_shared_refs(bid),
            f_owner_table_refs(bid),
        );
    };
    assert forall|i: int| 0 <= i < copies.len() implies {
        &&& f_copy_list_worker_read_refs(bid)(copies[i]) <= f_copy_list_refs(bid)(copies[i])
        &&& f_copy_list_put_write_refs(bid)(copies[i]) <= f_copy_list_refs(bid)(copies[i])
        &&& f_copy_list_fill_write_refs(bid)(copies[i]) <= f_copy_list_refs(bid)(copies[i])
    } by {
        crate::collections::lemma_seq_sum_le(copies[i]@, f_copy_worker_read_refs(bid), f_copy_refs(bid));
        crate::collections::lemma_seq_sum_le(copies[i]@, f_copy_put_write_refs(bid), f_copy_refs(bid));
        crate::collections::lemma_seq_sum_le(copies[i]@, f_copy_fill_write_refs(bid), f_copy_refs(bid));
    };
    crate::collections::lemma_seq_sum_le(copies, f_copy_list_worker_read_refs(bid), f_copy_list_refs(bid));
    crate::collections::lemma_seq_sum_le(copies, f_copy_list_put_write_refs(bid), f_copy_list_refs(bid));
    crate::collections::lemma_seq_sum_le(copies, f_copy_list_fill_write_refs(bid), f_copy_list_refs(bid));
    let f_ps = |o: Owner| f_owner_priv_refs(bid)(o) + f_owner_shared_refs(bid)(o);
    crate::collections::lemma_seq_sum_add(owners, f_owner_priv_refs(bid), f_owner_shared_refs(bid), f_ps);
    crate::collections::lemma_seq_sum_add(owners, f_owner_slot_refs(bid), f_ps, f_owner_refs(bid));

    assert forall|i: int| 0 <= i < groups.len() implies
        f_group_commit_refs(bid)(groups[i]) <= f_group_refs(bid)(groups[i])
    by {
        crate::collections::lemma_seq_sum_le(
            groups[i].deferred@,
            f_deferred_pair_commit_refs(bid),
            f_deferred_pair_refs(bid),
        );
    };
    crate::collections::lemma_seq_sum_le(groups, f_group_commit_refs(bid), f_group_refs(bid));

    let f_cw_sw = |c: Copy| f_copy_priv_write_refs(bid)(c) + f_copy_slot_write_refs(bid)(c);
    let f_list_cw_sw = |cs: Vec<Copy>| f_copy_list_priv_write_refs(bid)(cs) + f_copy_list_slot_write_refs(bid)(cs);
    assert forall|i: int| 0 <= i < copies.len() implies
        f_list_cw_sw(copies[i]) <= f_copy_list_refs(bid)(copies[i])
    by {
        crate::collections::lemma_seq_sum_add(
            copies[i]@,
            f_copy_priv_write_refs(bid),
            f_copy_slot_write_refs(bid),
            f_cw_sw,
        );
        crate::collections::lemma_seq_sum_le(copies[i]@, f_cw_sw, f_copy_refs(bid));
    };
    crate::collections::lemma_seq_sum_add(
        copies,
        f_copy_list_priv_write_refs(bid),
        f_copy_list_slot_write_refs(bid),
        f_list_cw_sw,
    );
    crate::collections::lemma_seq_sum_le(copies, f_list_cw_sw, f_copy_list_refs(bid));
}

/// Reversing a `Seq<Copy>` preserves `copy_list_priv_write_refs` and `copy_list_slot_write_refs`.
pub(crate) proof fn lemma_copy_list_write_refs_reverse(s: Seq<Copy>, r: Seq<Copy>)
    requires
        s.len() == r.len(),
        forall|i: int| 0 <= i < s.len() ==> r[i] == s[s.len() - 1 - i],
    ensures
        forall|bid: BlockId| copy_list_priv_write_refs(r, bid) == copy_list_priv_write_refs(s, bid),
        forall|bid: BlockId| copy_list_slot_write_refs(r, bid) == copy_list_slot_write_refs(s, bid),
{
    assert forall|bid: BlockId| copy_list_priv_write_refs(r, bid) == copy_list_priv_write_refs(s, bid) by {
        lemma_seq_sum_reverse(s, r, f_copy_priv_write_refs(bid));
    };
    assert forall|bid: BlockId| copy_list_slot_write_refs(r, bid) == copy_list_slot_write_refs(s, bid) by {
        lemma_seq_sum_reverse(s, r, f_copy_slot_write_refs(bid));
    };
}

/// Reversing a `Seq<(u64, Deferred)>` preserves waiting commit counts.
pub(crate) proof fn lemma_deferred_commit_refs_reverse(
    s: Seq<(u64, Deferred)>,
    r: Seq<(u64, Deferred)>,
)
    requires
        s.len() == r.len(),
        forall|i: int| 0 <= i < s.len() ==> r[i] == s[s.len() - 1 - i],
    ensures
        forall|bid: BlockId|
            seq_sum(r, f_deferred_pair_commit_refs(bid)) == seq_sum(s, f_deferred_pair_commit_refs(bid)),
{
    assert forall|bid: BlockId|
        seq_sum(r, f_deferred_pair_commit_refs(bid)) == seq_sum(s, f_deferred_pair_commit_refs(bid))
    by {
        lemma_seq_sum_reverse(s, r, f_deferred_pair_commit_refs(bid));
    };
}

/// Per-`BlockId` P1 (Isolation) and P2 (Integrity) role exclusivity invariant.
pub(crate) open spec fn block_roles_ok_fields(
    cache: Seq<Entry>,
    owners: Seq<Owner>,
    groups: Seq<Group>,
    holds: Seq<Vec<BlockId>>,
    copies: Seq<Vec<Copy>>,
    imported: Seq<BlockId>,
    ghost_held: spec_fn(BlockId) -> nat,
    ghost_priv: spec_fn(BlockId) -> nat,
    ghost_commit: spec_fn(BlockId) -> nat,
    bid: BlockId,
) -> bool {
    let cd = seq_sum(cache, f_entry_device_refs(bid));
    let ch = seq_sum(cache, f_entry_host_refs(bid));
    let cr = cd + ch;
    let imp = seq_sum(imported, f_bid_count(bid));
    let sl = seq_sum(owners, f_owner_slot_refs(bid));
    let pr = seq_sum(owners, f_owner_priv_refs(bid));
    let sh = seq_sum(owners, f_owner_shared_refs(bid));
    let gcm = held_at(ghost_commit, bid);
    let dc = seq_sum(groups, f_group_commit_refs(bid)) + gcm;
    let hld = seq_sum(holds, f_vec_bid_refs(bid));
    let cw = seq_sum(copies, f_copy_list_priv_write_refs(bid));
    let sw = seq_sum(copies, f_copy_list_slot_write_refs(bid));
    let wrd = seq_sum(copies, f_copy_list_worker_read_refs(bid));
    let put = seq_sum(copies, f_copy_list_put_write_refs(bid));
    let cfl = seq_sum(copies, f_copy_list_fill_write_refs(bid));
    let gh = held_at(ghost_held, bid);
    let gp = held_at(ghost_priv, bid);
    let priv_total = sl + pr + cw + gp;
    &&& gp <= gh
    &&& gcm <= gh
    &&& priv_total <= 1
    &&& (priv_total > 0 ==> cr == 0 && sh == 0 && imp == 0)
    &&& sw <= 1
    &&& (sw > 0 ==> cr == 0 && sh == 0 && imp == 0 && pr == 0 && cw == 0 && gp == 0 && dc == 0)
    &&& cr <= 1
    &&& imp <= 1
    &&& (cr > 0 ==> imp == 0)
    &&& (sh > 0 ==> cd == 1 || imp == 1)
    &&& (hld > 0 ==> ch == 1)
    &&& dc <= 1
    &&& (dc > 0 ==> cr == 0 && sh == 0 && imp == 0 && sl == 0 && cw == 0 && gp == 0 && sw == 0)
    &&& (pr > 0 || cw > 0 || gp > 0 || dc > 0) ==> wrd == 0
    &&& (cw > 0 || gp > 0) ==> put == 0 && cfl == 0
}

/// Global P1/P2 role exclusivity across every `BlockId`.
pub(crate) open spec fn roles_ok_fields(
    cache: Seq<Entry>,
    owners: Seq<Owner>,
    groups: Seq<Group>,
    holds: Seq<Vec<BlockId>>,
    copies: Seq<Vec<Copy>>,
    imported: Seq<BlockId>,
    ghost_held: spec_fn(BlockId) -> nat,
    ghost_priv: spec_fn(BlockId) -> nat,
    ghost_commit: spec_fn(BlockId) -> nat,
) -> bool {
    forall|bid: BlockId|
        #[trigger] block_roles_ok_fields(
            cache, owners, groups, holds, copies, imported, ghost_held, ghost_priv, ghost_commit, bid,
        )
}

/// Decreasing `ghost_priv` at `id` by up to `1` preserves `roles_ok_fields`.
pub(crate) proof fn lemma_roles_ok_drop_ghost_priv(
    cache: Seq<Entry>,
    owners: Seq<Owner>,
    groups: Seq<Group>,
    holds: Seq<Vec<BlockId>>,
    copies: Seq<Vec<Copy>>,
    imported: Seq<BlockId>,
    ghost_held: spec_fn(BlockId) -> nat,
    ghost_priv: spec_fn(BlockId) -> nat,
    ghost_commit: spec_fn(BlockId) -> nat,
    id: BlockId,
)
    requires
        roles_ok_fields(cache, owners, groups, holds, copies, imported, ghost_held, ghost_priv, ghost_commit),
    ensures
        roles_ok_fields(
            cache,
            owners,
            groups,
            holds,
            copies,
            imported,
            ghost_held,
            held_dec(ghost_priv, id, 1),
            ghost_commit,
        ),
{
    let new_gp = held_dec(ghost_priv, id, 1);
    assert forall|bid: BlockId|
        #[trigger] block_roles_ok_fields(
            cache, owners, groups, holds, copies, imported, ghost_held, new_gp, ghost_commit, bid,
        )
    by {
        assert(block_roles_ok_fields(
            cache, owners, groups, holds, copies, imported, ghost_held, ghost_priv, ghost_commit, bid,
        ));
    };
}

/// Decreasing `ghost_commit` at `id` by up to `1` preserves `roles_ok_fields`.
pub(crate) proof fn lemma_roles_ok_drop_ghost_commit(
    cache: Seq<Entry>,
    owners: Seq<Owner>,
    groups: Seq<Group>,
    holds: Seq<Vec<BlockId>>,
    copies: Seq<Vec<Copy>>,
    imported: Seq<BlockId>,
    ghost_held: spec_fn(BlockId) -> nat,
    ghost_priv: spec_fn(BlockId) -> nat,
    ghost_commit: spec_fn(BlockId) -> nat,
    id: BlockId,
)
    requires
        roles_ok_fields(cache, owners, groups, holds, copies, imported, ghost_held, ghost_priv, ghost_commit),
    ensures
        roles_ok_fields(
            cache,
            owners,
            groups,
            holds,
            copies,
            imported,
            ghost_held,
            ghost_priv,
            held_dec(ghost_commit, id, 1),
        ),
{
    let new_gc = held_dec(ghost_commit, id, 1);
    assert forall|bid: BlockId|
        #[trigger] block_roles_ok_fields(
            cache, owners, groups, holds, copies, imported, ghost_held, ghost_priv, new_gc, bid,
        )
    by {
        assert(block_roles_ok_fields(
            cache, owners, groups, holds, copies, imported, ghost_held, ghost_priv, ghost_commit, bid,
        ));
    };
}

/// Changing only `ghost_held` preserves `roles_ok_fields` whenever `ghost_priv` and `ghost_commit`
/// remain bounded by the new `ghost_held`.
pub(crate) proof fn lemma_roles_ok_ghost_held_monotone(
    cache: Seq<Entry>,
    owners: Seq<Owner>,
    groups: Seq<Group>,
    holds: Seq<Vec<BlockId>>,
    copies: Seq<Vec<Copy>>,
    imported: Seq<BlockId>,
    old_gh: spec_fn(BlockId) -> nat,
    new_gh: spec_fn(BlockId) -> nat,
    ghost_priv: spec_fn(BlockId) -> nat,
    ghost_commit: spec_fn(BlockId) -> nat,
)
    requires
        roles_ok_fields(cache, owners, groups, holds, copies, imported, old_gh, ghost_priv, ghost_commit),
        forall|bid: BlockId|
            held_at(ghost_priv, bid) <= held_at(new_gh, bid)
                && held_at(ghost_commit, bid) <= held_at(new_gh, bid),
    ensures
        roles_ok_fields(cache, owners, groups, holds, copies, imported, new_gh, ghost_priv, ghost_commit),
{
    assert forall|bid: BlockId|
        #[trigger] block_roles_ok_fields(
            cache, owners, groups, holds, copies, imported, new_gh, ghost_priv, ghost_commit, bid,
        )
    by {
        assert(block_roles_ok_fields(
            cache, owners, groups, holds, copies, imported, old_gh, ghost_priv, ghost_commit, bid,
        ));
    };
}

/// P2 cache entry well-formedness: every device-cached block is valid in at least one memory,
/// has backing storage (`paged` or `runs.len() > 0`), and within each key's device list all
/// blocks lie in distinct regions (`Block::region_spec`).
pub(crate) open spec fn cache_entries_wf(
    cache: Seq<Entry>,
    blocks: Seq<Option<Block>>,
) -> bool {
    forall|ci: int| 0 <= ci < cache.len() ==> {
        let dev = (#[trigger] cache[ci]).device@;
        &&& forall|d: int| 0 <= d < dev.len() ==> {
            let bid = (#[trigger] dev[d]).0;
            (bid as int) < blocks.len()
                && blocks[bid as int].is_some()
                && blocks[bid as int].unwrap().valid.nonempty_spec()
                && blocks[bid as int].unwrap().has_storage_spec()
        }
        &&& forall|d1: int, d2: int|
            #![trigger dev[d1], dev[d2]]
            0 <= d1 < d2 < dev.len() ==> {
                let b1 = dev[d1].0;
                let b2 = dev[d2].0;
                blocks[b1 as int].unwrap().region_spec()
                    != blocks[b2 as int].unwrap().region_spec()
            }
    }
}

/// Whether `block` is either not held privately in any owner table or sits specifically at
/// `(client, owner, class, at)`.
pub(crate) open spec fn owner_priv_at_ok(
    owners_vals: Seq<Owner>,
    owners_map: Map<(ClientId, OwnerId), Owner>,
    client: ClientId,
    owner: OwnerId,
    class: u8,
    at: u32,
    block: BlockId,
) -> bool {
    seq_sum(owners_vals, f_owner_priv_refs(block)) > 0 ==> (
        owners_map.dom().contains((client, owner))
            && (class as int) < owners_map[(client, owner)].tables@.len()
            && table_lookup_spec(owners_map[(client, owner)].tables@[class as int]@, at)
                == Some(Held::Private(block))
    )
}

/// P2 waiting-commit well-formedness for one `Deferred` item.
pub(crate) open spec fn deferred_item_wf(
    owners_vals: Seq<Owner>,
    owners_map: Map<(ClientId, OwnerId), Owner>,
    blocks: Seq<Option<Block>>,
    d: Deferred,
) -> bool {
    match d {
        Deferred::Commit { queue, owner, class, at, block, .. }
        | Deferred::Seal { queue, owner, class, at, block, .. } => {
            &&& (block as int) < blocks.len()
            &&& blocks[block as int].is_some()
            &&& blocks[block as int].unwrap().valid.nonempty_spec()
            &&& blocks[block as int].unwrap().has_storage_spec()
            &&& owner_priv_at_ok(owners_vals, owners_map, queue.0, owner, class, at, block)
        }
        _ => true,
    }
}

/// P2 waiting-commit well-formedness across every deferred queue in `self.workload.groups`.
pub(crate) open spec fn deferred_commits_wf(
    groups: Seq<Group>,
    owners_vals: Seq<Owner>,
    owners_map: Map<(ClientId, OwnerId), Owner>,
    blocks: Seq<Option<Block>>,
) -> bool {
    forall|gi: int, di: int|
        0 <= gi < groups.len() && 0 <= di < (#[trigger] groups[gi]).deferred@.len() ==>
            deferred_item_wf(owners_vals, owners_map, blocks, (#[trigger] groups[gi].deferred@[di]).1)
}

/// Whether a copy target writes on behalf of `owner` (an owner table, an owner's slot, or an
/// import into an owner).
pub(crate) open spec fn target_names_owner(to: Target, owner: OwnerId) -> bool {
    match to {
        Target::Owner { owner: o, .. } => o == owner,
        Target::Slot { owner: o } => o == owner,
        Target::Import { owner: o, .. } => o == owner,
        Target::Swap { owner: o, .. } => o == owner,
        _ => false,
    }
}

/// P1 `Restore` slot-copy well-formedness: every `Target::Slot { owner }` copy is non-fill and
/// writes only `(task.0.0, owner)`'s slot (never any other live owner's slot).
pub(crate) open spec fn slot_copies_wf(
    copies: Map<(QueueId, RequestId), Vec<Copy>>,
    owners: Map<(ClientId, OwnerId), Owner>,
) -> bool {
    forall|task: (QueueId, RequestId), ci: int|
        copies.dom().contains(task) && 0 <= ci < (#[trigger] copies[task])@.len() ==> {
            let cp = (#[trigger] copies[task]@[ci]);
            match cp.to {
                Target::Slot { owner } => {
                    &&& !cp.fill
                    &&& forall|c2: ClientId, o2: OwnerId|
                        #![trigger owners[(c2, o2)]]
                        owners.dom().contains((c2, o2)) && owners[(c2, o2)].slot == cp.write
                            ==> c2 == task.0.0 && o2 == owner
                }
                _ => true,
            }
        }
}

/// P2/P8 fill-copy cache target invariant: every `Load` fill copy targets a device-cached block,
/// every `Store` fill copy targets a host-cached block in a worker-run task (no deadline),
/// `Replicate` copies may fill, and no other copy target may set `fill`.
pub(crate) open spec fn fill_copies_cache_wf(
    copies: Seq<Vec<Copy>>,
    cache: Seq<Entry>,
) -> bool {
    forall|ti: int, ci: int|
        0 <= ti < copies.len() && 0 <= ci < (#[trigger] copies[ti])@.len() ==> {
            let cp = (#[trigger] copies[ti]@[ci]);
            cp.fill ==> match cp.to {
                Target::Owner { key: Some(_), .. } =>
                    seq_sum(cache, f_entry_device_refs(cp.write)) == 1,
                Target::Entry { remote: false, .. } =>
                    seq_sum(cache, f_entry_host_refs(cp.write)) == 1
                        && forall|k: int| 0 <= k < copies[ti]@.len()
                            ==> (#[trigger] copies[ti]@[k]).deadline.is_none(),
                Target::Memory { .. } => true,
                _ => false,
            }
        }
}

/// Every `Held::Private(bid)` in every owner's block tables has non-empty validity.
pub(crate) open spec fn owners_priv_valid_wf(
    owners: Seq<Owner>,
    blocks: Seq<Option<Block>>,
) -> bool {
    forall|oi: int, cls: int, j: int|
        0 <= oi < owners.len()
            && 0 <= cls < (#[trigger] owners[oi]).tables@.len()
            && 0 <= j < (#[trigger] owners[oi].tables@[cls])@.len()
        ==> match (#[trigger] owners[oi].tables@[cls]@[j]).1 {
            Held::Private(bid) => (bid as int) < blocks.len()
                && blocks[bid as int].is_some()
                && blocks[bid as int].unwrap().valid.nonempty_spec(),
            Held::Shared(_) => true,
        }
}

/// [`owners_priv_valid_wf`] carries over when one owner's table at `class` is replaced by a sorted
/// table that maps `pos` to `held` (a valid private block, or a shared one) and agrees with the
/// previous table at every other position; all other owners and tables are unchanged.
pub(crate) proof fn lemma_owners_priv_valid_wf_table(
    pre: Seq<Owner>,
    post: Seq<Owner>,
    blocks: Seq<Option<Block>>,
    oidx: int,
    class: int,
    pos: u32,
    held: Held,
)
    requires
        owners_priv_valid_wf(pre, blocks),
        0 <= oidx < pre.len(),
        0 <= class < pre[oidx].tables@.len(),
        post =~= pre.update(oidx, post[oidx]),
        post[oidx].tables@ =~= pre[oidx].tables@.update(class, post[oidx].tables@[class]),
        table_sorted(post[oidx].tables@[class]@),
        table_lookup_spec(post[oidx].tables@[class]@, pos) == Some(held),
        forall|p: u32| p != pos ==> table_lookup_spec(post[oidx].tables@[class]@, p)
            == table_lookup_spec(pre[oidx].tables@[class]@, p),
        match held {
            Held::Private(b) => (b as int) < blocks.len()
                && blocks[b as int].is_some()
                && blocks[b as int].unwrap().valid.nonempty_spec(),
            Held::Shared(_) => true,
        },
    ensures
        owners_priv_valid_wf(post, blocks),
{
    assert forall|oi: int, cls: int, j: int|
        0 <= oi < post.len()
            && 0 <= cls < (#[trigger] post[oi]).tables@.len()
            && 0 <= j < (#[trigger] post[oi].tables@[cls])@.len()
    implies match (#[trigger] post[oi].tables@[cls]@[j]).1 {
        Held::Private(bid) => (bid as int) < blocks.len()
            && blocks[bid as int].is_some()
            && blocks[bid as int].unwrap().valid.nonempty_spec(),
        Held::Shared(_) => true,
    } by {
        if oi == oidx && cls == class {
            let tbl_s = post[oidx].tables@[class]@;
            let pre_s = pre[oidx].tables@[class]@;
            let pair = tbl_s[j];
            // Sortedness makes `j` the unique index holding `pair.0`, so the lookup returns `pair.1`.
            assert(table_lookup_spec(tbl_s, pair.0) == Some(pair.1)) by {
                let idx_j = choose|m: int| 0 <= m < tbl_s.len() && tbl_s[m].0 == pair.0;
                if idx_j < j {
                    assert(tbl_s[idx_j].0 < tbl_s[j].0);
                } else if j < idx_j {
                    assert(tbl_s[j].0 < tbl_s[idx_j].0);
                }
            };
            if pair.0 != pos {
                assert(table_lookup_spec(pre_s, pair.0) == Some(pair.1));
                let pj = choose|m: int| 0 <= m < pre_s.len() && pre_s[m].0 == pair.0;
                assert(pre_s[pj].1 == pair.1);
                assert(pre[oidx].tables@[class]@[pj] == pre_s[pj]);
            }
        } else if oi == oidx {
            assert(post[oi].tables@[cls] == pre[oi].tables@[cls]);
            assert(post[oi].tables@[cls]@[j] == pre[oi].tables@[cls]@[j]);
        } else {
            assert(post[oi] == pre[oi]);
        }
    };
}

/// [`owners_priv_valid_wf`] carries over when one owner's table at `class` is replaced by a sorted
/// table that has no entry at `pos` and agrees with the previous table at every other position;
/// all other owners and tables are unchanged.
pub(crate) proof fn lemma_owners_priv_valid_wf_remove(
    pre: Seq<Owner>,
    post: Seq<Owner>,
    blocks: Seq<Option<Block>>,
    oidx: int,
    class: int,
    pos: u32,
)
    requires
        owners_priv_valid_wf(pre, blocks),
        0 <= oidx < pre.len(),
        0 <= class < pre[oidx].tables@.len(),
        post =~= pre.update(oidx, post[oidx]),
        post[oidx].tables@ =~= pre[oidx].tables@.update(class, post[oidx].tables@[class]),
        table_sorted(post[oidx].tables@[class]@),
        table_lookup_spec(post[oidx].tables@[class]@, pos).is_none(),
        forall|p: u32| p != pos ==> table_lookup_spec(post[oidx].tables@[class]@, p)
            == table_lookup_spec(pre[oidx].tables@[class]@, p),
    ensures
        owners_priv_valid_wf(post, blocks),
{
    assert forall|oi: int, cls: int, j: int|
        0 <= oi < post.len()
            && 0 <= cls < (#[trigger] post[oi]).tables@.len()
            && 0 <= j < (#[trigger] post[oi].tables@[cls])@.len()
    implies match (#[trigger] post[oi].tables@[cls]@[j]).1 {
        Held::Private(bid) => (bid as int) < blocks.len()
            && blocks[bid as int].is_some()
            && blocks[bid as int].unwrap().valid.nonempty_spec(),
        Held::Shared(_) => true,
    } by {
        if oi == oidx && cls == class {
            let tbl_s = post[oidx].tables@[class]@;
            let pre_s = pre[oidx].tables@[class]@;
            let pair = tbl_s[j];
            // Sortedness makes `j` the unique index holding `pair.0`, so the lookup returns `pair.1`.
            assert(table_lookup_spec(tbl_s, pair.0) == Some(pair.1)) by {
                let idx_j = choose|m: int| 0 <= m < tbl_s.len() && tbl_s[m].0 == pair.0;
                if idx_j < j {
                    assert(tbl_s[idx_j].0 < tbl_s[j].0);
                } else if j < idx_j {
                    assert(tbl_s[j].0 < tbl_s[idx_j].0);
                }
            };
            assert(pair.0 != pos);
            assert(table_lookup_spec(pre_s, pair.0) == Some(pair.1));
            let pj = choose|m: int| 0 <= m < pre_s.len() && pre_s[m].0 == pair.0;
            assert(pre_s[pj].1 == pair.1);
            assert(pre[oidx].tables@[class]@[pj] == pre_s[pj]);
        } else if oi == oidx {
            assert(post[oi].tables@[cls] == pre[oi].tables@[cls]);
            assert(post[oi].tables@[cls]@[j] == pre[oi].tables@[cls]@[j]);
        } else {
            assert(post[oi] == pre[oi]);
        }
    };
}

/// Per-block owner sums after `owner_table_insert` puts `held` into owner `oidx`'s table `class`
/// and displaces `prev`: each sum gains `held`'s contribution and loses `prev`'s, and slot
/// references are unchanged.
pub(crate) proof fn lemma_owner_table_insert_sums(
    pre: Seq<Owner>,
    post: Seq<Owner>,
    oidx: int,
    class: int,
    held: Held,
    prev: Option<Held>,
)
    requires
        0 <= oidx < pre.len(),
        0 <= class < pre[oidx].tables@.len(),
        post =~= pre.update(oidx, post[oidx]),
        post[oidx].tables@ =~= pre[oidx].tables@.update(class, post[oidx].tables@[class]),
        post[oidx].slot == pre[oidx].slot,
        forall|bid: BlockId|
            owner_table_refs(post[oidx].tables@[class]@, bid)
                + match prev { Some(h) if h.block_id_spec() == bid => 1nat, _ => 0nat }
                == owner_table_refs(pre[oidx].tables@[class]@, bid)
                    + (if held.block_id_spec() == bid { 1nat } else { 0nat }),
        forall|bid: BlockId|
            owner_table_priv_refs(post[oidx].tables@[class]@, bid)
                + match prev { Some(Held::Private(b)) if b == bid => 1nat, _ => 0nat }
                == owner_table_priv_refs(pre[oidx].tables@[class]@, bid)
                    + match held { Held::Private(b) if b == bid => 1nat, _ => 0nat },
        forall|bid: BlockId|
            owner_table_shared_refs(post[oidx].tables@[class]@, bid)
                + match prev { Some(Held::Shared(b)) if b == bid => 1nat, _ => 0nat }
                == owner_table_shared_refs(pre[oidx].tables@[class]@, bid)
                    + match held { Held::Shared(b) if b == bid => 1nat, _ => 0nat },
    ensures
        forall|b: BlockId|
            #[trigger] seq_sum(post, f_owner_refs(b))
                + match prev { Some(h) if h.block_id_spec() == b => 1nat, _ => 0nat }
                == seq_sum(pre, f_owner_refs(b)) + (if held.block_id_spec() == b { 1nat } else { 0nat }),
        forall|b: BlockId|
            #[trigger] seq_sum(post, f_owner_slot_refs(b)) == seq_sum(pre, f_owner_slot_refs(b)),
        forall|b: BlockId|
            #[trigger] seq_sum(post, f_owner_priv_refs(b))
                + match prev { Some(Held::Private(pb)) if pb == b => 1nat, _ => 0nat }
                == seq_sum(pre, f_owner_priv_refs(b))
                    + match held { Held::Private(hb) if hb == b => 1nat, _ => 0nat },
        forall|b: BlockId|
            #[trigger] seq_sum(post, f_owner_shared_refs(b))
                + match prev { Some(Held::Shared(pb)) if pb == b => 1nat, _ => 0nat }
                == seq_sum(pre, f_owner_shared_refs(b))
                    + match held { Held::Shared(hb) if hb == b => 1nat, _ => 0nat },
{
    let pre_o = pre[oidx];
    let post_o = post[oidx];
    let tbl = post_o.tables@[class];
    assert forall|b: BlockId|
        #[trigger] seq_sum(post, f_owner_refs(b))
            + match prev { Some(h) if h.block_id_spec() == b => 1nat, _ => 0nat }
            == seq_sum(pre, f_owner_refs(b)) + (if held.block_id_spec() == b { 1nat } else { 0nat })
    by {
        lemma_seq_sum_update(pre_o.tables@, class, tbl, f_owner_table_refs(b));
        lemma_seq_sum_update(pre, oidx, post_o, f_owner_refs(b));
    };
    assert forall|b: BlockId|
        #[trigger] seq_sum(post, f_owner_slot_refs(b)) == seq_sum(pre, f_owner_slot_refs(b))
    by {
        lemma_seq_sum_update(pre, oidx, post_o, f_owner_slot_refs(b));
    };
    assert forall|b: BlockId|
        #[trigger] seq_sum(post, f_owner_priv_refs(b))
            + match prev { Some(Held::Private(pb)) if pb == b => 1nat, _ => 0nat }
            == seq_sum(pre, f_owner_priv_refs(b))
                + match held { Held::Private(hb) if hb == b => 1nat, _ => 0nat }
    by {
        lemma_seq_sum_update(pre_o.tables@, class, tbl, f_owner_table_priv_refs(b));
        lemma_seq_sum_update(pre, oidx, post_o, f_owner_priv_refs(b));
    };
    assert forall|b: BlockId|
        #[trigger] seq_sum(post, f_owner_shared_refs(b))
            + match prev { Some(Held::Shared(pb)) if pb == b => 1nat, _ => 0nat }
            == seq_sum(pre, f_owner_shared_refs(b))
                + match held { Held::Shared(hb) if hb == b => 1nat, _ => 0nat }
    by {
        lemma_seq_sum_update(pre_o.tables@, class, tbl, f_owner_table_shared_refs(b));
        lemma_seq_sum_update(pre, oidx, post_o, f_owner_shared_refs(b));
    };
}

/// Replacing one owner table entry keeps every pending commit's private placement intact: after
/// `owner_table_insert` puts `held` at `(owner oidx, class, pos)` and displaces `prev`, every
/// deferred commit still names a private placement that exists ([`deferred_commits_wf`]), and
/// every placement a pending commit relies on survives ([`keeps_pending_commits`]).
///
/// A commit-tracked block has no free private token, so `held` never names it; the only placement
/// that changes is `pos`, and a commit-tracked block displaced from there has no private
/// reference left, which makes [`owner_priv_at_ok`] hold vacuously.
pub(crate) proof fn lemma_owner_table_insert_commits(
    pre: BufferPool,
    post: BufferPool,
    oidx: int,
    class: u8,
    pos: u32,
    held: Held,
    prev: Option<Held>,
)
    requires
        pre.inv(),
        0 <= oidx < pre.workload.owners.keys_spec().len(),
        (class as int) < pre.workload.owners.vals_spec()[oidx].tables@.len(),
        match held {
            Held::Private(b) => held_at(pre._ghost_priv@, b) >= 1,
            Held::Shared(_) => true,
        },
        post.workload.owners.vals_spec() =~= pre.workload.owners.vals_spec().update(oidx, post.workload.owners.vals_spec()[oidx]),
        post.workload.owners.map_view() =~= pre.workload.owners.map_view().insert(
            pre.workload.owners.keys_spec()[oidx],
            post.workload.owners.vals_spec()[oidx],
        ),
        pre.workload.owners.map_view()[pre.workload.owners.keys_spec()[oidx]] == pre.workload.owners.vals_spec()[oidx],
        post.workload.owners.vals_spec()[oidx].tables@ =~= pre.workload.owners.vals_spec()[oidx].tables@.update(
            class as int,
            post.workload.owners.vals_spec()[oidx].tables@[class as int],
        ),
        prev == table_lookup_spec(pre.workload.owners.vals_spec()[oidx].tables@[class as int]@, pos),
        forall|p: u32| p != pos ==> table_lookup_spec(post.workload.owners.vals_spec()[oidx].tables@[class as int]@, p)
            == table_lookup_spec(pre.workload.owners.vals_spec()[oidx].tables@[class as int]@, p),
        forall|b: BlockId|
            #[trigger] seq_sum(post.workload.owners.vals_spec(), f_owner_priv_refs(b))
                + match prev { Some(Held::Private(pb)) if pb == b => 1nat, _ => 0nat }
                == seq_sum(pre.workload.owners.vals_spec(), f_owner_priv_refs(b))
                    + match held { Held::Private(hb) if hb == b => 1nat, _ => 0nat },
        post.workload.groups == pre.workload.groups,
        post.store.cache == pre.store.cache,
        post.store.holds == pre.store.holds,
        post.workload.copies == pre.workload.copies,
        post.store.blocks@ == pre.store.blocks@,
        post._ghost_commit@ == pre._ghost_commit@,
    ensures
        deferred_commits_wf(post.workload.groups.vals_spec(), post.workload.owners.vals_spec(), post.workload.owners.map_view(), post.store.blocks@),
        keeps_pending_commits(pre, post),
{
    let pre_owners = pre.workload.owners.vals_spec();
    let pre_owners_map = pre.workload.owners.map_view();
    let okey = pre.workload.owners.keys_spec()[oidx];
    let pre_tbl = pre_owners[oidx].tables@[class as int]@;

    // A placement of a commit-tracked block `b2` still exists in `post` whenever it existed in
    // `pre` and `post` still holds a private reference to `b2`.
    assert forall|c: ClientId, o: OwnerId, cls: u8, a: u32, b2: BlockId|
        #![trigger owner_priv_at_ok(post.workload.owners.vals_spec(), post.workload.owners.map_view(), c, o, cls, a, b2)]
        held_at(pre._ghost_commit@, b2) >= 1
            && owner_priv_at_ok(pre_owners, pre_owners_map, c, o, cls, a, b2)
    implies owner_priv_at_ok(post.workload.owners.vals_spec(), post.workload.owners.map_view(), c, o, cls, a, b2) by {
        if seq_sum(post.workload.owners.vals_spec(), f_owner_priv_refs(b2)) > 0 {
            // `b2` is commit-tracked, so it has no free private token: `held` cannot name it.
            assert(block_roles_ok_fields(
                pre.store.cache.vals_spec(),
                pre_owners,
                pre.workload.groups.vals_spec(),
                pre.store.holds.vals_spec(),
                pre.workload.copies.vals_spec(),
                pre.handoffs.imported_sources.vals_spec(),
                pre._ghost_held@,
                pre._ghost_priv@,
                pre._ghost_commit@,
                b2,
            ));
            assert(seq_sum(pre_owners, f_owner_priv_refs(b2)) > 0);
            if (c, o) == okey && cls == class && a == pos {
                assert(table_lookup_spec(pre_tbl, pos) == Some(Held::Private(b2)));
                assert(prev == Some(Held::Private(b2)));
                assert(seq_sum(post.workload.owners.vals_spec(), f_owner_priv_refs(b2)) == 0);
            }
        }
    };

    assert forall|gi: int, di: int|
        0 <= gi < post.workload.groups.vals_spec().len()
            && 0 <= di < (#[trigger] post.workload.groups.vals_spec()[gi]).deferred@.len()
    implies deferred_item_wf(
        post.workload.owners.vals_spec(),
        post.workload.owners.map_view(),
        post.store.blocks@,
        (#[trigger] post.workload.groups.vals_spec()[gi].deferred@[di]).1,
    ) by {
        let d = post.workload.groups.vals_spec()[gi].deferred@[di].1;
        assert(deferred_item_wf(pre_owners, pre_owners_map, pre.store.blocks@, d));
        match d {
            Deferred::Commit { queue, owner: oid, class: c2, at: at2, block: b2, .. }
            | Deferred::Seal { queue, owner: oid, class: c2, at: at2, block: b2, .. } => {
                if seq_sum(post.workload.owners.vals_spec(), f_owner_priv_refs(b2)) > 0 {
                    // A deferred commit of `b2` is itself a commit reference to `b2`.
                    assert(block_roles_ok_fields(
                        pre.store.cache.vals_spec(),
                        pre_owners,
                        pre.workload.groups.vals_spec(),
                        pre.store.holds.vals_spec(),
                        pre.workload.copies.vals_spec(),
                        pre.handoffs.imported_sources.vals_spec(),
                        pre._ghost_held@,
                        pre._ghost_priv@,
                        pre._ghost_commit@,
                        b2,
                    ));
                    lemma_seq_sum_at(pre.workload.groups.vals_spec()[gi].deferred@, di, f_deferred_pair_commit_refs(b2));
                    lemma_seq_sum_at(pre.workload.groups.vals_spec(), gi, f_group_commit_refs(b2));
                    assert(seq_sum(pre_owners, f_owner_priv_refs(b2)) > 0);
                    if (queue.0, oid) == okey && c2 == class && at2 == pos {
                        assert(table_lookup_spec(pre_tbl, pos) == Some(Held::Private(b2)));
                        assert(prev == Some(Held::Private(b2)));
                        assert(seq_sum(post.workload.owners.vals_spec(), f_owner_priv_refs(b2)) == 0);
                    }
                }
            }
            _ => {}
        }
    };
}

/// [`sessions_meta_wf`] carries over when the owner at `key` is replaced by one in the same group.
pub(crate) proof fn lemma_sessions_meta_wf_same_group(
    sessions: Map<ClientId, u64>,
    trial: Map<u64, bool>,
    groups: Map<(ClientId, GroupId), Group>,
    pre: Map<(ClientId, OwnerId), Owner>,
    post: Map<(ClientId, OwnerId), Owner>,
    copies: Map<(QueueId, RequestId), Vec<Copy>>,
    imports: Set<(QueueId, RequestId)>,
    closing: Option<ClientId>,
    key: (ClientId, OwnerId),
    owner: Owner,
)
    requires
        sessions_meta_wf(sessions, trial, groups, pre, copies, imports, closing),
        pre.dom().contains(key),
        post =~= pre.insert(key, owner),
        owner.group == pre[key].group,
    ensures
        sessions_meta_wf(sessions, trial, groups, post, copies, imports, closing),
{
    assert forall|k: (ClientId, OwnerId)| #[trigger] post.dom().contains(k)
    implies {
        &&& sessions.dom().contains(k.0)
        &&& (closing != Some(k.0) ==> groups.dom().contains((k.0, post[k].group)))
    } by {
        assert(pre.dom().contains(k));
    };
}

/// [`slot_copies_wf`] carries over when the owner at `key` is replaced by one with the same slot.
pub(crate) proof fn lemma_slot_copies_wf_same_slot(
    copies: Map<(QueueId, RequestId), Vec<Copy>>,
    pre: Map<(ClientId, OwnerId), Owner>,
    post: Map<(ClientId, OwnerId), Owner>,
    key: (ClientId, OwnerId),
    owner: Owner,
)
    requires
        slot_copies_wf(copies, pre),
        pre.dom().contains(key),
        post =~= pre.insert(key, owner),
        owner.slot == pre[key].slot,
    ensures
        slot_copies_wf(copies, post),
{
    assert forall|task: (QueueId, RequestId), ci: int|
        copies.dom().contains(task) && 0 <= ci < (#[trigger] copies[task])@.len()
    implies {
        let cp = (#[trigger] copies[task]@[ci]);
        match cp.to {
            Target::Slot { owner: ow } => {
                &&& !cp.fill
                &&& forall|c2: ClientId, o2: OwnerId|
                    #![trigger post[(c2, o2)]]
                    post.dom().contains((c2, o2)) && post[(c2, o2)].slot == cp.write
                        ==> c2 == task.0.0 && o2 == ow
            }
            _ => true,
        }
    } by {
        let cp = copies[task]@[ci];
        match cp.to {
            Target::Slot { owner: ow } => {
                assert forall|c2: ClientId, o2: OwnerId|
                    #![trigger post[(c2, o2)]]
                    post.dom().contains((c2, o2)) && post[(c2, o2)].slot == cp.write
                implies c2 == task.0.0 && o2 == ow by {
                    assert(pre[(c2, o2)].slot == cp.write);
                };
            }
            _ => {}
        }
    };
}

/// [`owners_priv_valid_wf`] carries over to any owner sequence whose every owner is one of
/// `pre`'s (a removal or a swap-removal of an owner).
pub(crate) proof fn lemma_owners_priv_valid_wf_sub(
    pre: Seq<Owner>,
    post: Seq<Owner>,
    blocks: Seq<Option<Block>>,
)
    requires
        owners_priv_valid_wf(pre, blocks),
        forall|i: int| 0 <= i < post.len() ==> exists|k: int| 0 <= k < pre.len() && #[trigger] post[i] == pre[k],
    ensures
        owners_priv_valid_wf(post, blocks),
{
    assert forall|oi: int, cls: int, j: int|
        0 <= oi < post.len()
            && 0 <= cls < (#[trigger] post[oi]).tables@.len()
            && 0 <= j < (#[trigger] post[oi].tables@[cls])@.len()
    implies match (#[trigger] post[oi].tables@[cls]@[j]).1 {
        Held::Private(bid) => (bid as int) < blocks.len()
            && blocks[bid as int].is_some()
            && blocks[bid as int].unwrap().valid.nonempty_spec(),
        Held::Shared(_) => true,
    } by {
        let k = choose|k: int| 0 <= k < pre.len() && post[oi] == pre[k];
        assert(pre[k].tables@[cls]@[j] == post[oi].tables@[cls]@[j]);
    };
}

/// Every `Clone`/`Load` copy carries a non-empty destination memory bitmask, every non-fill `Load`
/// copy target has backing storage, and every `Import` copy target has non-empty validity.
pub(crate) open spec fn copies_valid_mem_wf(
    copies: Seq<Vec<Copy>>,
    blocks: Seq<Option<Block>>,
) -> bool {
    forall|ti: int, ci: int|
        0 <= ti < copies.len() && 0 <= ci < (#[trigger] copies[ti])@.len() ==> {
            let cp = (#[trigger] copies[ti]@[ci]);
            match cp.to {
                Target::Owner { key, .. } => {
                    &&& cp.memory.0 != 0
                    &&& (key.is_some() && !cp.fill ==> (cp.write as int) < blocks.len()
                        && blocks[cp.write as int].is_some()
                        && blocks[cp.write as int].unwrap().has_storage_spec())
                }
                Target::Import { .. } => {
                    &&& (cp.write as int) < blocks.len()
                    &&& blocks[cp.write as int].is_some()
                    &&& blocks[cp.write as int].unwrap().valid.nonempty_spec()
                    &&& blocks[cp.write as int].unwrap().has_storage_spec()
                }
                _ => true,
            }
        }
}

/// Session, trial, group, owner, and worker-copy structural coherence invariant.
pub(crate) open spec fn sessions_meta_wf(
    sessions: Map<ClientId, u64>,
    trial: Map<u64, bool>,
    groups: Map<(ClientId, GroupId), Group>,
    owners: Map<(ClientId, OwnerId), Owner>,
    copies: Map<(QueueId, RequestId), Vec<Copy>>,
    imports: Set<(QueueId, RequestId)>,
    ghost_closing: Option<ClientId>,
) -> bool {
    &&& forall|c: ClientId| #[trigger] sessions.dom().contains(c)
        ==> trial.dom().contains(sessions[c])
    &&& forall|k: (ClientId, GroupId)| #[trigger] groups.dom().contains(k)
        ==> sessions.dom().contains(k.0)
    &&& forall|k: (ClientId, OwnerId)| #[trigger] owners.dom().contains(k)
        ==> {
            &&& sessions.dom().contains(k.0)
            &&& (ghost_closing != Some(k.0) ==> groups.dom().contains((k.0, owners[k].group)))
        }
    &&& forall|task: (QueueId, RequestId), ci: int|
        copies.dom().contains(task)
            && 0 <= ci < (#[trigger] copies[task])@.len()
            && is_worker_copy((#[trigger] copies[task]@[ci]))
        ==> {
            &&& sessions.dom().contains(task.0.0)
            &&& !imports.contains(task)
            &&& forall|k: int| 0 <= k < copies[task]@.len()
                ==> (#[trigger] copies[task]@[k]).deadline.is_none()
        }
}

/// Whether owner `o` pins block `bid`: one of its tables holds `bid` shared.
pub(crate) open spec fn owner_pins(
    owners: Map<(ClientId, OwnerId), Owner>,
    o: (ClientId, OwnerId),
    bid: BlockId,
) -> bool {
    owners.dom().contains(o) && owner_shared_refs(owners[o], bid) > 0
}

/// Whether every owner that pins the block of device copy `copy` (its block and the epoch on
/// trial that made it, if any) belongs to a session that sees the copy.
pub(crate) open spec fn device_pins_visible(
    owners: Map<(ClientId, OwnerId), Owner>,
    sessions: Map<ClientId, u64>,
    copy: (BlockId, Option<u64>),
) -> bool {
    forall|o: (ClientId, OwnerId)|
        #[trigger] owner_pins(owners, o, copy.0) ==> spec_visible_client(sessions, copy.1, o.0)
}

/// Whether `client`'s session sees every device copy of block `bid` in `cache`.
pub(crate) open spec fn block_seen_spec(
    cache: Seq<Entry>,
    sessions: Map<ClientId, u64>,
    bid: BlockId,
    client: ClientId,
) -> bool {
    forall|ci: int, d: int|
        0 <= ci < cache.len() && 0 <= d < cache[ci].device@.len()
            && (#[trigger] cache[ci].device@[d]).0 == bid
            ==> spec_visible_client(sessions, cache[ci].device@[d].1, client)
}

/// Per-entry predicate for [`imported_sources_wf`]: `bid` is live with non-empty validity and
/// backing storage, `key.client` is an open session, and every owner pinning `bid` belongs to
/// `key.client`.
pub(crate) open spec fn imported_entry_wf(
    key: ImportSourceKey,
    bid: BlockId,
    blocks: Seq<Option<Block>>,
    owners: Map<(ClientId, OwnerId), Owner>,
    sessions: Map<ClientId, u64>,
) -> bool {
    &&& (bid as int) < blocks.len()
    &&& blocks[bid as int].is_some()
    &&& blocks[bid as int].unwrap().valid.nonempty_spec()
    &&& blocks[bid as int].unwrap().has_storage_spec()
    &&& sessions.dom().contains(key.client)
    &&& forall|o: (ClientId, OwnerId)|
        #[trigger] owner_pins(owners, o, bid) ==> o.0 == key.client
}

/// Session-scoped cross-layout import deduplication invariant (`SessionScopedImportDedup`):
/// every entry `(key, bid)` in `imported_sources` points to a live block with non-empty validity
/// and backing storage, belongs to an open destination session (`LeakedImportDedupOnClose`
/// prevented), and is shared-mounted only by owners of `key.client` (`CrossSessionDedupLeak`
/// prevented).
#[verifier::opaque]
pub(crate) open spec fn imported_sources_wf(
    imported_keys: Seq<ImportSourceKey>,
    imported_vals: Seq<BlockId>,
    blocks: Seq<Option<Block>>,
    owners: Map<(ClientId, OwnerId), Owner>,
    sessions: Map<ClientId, u64>,
) -> bool {
    &&& imported_keys.len() == imported_vals.len()
    &&& forall|i: int| 0 <= i < imported_keys.len() ==>
        imported_entry_wf(#[trigger] imported_keys[i], imported_vals[i], blocks, owners, sessions)
}

/// Whether `block` holds units of a host region: a block of runs lies in the region of its first
/// run (every run of a block is of one region), and a paged block's pages lie in a device arena.
pub(crate) open spec fn block_on_host(block: Block, regions: Seq<Region>) -> bool {
    &&& block.paged.is_none()
    &&& block.runs@.len() > 0
    &&& (block.runs@[0].region as int) < regions.len()
    &&& regions[block.runs@[0].region as int].tier == crate::storage::Medium::Host
}

/// Whether `owner`'s table of class `c` names, at position `p`, a live block lying in a host
/// region.
pub(crate) open spec fn owner_names_host(
    owner: Owner,
    c: int,
    p: u32,
    blocks: Seq<Option<Block>>,
    regions: Seq<Region>,
) -> bool {
    &&& 0 <= c < owner.tables@.len()
    &&& match table_lookup_spec(owner.tables@[c]@, p) {
        Some(h) => {
            let b = h.block_id_spec();
            &&& (b as int) < blocks.len()
            &&& blocks[b as int].is_some()
            &&& block_on_host(blocks[b as int].unwrap(), regions)
        }
        None => false,
    }
}

/// Host isolation (P9): only a lent owner's table names a block lying in a host region, so a
/// block a swap moved to host memory ([`crate::storage::Request::SwapOut`]) is read by imports
/// alone and never by a step's kernels. A lent owner is `moving` from its `Lend` on, and every
/// request but a `Detach` refuses a moving owner (`Workload::settled`), so no step names it; its
/// lend ends only with the owner ([`BufferPool::give_back`], [`BufferPool::detach`], a session's
/// close), so no owner outlives its lend holding a host block.
#[verifier::opaque]
pub(crate) open spec fn host_blocks_lent_wf(
    owners: Map<(ClientId, OwnerId), Owner>,
    lends: Set<(ClientId, OwnerId)>,
    blocks: Seq<Option<Block>>,
    regions: Seq<Region>,
) -> bool {
    forall|o: (ClientId, OwnerId), c: int, p: u32|
        owners.dom().contains(o) && #[trigger] owner_names_host(owners[o], c, p, blocks, regions)
            ==> lends.contains(o)
}

/// [`host_blocks_lent_wf`] carries over any change after which every owner naming a host block at
/// a position is lent, either because it is lent now or because it named a host block there
/// before the change, when it was lent, and stays lent.
pub(crate) proof fn lemma_host_blocks_lent(
    owners1: Map<(ClientId, OwnerId), Owner>,
    lends1: Set<(ClientId, OwnerId)>,
    blocks1: Seq<Option<Block>>,
    regions1: Seq<Region>,
    owners2: Map<(ClientId, OwnerId), Owner>,
    lends2: Set<(ClientId, OwnerId)>,
    blocks2: Seq<Option<Block>>,
    regions2: Seq<Region>,
)
    requires
        host_blocks_lent_wf(owners1, lends1, blocks1, regions1),
        forall|o: (ClientId, OwnerId), c: int, p: u32|
            owners2.dom().contains(o) && #[trigger] owner_names_host(owners2[o], c, p, blocks2, regions2)
                ==> lends2.contains(o) || (
                    owners1.dom().contains(o)
                        && owner_names_host(owners1[o], c, p, blocks1, regions1)
                        && (lends1.contains(o) ==> lends2.contains(o))
                ),
    ensures
        host_blocks_lent_wf(owners2, lends2, blocks2, regions2),
{
    reveal(host_blocks_lent_wf);
    assert forall|o: (ClientId, OwnerId), c: int, p: u32|
        owners2.dom().contains(o) && #[trigger] owner_names_host(owners2[o], c, p, blocks2, regions2)
        implies lends2.contains(o)
    by {
        if !lends2.contains(o) {
            assert(owner_names_host(owners1[o], c, p, blocks1, regions1));
            assert(lends1.contains(o));
        }
    };
}

/// [`host_blocks_lent_wf`] carries over a change of class `class` of owner `okey`'s tables in which
/// every position that names a host block named one before or belongs to a lent owner.
pub(crate) proof fn lemma_host_blocks_lent_table(
    pre: Map<(ClientId, OwnerId), Owner>,
    post: Map<(ClientId, OwnerId), Owner>,
    okey: (ClientId, OwnerId),
    new_owner: Owner,
    class: int,
    lends: Set<(ClientId, OwnerId)>,
    blocks: Seq<Option<Block>>,
    regions: Seq<Region>,
)
    requires
        host_blocks_lent_wf(pre, lends, blocks, regions),
        pre.dom().contains(okey),
        post == pre.insert(okey, new_owner),
        new_owner.tables@.len() == pre[okey].tables@.len(),
        forall|c: int| 0 <= c < new_owner.tables@.len() && c != class
            ==> #[trigger] new_owner.tables@[c] == pre[okey].tables@[c],
        forall|p: u32| #[trigger] owner_names_host(new_owner, class, p, blocks, regions)
            ==> owner_names_host(pre[okey], class, p, blocks, regions) || lends.contains(okey),
    ensures
        host_blocks_lent_wf(post, lends, blocks, regions),
{
    assert forall|o: (ClientId, OwnerId), c: int, p: u32|
        post.dom().contains(o) && #[trigger] owner_names_host(post[o], c, p, blocks, regions)
        implies lends.contains(o) || (
            pre.dom().contains(o)
                && owner_names_host(pre[o], c, p, blocks, regions)
                && (lends.contains(o) ==> lends.contains(o))
        )
    by {
        if o == okey && c != class {
            assert(new_owner.tables@[c] == pre[okey].tables@[c]);
        }
    };
    lemma_host_blocks_lent(pre, lends, blocks, regions, post, lends, blocks, regions);
}

/// [`host_blocks_lent_wf`] carries over the insertion of `held` at position `pos` of class `class`
/// of owner `okey`'s tables, which names a host block only for a lent owner.
pub(crate) proof fn lemma_host_blocks_lent_insert(
    pre: Map<(ClientId, OwnerId), Owner>,
    post: Map<(ClientId, OwnerId), Owner>,
    okey: (ClientId, OwnerId),
    new_owner: Owner,
    class: int,
    pos: u32,
    held: Held,
    lends: Set<(ClientId, OwnerId)>,
    blocks: Seq<Option<Block>>,
    regions: Seq<Region>,
)
    requires
        host_blocks_lent_wf(pre, lends, blocks, regions),
        pre.dom().contains(okey),
        post == pre.insert(okey, new_owner),
        new_owner.tables@.len() == pre[okey].tables@.len(),
        forall|c: int| 0 <= c < new_owner.tables@.len() && c != class
            ==> #[trigger] new_owner.tables@[c] == pre[okey].tables@[c],
        0 <= class < new_owner.tables@.len() ==> {
            &&& table_lookup_spec(new_owner.tables@[class]@, pos) == Some(held)
            &&& forall|p: u32| p != pos ==> #[trigger] table_lookup_spec(new_owner.tables@[class]@, p)
                == table_lookup_spec(pre[okey].tables@[class]@, p)
        },
        ((held.block_id_spec() as int) < blocks.len()
            && blocks[held.block_id_spec() as int].is_some()
            && block_on_host(blocks[held.block_id_spec() as int].unwrap(), regions))
            ==> lends.contains(okey),
    ensures
        host_blocks_lent_wf(post, lends, blocks, regions),
{
    assert forall|o: (ClientId, OwnerId), c: int, p: u32|
        post.dom().contains(o) && #[trigger] owner_names_host(post[o], c, p, blocks, regions)
        implies lends.contains(o) || (
            pre.dom().contains(o)
                && owner_names_host(pre[o], c, p, blocks, regions)
                && (lends.contains(o) ==> lends.contains(o))
        )
    by {
        if o == okey {
            if c != class {
                assert(new_owner.tables@[c] == pre[okey].tables@[c]);
            } else if p != pos {
                assert(table_lookup_spec(new_owner.tables@[class]@, p)
                    == table_lookup_spec(pre[okey].tables@[class]@, p));
            }
        }
    };
    lemma_host_blocks_lent(pre, lends, blocks, regions, post, lends, blocks, regions);
}

/// [`host_blocks_lent_wf`] carries over a change of the owners that keeps every lend, block and
/// region, in which every owner either keeps the tables it had or holds empty tables (a new
/// owner): no owner names a host block it did not name before.
pub(crate) proof fn lemma_host_blocks_lent_owners(
    owners1: Map<(ClientId, OwnerId), Owner>,
    owners2: Map<(ClientId, OwnerId), Owner>,
    lends: Set<(ClientId, OwnerId)>,
    blocks: Seq<Option<Block>>,
    regions: Seq<Region>,
)
    requires
        host_blocks_lent_wf(owners1, lends, blocks, regions),
        forall|o: (ClientId, OwnerId)| #[trigger] owners2.dom().contains(o) ==> (
            (owners1.dom().contains(o) && owners2[o].tables@ == owners1[o].tables@)
                || forall|c: int| 0 <= c < owners2[o].tables@.len() ==> (#[trigger] owners2[o].tables@[c])@.len() == 0
        ),
    ensures
        host_blocks_lent_wf(owners2, lends, blocks, regions),
{
    assert forall|o: (ClientId, OwnerId), c: int, p: u32|
        owners2.dom().contains(o) && #[trigger] owner_names_host(owners2[o], c, p, blocks, regions)
        implies lends.contains(o) || (
            owners1.dom().contains(o)
                && owner_names_host(owners1[o], c, p, blocks, regions)
                && (lends.contains(o) ==> lends.contains(o))
        )
    by {
        if !(owners1.dom().contains(o) && owners2[o].tables@ == owners1[o].tables@) {
            assert(owners2[o].tables@[c]@.len() == 0);
            assert(!table_has_pos(owners2[o].tables@[c]@, p));
        }
    };
    lemma_host_blocks_lent(owners1, lends, blocks, regions, owners2, lends, blocks, regions);
}

/// [`host_blocks_lent_wf`] carries over a change that keeps every owner's tables and every lend
/// and changes no live block's runs nor any region's tier: every block an owner names lies where
/// it lay.
pub(crate) proof fn lemma_host_blocks_lent_runs_kept(
    owners1: Map<(ClientId, OwnerId), Owner>,
    owners2: Map<(ClientId, OwnerId), Owner>,
    lends: Set<(ClientId, OwnerId)>,
    blocks1: Seq<Option<Block>>,
    regions1: Seq<Region>,
    blocks2: Seq<Option<Block>>,
    regions2: Seq<Region>,
)
    requires
        host_blocks_lent_wf(owners1, lends, blocks1, regions1),
        owners2.dom() == owners1.dom(),
        forall|o: (ClientId, OwnerId)| #[trigger] owners2.dom().contains(o)
            ==> owners2[o].tables@ == owners1[o].tables@,
        regions_tiers_kept(regions1, regions2),
        forall|b: int| 0 <= b < blocks2.len() && (#[trigger] blocks2[b]).is_some() ==> {
            &&& b < blocks1.len()
            &&& blocks1[b].is_some()
            &&& blocks2[b].unwrap().runs@ == blocks1[b].unwrap().runs@
            &&& blocks2[b].unwrap().paged == blocks1[b].unwrap().paged
        },
        forall|b: int| 0 <= b < blocks1.len() && (#[trigger] blocks1[b]).is_some()
            && blocks1[b].unwrap().runs@.len() > 0
            ==> (blocks1[b].unwrap().runs@[0].region as int) < regions1.len(),
    ensures
        host_blocks_lent_wf(owners2, lends, blocks2, regions2),
{
    assert forall|o: (ClientId, OwnerId), c: int, p: u32|
        owners2.dom().contains(o) && #[trigger] owner_names_host(owners2[o], c, p, blocks2, regions2)
        implies lends.contains(o) || (
            owners1.dom().contains(o)
                && owner_names_host(owners1[o], c, p, blocks1, regions1)
                && (lends.contains(o) ==> lends.contains(o))
        )
    by {
        assert(owners2[o].tables@ == owners1[o].tables@);
        let h = table_lookup_spec(owners2[o].tables@[c]@, p).unwrap();
        let b = h.block_id_spec();
        assert(blocks2[b as int].is_some());
        let r = blocks1[b as int].unwrap().runs@[0].region as int;
        assert(regions2[r].tier == regions1[r].tier);
    };
    lemma_host_blocks_lent(owners1, lends, blocks1, regions1, owners2, lends, blocks2, regions2);
}

/// Every region of `regions1` keeps its tier in `regions2`, which holds at least as many regions.
pub(crate) open spec fn regions_tiers_kept(regions1: Seq<Region>, regions2: Seq<Region>) -> bool {
    &&& regions1.len() <= regions2.len()
    &&& forall|r: int| 0 <= r < regions1.len() ==> (#[trigger] regions2[r]).tier == regions1[r].tier
}

/// Bijection invariant linking [`BufferPool::imported_sources`] (`ImportSourceKey -> BlockId`)
/// and its O(1) reverse index [`BufferPool::imported_by_block`] (`BlockId -> ImportSourceKey`).
#[verifier::opaque]
pub(crate) open spec fn imported_by_block_wf(
    fwd: Map<ImportSourceKey, BlockId>,
    rev: DenseMap<BlockId, ImportSourceKey>,
) -> bool {
    &&& rev.wf()
    &&& forall|k: ImportSourceKey|
        #[trigger] fwd.dom().contains(k) ==> (
            rev.map_view().dom().contains(fwd[k]) && rev.map_view()[fwd[k]] == k
        )
    &&& forall|b: BlockId|
        #[trigger] rev.map_view().dom().contains(b) ==> (
            fwd.dom().contains(rev.map_view()[b]) && fwd[rev.map_view()[b]] == b
        )
}

/// Opaque well-formedness predicate for the internal bounded-step maintenance queue so unrelated
/// `BufferPool` proofs pay zero SMT overhead for [`FifoQueue::wf`].
#[verifier::opaque]
pub(crate) open spec fn pending_maintenance_wf(q: FifoQueue<maintenance::Maintenance>) -> bool {
    q.wf()
}

/// Opaque well-formedness predicate for [`BufferPool::dirty_ledgers`] so unrelated `BufferPool`
/// proofs pay zero SMT overhead for its map well-formedness (`S9-006`).
#[verifier::opaque]
pub(crate) open spec fn dirty_ledgers_wf(m: DenseMap<LedgerId, ()>) -> bool {
    m.wf()
}

/// Whether cache entry `e` holds at least one trial-made copy (`maker: Some(_)`).
pub(crate) open spec fn entry_has_trial(e: Entry) -> bool {
    (exists|d: int| 0 <= d < e.device@.len() && (#[trigger] e.device@[d]).1 is Some)
    || match e.host {
        Some((_, Some(_), _)) => true,
        _ => false,
    }
}

/// Opaque superset invariant for [`super::blocks::BlockStore::trial_keys`]: every key in `cache`
/// that currently holds at least one trial-made copy (`maker: Some(_)`) is present in `trial_keys`,
/// enabling O(1) steady-state `sweep` and O(|trial_keys|) `commit_update` / `roll_back` while
/// unrelated `BufferPool` proofs pay zero SMT overhead.
#[verifier::opaque]
pub(crate) open spec fn trial_keys_wf(
    cache: Map<Key, Entry>,
    trial_keys: DenseMap<Key, ()>,
) -> bool {
    &&& trial_keys.wf()
    &&& forall|k: Key|
        #[trigger] cache.dom().contains(k) && entry_has_trial(cache[k])
        ==> trial_keys.dom_spec().contains(k)
}

/// Preserves [`trial_keys_wf`] when key `k` in `cache` is inserted or updated to `new_e` and
/// `post_tk` retains every other key and includes `k` whenever `entry_has_trial(new_e)`.
pub(crate) proof fn lemma_trial_keys_wf_update_key(
    pre_cache: Map<Key, Entry>,
    post_cache: Map<Key, Entry>,
    pre_tk: DenseMap<Key, ()>,
    post_tk: DenseMap<Key, ()>,
    k: Key,
    new_e: Entry,
)
    requires
        trial_keys_wf(pre_cache, pre_tk),
        post_cache =~= pre_cache.insert(k, new_e),
        post_tk.wf(),
        entry_has_trial(new_e) ==> post_tk.dom_spec().contains(k),
        forall|k2: Key| k2 != k && #[trigger] pre_tk.dom_spec().contains(k2)
            ==> post_tk.dom_spec().contains(k2),
    ensures
        trial_keys_wf(post_cache, post_tk),
{
    reveal(trial_keys_wf);
    assert forall|k2: Key|
        #[trigger] post_cache.dom().contains(k2) && entry_has_trial(post_cache[k2])
    implies post_tk.dom_spec().contains(k2) by {
        if k2 == k {
            assert(post_cache[k2] == new_e);
        } else {
            assert(pre_cache.dom().contains(k2));
            assert(pre_cache[k2] == post_cache[k2]);
            assert(pre_tk.dom_spec().contains(k2));
        }
    };
}

/// Preserves [`trial_keys_wf`] when key `k` is removed from `cache` and `post_tk` retains every
/// other key.
pub(crate) proof fn lemma_trial_keys_wf_remove_key(
    pre_cache: Map<Key, Entry>,
    post_cache: Map<Key, Entry>,
    pre_tk: DenseMap<Key, ()>,
    post_tk: DenseMap<Key, ()>,
    k: Key,
)
    requires
        trial_keys_wf(pre_cache, pre_tk),
        post_cache =~= pre_cache.remove(k),
        post_tk.wf(),
        forall|k2: Key| k2 != k && #[trigger] pre_tk.dom_spec().contains(k2)
            ==> post_tk.dom_spec().contains(k2),
    ensures
        trial_keys_wf(post_cache, post_tk),
{
    reveal(trial_keys_wf);
    assert forall|k2: Key|
        #[trigger] post_cache.dom().contains(k2) && entry_has_trial(post_cache[k2])
    implies post_tk.dom_spec().contains(k2) by {
        assert(k2 != k);
        assert(pre_cache.dom().contains(k2));
        assert(pre_cache[k2] == post_cache[k2]);
        assert(pre_tk.dom_spec().contains(k2));
    };
}

/// Opaque well-formedness predicate for [`super::blocks::BlockStore::non_paged_keys`]: a per-region
/// index of keys holding a host copy or non-paged device copy in region `r`, enabling
/// O(|entries_in_region|) region retirement (`detach_host`, `close_region`) without scanning
/// paged device caches.
#[verifier::opaque]
pub(crate) open spec fn non_paged_keys_wf(
    m: DenseMap<u8, DenseMap<Key, ()>>,
) -> bool {
    &&& m.wf()
    &&& forall|r: u8| #[trigger] m.dom_spec().contains(r) ==> m.map_view()[r].wf()
}

/// Whether some open group in `groups` pairs mutable region `rw` with immutable partner `ro`.
pub(crate) open spec fn group_pairs_immutable(groups: Seq<Group>, rw: u8, ro: u8) -> bool {
    exists|g: int, c: int|
        0 <= g < groups.len()
        && 0 <= c < (#[trigger] groups[g]).regions@.len()
        && (#[trigger] groups[g].regions@[c])@.len() == 2
        && groups[g].regions@[c]@[0] == rw
        && groups[g].regions@[c]@[1] == ro
        && ro != rw
}

/// Opaque invariant binding each region's O(1) cached `immutable_partner` to the open groups'
/// `[rw, ro]` dual-arena declarations (`S9-005`).
#[verifier::opaque]
pub(crate) open spec fn immutable_partners_wf(regions: Seq<Region>, groups: Seq<Group>) -> bool {
    forall|r: int| 0 <= r < regions.len() ==> match (#[trigger] regions[r]).immutable_partner {
        Some(ro) => group_pairs_immutable(groups, r as u8, ro),
        None => forall|ro: u8| !(#[trigger] group_pairs_immutable(groups, r as u8, ro)),
    }
}

/// Frame lemma: [`immutable_partners_wf`] is preserved when every region keeps its
/// `immutable_partner` and every group keeps its `regions` layout.
pub(crate) proof fn lemma_immutable_partners_wf_frame(
    pre_r: Seq<Region>,
    post_r: Seq<Region>,
    pre_g: Seq<Group>,
    post_g: Seq<Group>,
)
    requires
        immutable_partners_wf(pre_r, pre_g),
        post_r.len() == pre_r.len(),
        forall|i: int| 0 <= i < pre_r.len() ==> (#[trigger] post_r[i]).immutable_partner == pre_r[i].immutable_partner,
        post_g.len() == pre_g.len(),
        forall|i: int| 0 <= i < pre_g.len() ==> (#[trigger] post_g[i]).regions@ == pre_g[i].regions@,
    ensures
        immutable_partners_wf(post_r, post_g),
{
    reveal(immutable_partners_wf);
    assert forall|r: int| 0 <= r < post_r.len() implies match (#[trigger] post_r[r]).immutable_partner {
        Some(ro) => group_pairs_immutable(post_g, r as u8, ro),
        None => forall|ro: u8| !(#[trigger] group_pairs_immutable(post_g, r as u8, ro)),
    } by {
        assert(post_r[r].immutable_partner == pre_r[r].immutable_partner);
        match pre_r[r].immutable_partner {
            Some(ro) => {
                let (g, c) = choose|g: int, c: int|
                    0 <= g < pre_g.len()
                    && 0 <= c < pre_g[g].regions@.len()
                    && pre_g[g].regions@[c]@.len() == 2
                    && pre_g[g].regions@[c]@[0] == r as u8
                    && pre_g[g].regions@[c]@[1] == ro
                    && ro != r as u8;
                assert(post_g[g].regions@ == pre_g[g].regions@);
                assert(post_g[g].regions@[c]@ == pre_g[g].regions@[c]@);
            }
            None => {
                assert forall|ro: u8| !(#[trigger] group_pairs_immutable(post_g, r as u8, ro)) by {
                    if group_pairs_immutable(post_g, r as u8, ro) {
                        let (g, c) = choose|g: int, c: int|
                            0 <= g < post_g.len()
                            && 0 <= c < post_g[g].regions@.len()
                            && post_g[g].regions@[c]@.len() == 2
                            && post_g[g].regions@[c]@[0] == r as u8
                            && post_g[g].regions@[c]@[1] == ro
                            && ro != r as u8;
                        assert(pre_g[g].regions@ == post_g[g].regions@);
                        assert(pre_g[g].regions@[c]@ == post_g[g].regions@[c]@);
                        assert(group_pairs_immutable(pre_g, r as u8, ro));
                    }
                };
            }
        }
    };
}

/// Updating only `Region::immutable_partner` preserves block well-formedness, region coverage,
/// and memory index bounds.
pub(crate) proof fn lemma_regions_partner_only_preserves(
    pre: Seq<Region>,
    post: Seq<Region>,
    blocks: Seq<Option<Block>>,
    groups: Seq<Group>,
)
    requires
        post.len() == pre.len(),
        forall|i: int| 0 <= i < pre.len() ==> {
            let a = pre[i];
            let b = #[trigger] post[i];
            &&& b.free_set() == a.free_set()
            &&& b.outside_set() == a.outside_set()
            &&& b.span_spec() == a.span_spec()
            &&& b.memory_spec() == a.memory_spec()
        },
    ensures
        (forall|bid: int| 0 <= bid < blocks.len() ==> match #[trigger] blocks[bid] {
            None => true,
            Some(b) => b.wf(pre),
        }) ==> (forall|bid: int| 0 <= bid < blocks.len() ==> match #[trigger] blocks[bid] {
            None => true,
            Some(b) => b.wf(post),
        }),
        regions_covered(pre, blocks) ==> regions_covered(post, blocks),
        memories_indices_wf(groups, pre) ==> memories_indices_wf(groups, post),
{
    if forall|bid: int| 0 <= bid < blocks.len() ==> match #[trigger] blocks[bid] {
        None => true,
        Some(b) => b.wf(pre),
    } {
        assert forall|bid: int| 0 <= bid < blocks.len() implies match #[trigger] blocks[bid] {
            None => true,
            Some(b) => b.wf(post),
        } by {
            if let Some(b) = blocks[bid] {
                assert forall|k: int| 0 <= k < b.runs@.len() implies {
                    let run = #[trigger] b.runs@[k];
                    &&& (run.region as int) < post.len()
                    &&& run.wf(
                        run.region,
                        post[run.region as int].span_spec().0,
                        post[run.region as int].span_spec().1,
                    )
                    &&& post[run.region as int].free_set().disjoint(run.unit_set())
                    &&& post[run.region as int].outside_set().disjoint(run.unit_set())
                } by {
                    let run = b.runs@[k];
                    assert(post[run.region as int].span_spec() == pre[run.region as int].span_spec());
                    assert(post[run.region as int].free_set() == pre[run.region as int].free_set());
                    assert(post[run.region as int].outside_set() == pre[run.region as int].outside_set());
                };
            }
        };
    }
    if regions_covered(pre, blocks) {
        assert forall|r: int, u: int|
            0 <= r < post.len()
                && (#[trigger] post[r].member_set().contains(u))
                && !post[r].free_set().contains(u)
            implies (
                runs_hold_unit(Seq::empty(), r as u8, u)
                || exists|bid: int|
                    0 <= bid < blocks.len()
                        && (#[trigger] blocks[bid]).is_some()
                        && runs_hold_unit(blocks[bid].unwrap().runs@, r as u8, u)
            )
        by {
            assert(post[r].span_set() =~= pre[r].span_set());
            assert(post[r].member_set() =~= pre[r].member_set());
            assert(pre[r].member_set().contains(u));
            assert(!pre[r].free_set().contains(u));
        };
    }
    if memories_indices_wf(groups, pre) {
        assert forall|r: int| 0 <= r < post.len() implies match (#[trigger] post[r]).memory_spec() {
            Some(m) => m < 64,
            None => true,
        } by {
            assert(post[r].memory_spec() == pre[r].memory_spec());
        };
    }
}

/// Recomputes every region's cached O(1) `immutable_partner` from the open groups (`S9-005`).
pub(crate) fn sync_immutable_partners(
    regions: &mut Vec<Region>,
    groups: &DenseMap<(ClientId, GroupId), Group>,
)
    requires
        old(regions)@.len() <= 255,
        forall|i: int| 0 <= i < old(regions)@.len() ==> (#[trigger] old(regions)@[i]).wf(i as u8),
        groups.wf(),
    ensures
        final(regions)@.len() == old(regions)@.len(),
        forall|i: int| 0 <= i < final(regions)@.len() ==> {
            let pre = old(regions)@[i];
            let post = #[trigger] final(regions)@[i];
            &&& post.wf(i as u8)
            &&& post.state() == pre.state()
            &&& post.free_set() == pre.free_set()
            &&& post.outside_set() == pre.outside_set()
            &&& post.span_spec() == pre.span_spec()
            &&& post.units_spec() == pre.units_spec()
            &&& post.free_units_spec() == pre.free_units_spec()
            &&& post.memory_spec() == pre.memory_spec()
            &&& post.closed_spec() == pre.closed_spec()
            &&& post.tier == pre.tier
        },
        immutable_partners_wf(final(regions)@, groups.vals_spec()),
{
    let mut r: usize = 0;
    while r < regions.len()
        invariant
            regions@.len() == old(regions)@.len(),
            regions@.len() <= 255,
            0 <= r <= regions@.len(),
            forall|i: int| 0 <= i < regions@.len() ==> {
                let pre = old(regions)@[i];
                let cur = #[trigger] regions@[i];
                &&& cur.wf(i as u8)
                &&& cur.state() == pre.state()
                &&& cur.free_set() == pre.free_set()
                &&& cur.outside_set() == pre.outside_set()
                &&& cur.span_spec() == pre.span_spec()
                &&& cur.units_spec() == pre.units_spec()
                &&& cur.free_units_spec() == pre.free_units_spec()
                &&& cur.memory_spec() == pre.memory_spec()
                &&& cur.closed_spec() == pre.closed_spec()
                &&& cur.tier == pre.tier
            },
            forall|i: int| 0 <= i < r ==> (#[trigger] regions@[i]).immutable_partner is None,
        decreases regions@.len() - r,
    {
        regions[r].set_immutable_partner(None);
        r = r + 1;
    }

    let g_len = groups.len();
    proof {
        groups.lemma_wf_lens();
    }
    let mut g: usize = 0;
    while g < g_len
        invariant
            regions@.len() == old(regions)@.len(),
            regions@.len() <= 255,
            groups.wf(),
            g_len == groups.keys_spec().len(),
            g_len == groups.vals_spec().len(),
            0 <= g <= g_len,
            forall|i: int| 0 <= i < regions@.len() ==> {
                let pre = old(regions)@[i];
                let cur = #[trigger] regions@[i];
                &&& cur.wf(i as u8)
                &&& cur.state() == pre.state()
                &&& cur.free_set() == pre.free_set()
                &&& cur.outside_set() == pre.outside_set()
                &&& cur.span_spec() == pre.span_spec()
                &&& cur.units_spec() == pre.units_spec()
                &&& cur.free_units_spec() == pre.free_units_spec()
                &&& cur.memory_spec() == pre.memory_spec()
                &&& cur.closed_spec() == pre.closed_spec()
                &&& cur.tier == pre.tier
            },
            forall|ri: int| 0 <= ri < regions@.len() ==> match (#[trigger] regions@[ri]).immutable_partner {
                Some(ro) => group_pairs_immutable(groups.vals_spec(), ri as u8, ro),
                None => forall|gp: int, cp: int|
                    0 <= gp < g
                    && 0 <= cp < (#[trigger] groups.vals_spec()[gp]).regions@.len()
                    ==> !(
                        (#[trigger] groups.vals_spec()[gp].regions@[cp])@.len() == 2
                        && groups.vals_spec()[gp].regions@[cp]@[0] == ri as u8
                        && groups.vals_spec()[gp].regions@[cp]@[1] != ri as u8
                    ),
            },
        decreases groups.vals_spec().len() - g,
    {
        let group = groups.val_at(g);
        let mut c: usize = 0;
        while c < group.regions.len()
            invariant
                regions@.len() == old(regions)@.len(),
                regions@.len() <= 255,
                groups.wf(),
                0 <= g < groups.vals_spec().len(),
                group == groups.vals_spec()[g as int],
                0 <= c <= group.regions@.len(),
                forall|i: int| 0 <= i < regions@.len() ==> {
                    let pre = old(regions)@[i];
                    let cur = #[trigger] regions@[i];
                    &&& cur.wf(i as u8)
                    &&& cur.state() == pre.state()
                    &&& cur.free_set() == pre.free_set()
                    &&& cur.outside_set() == pre.outside_set()
                    &&& cur.span_spec() == pre.span_spec()
                    &&& cur.units_spec() == pre.units_spec()
                    &&& cur.free_units_spec() == pre.free_units_spec()
                    &&& cur.memory_spec() == pre.memory_spec()
                    &&& cur.closed_spec() == pre.closed_spec()
                &&& cur.tier == pre.tier
                },
                forall|ri: int| 0 <= ri < regions@.len() ==> match (#[trigger] regions@[ri]).immutable_partner {
                    Some(ro) => group_pairs_immutable(groups.vals_spec(), ri as u8, ro),
                    None => (
                        forall|gp: int, cp: int|
                            0 <= gp < g
                            && 0 <= cp < (#[trigger] groups.vals_spec()[gp]).regions@.len()
                            ==> !(
                                (#[trigger] groups.vals_spec()[gp].regions@[cp])@.len() == 2
                                && groups.vals_spec()[gp].regions@[cp]@[0] == ri as u8
                                && groups.vals_spec()[gp].regions@[cp]@[1] != ri as u8
                            )
                    ) && (
                        forall|cp: int|
                            0 <= cp < c
                            ==> !(
                                (#[trigger] groups.vals_spec()[g as int].regions@[cp])@.len() == 2
                                && groups.vals_spec()[g as int].regions@[cp]@[0] == ri as u8
                                && groups.vals_spec()[g as int].regions@[cp]@[1] != ri as u8
                            )
                    ),
                },
            decreases group.regions@.len() - c,
        {
            let regs = &group.regions[c];
            if regs.len() == 2 && regs[0] != regs[1] && (regs[0] as usize) < regions.len() {
                let rw = regs[0] as usize;
                let ro = regs[1];
                if regions[rw].immutable_partner.is_none() {
                    regions[rw].set_immutable_partner(Some(ro));
                    proof {
                        assert(groups.vals_spec()[g as int].regions@[c as int]@.len() == 2);
                        assert(groups.vals_spec()[g as int].regions@[c as int]@[0] == rw as u8);
                        assert(groups.vals_spec()[g as int].regions@[c as int]@[1] == ro);
                        assert(group_pairs_immutable(groups.vals_spec(), rw as u8, ro));
                    }
                }
            }
            c = c + 1;
        }
        g = g + 1;
    }
    proof {
        reveal(immutable_partners_wf);
        assert forall|ri: int| 0 <= ri < regions@.len() implies match (#[trigger] regions@[ri]).immutable_partner {
            Some(ro) => group_pairs_immutable(groups.vals_spec(), ri as u8, ro),
            None => forall|ro: u8| !(#[trigger] group_pairs_immutable(groups.vals_spec(), ri as u8, ro)),
        } by {
            if regions@[ri].immutable_partner is None {
                assert forall|ro: u8| !(#[trigger] group_pairs_immutable(groups.vals_spec(), ri as u8, ro)) by {
                    if group_pairs_immutable(groups.vals_spec(), ri as u8, ro) {
                        assert(g == g_len && g_len == groups.vals_spec().len());
                        let (gp, cp) = choose|gp: int, cp: int|
                            0 <= gp < groups.vals_spec().len()
                            && 0 <= cp < groups.vals_spec()[gp].regions@.len()
                            && groups.vals_spec()[gp].regions@[cp]@.len() == 2
                            && groups.vals_spec()[gp].regions@[cp]@[0] == ri as u8
                            && groups.vals_spec()[gp].regions@[cp]@[1] == ro
                            && ro != ri as u8;
                        assert(0 <= gp < g);
                    }
                };
            }
        };
    }
}


/// Spec predicate: block `bid` is device-cached inside `cache`.
pub(crate) open spec fn block_cached_device_fields(cache: Seq<Entry>, bid: BlockId) -> bool {
    exists|ci: int, di: int|
        0 <= ci < cache.len()
            && 0 <= di < cache[ci].device@.len()
            && (#[trigger] cache[ci].device@[di]).0 == bid
}

/// Spec predicate: block `bid` is live, indexed as a device-cached block or session-scoped
/// imported source, and held by nothing beyond that single index entry (`refs <= 1`).
pub(crate) open spec fn block_unheld_cached_fields(
    blocks: Seq<Option<Block>>,
    cache: Seq<Entry>,
    imported: Set<BlockId>,
    bid: BlockId,
) -> bool {
    (bid as int) < blocks.len()
        && blocks[bid as int].is_some()
        && blocks[bid as int].unwrap().refs <= 1
        && (block_cached_device_fields(cache, bid) || imported.contains(bid))
}

/// Spec predicate: `b`'s page table lists a `Location::Page` at `(arena, offset)`.
pub(crate) open spec fn block_lists_place(b: Block, arena: u32, offset: u64) -> bool {
    match b.paged {
        Some(p) => exists|pi: int|
            0 <= pi < p.pages@.len()
                && match #[trigger] p.pages@[pi] {
                    crate::storage::Location::Page(pg) => pg.arena == arena && pg.offset == offset,
                    crate::storage::Location::Tier(_) => false,
                },
        None => false,
    }
}

/// Opaque soundness invariant linking per-leaf `Extents` unheld flags to `BufferPool` state: every
/// range marked unheld in any arena extent tree is a live page whose reverse `places` entry names
/// an unheld device-cached or imported-source block that lists that page in its `PageTable`.
#[verifier::opaque]
pub(crate) open spec fn extents_unheld_sound(
    ledgers: Map<LedgerId, super::arena::Arenas>,
    places: Map<(u32, u64), u64>,
    blocks: Seq<Option<Block>>,
    cache: Seq<Entry>,
    imported: Set<BlockId>,
) -> bool {
    forall|q: LedgerId, idx: u32, h: super::arena::Held|
        ledgers.dom().contains(q)
            && (#[trigger] ledgers[q].unheld_contains_spec(idx, h)) ==> {
            &&& super::arena::extents::is_live(h.hold)
            &&& idx <= 255
            &&& places.dom().contains((idx, h.offset))
            &&& {
                let bid = places[(idx, h.offset)] as BlockId;
                &&& block_unheld_cached_fields(blocks, cache, imported, bid)
                &&& block_lists_place(blocks[bid as int].unwrap(), idx, h.offset)
            }
        }
}

/// Frame lemma: [`extents_unheld_sound`] is preserved whenever `ledgers` only shrinks or preserves
/// its unheld flags (e.g. `Arenas::take`, `Arenas::flush_retired`, ledger removal, or inserting a
/// fresh ledger with zero unheld flags) while `places`, `blocks`, `cache`, and `imported` stay
/// unchanged.
pub(crate) proof fn lemma_extents_unheld_sound_monotone_ledgers(
    pre_ledgers: Map<LedgerId, super::arena::Arenas>,
    post_ledgers: Map<LedgerId, super::arena::Arenas>,
    places: Map<(u32, u64), u64>,
    blocks: Seq<Option<Block>>,
    cache: Seq<Entry>,
    imported: Set<BlockId>,
)
    requires
        extents_unheld_sound(pre_ledgers, places, blocks, cache, imported),
        forall|q: LedgerId, idx: u32, h: super::arena::Held|
            post_ledgers.dom().contains(q)
                && (#[trigger] post_ledgers[q].unheld_contains_spec(idx, h))
                ==> pre_ledgers.dom().contains(q) && pre_ledgers[q].unheld_contains_spec(idx, h),
    ensures
        extents_unheld_sound(post_ledgers, places, blocks, cache, imported),
{
    reveal(extents_unheld_sound);
}

/// Frame lemma: [`extents_unheld_sound`] is preserved across a repoint that clears all unheld
/// flags for `bid`, `from`, and optional `to_place`, updates `places` at `from` / `to_place`, and
/// modifies only `blocks[bid]`.
pub(crate) proof fn lemma_extents_unheld_sound_repoint(
    ledgers: Map<LedgerId, super::arena::Arenas>,
    pre_places: Map<(u32, u64), u64>,
    post_places: Map<(u32, u64), u64>,
    pre_blocks: Seq<Option<Block>>,
    post_blocks: Seq<Option<Block>>,
    cache: Seq<Entry>,
    imported: Set<BlockId>,
    bid: BlockId,
    from_place: (u32, u64),
    to_place: Option<(u32, u64)>,
)
    requires
        extents_unheld_sound(ledgers, pre_places, pre_blocks, cache, imported),
        post_blocks.len() == pre_blocks.len(),
        forall|b: int| 0 <= b < pre_blocks.len() && b != bid as int
            ==> post_blocks[b] == pre_blocks[b],
        forall|p: (u32, u64)| p != from_place && to_place != Some(p) ==> (
            post_places.dom().contains(p) == pre_places.dom().contains(p)
                && (pre_places.dom().contains(p) ==> post_places[p] == pre_places[p])
        ),
        forall|q: LedgerId, idx: u32, h: super::arena::Held|
            ledgers.dom().contains(q)
                && (#[trigger] ledgers[q].unheld_contains_spec(idx, h))
                ==> (idx, h.offset) != from_place
                    && to_place != Some((idx, h.offset))
                    && pre_places.dom().contains((idx, h.offset))
                    && pre_places[(idx, h.offset)] as BlockId != bid,
    ensures
        extents_unheld_sound(ledgers, post_places, post_blocks, cache, imported),
{
    reveal(extents_unheld_sound);
    assert forall|q: LedgerId, idx: u32, h: super::arena::Held|
        ledgers.dom().contains(q)
            && (#[trigger] ledgers[q].unheld_contains_spec(idx, h))
    implies {
        &&& super::arena::extents::is_live(h.hold)
        &&& idx <= 255
        &&& post_places.dom().contains((idx, h.offset))
        &&& {
            let b2 = post_places[(idx, h.offset)] as BlockId;
            &&& block_unheld_cached_fields(post_blocks, cache, imported, b2)
            &&& block_lists_place(post_blocks[b2 as int].unwrap(), idx, h.offset)
        }
    } by {
        let p = (idx, h.offset);
        assert(pre_places.dom().contains(p));
        assert(post_places.dom().contains(p));
        assert(post_places[p] == pre_places[p]);
        let b2 = pre_places[p] as BlockId;
        assert(b2 != bid);
        assert(post_blocks[b2 as int] == pre_blocks[b2 as int]);
    };
}

/// Frame lemma: [`extents_unheld_sound`] is preserved when `blocks` changes only fields outside
/// `is_some`, `refs <= 1`, and `paged` (or decreases `refs`, or allocates into `None` slots).
pub(crate) proof fn lemma_extents_unheld_sound_blocks_monotone(
    ledgers: Map<LedgerId, super::arena::Arenas>,
    places: Map<(u32, u64), u64>,
    pre_blocks: Seq<Option<Block>>,
    post_blocks: Seq<Option<Block>>,
    cache: Seq<Entry>,
    imported: Set<BlockId>,
)
    requires
        extents_unheld_sound(ledgers, places, pre_blocks, cache, imported),
        pre_blocks.len() <= post_blocks.len(),
        forall|b: int| 0 <= b < pre_blocks.len() && pre_blocks[b].is_some() ==> {
            &&& post_blocks[b].is_some()
            &&& (pre_blocks[b].unwrap().refs <= 1 ==> post_blocks[b].unwrap().refs <= 1)
            &&& post_blocks[b].unwrap().paged == pre_blocks[b].unwrap().paged
        },
    ensures
        extents_unheld_sound(ledgers, places, post_blocks, cache, imported),
{
    reveal(extents_unheld_sound);
    assert forall|q: LedgerId, idx: u32, h: super::arena::Held|
        ledgers.dom().contains(q)
            && (#[trigger] ledgers[q].unheld_contains_spec(idx, h))
    implies {
        &&& super::arena::extents::is_live(h.hold)
        &&& idx <= 255
        &&& places.dom().contains((idx, h.offset))
        &&& {
            let bid = places[(idx, h.offset)] as BlockId;
            &&& block_unheld_cached_fields(post_blocks, cache, imported, bid)
            &&& block_lists_place(post_blocks[bid as int].unwrap(), idx, h.offset)
        }
    } by {
        let bid = places[(idx, h.offset)] as BlockId;
        assert(pre_blocks[bid as int].is_some());
        assert(post_blocks[bid as int].is_some());
        assert(post_blocks[bid as int].unwrap().paged == pre_blocks[bid as int].unwrap().paged);
    };
}

/// Frame lemma: [`extents_unheld_sound`] is preserved when `cache` appends a new entry.
pub(crate) proof fn lemma_extents_unheld_sound_cache_push(
    ledgers: Map<LedgerId, super::arena::Arenas>,
    places: Map<(u32, u64), u64>,
    blocks: Seq<Option<Block>>,
    pre_cache: Seq<Entry>,
    post_cache: Seq<Entry>,
    imported: Set<BlockId>,
)
    requires
        extents_unheld_sound(ledgers, places, blocks, pre_cache, imported),
        pre_cache.len() <= post_cache.len(),
        forall|i: int| 0 <= i < pre_cache.len() ==> #[trigger] post_cache[i] == pre_cache[i],
    ensures
        extents_unheld_sound(ledgers, places, blocks, post_cache, imported),
{
    reveal(extents_unheld_sound);
    assert forall|q: LedgerId, idx: u32, h: super::arena::Held|
        ledgers.dom().contains(q)
            && (#[trigger] ledgers[q].unheld_contains_spec(idx, h))
    implies {
        &&& super::arena::extents::is_live(h.hold)
        &&& idx <= 255
        &&& places.dom().contains((idx, h.offset))
        &&& {
            let bid = places[(idx, h.offset)] as BlockId;
            &&& block_unheld_cached_fields(blocks, post_cache, imported, bid)
            &&& block_lists_place(blocks[bid as int].unwrap(), idx, h.offset)
        }
    } by {
        let bid = places[(idx, h.offset)] as BlockId;
        if block_cached_device_fields(pre_cache, bid) {
            let (ci, di) = choose|ci: int, di: int|
                0 <= ci < pre_cache.len()
                    && 0 <= di < pre_cache[ci].device@.len()
                    && (#[trigger] pre_cache[ci].device@[di]).0 == bid;
            assert(post_cache[ci] == pre_cache[ci]);
            assert(post_cache[ci].device@[di].0 == bid);
        } else {
            assert(imported.contains(bid));
        }
    };
}

/// Frame lemma: [`extents_unheld_sound`] is preserved when `cache` updates entry `cidx` while
/// retaining every existing device block ID at its previous index in `device`.
pub(crate) proof fn lemma_extents_unheld_sound_cache_update(
    ledgers: Map<LedgerId, super::arena::Arenas>,
    places: Map<(u32, u64), u64>,
    blocks: Seq<Option<Block>>,
    pre_cache: Seq<Entry>,
    post_cache: Seq<Entry>,
    imported: Set<BlockId>,
    cidx: int,
)
    requires
        extents_unheld_sound(ledgers, places, blocks, pre_cache, imported),
        0 <= cidx < pre_cache.len(),
        post_cache.len() == pre_cache.len(),
        forall|i: int| 0 <= i < pre_cache.len() && i != cidx ==> #[trigger] post_cache[i] == pre_cache[i],
        pre_cache[cidx].device@.len() <= post_cache[cidx].device@.len(),
        forall|d: int| 0 <= d < pre_cache[cidx].device@.len()
            ==> (#[trigger] post_cache[cidx].device@[d]).0 == pre_cache[cidx].device@[d].0,
    ensures
        extents_unheld_sound(ledgers, places, blocks, post_cache, imported),
{
    reveal(extents_unheld_sound);
    assert forall|q: LedgerId, idx: u32, h: super::arena::Held|
        ledgers.dom().contains(q)
            && (#[trigger] ledgers[q].unheld_contains_spec(idx, h))
    implies {
        &&& super::arena::extents::is_live(h.hold)
        &&& idx <= 255
        &&& places.dom().contains((idx, h.offset))
        &&& {
            let bid = places[(idx, h.offset)] as BlockId;
            &&& block_unheld_cached_fields(blocks, post_cache, imported, bid)
            &&& block_lists_place(blocks[bid as int].unwrap(), idx, h.offset)
        }
    } by {
        let bid = places[(idx, h.offset)] as BlockId;
        if block_cached_device_fields(pre_cache, bid) {
            let (ci, di) = choose|ci: int, di: int|
                0 <= ci < pre_cache.len()
                    && 0 <= di < pre_cache[ci].device@.len()
                    && (#[trigger] pre_cache[ci].device@[di]).0 == bid;
            if ci != cidx {
                assert(post_cache[ci] == pre_cache[ci]);
            }
            assert(post_cache[ci].device@[di].0 == bid);
        } else {
            assert(imported.contains(bid));
        }
    };
}

/// Frame lemma: [`extents_unheld_sound`] is preserved when evicting one device/host copy at
/// `(cidx, dev_at)` after `clear_block_unheld(left)` has cleared any unheld flags for `left`.
pub(crate) proof fn lemma_extents_unheld_sound_cache_evict(
    ledgers: Map<LedgerId, super::arena::Arenas>,
    places: Map<(u32, u64), u64>,
    blocks: Seq<Option<Block>>,
    pre_cache: Seq<Entry>,
    mid_cache: Seq<Entry>,
    post_cache: Seq<Entry>,
    imported: Set<BlockId>,
    cidx: int,
    dev_at: Option<usize>,
    left: BlockId,
    empty: bool,
)
    requires
        extents_unheld_sound(ledgers, places, blocks, pre_cache, imported),
        0 <= cidx < pre_cache.len(),
        mid_cache.len() == pre_cache.len(),
        forall|i: int| 0 <= i < pre_cache.len() && i != cidx ==> #[trigger] mid_cache[i] == pre_cache[i],
        match dev_at {
            Some(at) => {
                &&& (at as int) < pre_cache[cidx].device@.len()
                &&& pre_cache[cidx].device@[at as int].0 == left
                &&& mid_cache[cidx].device@ =~= pre_cache[cidx].device@.remove(at as int)
                &&& forall|q: LedgerId, idx: u32, h: super::arena::Held|
                    ledgers.dom().contains(q)
                        && (#[trigger] ledgers[q].unheld_contains_spec(idx, h))
                        ==> places.dom().contains((idx, h.offset))
                            && places[(idx, h.offset)] as BlockId != left
            }
            None => mid_cache[cidx].device@ == pre_cache[cidx].device@,
        },
        empty ==> {
            &&& mid_cache[cidx].device@.len() == 0
            &&& post_cache == if cidx == mid_cache.len() - 1 {
                mid_cache.drop_last()
            } else {
                mid_cache.update(cidx, mid_cache.last()).drop_last()
            }
        },
        !empty ==> post_cache == mid_cache,
    ensures
        extents_unheld_sound(ledgers, places, blocks, post_cache, imported),
{
    reveal(extents_unheld_sound);
    assert forall|q: LedgerId, idx: u32, h: super::arena::Held|
        ledgers.dom().contains(q)
            && (#[trigger] ledgers[q].unheld_contains_spec(idx, h))
    implies {
        &&& super::arena::extents::is_live(h.hold)
        &&& idx <= 255
        &&& places.dom().contains((idx, h.offset))
        &&& {
            let b = places[(idx, h.offset)] as BlockId;
            &&& block_unheld_cached_fields(blocks, post_cache, imported, b)
            &&& block_lists_place(blocks[b as int].unwrap(), idx, h.offset)
        }
    } by {
        let b = places[(idx, h.offset)] as BlockId;
        if block_cached_device_fields(pre_cache, b) {
            let (ci, di) = choose|ci: int, di: int|
                0 <= ci < pre_cache.len()
                    && 0 <= di < pre_cache[ci].device@.len()
                    && (#[trigger] pre_cache[ci].device@[di]).0 == b;
            if empty {
                assert(ci != cidx) by {
                    if ci == cidx {
                        match dev_at {
                            Some(at) => {
                                if di == at as int {
                                    assert(b == left);
                                    assert(false);
                                } else {
                                    assert(mid_cache[cidx].device@.len() > 0);
                                    assert(false);
                                }
                            }
                            None => {
                                assert(mid_cache[cidx].device@.len() > 0);
                                assert(false);
                            }
                        }
                    }
                };
                if ci < post_cache.len() {
                    assert(post_cache[ci] == mid_cache[ci]);
                    assert(mid_cache[ci] == pre_cache[ci]);
                    assert(post_cache[ci].device@[di].0 == b);
                } else {
                    assert(ci == pre_cache.len() - 1);
                    assert(post_cache[cidx] == mid_cache[ci]);
                    assert(mid_cache[ci] == pre_cache[ci]);
                    assert(post_cache[cidx].device@[di].0 == b);
                }
            } else {
                if ci != cidx {
                    assert(post_cache[ci] == pre_cache[ci]);
                    assert(post_cache[ci].device@[di].0 == b);
                } else {
                    match dev_at {
                        Some(at) => {
                            assert(di != at as int);
                            let nd = if di < at as int { di } else { di - 1 };
                            assert(post_cache[cidx].device@[nd].0 == b);
                        }
                        None => {
                            assert(post_cache[cidx].device@[di].0 == b);
                        }
                    }
                }
            }
        } else {
            assert(imported.contains(b));
        }
    };
}

/// Frame lemma: [`extents_unheld_sound`] is preserved when `imported` grows monotonically.
pub(crate) proof fn lemma_extents_unheld_sound_imported_insert(
    ledgers: Map<LedgerId, super::arena::Arenas>,
    places: Map<(u32, u64), u64>,
    blocks: Seq<Option<Block>>,
    cache: Seq<Entry>,
    pre_imported: Set<BlockId>,
    post_imported: Set<BlockId>,
    bid: BlockId,
)
    requires
        extents_unheld_sound(ledgers, places, blocks, cache, pre_imported),
        post_imported =~= pre_imported.insert(bid),
    ensures
        extents_unheld_sound(ledgers, places, blocks, cache, post_imported),
{
    reveal(extents_unheld_sound);
    assert forall|q: LedgerId, idx: u32, h: super::arena::Held|
        ledgers.dom().contains(q)
            && (#[trigger] ledgers[q].unheld_contains_spec(idx, h))
    implies {
        &&& super::arena::extents::is_live(h.hold)
        &&& idx <= 255
        &&& places.dom().contains((idx, h.offset))
        &&& {
            let b = places[(idx, h.offset)] as BlockId;
            &&& block_unheld_cached_fields(blocks, cache, post_imported, b)
            &&& block_lists_place(blocks[b as int].unwrap(), idx, h.offset)
        }
    } by {
        let b = places[(idx, h.offset)] as BlockId;
        if pre_imported.contains(b) {
            assert(post_imported.contains(b));
        }
    };
}

/// Frame lemma: [`extents_unheld_sound`] is preserved when removing `bid` from `imported` after
/// `clear_block_unheld(bid)` has cleared every unheld flag resolving to `bid`.
pub(crate) proof fn lemma_extents_unheld_sound_imported_remove(
    ledgers: Map<LedgerId, super::arena::Arenas>,
    places: Map<(u32, u64), u64>,
    blocks: Seq<Option<Block>>,
    cache: Seq<Entry>,
    pre_imported: Set<BlockId>,
    post_imported: Set<BlockId>,
    bid: BlockId,
)
    requires
        extents_unheld_sound(ledgers, places, blocks, cache, pre_imported),
        post_imported =~= pre_imported.remove(bid),
        forall|q: LedgerId, idx: u32, h: super::arena::Held|
            ledgers.dom().contains(q)
                && (#[trigger] ledgers[q].unheld_contains_spec(idx, h))
                ==> places.dom().contains((idx, h.offset))
                    && places[(idx, h.offset)] as BlockId != bid,
    ensures
        extents_unheld_sound(ledgers, places, blocks, cache, post_imported),
{
    reveal(extents_unheld_sound);
    assert forall|q: LedgerId, idx: u32, h: super::arena::Held|
        ledgers.dom().contains(q)
            && (#[trigger] ledgers[q].unheld_contains_spec(idx, h))
    implies {
        &&& super::arena::extents::is_live(h.hold)
        &&& idx <= 255
        &&& places.dom().contains((idx, h.offset))
        &&& {
            let b = places[(idx, h.offset)] as BlockId;
            &&& block_unheld_cached_fields(blocks, cache, post_imported, b)
            &&& block_lists_place(blocks[b as int].unwrap(), idx, h.offset)
        }
    } by {
        let b = places[(idx, h.offset)] as BlockId;
        assert(b != bid);
        if pre_imported.contains(b) {
            assert(post_imported.contains(b));
        }
    };
}

/// Frame lemma: [`extents_unheld_sound`] is preserved across an atomic promotion that removes
/// `block` from `imported` while appending `(block, _)` to `cache[cidx].device`.
pub(crate) proof fn lemma_extents_unheld_sound_promote_imported(
    ledgers: Map<LedgerId, super::arena::Arenas>,
    places: Map<(u32, u64), u64>,
    blocks: Seq<Option<Block>>,
    pre_cache: Seq<Entry>,
    post_cache: Seq<Entry>,
    pre_imported: Set<BlockId>,
    post_imported: Set<BlockId>,
    cidx: int,
    block: BlockId,
)
    requires
        extents_unheld_sound(ledgers, places, blocks, pre_cache, pre_imported),
        0 <= cidx < pre_cache.len(),
        post_cache.len() == pre_cache.len(),
        forall|i: int| 0 <= i < pre_cache.len() && i != cidx ==> #[trigger] post_cache[i] == pre_cache[i],
        post_cache[cidx].device@.len() == pre_cache[cidx].device@.len() + 1,
        forall|d: int| 0 <= d < pre_cache[cidx].device@.len()
            ==> (#[trigger] post_cache[cidx].device@[d]).0 == pre_cache[cidx].device@[d].0,
        post_cache[cidx].device@[pre_cache[cidx].device@.len() as int].0 == block,
        post_imported =~= pre_imported.remove(block),
    ensures
        extents_unheld_sound(ledgers, places, blocks, post_cache, post_imported),
{
    reveal(extents_unheld_sound);
    assert forall|q: LedgerId, idx: u32, h: super::arena::Held|
        ledgers.dom().contains(q)
            && (#[trigger] ledgers[q].unheld_contains_spec(idx, h))
    implies {
        &&& super::arena::extents::is_live(h.hold)
        &&& idx <= 255
        &&& places.dom().contains((idx, h.offset))
        &&& {
            let b = places[(idx, h.offset)] as BlockId;
            &&& block_unheld_cached_fields(blocks, post_cache, post_imported, b)
            &&& block_lists_place(blocks[b as int].unwrap(), idx, h.offset)
        }
    } by {
        let b = places[(idx, h.offset)] as BlockId;
        if b == block {
            let last = pre_cache[cidx].device@.len() as int;
            assert(post_cache[cidx].device@[last].0 == b);
        } else if block_cached_device_fields(pre_cache, b) {
            let (ci, di) = choose|ci: int, di: int|
                0 <= ci < pre_cache.len()
                    && 0 <= di < pre_cache[ci].device@.len()
                    && (#[trigger] pre_cache[ci].device@[di]).0 == b;
            if ci != cidx {
                assert(post_cache[ci] == pre_cache[ci]);
            }
            assert(post_cache[ci].device@[di].0 == b);
        } else {
            assert(pre_imported.contains(b));
            assert(post_imported.contains(b));
        }
    };
}

/// Whether `borrows` grants cross-host share `(raw_peer, client, owner)` on `bid`, either under
/// the live connection key `(raw_peer, client, owner)` or its revocation key
/// `(raw_peer + REVOKING, client, owner)`.
pub(crate) open spec fn borrows_has_share(
    borrows: DenseMap<(u64, ClientId, OwnerId), Vec<BlockId>>,
    raw_peer: u64,
    client: ClientId,
    owner: OwnerId,
    bid: BlockId,
) -> bool {
    raw_peer < super::REVOKING && (
        (borrows.dom_spec().contains((raw_peer, client, owner))
            && bid_seq_count(borrows.map_view()[(raw_peer, client, owner)]@, bid) > 0)
        || (borrows.dom_spec().contains(((raw_peer + super::REVOKING) as u64, client, owner))
            && bid_seq_count(
                borrows.map_view()[((raw_peer + super::REVOKING) as u64, client, owner)]@,
                bid,
            ) > 0)
    )
}

/// Every cross-host share `(raw_peer, client, owner)` covers the exact same blocks in `pre` and
/// `post`, regardless of whether the entry is keyed by `raw_peer` or `raw_peer + REVOKING`.
pub(crate) open spec fn borrows_modulo_peer_eq(
    pre: DenseMap<(u64, ClientId, OwnerId), Vec<BlockId>>,
    post: DenseMap<(u64, ClientId, OwnerId), Vec<BlockId>>,
) -> bool {
    forall|raw_peer: u64, client: ClientId, owner: OwnerId, bid: BlockId|
        #[trigger] borrows_has_share(post, raw_peer, client, owner, bid)
            == borrows_has_share(pre, raw_peer, client, owner, bid)
}

/// `post` differs from `pre` solely by removing `key`; every other borrow key keeps its exact
/// block list.
pub(crate) open spec fn borrows_removed_key(
    pre: DenseMap<(u64, ClientId, OwnerId), Vec<BlockId>>,
    post: DenseMap<(u64, ClientId, OwnerId), Vec<BlockId>>,
    key: (u64, ClientId, OwnerId),
) -> bool {
    &&& post.dom_spec() =~= pre.dom_spec().remove(key)
    &&& forall|k: (u64, ClientId, OwnerId)|
        #[trigger] post.dom_spec().contains(k) ==> post.map_view()[k] == pre.map_view()[k]
}

/// `store.blocks` only frees slots or updates non-layout metadata: no new slots appear, no `None`
/// slot becomes `Some`, and every slot live in `post` was live in `pre` with identical `runs@`.
pub(crate) open spec fn blocks_runs_monotone_free(
    pre: Seq<Option<Block>>,
    post: Seq<Option<Block>>,
) -> bool {
    &&& post.len() == pre.len()
    &&& forall|bid: int| 0 <= bid < pre.len() ==> (
        (#[trigger] post[bid]).is_some() ==> {
            &&& pre[bid].is_some()
            &&& post[bid].unwrap().runs@ == pre[bid].unwrap().runs@
        }
    )
}

/// Two copy lists carry identical block references and copy roles (ignoring only `deadline`,
/// which `pass_deadline` transitions to `Some(Deadline::Passed)`).
pub(crate) open spec fn copy_list_refs_eq(a: Seq<Copy>, b: Seq<Copy>) -> bool {
    &&& a.len() == b.len()
    &&& forall|i: int| 0 <= i < a.len() ==> {
        &&& (#[trigger] b[i]).fill == a[i].fill
        &&& b[i].write == a[i].write
        &&& b[i].reads == a[i].reads
        &&& b[i].memory == a[i].memory
        &&& b[i].to == a[i].to
    }
}

/// Whether `task` currently has a pending placement entry in `placing`.
pub(crate) open spec fn task_is_placing(
    placing: DenseMap<u64, Placing>,
    task: (QueueId, RequestId),
) -> bool {
    exists|i: int|
        0 <= i < placing.vals_spec().len()
            && (#[trigger] placing.vals_spec()[i]).queue == task.0
            && placing.vals_spec()[i].request == task.1
}

/// Whether `placing` currently holds any pending page-placement entry for session `client`.
pub(crate) open spec fn client_is_placing(
    placing: DenseMap<u64, Placing>,
    client: ClientId,
) -> bool {
    exists|i: int|
        0 <= i < placing.vals_spec().len()
            && (#[trigger] placing.vals_spec()[i]).queue.0 == client
}

/// Frame preserved for closed sessions: `topology.sessions` is unchanged and no pending
/// `paging.placing` entry is created for any closed session `c`.
pub(crate) open spec fn closed_sessions_placing_clean(pre: BufferPool, post: BufferPool) -> bool {
    &&& post.topology.sessions == pre.topology.sessions
    &&& forall|c: ClientId|
        !pre.topology.sessions.dom_spec().contains(c)
            && !client_is_placing(pre.paging.placing, c)
            ==> !#[trigger] client_is_placing(post.paging.placing, c)
}

pub(crate) proof fn lemma_closed_sessions_placing_clean_refl(s: BufferPool)
    ensures
        closed_sessions_placing_clean(s, s),
{
}

pub(crate) proof fn lemma_closed_sessions_placing_clean_trans(
    a: BufferPool,
    b: BufferPool,
    c: BufferPool,
)
    requires
        closed_sessions_placing_clean(a, b),
        closed_sessions_placing_clean(b, c),
    ensures
        closed_sessions_placing_clean(a, c),
{
}

pub(crate) proof fn lemma_reclaim_frame_closed_placing(pre: BufferPool, post: BufferPool)
    requires
        post.topology.sessions == pre.topology.sessions,
        reclaim_frame(pre, post),
    ensures
        closed_sessions_placing_clean(pre, post),
{
    assert forall|c: ClientId|
        !pre.topology.sessions.dom_spec().contains(c)
            && !client_is_placing(pre.paging.placing, c)
        implies !#[trigger] client_is_placing(post.paging.placing, c)
    by {
        lemma_client_not_placing_from_tasks(pre.paging.placing, post.paging.placing, c);
    };
}

/// Frame preserved across eviction, settlement, and maintenance for every closed session `c`:
/// `topology.sessions` is unchanged, no pending `paging.placing` entry is created for `c`, and
/// no new `workload.copies` task is created for `c`.
pub(crate) open spec fn closed_sessions_clean_frame(pre: BufferPool, post: BufferPool) -> bool {
    &&& post.topology.sessions == pre.topology.sessions
    &&& forall|c: ClientId|
        !pre.topology.sessions.dom_spec().contains(c)
            && !client_is_placing(pre.paging.placing, c)
            ==> !#[trigger] client_is_placing(post.paging.placing, c)
    &&& forall|t: (QueueId, RequestId)|
        !pre.topology.sessions.dom_spec().contains(t.0.0)
            && (#[trigger] post.workload.copies.dom_spec().contains(t))
            ==> (pre.workload.copies.dom_spec().contains(t)
                && post.workload.copies.map_view()[t] == pre.workload.copies.map_view()[t])
}

pub(crate) proof fn lemma_closed_sessions_clean_frame_refl(s: BufferPool)
    ensures
        closed_sessions_clean_frame(s, s),
{
}

pub(crate) proof fn lemma_closed_sessions_clean_frame_trans(
    a: BufferPool,
    b: BufferPool,
    c: BufferPool,
)
    requires
        closed_sessions_clean_frame(a, b),
        closed_sessions_clean_frame(b, c),
    ensures
        closed_sessions_clean_frame(a, c),
{
}

pub(crate) proof fn lemma_client_not_placing_from_tasks(
    pre: DenseMap<u64, Placing>,
    post: DenseMap<u64, Placing>,
    client: ClientId,
)
    requires
        !client_is_placing(pre, client),
        forall|t: (QueueId, RequestId)|
            #[trigger] task_is_placing(post, t) ==> task_is_placing(pre, t),
    ensures
        !client_is_placing(post, client),
{
    if client_is_placing(post, client) {
        let i = choose|i: int|
            0 <= i < post.vals_spec().len()
                && (#[trigger] post.vals_spec()[i]).queue.0 == client;
        let t = (post.vals_spec()[i].queue, post.vals_spec()[i].request);
        assert(task_is_placing(post, t));
        assert(task_is_placing(pre, t));
        let j = choose|j: int|
            0 <= j < pre.vals_spec().len()
                && (#[trigger] pre.vals_spec()[j]).queue == t.0
                && pre.vals_spec()[j].request == t.1;
        assert(pre.vals_spec()[j].queue.0 == client);
    }
}

/// Whether `task` has a queued `Deferred::Finish` awaiting stamps in `groups`.
pub(crate) open spec fn task_has_deferred_finish(
    groups: DenseMap<(ClientId, GroupId), Group>,
    task: (QueueId, RequestId),
) -> bool {
    exists|gi: int, di: int|
        0 <= gi < groups.vals_spec().len()
            && 0 <= di < (#[trigger] groups.vals_spec()[gi]).deferred@.len()
            && deferred_is_finish_for((#[trigger] groups.vals_spec()[gi].deferred@[di]).1, task)
}

/// Whether deferred item `d` is a `Deferred::Finish` targeting copy task `task`.
pub(crate) open spec fn deferred_is_finish_for(d: Deferred, task: (QueueId, RequestId)) -> bool {
    match d {
        Deferred::Finish { queue, copy, .. } => (queue, copy) == task,
        _ => false,
    }
}

/// Every live copy task in `pre` not targeted by `work` (when `work` is `Deferred::Finish`)
/// remains live in `post` with identical copy block references/roles and identical live `runs@`.
pub(crate) open spec fn live_copies_preserved_except_finish(
    pre: BufferPool,
    post: BufferPool,
    work: Deferred,
) -> bool {
    forall|t: (QueueId, RequestId)|
        #[trigger] copy_task_live(pre, t) && !deferred_is_finish_for(work, t) ==> {
            &&& copy_task_live(post, t)
            &&& copy_list_refs_eq(
                pre.workload.copies.map_view()[t]@,
                post.workload.copies.map_view()[t]@,
            )
            &&& forall|bid: BlockId|
                copy_list_refs(pre.workload.copies.map_view()[t]@, bid) > 0 ==> {
                    &&& (bid as int) < pre.store.blocks@.len()
                    &&& (bid as int) < post.store.blocks@.len()
                    &&& pre.store.blocks@[bid as int].is_some()
                    &&& post.store.blocks@[bid as int].is_some()
                    &&& post.store.blocks@[bid as int].unwrap().runs@
                        == pre.store.blocks@[bid as int].unwrap().runs@
                }
        }
}

/// A started copy task whose copies are neither awaiting placement nor queued for deferred worker
/// finish: it holds its blocks until `Ended` (R9).
pub(crate) open spec fn copy_task_live(p: BufferPool, task: (QueueId, RequestId)) -> bool {
    &&& p.workload.copies.dom_spec().contains(task)
    &&& !task_is_placing(p.paging.placing, task)
    &&& !task_has_deferred_finish(p.workload.groups, task)
}

/// No new placing task is introduced, and every copy task not awaiting placement keeps its exact
/// copy list.
pub(crate) open spec fn non_placing_copies_kept(
    pre_placing: DenseMap<u64, Placing>,
    pre_copies: DenseMap<(QueueId, RequestId), Vec<Copy>>,
    post_placing: DenseMap<u64, Placing>,
    post_copies: DenseMap<(QueueId, RequestId), Vec<Copy>>,
) -> bool {
    &&& forall|t: (QueueId, RequestId)|
        #[trigger] task_is_placing(post_placing, t) ==> task_is_placing(pre_placing, t)
    &&& forall|t: (QueueId, RequestId)|
        !task_is_placing(pre_placing, t) && (#[trigger] pre_copies.dom_spec().contains(t)) ==> {
            &&& post_copies.dom_spec().contains(t)
            &&& post_copies.map_view()[t] == pre_copies.map_view()[t]
        }
}

/// Frame preserved across reclamation, eviction, sweep, ledger flush, and page return:
/// `borrows` and `groups` are unchanged, `blocks` only frees or updates metadata without altering
/// live `runs@`, and every non-placing copy task keeps its exact copy list.
pub(crate) open spec fn reclaim_frame(pre: BufferPool, post: BufferPool) -> bool {
    &&& post.handoffs.borrows == pre.handoffs.borrows
    &&& post.workload.groups == pre.workload.groups
    &&& blocks_runs_monotone_free(pre.store.blocks@, post.store.blocks@)
    &&& non_placing_copies_kept(
        pre.paging.placing,
        pre.workload.copies,
        post.paging.placing,
        post.workload.copies,
    )
}

/// Frame preserved across `BufferPool::borrower_gone`: every non-borrow holder table and
/// `store.blocks@` stay identical, and every cross-host borrow share `(raw_peer, client, owner)`
/// covers the exact same blocks (merely moving `peer` to `peer + REVOKING`).
pub open(crate) spec fn borrower_gone_frame(pre: BufferPool, post: BufferPool) -> bool {
    &&& post.store.blocks@ == pre.store.blocks@
    &&& post.store.cache == pre.store.cache
    &&& post.store.holds == pre.store.holds
    &&& post.workload.owners == pre.workload.owners
    &&& post.workload.groups == pre.workload.groups
    &&& post.workload.copies == pre.workload.copies
    &&& post.paging.placing == pre.paging.placing
    &&& post.handoffs.imported_sources == pre.handoffs.imported_sources
    &&& borrows_modulo_peer_eq(pre.handoffs.borrows, post.handoffs.borrows)
}

/// Frame preserved across `BufferPool::revoked` and `BufferPool::release_borrows` when releasing
/// borrow key `key`: only `key` leaves `handoffs.borrows`, live blocks keep their `runs@`, and
/// non-placing copy tasks and deferred groups stay intact.
pub open(crate) spec fn borrow_released_frame(
    pre: BufferPool,
    post: BufferPool,
    key: (u64, ClientId, OwnerId),
) -> bool {
    &&& borrows_removed_key(pre.handoffs.borrows, post.handoffs.borrows, key)
    &&& blocks_runs_monotone_free(pre.store.blocks@, post.store.blocks@)
    &&& non_placing_copies_kept(
        pre.paging.placing,
        pre.workload.copies,
        post.paging.placing,
        post.workload.copies,
    )
    &&& post.workload.groups == pre.workload.groups
}

/// Frame preserved when `BufferPool::revoked` or `BufferPool::release_borrows` is a no-op
/// (`peer >= REVOKING`).
pub open(crate) spec fn borrows_unchanged_frame(pre: BufferPool, post: BufferPool) -> bool {
    &&& post.handoffs.borrows == pre.handoffs.borrows
    &&& blocks_runs_monotone_free(pre.store.blocks@, post.store.blocks@)
    &&& non_placing_copies_kept(
        pre.paging.placing,
        pre.workload.copies,
        post.paging.placing,
        post.workload.copies,
    )
    &&& post.workload.groups == pre.workload.groups
}

/// Every cross-host borrow key in `pre` remains in `post` with every previously borrowed block
/// still listed, still live in `post.store.blocks`, and with identical `runs@`.
pub open(crate) spec fn borrows_preserved(pre: BufferPool, post: BufferPool) -> bool {
    forall|k: (u64, ClientId, OwnerId)|
        #[trigger] pre.handoffs.borrows.dom_spec().contains(k) ==> {
            &&& post.handoffs.borrows.dom_spec().contains(k)
            &&& forall|bid: BlockId|
                bid_seq_count(pre.handoffs.borrows.map_view()[k]@, bid) > 0 ==> {
                    &&& bid_seq_count(post.handoffs.borrows.map_view()[k]@, bid) > 0
                    &&& (bid as int) < pre.store.blocks@.len()
                    &&& (bid as int) < post.store.blocks@.len()
                    &&& pre.store.blocks@[bid as int].is_some()
                    &&& post.store.blocks@[bid as int].is_some()
                    &&& post.store.blocks@[bid as int].unwrap().runs@
                        == pre.store.blocks@[bid as int].unwrap().runs@
                }
        }
}

/// Every started live copy task in `pre` remains live in `post` with identical copy block
/// references/roles (`copy_list_refs_eq`), and every block it references remains live in
/// `post.store.blocks` with identical `runs@`.
pub open(crate) spec fn live_copies_preserved(pre: BufferPool, post: BufferPool) -> bool {
    forall|t: (QueueId, RequestId)| #[trigger] copy_task_live(pre, t) ==> {
        &&& copy_task_live(post, t)
        &&& copy_list_refs_eq(
            pre.workload.copies.map_view()[t]@,
            post.workload.copies.map_view()[t]@,
        )
        &&& forall|bid: BlockId|
            copy_list_refs(pre.workload.copies.map_view()[t]@, bid) > 0 ==> {
                &&& (bid as int) < pre.store.blocks@.len()
                &&& (bid as int) < post.store.blocks@.len()
                &&& pre.store.blocks@[bid as int].is_some()
                &&& post.store.blocks@[bid as int].is_some()
                &&& post.store.blocks@[bid as int].unwrap().runs@
                    == pre.store.blocks@[bid as int].unwrap().runs@
            }
    }
}

/// Any block referenced by a borrow entry in an invariant pool is live in `store.blocks`.
pub(crate) proof fn lemma_borrow_bid_live(
    p: BufferPool,
    k: (u64, ClientId, OwnerId),
    bid: BlockId,
)
    requires
        p.inv(),
        p.handoffs.borrows.dom_spec().contains(k),
        bid_seq_count(p.handoffs.borrows.map_view()[k]@, bid) > 0,
    ensures
        (bid as int) < p.store.blocks@.len(),
        p.store.blocks@[bid as int].is_some(),
{
    p.handoffs.borrows.lemma_wf_lens();
    let idx = choose|idx: int|
        0 <= idx < p.handoffs.borrows.keys_spec().len()
            && p.handoffs.borrows.keys_spec()[idx] == k;
    p.handoffs.borrows.lemma_map_view_at(idx);
    lemma_seq_sum_at(p.handoffs.borrows.vals_spec(), idx, f_vec_bid_refs(bid));
    assert(block_refs_ok_fields(
        p.store.blocks@,
        p._ghost_held@,
        p.store.cache.vals_spec(),
        p.workload.owners.vals_spec(),
        p.workload.groups.vals_spec(),
        p.store.holds.vals_spec(),
        p.handoffs.borrows.vals_spec(),
        p.paging.placing.vals_spec(),
        p.workload.copies.vals_spec(),
        p.handoffs.imported_sources.vals_spec(),
        bid,
    ));
}

/// Any block referenced by a copy task in an invariant pool is live in `store.blocks`.
pub(crate) proof fn lemma_copy_bid_live(
    p: BufferPool,
    task: (QueueId, RequestId),
    bid: BlockId,
)
    requires
        p.inv(),
        p.workload.copies.dom_spec().contains(task),
        copy_list_refs(p.workload.copies.map_view()[task]@, bid) > 0,
    ensures
        (bid as int) < p.store.blocks@.len(),
        p.store.blocks@[bid as int].is_some(),
{
    p.workload.copies.lemma_wf_lens();
    let idx = choose|idx: int|
        0 <= idx < p.workload.copies.keys_spec().len()
            && p.workload.copies.keys_spec()[idx] == task;
    p.workload.copies.lemma_map_view_at(idx);
    lemma_seq_sum_at(p.workload.copies.vals_spec(), idx, f_copy_list_refs(bid));
    assert(block_refs_ok_fields(
        p.store.blocks@,
        p._ghost_held@,
        p.store.cache.vals_spec(),
        p.workload.owners.vals_spec(),
        p.workload.groups.vals_spec(),
        p.store.holds.vals_spec(),
        p.handoffs.borrows.vals_spec(),
        p.paging.placing.vals_spec(),
        p.workload.copies.vals_spec(),
        p.handoffs.imported_sources.vals_spec(),
        bid,
    ));
}

/// Equal copy reference/role lists have identical `copy_list_refs` counts for every block.
pub(crate) proof fn lemma_copy_list_refs_eq_counts(a: Seq<Copy>, b: Seq<Copy>, bid: BlockId)
    requires
        copy_list_refs_eq(a, b),
    ensures
        copy_list_refs(b, bid) == copy_list_refs(a, bid),
{
    assert forall|i: int| 0 <= i < a.len() implies
        f_copy_refs(bid)(b[i]) == f_copy_refs(bid)(a[i]) by {
        assert(b[i].write == a[i].write);
        assert(b[i].reads == a[i].reads);
    };
    lemma_seq_sum_eq(b, a, f_copy_refs(bid));
}

/// `reclaim_frame` implies both `borrows_preserved` and `live_copies_preserved`.
pub(crate) proof fn lemma_reclaim_frame_preserves(pre: BufferPool, post: BufferPool)
    requires
        pre.inv(),
        post.inv(),
        reclaim_frame(pre, post),
    ensures
        borrows_preserved(pre, post),
        live_copies_preserved(pre, post),
{
    assert forall|k: (u64, ClientId, OwnerId)|
        #[trigger] pre.handoffs.borrows.dom_spec().contains(k)
    implies ({
        &&& post.handoffs.borrows.dom_spec().contains(k)
        &&& forall|bid: BlockId|
            bid_seq_count(pre.handoffs.borrows.map_view()[k]@, bid) > 0 ==> {
                &&& bid_seq_count(post.handoffs.borrows.map_view()[k]@, bid) > 0
                &&& (bid as int) < pre.store.blocks@.len()
                &&& (bid as int) < post.store.blocks@.len()
                &&& pre.store.blocks@[bid as int].is_some()
                &&& post.store.blocks@[bid as int].is_some()
                &&& post.store.blocks@[bid as int].unwrap().runs@
                    == pre.store.blocks@[bid as int].unwrap().runs@
            }
    }) by {
        assert forall|bid: BlockId|
            bid_seq_count(pre.handoffs.borrows.map_view()[k]@, bid) > 0
        implies ({
            &&& bid_seq_count(post.handoffs.borrows.map_view()[k]@, bid) > 0
            &&& (bid as int) < pre.store.blocks@.len()
            &&& (bid as int) < post.store.blocks@.len()
            &&& pre.store.blocks@[bid as int].is_some()
            &&& post.store.blocks@[bid as int].is_some()
            &&& post.store.blocks@[bid as int].unwrap().runs@
                == pre.store.blocks@[bid as int].unwrap().runs@
        }) by {
            lemma_borrow_bid_live(pre, k, bid);
            lemma_borrow_bid_live(post, k, bid);
            assert(post.store.blocks@[bid as int].is_some());
        };
    };
    assert forall|t: (QueueId, RequestId)| #[trigger] copy_task_live(pre, t)
    implies ({
        &&& copy_task_live(post, t)
        &&& copy_list_refs_eq(
            pre.workload.copies.map_view()[t]@,
            post.workload.copies.map_view()[t]@,
        )
        &&& forall|bid: BlockId|
            copy_list_refs(pre.workload.copies.map_view()[t]@, bid) > 0 ==> {
                &&& (bid as int) < pre.store.blocks@.len()
                &&& (bid as int) < post.store.blocks@.len()
                &&& pre.store.blocks@[bid as int].is_some()
                &&& post.store.blocks@[bid as int].is_some()
                &&& post.store.blocks@[bid as int].unwrap().runs@
                    == pre.store.blocks@[bid as int].unwrap().runs@
            }
    }) by {
        assert(pre.workload.copies.dom_spec().contains(t));
        assert(!task_is_placing(post.paging.placing, t));
        assert(!task_has_deferred_finish(post.workload.groups, t));
        assert(post.workload.copies.map_view()[t] == pre.workload.copies.map_view()[t]);
        assert forall|bid: BlockId|
            copy_list_refs(pre.workload.copies.map_view()[t]@, bid) > 0
        implies ({
            &&& (bid as int) < pre.store.blocks@.len()
            &&& (bid as int) < post.store.blocks@.len()
            &&& pre.store.blocks@[bid as int].is_some()
            &&& post.store.blocks@[bid as int].is_some()
            &&& post.store.blocks@[bid as int].unwrap().runs@
                == pre.store.blocks@[bid as int].unwrap().runs@
        }) by {
            lemma_copy_bid_live(pre, t, bid);
            lemma_copy_bid_live(post, t, bid);
            assert(post.store.blocks@[bid as int].is_some());
        };
    };
}

/// Transitivity of [`borrows_preserved`].
pub(crate) proof fn lemma_borrows_preserved_trans(
    a: BufferPool,
    b: BufferPool,
    c: BufferPool,
)
    requires
        borrows_preserved(a, b),
        borrows_preserved(b, c),
    ensures
        borrows_preserved(a, c),
{
    assert forall|k: (u64, ClientId, OwnerId)|
        #[trigger] a.handoffs.borrows.dom_spec().contains(k)
    implies ({
        &&& c.handoffs.borrows.dom_spec().contains(k)
        &&& forall|bid: BlockId|
            bid_seq_count(a.handoffs.borrows.map_view()[k]@, bid) > 0 ==> {
                &&& bid_seq_count(c.handoffs.borrows.map_view()[k]@, bid) > 0
                &&& (bid as int) < a.store.blocks@.len()
                &&& (bid as int) < c.store.blocks@.len()
                &&& a.store.blocks@[bid as int].is_some()
                &&& c.store.blocks@[bid as int].is_some()
                &&& c.store.blocks@[bid as int].unwrap().runs@
                    == a.store.blocks@[bid as int].unwrap().runs@
            }
    }) by {
        assert(b.handoffs.borrows.dom_spec().contains(k));
    };
}

/// Transitivity of [`live_copies_preserved`].
pub(crate) proof fn lemma_live_copies_preserved_trans(
    a: BufferPool,
    b: BufferPool,
    c: BufferPool,
)
    requires
        live_copies_preserved(a, b),
        live_copies_preserved(b, c),
    ensures
        live_copies_preserved(a, c),
{
    assert forall|t: (QueueId, RequestId)| #[trigger] copy_task_live(a, t)
    implies ({
        &&& copy_task_live(c, t)
        &&& copy_list_refs_eq(
            a.workload.copies.map_view()[t]@,
            c.workload.copies.map_view()[t]@,
        )
        &&& forall|bid: BlockId|
            copy_list_refs(a.workload.copies.map_view()[t]@, bid) > 0 ==> {
                &&& (bid as int) < a.store.blocks@.len()
                &&& (bid as int) < c.store.blocks@.len()
                &&& a.store.blocks@[bid as int].is_some()
                &&& c.store.blocks@[bid as int].is_some()
                &&& c.store.blocks@[bid as int].unwrap().runs@
                    == a.store.blocks@[bid as int].unwrap().runs@
            }
    }) by {
        assert(copy_task_live(b, t));
        let la = a.workload.copies.map_view()[t]@;
        let lb = b.workload.copies.map_view()[t]@;
        let lc = c.workload.copies.map_view()[t]@;
        assert(copy_list_refs_eq(la, lb));
        assert(copy_list_refs_eq(lb, lc));
        assert forall|i: int| 0 <= i < la.len() implies ({
            &&& (#[trigger] lc[i]).fill == la[i].fill
            &&& lc[i].write == la[i].write
            &&& lc[i].reads == la[i].reads
            &&& lc[i].memory == la[i].memory
            &&& lc[i].to == la[i].to
        }) by {
            assert(lb[i].write == la[i].write);
        };
        assert forall|bid: BlockId|
            copy_list_refs(la, bid) > 0
        implies ({
            &&& (bid as int) < a.store.blocks@.len()
            &&& (bid as int) < c.store.blocks@.len()
            &&& a.store.blocks@[bid as int].is_some()
            &&& c.store.blocks@[bid as int].is_some()
            &&& c.store.blocks@[bid as int].unwrap().runs@
                == a.store.blocks@[bid as int].unwrap().runs@
        }) by {
            lemma_copy_list_refs_eq_counts(la, lb, bid);
            assert(copy_list_refs(lb, bid) > 0);
        };
    };
}

/// Reflexivity of [`borrows_preserved`] and [`live_copies_preserved`].
pub(crate) proof fn lemma_preserved_refl(p: BufferPool)
    requires
        p.inv(),
    ensures
        borrows_preserved(p, p),
        live_copies_preserved(p, p),
{
    lemma_reclaim_frame_preserves(p, p);
}

/// Adding new blocks (without mutating existing live blocks' `runs@`) and keeping `borrows`,
/// `groups`, and every live copy task intact preserves both `borrows_preserved` and
/// `live_copies_preserved`.
pub(crate) proof fn lemma_monotone_alloc_preserves(pre: BufferPool, post: BufferPool)
    requires
        pre.inv(),
        post.inv(),
        post.handoffs.borrows == pre.handoffs.borrows,
        post.workload.groups == pre.workload.groups,
        post.store.blocks@.len() >= pre.store.blocks@.len(),
        forall|b: int| 0 <= b < pre.store.blocks@.len() && (#[trigger] pre.store.blocks@[b]).is_some() ==> {
            &&& post.store.blocks@[b].is_some()
            &&& post.store.blocks@[b].unwrap().runs@ == pre.store.blocks@[b].unwrap().runs@
        },
        forall|t: (QueueId, RequestId)| #[trigger] copy_task_live(pre, t) ==> {
            &&& !task_is_placing(post.paging.placing, t)
            &&& post.workload.copies.dom_spec().contains(t)
            &&& post.workload.copies.map_view()[t] == pre.workload.copies.map_view()[t]
        },
    ensures
        borrows_preserved(pre, post),
        live_copies_preserved(pre, post),
{
    assert forall|k: (u64, ClientId, OwnerId)|
        #[trigger] pre.handoffs.borrows.dom_spec().contains(k)
    implies ({
        &&& post.handoffs.borrows.dom_spec().contains(k)
        &&& forall|bid: BlockId|
            bid_seq_count(pre.handoffs.borrows.map_view()[k]@, bid) > 0 ==> {
                &&& bid_seq_count(post.handoffs.borrows.map_view()[k]@, bid) > 0
                &&& (bid as int) < pre.store.blocks@.len()
                &&& (bid as int) < post.store.blocks@.len()
                &&& pre.store.blocks@[bid as int].is_some()
                &&& post.store.blocks@[bid as int].is_some()
                &&& post.store.blocks@[bid as int].unwrap().runs@
                    == pre.store.blocks@[bid as int].unwrap().runs@
            }
    }) by {
        assert forall|bid: BlockId|
            bid_seq_count(pre.handoffs.borrows.map_view()[k]@, bid) > 0
        implies ({
            &&& bid_seq_count(post.handoffs.borrows.map_view()[k]@, bid) > 0
            &&& (bid as int) < pre.store.blocks@.len()
            &&& (bid as int) < post.store.blocks@.len()
            &&& pre.store.blocks@[bid as int].is_some()
            &&& post.store.blocks@[bid as int].is_some()
            &&& post.store.blocks@[bid as int].unwrap().runs@
                == pre.store.blocks@[bid as int].unwrap().runs@
        }) by {
            lemma_borrow_bid_live(pre, k, bid);
            assert(pre.store.blocks@[bid as int].is_some());
        };
    };
    assert forall|t: (QueueId, RequestId)| #[trigger] copy_task_live(pre, t)
    implies ({
        &&& copy_task_live(post, t)
        &&& copy_list_refs_eq(
            pre.workload.copies.map_view()[t]@,
            post.workload.copies.map_view()[t]@,
        )
        &&& forall|bid: BlockId|
            copy_list_refs(pre.workload.copies.map_view()[t]@, bid) > 0 ==> {
                &&& (bid as int) < pre.store.blocks@.len()
                &&& (bid as int) < post.store.blocks@.len()
                &&& pre.store.blocks@[bid as int].is_some()
                &&& post.store.blocks@[bid as int].is_some()
                &&& post.store.blocks@[bid as int].unwrap().runs@
                    == pre.store.blocks@[bid as int].unwrap().runs@
            }
    }) by {
        assert(!task_is_placing(post.paging.placing, t));
        assert(!task_has_deferred_finish(post.workload.groups, t));
        assert forall|bid: BlockId|
            copy_list_refs(pre.workload.copies.map_view()[t]@, bid) > 0
        implies ({
            &&& (bid as int) < pre.store.blocks@.len()
            &&& (bid as int) < post.store.blocks@.len()
            &&& pre.store.blocks@[bid as int].is_some()
            &&& post.store.blocks@[bid as int].is_some()
            &&& post.store.blocks@[bid as int].unwrap().runs@
                == pre.store.blocks@[bid as int].unwrap().runs@
        }) by {
            lemma_copy_bid_live(pre, t, bid);
            assert(pre.store.blocks@[bid as int].is_some());
        };
    };
}

/// Extending an existing borrow entry `key` by appending `extra` without touching `blocks`,
/// `copies`, `placing`, or `groups` preserves both `borrows_preserved` and `live_copies_preserved`.
pub(crate) proof fn lemma_borrows_extend_preserves(
    pre: BufferPool,
    post: BufferPool,
    key: (u64, ClientId, OwnerId),
    extra: Seq<BlockId>,
)
    requires
        pre.inv(),
        post.inv(),
        pre.handoffs.borrows.dom_spec().contains(key),
        post.store.blocks@ == pre.store.blocks@,
        post.workload.copies == pre.workload.copies,
        post.paging.placing == pre.paging.placing,
        post.workload.groups == pre.workload.groups,
        post.handoffs.borrows.dom_spec() =~= pre.handoffs.borrows.dom_spec(),
        forall|k2: (u64, ClientId, OwnerId)|
            pre.handoffs.borrows.dom_spec().contains(k2) && k2 != key ==>
                post.handoffs.borrows.map_view()[k2] == pre.handoffs.borrows.map_view()[k2],
        post.handoffs.borrows.map_view()[key]@ =~= pre.handoffs.borrows.map_view()[key]@ + extra,
    ensures
        borrows_preserved(pre, post),
        live_copies_preserved(pre, post),
{
    assert forall|k: (u64, ClientId, OwnerId)|
        #[trigger] pre.handoffs.borrows.dom_spec().contains(k)
    implies ({
        &&& post.handoffs.borrows.dom_spec().contains(k)
        &&& forall|bid: BlockId|
            bid_seq_count(pre.handoffs.borrows.map_view()[k]@, bid) > 0 ==> {
                &&& bid_seq_count(post.handoffs.borrows.map_view()[k]@, bid) > 0
                &&& (bid as int) < pre.store.blocks@.len()
                &&& (bid as int) < post.store.blocks@.len()
                &&& pre.store.blocks@[bid as int].is_some()
                &&& post.store.blocks@[bid as int].is_some()
                &&& post.store.blocks@[bid as int].unwrap().runs@
                    == pre.store.blocks@[bid as int].unwrap().runs@
            }
    }) by {
        assert forall|bid: BlockId|
            bid_seq_count(pre.handoffs.borrows.map_view()[k]@, bid) > 0
        implies ({
            &&& bid_seq_count(post.handoffs.borrows.map_view()[k]@, bid) > 0
            &&& (bid as int) < pre.store.blocks@.len()
            &&& (bid as int) < post.store.blocks@.len()
            &&& pre.store.blocks@[bid as int].is_some()
            &&& post.store.blocks@[bid as int].is_some()
            &&& post.store.blocks@[bid as int].unwrap().runs@
                == pre.store.blocks@[bid as int].unwrap().runs@
        }) by {
            lemma_borrow_bid_live(pre, k, bid);
            if k == key {
                lemma_seq_sum_concat(
                    pre.handoffs.borrows.map_view()[key]@,
                    extra,
                    f_bid_count(bid),
                );
            }
        };
    };
    assert forall|t: (QueueId, RequestId)| #[trigger] copy_task_live(pre, t)
    implies ({
        &&& copy_task_live(post, t)
        &&& copy_list_refs_eq(
            pre.workload.copies.map_view()[t]@,
            post.workload.copies.map_view()[t]@,
        )
        &&& forall|bid: BlockId|
            copy_list_refs(pre.workload.copies.map_view()[t]@, bid) > 0 ==> {
                &&& (bid as int) < pre.store.blocks@.len()
                &&& (bid as int) < post.store.blocks@.len()
                &&& pre.store.blocks@[bid as int].is_some()
                &&& post.store.blocks@[bid as int].is_some()
                &&& post.store.blocks@[bid as int].unwrap().runs@
                    == pre.store.blocks@[bid as int].unwrap().runs@
            }
    }) by {
        assert forall|bid: BlockId|
            copy_list_refs(pre.workload.copies.map_view()[t]@, bid) > 0
        implies ({
            &&& (bid as int) < pre.store.blocks@.len()
            &&& (bid as int) < post.store.blocks@.len()
            &&& pre.store.blocks@[bid as int].is_some()
            &&& post.store.blocks@[bid as int].is_some()
            &&& post.store.blocks@[bid as int].unwrap().runs@
                == pre.store.blocks@[bid as int].unwrap().runs@
        }) by {
            lemma_copy_bid_live(pre, t, bid);
        };
    };
}

/// Chains `live_copies_preserved(a, b)` with a step `b -> c` satisfying
/// `live_copies_preserved_except_finish(b, c, work)` when no task live in `a` is targeted by
/// `work`.
pub(crate) proof fn lemma_live_copies_preserved_step_except_finish(
    a: BufferPool,
    b: BufferPool,
    c: BufferPool,
    work: Deferred,
)
    requires
        live_copies_preserved(a, b),
        live_copies_preserved_except_finish(b, c, work),
        forall|t: (QueueId, RequestId)|
            #[trigger] copy_task_live(a, t) ==> !deferred_is_finish_for(work, t),
    ensures
        live_copies_preserved(a, c),
{
    assert forall|t: (QueueId, RequestId)| #[trigger] copy_task_live(a, t)
    implies ({
        &&& copy_task_live(c, t)
        &&& copy_list_refs_eq(
            a.workload.copies.map_view()[t]@,
            c.workload.copies.map_view()[t]@,
        )
        &&& forall|bid: BlockId|
            copy_list_refs(a.workload.copies.map_view()[t]@, bid) > 0 ==> {
                &&& (bid as int) < a.store.blocks@.len()
                &&& (bid as int) < c.store.blocks@.len()
                &&& a.store.blocks@[bid as int].is_some()
                &&& c.store.blocks@[bid as int].is_some()
                &&& c.store.blocks@[bid as int].unwrap().runs@
                    == a.store.blocks@[bid as int].unwrap().runs@
            }
    }) by {
        assert(copy_task_live(b, t));
        assert(!deferred_is_finish_for(work, t));
        let la = a.workload.copies.map_view()[t]@;
        let lb = b.workload.copies.map_view()[t]@;
        let lc = c.workload.copies.map_view()[t]@;
        assert(copy_list_refs_eq(la, lb));
        assert(copy_list_refs_eq(lb, lc));
        assert forall|i: int| 0 <= i < la.len() implies ({
            &&& (#[trigger] lc[i]).fill == la[i].fill
            &&& lc[i].write == la[i].write
            &&& lc[i].reads == la[i].reads
            &&& lc[i].memory == la[i].memory
            &&& lc[i].to == la[i].to
        }) by {
            assert(lb[i].write == la[i].write);
        };
        assert forall|bid: BlockId|
            copy_list_refs(la, bid) > 0
        implies ({
            &&& (bid as int) < a.store.blocks@.len()
            &&& (bid as int) < c.store.blocks@.len()
            &&& a.store.blocks@[bid as int].is_some()
            &&& c.store.blocks@[bid as int].is_some()
            &&& c.store.blocks@[bid as int].unwrap().runs@
                == a.store.blocks@[bid as int].unwrap().runs@
        }) by {
            lemma_copy_list_refs_eq_counts(la, lb, bid);
            assert(copy_list_refs(lb, bid) > 0);
        };
    };
}

/// Chains `live_copies_preserved_except_finish(a, b, work)` with `live_copies_preserved(b, c)`.
pub(crate) proof fn lemma_live_copies_except_finish_trans(
    a: BufferPool,
    b: BufferPool,
    c: BufferPool,
    work: Deferred,
)
    requires
        live_copies_preserved_except_finish(a, b, work),
        live_copies_preserved(b, c),
    ensures
        live_copies_preserved_except_finish(a, c, work),
{
    assert forall|t: (QueueId, RequestId)|
        #[trigger] copy_task_live(a, t) && !deferred_is_finish_for(work, t)
    implies ({
        &&& copy_task_live(c, t)
        &&& copy_list_refs_eq(
            a.workload.copies.map_view()[t]@,
            c.workload.copies.map_view()[t]@,
        )
        &&& forall|bid: BlockId|
            copy_list_refs(a.workload.copies.map_view()[t]@, bid) > 0 ==> {
                &&& (bid as int) < a.store.blocks@.len()
                &&& (bid as int) < c.store.blocks@.len()
                &&& a.store.blocks@[bid as int].is_some()
                &&& c.store.blocks@[bid as int].is_some()
                &&& c.store.blocks@[bid as int].unwrap().runs@
                    == a.store.blocks@[bid as int].unwrap().runs@
            }
    }) by {
        assert(copy_task_live(b, t));
        let la = a.workload.copies.map_view()[t]@;
        let lb = b.workload.copies.map_view()[t]@;
        let lc = c.workload.copies.map_view()[t]@;
        assert(copy_list_refs_eq(la, lb));
        assert(copy_list_refs_eq(lb, lc));
        assert forall|i: int| 0 <= i < la.len() implies ({
            &&& (#[trigger] lc[i]).fill == la[i].fill
            &&& lc[i].write == la[i].write
            &&& lc[i].reads == la[i].reads
            &&& lc[i].memory == la[i].memory
            &&& lc[i].to == la[i].to
        }) by {
            assert(lb[i].write == la[i].write);
        };
        assert forall|bid: BlockId|
            copy_list_refs(la, bid) > 0
        implies ({
            &&& (bid as int) < a.store.blocks@.len()
            &&& (bid as int) < c.store.blocks@.len()
            &&& a.store.blocks@[bid as int].is_some()
            &&& c.store.blocks@[bid as int].is_some()
            &&& c.store.blocks@[bid as int].unwrap().runs@
                == a.store.blocks@[bid as int].unwrap().runs@
        }) by {
            lemma_copy_list_refs_eq_counts(la, lb, bid);
            assert(copy_list_refs(lb, bid) > 0);
        };
    };
}

/// Finishing a single deferred copy task `work` (`Deferred::Finish`) preserves all cross-host
/// borrows and every other live copy task.
pub(crate) proof fn lemma_finished_frame_preserves(
    pre: BufferPool,
    post: BufferPool,
    work: Deferred,
)
    requires
        pre.inv(),
        post.inv(),
        post.handoffs.borrows == pre.handoffs.borrows,
        post.workload.groups == pre.workload.groups,
        post.paging.placing == pre.paging.placing,
        blocks_runs_monotone_free(pre.store.blocks@, post.store.blocks@),
        forall|t: (QueueId, RequestId)|
            #[trigger] copy_task_live(pre, t) && !deferred_is_finish_for(work, t) ==> {
                &&& post.workload.copies.dom_spec().contains(t)
                &&& post.workload.copies.map_view()[t] == pre.workload.copies.map_view()[t]
            },
    ensures
        borrows_preserved(pre, post),
        live_copies_preserved_except_finish(pre, post, work),
{
    assert forall|k: (u64, ClientId, OwnerId)|
        #[trigger] pre.handoffs.borrows.dom_spec().contains(k)
    implies ({
        &&& post.handoffs.borrows.dom_spec().contains(k)
        &&& forall|bid: BlockId|
            bid_seq_count(pre.handoffs.borrows.map_view()[k]@, bid) > 0 ==> {
                &&& bid_seq_count(post.handoffs.borrows.map_view()[k]@, bid) > 0
                &&& (bid as int) < pre.store.blocks@.len()
                &&& (bid as int) < post.store.blocks@.len()
                &&& pre.store.blocks@[bid as int].is_some()
                &&& post.store.blocks@[bid as int].is_some()
                &&& post.store.blocks@[bid as int].unwrap().runs@
                    == pre.store.blocks@[bid as int].unwrap().runs@
            }
    }) by {
        assert forall|bid: BlockId|
            bid_seq_count(pre.handoffs.borrows.map_view()[k]@, bid) > 0
        implies ({
            &&& bid_seq_count(post.handoffs.borrows.map_view()[k]@, bid) > 0
            &&& (bid as int) < pre.store.blocks@.len()
            &&& (bid as int) < post.store.blocks@.len()
            &&& pre.store.blocks@[bid as int].is_some()
            &&& post.store.blocks@[bid as int].is_some()
            &&& post.store.blocks@[bid as int].unwrap().runs@
                == pre.store.blocks@[bid as int].unwrap().runs@
        }) by {
            lemma_borrow_bid_live(pre, k, bid);
            lemma_borrow_bid_live(post, k, bid);
            assert(post.store.blocks@[bid as int].is_some());
        };
    };
    assert forall|t: (QueueId, RequestId)|
        #[trigger] copy_task_live(pre, t) && !deferred_is_finish_for(work, t)
    implies ({
        &&& copy_task_live(post, t)
        &&& copy_list_refs_eq(
            pre.workload.copies.map_view()[t]@,
            post.workload.copies.map_view()[t]@,
        )
        &&& forall|bid: BlockId|
            copy_list_refs(pre.workload.copies.map_view()[t]@, bid) > 0 ==> {
                &&& (bid as int) < pre.store.blocks@.len()
                &&& (bid as int) < post.store.blocks@.len()
                &&& pre.store.blocks@[bid as int].is_some()
                &&& post.store.blocks@[bid as int].is_some()
                &&& post.store.blocks@[bid as int].unwrap().runs@
                    == pre.store.blocks@[bid as int].unwrap().runs@
            }
    }) by {
        assert(!task_is_placing(post.paging.placing, t));
        assert(!task_has_deferred_finish(post.workload.groups, t));
        assert forall|bid: BlockId|
            copy_list_refs(pre.workload.copies.map_view()[t]@, bid) > 0
        implies ({
            &&& (bid as int) < pre.store.blocks@.len()
            &&& (bid as int) < post.store.blocks@.len()
            &&& pre.store.blocks@[bid as int].is_some()
            &&& post.store.blocks@[bid as int].is_some()
            &&& post.store.blocks@[bid as int].unwrap().runs@
                == pre.store.blocks@[bid as int].unwrap().runs@
        }) by {
            lemma_copy_bid_live(pre, t, bid);
            lemma_copy_bid_live(post, t, bid);
            assert(post.store.blocks@[bid as int].is_some());
        };
    };
}

// =========================================================================
// O(1) read-set refcount index and held-end recheck invariants & helpers
// =========================================================================

/// Cohesive derived O(1) read-set refcount indices, held-move-end recheck gate, and unheld
/// imported-source index owned by [`BufferPool`]. Not part of [`super::Snapshot`] wire state;
/// rebuilt on restore.
pub(crate) struct ReadSets {
    /// Page-set refcounts across all live `workload.copies` (`Copy::reads`).
    pub(crate) copy_counts: DenseMap<BlockId, u64>,
    /// Set if a count in [`Self::copy_counts`] would exceed `u64::MAX`, falling back to scanning
    /// `workload.copies` until `copies` empties.
    pub(crate) copy_overflowed: bool,
    /// Page-set refcounts across all live `handoffs.borrows`.
    pub(crate) borrow_counts: DenseMap<BlockId, u64>,
    /// Set if a count in [`Self::borrow_counts`] would exceed `u64::MAX`, falling back to scanning
    /// `handoffs.borrows` until `borrows` empties.
    pub(crate) borrow_overflowed: bool,
    /// Derived set of page sets (`PageTable::set`) currently awaited by at least one entry in
    /// `paging.held_ends`.
    pub(crate) held_end_sets: DenseMap<BlockId, ()>,
    /// Whether `BufferPool::answer_held_ends` must re-scan `paging.held_ends`. When `false`,
    /// `held_ends_sound` guarantees every held end is still in flight and still read, so
    /// `answer_held_ends` returns in O(1).
    pub(crate) held_ends_recheck: bool,
    /// Secondary index of unheld (`refs == 1`) `handoffs.imported_sources` entries keyed by
    /// `(client, region)` so per-session shortage reclamation runs in O(1) when all imported
    /// blocks are held (`refs >= 2`) and O(|unheld entries|) otherwise.
    pub(crate) unheld_imported: DenseMap<(ClientId, u8), DenseMap<ImportSourceKey, ()>>,
}

/// Structural well-formedness of [`ReadSets::unheld_imported`].
pub(crate) open spec fn unheld_imported_map_wf(
    m: DenseMap<(ClientId, u8), DenseMap<ImportSourceKey, ()>>,
) -> bool {
    &&& m.wf()
    &&& forall|bk: (ClientId, u8)|
        #[trigger] m.dom_spec().contains(bk) ==> m.map_view()[bk].wf()
}

/// Membership test for `(bk, k)` in [`ReadSets::unheld_imported`].
pub(crate) open spec fn unheld_imported_has(
    m: DenseMap<(ClientId, u8), DenseMap<ImportSourceKey, ()>>,
    bk: (ClientId, u8),
    k: ImportSourceKey,
) -> bool {
    m.dom_spec().contains(bk) && m.map_view()[bk].dom_spec().contains(k)
}

impl ReadSets {
    pub(crate) fn new() -> (res: Self)
        ensures
            res.copy_counts.wf(),
            res.copy_counts.dom_spec() =~= Set::empty(),
            !res.copy_overflowed,
            res.borrow_counts.wf(),
            res.borrow_counts.dom_spec() =~= Set::empty(),
            !res.borrow_overflowed,
            res.held_end_sets.wf(),
            res.held_end_sets.dom_spec() =~= Set::empty(),
            !res.held_ends_recheck,
            unheld_imported_map_wf(res.unheld_imported),
            res.unheld_imported.dom_spec() =~= Set::empty(),
    {
        Self {
            copy_counts: DenseMap::new(),
            copy_overflowed: false,
            borrow_counts: DenseMap::new(),
            borrow_overflowed: false,
            held_end_sets: DenseMap::new(),
            held_ends_recheck: false,
            unheld_imported: DenseMap::new(),
        }
    }

    /// Inserts `key` into bucket `bk` of [`Self::unheld_imported`] in O(1).
    pub(crate) fn unheld_imported_add(&mut self, bk: (ClientId, u8), key: ImportSourceKey)
        requires
            unheld_imported_map_wf(old(self).unheld_imported),
        ensures
            final(self).copy_counts == old(self).copy_counts,
            final(self).copy_overflowed == old(self).copy_overflowed,
            final(self).borrow_counts == old(self).borrow_counts,
            final(self).borrow_overflowed == old(self).borrow_overflowed,
            final(self).held_end_sets == old(self).held_end_sets,
            final(self).held_ends_recheck == old(self).held_ends_recheck,
            unheld_imported_map_wf(final(self).unheld_imported),
            unheld_imported_has(final(self).unheld_imported, bk, key),
            forall|bk2: (ClientId, u8), k2: ImportSourceKey|
                #[trigger] unheld_imported_has(old(self).unheld_imported, bk2, k2)
                    ==> unheld_imported_has(final(self).unheld_imported, bk2, k2),
    {
        let ghost pre = self.unheld_imported;
        match self.unheld_imported.find(&bk) {
            Some(idx) => {
                let mut inner: DenseMap<ImportSourceKey, ()> = DenseMap::new();
                self.unheld_imported.swap_val(idx, &mut inner);
                proof {
                    assert(pre.dom_spec().contains(bk));
                    assert(inner == pre.map_view()[bk]);
                    assert(inner.wf());
                }
                let _ = inner.insert(key, ());
                let ghost inner1 = inner;
                self.unheld_imported.swap_val(idx, &mut inner);
                proof {
                    assert(self.unheld_imported.map_view() =~= pre.map_view().insert(bk, inner1));
                    assert forall|r: (ClientId, u8)|
                        #[trigger] self.unheld_imported.dom_spec().contains(r)
                        implies self.unheld_imported.map_view()[r].wf()
                    by {
                        if r != bk {
                            assert(pre.dom_spec().contains(r));
                        }
                    };
                }
            }
            None => {
                let mut inner: DenseMap<ImportSourceKey, ()> = DenseMap::new();
                let _ = inner.insert(key, ());
                let ghost inner1 = inner;
                let _ = self.unheld_imported.insert(bk, inner);
                proof {
                    assert(self.unheld_imported.map_view() =~= pre.map_view().insert(bk, inner1));
                    assert forall|r: (ClientId, u8)|
                        #[trigger] self.unheld_imported.dom_spec().contains(r)
                        implies self.unheld_imported.map_view()[r].wf()
                    by {
                        if r != bk {
                            assert(pre.dom_spec().contains(r));
                        }
                    };
                }
            }
        }
    }

    /// Removes `key` from bucket `bk` of [`Self::unheld_imported`] in O(1), dropping the inner
    /// bucket when empty.
    pub(crate) fn unheld_imported_remove(&mut self, bk: (ClientId, u8), key: &ImportSourceKey)
        requires
            unheld_imported_map_wf(old(self).unheld_imported),
        ensures
            final(self).copy_counts == old(self).copy_counts,
            final(self).copy_overflowed == old(self).copy_overflowed,
            final(self).borrow_counts == old(self).borrow_counts,
            final(self).borrow_overflowed == old(self).borrow_overflowed,
            final(self).held_end_sets == old(self).held_end_sets,
            final(self).held_ends_recheck == old(self).held_ends_recheck,
            unheld_imported_map_wf(final(self).unheld_imported),
            !unheld_imported_has(final(self).unheld_imported, bk, *key),
            forall|bk2: (ClientId, u8), k2: ImportSourceKey|
                (#[trigger] unheld_imported_has(old(self).unheld_imported, bk2, k2)
                    && (bk2 != bk || k2 != *key))
                    ==> unheld_imported_has(final(self).unheld_imported, bk2, k2),
    {
        let ghost pre = self.unheld_imported;
        if let Some(idx) = self.unheld_imported.find(&bk) {
            let mut inner: DenseMap<ImportSourceKey, ()> = DenseMap::new();
            self.unheld_imported.swap_val(idx, &mut inner);
            proof {
                assert(pre.dom_spec().contains(bk));
                assert(inner == pre.map_view()[bk]);
                assert(inner.wf());
            }
            let _ = inner.remove(key);
            let ghost inner1 = inner;
            if !inner.is_empty() {
                self.unheld_imported.swap_val(idx, &mut inner);
                proof {
                    assert(self.unheld_imported.map_view() =~= pre.map_view().insert(bk, inner1));
                    assert forall|r: (ClientId, u8)|
                        #[trigger] self.unheld_imported.dom_spec().contains(r)
                        implies self.unheld_imported.map_view()[r].wf()
                    by {
                        if r != bk {
                            assert(pre.dom_spec().contains(r));
                        }
                    };
                }
            } else {
                let _ = self.unheld_imported.remove_at(idx);
                proof {
                    assert(self.unheld_imported.map_view() =~= pre.map_view().remove(bk));
                    assert forall|r: (ClientId, u8)|
                        #[trigger] self.unheld_imported.dom_spec().contains(r)
                        implies self.unheld_imported.map_view()[r].wf()
                    by {
                        assert(pre.dom_spec().contains(r));
                    };
                    assert forall|bk2: (ClientId, u8), k2: ImportSourceKey|
                        (#[trigger] unheld_imported_has(pre, bk2, k2)
                            && (bk2 != bk || k2 != *key))
                        implies unheld_imported_has(self.unheld_imported, bk2, k2)
                    by {
                        if bk2 == bk {
                            assert(pre.map_view()[bk].dom_spec().contains(k2));
                            assert(inner1.dom_spec().contains(k2));
                            inner1.lemma_wf_lens();
                            assert(inner1.keys_spec().len() > 0);
                            assert(false);
                        }
                    };
                }
            }
        }
    }
}

/// Opaque soundness invariant linking [`ReadSets::unheld_imported`] to `handoffs.imported_sources`
/// and `store.blocks`: every imported block currently at `refs == 1` (unheld by any owner, copy,
/// borrow, or hold) is recorded in `unheld_imported[(key.client, region)]`.
#[verifier::opaque]
pub(crate) open spec fn unheld_imported_sound(
    blocks: Seq<Option<Block>>,
    imported_sources: DenseMap<ImportSourceKey, BlockId>,
    unheld_imported: DenseMap<(ClientId, u8), DenseMap<ImportSourceKey, ()>>,
) -> bool {
    &&& unheld_imported_map_wf(unheld_imported)
    &&& forall|k: ImportSourceKey|
        #[trigger] imported_sources.dom_spec().contains(k) ==> {
            let bid = imported_sources.map_view()[k];
            ((bid as int) < blocks.len()
                && blocks[bid as int].is_some()
                && blocks[bid as int].unwrap().refs == 1)
                ==> unheld_imported_has(
                    unheld_imported,
                    (k.client, blocks[bid as int].unwrap().region_spec()),
                    k,
                )
        }
}

/// Unified opaque invariant tying [`BufferPool::read_sets`] to `store.blocks`, `workload.copies`,
/// `handoffs.borrows`, `paging.held_ends`, `paging.ledgers`, and `handoffs.imported_sources`.
/// Taking raw fields (with zero `.vals_spec()` / `.map_view()` projections at the
/// `BufferPool::inv()` level) prevents Z3 from instantiating extra `DenseMap` axioms in unrelated
/// pool methods.
#[verifier::opaque]
pub(crate) open spec fn read_sets_inv_fields(
    blocks: Vec<Option<Block>>,
    copies: DenseMap<(QueueId, RequestId), Vec<Copy>>,
    borrows: DenseMap<(u64, ClientId, OwnerId), Vec<BlockId>>,
    held_ends: Vec<HeldEnd>,
    ledgers: DenseMap<LedgerId, super::arena::Arenas>,
    imported_sources: DenseMap<ImportSourceKey, BlockId>,
    read_sets: ReadSets,
) -> bool {
    &&& read_sets_sound(
        blocks@,
        copies.vals_spec(),
        read_sets.copy_counts,
        read_sets.copy_overflowed,
        borrows.vals_spec(),
        read_sets.borrow_counts,
        read_sets.borrow_overflowed,
    )
    &&& held_ends_sound(
        held_ends@,
        read_sets.held_end_sets,
        read_sets.held_ends_recheck,
        ledgers.map_view(),
        blocks@,
        copies.vals_spec(),
        borrows.vals_spec(),
    )
    &&& unheld_imported_sound(blocks@, imported_sources, read_sets.unheld_imported)
}

/// Count stored in a read-set refcount index for page set `set` (`0` when absent).
pub(crate) open spec fn read_set_map_count(m: DenseMap<BlockId, u64>, set: BlockId) -> nat {
    if m.dom_spec().contains(set) {
        m.map_view()[set] as nat
    } else {
        0nat
    }
}

/// Every entry present in a read-set refcount index has a strictly positive count.
#[verifier::opaque]
pub(crate) open spec fn read_set_map_pos(m: DenseMap<BlockId, u64>) -> bool {
    forall|set: BlockId| #[trigger] m.dom_spec().contains(set) ==> m.map_view()[set] > 0
}

/// 1 if block `bid` is live in `blocks` with page set `set`, else 0.
pub(crate) open spec fn block_set_weight(
    blocks: Seq<Option<Block>>,
    bid: BlockId,
    set: BlockId,
) -> nat {
    if BufferPool::block_has_set(blocks, bid, set) {
        1nat
    } else {
        0nat
    }
}

/// Weight function for summing page-set `set` occurrences in a sequence of `BlockId`s.
pub(crate) open spec fn f_block_set_weight(
    blocks: Seq<Option<Block>>,
    set: BlockId,
) -> spec_fn(BlockId) -> nat {
    |bid: BlockId| block_set_weight(blocks, bid, set)
}

/// Number of entries in `list` whose live block in `blocks` belongs to page set `set`.
pub(crate) open spec fn bid_list_set_count(
    blocks: Seq<Option<Block>>,
    list: Seq<BlockId>,
    set: BlockId,
) -> nat {
    seq_sum(list, f_block_set_weight(blocks, set))
}

/// Weight function for summing page-set `set` occurrences across `handoffs.borrows`.
pub(crate) open spec fn f_bid_list_set_count(
    blocks: Seq<Option<Block>>,
    set: BlockId,
) -> spec_fn(Vec<BlockId>) -> nat {
    |list: Vec<BlockId>| bid_list_set_count(blocks, list@, set)
}

/// Number of read-block occurrences in `c.reads` whose live block belongs to page set `set`.
pub(crate) open spec fn copy_read_set_count(
    blocks: Seq<Option<Block>>,
    c: Copy,
    set: BlockId,
) -> nat {
    bid_list_set_count(blocks, c.reads@, set)
}

/// Weight function for summing page-set `set` read occurrences across a task's copies.
pub(crate) open spec fn f_copy_read_set_count(
    blocks: Seq<Option<Block>>,
    set: BlockId,
) -> spec_fn(Copy) -> nat {
    |c: Copy| copy_read_set_count(blocks, c, set)
}

/// Number of read-block occurrences across `cs` whose live block belongs to page set `set`.
pub(crate) open spec fn copy_list_read_set_count(
    blocks: Seq<Option<Block>>,
    cs: Seq<Copy>,
    set: BlockId,
) -> nat {
    seq_sum(cs, f_copy_read_set_count(blocks, set))
}

/// Weight function for summing page-set `set` read occurrences across `workload.copies`.
pub(crate) open spec fn f_copy_list_read_set_count(
    blocks: Seq<Option<Block>>,
    set: BlockId,
) -> spec_fn(Vec<Copy>) -> nat {
    |cs: Vec<Copy>| copy_list_read_set_count(blocks, cs@, set)
}

/// Opaque soundness invariant linking `Workload::copy_read_sets` and `Handoffs::borrow_read_sets`
/// to the exact reader counts of every page set `set`. When `*_overflowed` is false (all physical
/// executions), `dom_spec().contains(set)` is equivalent to a positive reader count, enabling O(1)
/// [`BufferPool::reads_set`].
#[verifier::opaque]
pub(crate) open spec fn read_sets_sound(
    blocks: Seq<Option<Block>>,
    copies_vals: Seq<Vec<Copy>>,
    copy_read_sets: DenseMap<BlockId, u64>,
    copy_read_sets_overflowed: bool,
    borrows_vals: Seq<Vec<BlockId>>,
    borrow_read_sets: DenseMap<BlockId, u64>,
    borrow_read_sets_overflowed: bool,
) -> bool {
    &&& copy_read_sets.wf()
    &&& read_set_map_pos(copy_read_sets)
    &&& borrow_read_sets.wf()
    &&& read_set_map_pos(borrow_read_sets)
    &&& (!copy_read_sets_overflowed ==> forall|set: BlockId|
        #[trigger] read_set_map_count(copy_read_sets, set)
            == seq_sum(copies_vals, f_copy_list_read_set_count(blocks, set)))
    &&& (!borrow_read_sets_overflowed ==> forall|set: BlockId|
        #[trigger] read_set_map_count(borrow_read_sets, set)
            == seq_sum(borrows_vals, f_bid_list_set_count(blocks, set)))
}

/// Opaque soundness invariant linking `Paging::held_ends_recheck` and `Paging::held_end_sets` to
/// `Paging::held_ends`: whenever `held_ends_recheck == false`, every entry in `held_ends` names an
/// in-flight move whose page set is recorded in `held_end_sets` and still read by a live copy or
/// cross-host borrow, so `BufferPool::answer_held_ends` is a verified no-op and returns in O(1).
#[verifier::opaque]
pub(crate) open spec fn held_ends_sound(
    held_ends: Seq<HeldEnd>,
    held_end_sets: DenseMap<BlockId, ()>,
    held_ends_recheck: bool,
    ledgers: Map<LedgerId, super::arena::Arenas>,
    blocks: Seq<Option<Block>>,
    copies_vals: Seq<Vec<Copy>>,
    borrows_vals: Seq<Vec<BlockId>>,
) -> bool {
    &&& held_end_sets.wf()
    &&& (!held_ends_recheck ==> forall|i: int| 0 <= i < held_ends.len() ==> {
        let e = #[trigger] held_ends[i];
        &&& ledgers.dom().contains(e.ledger)
        &&& match ledgers[e.ledger].spec_flight_set(e.id) {
            Some(set) => {
                &&& held_end_sets.dom_spec().contains(set)
                &&& (seq_sum(copies_vals, f_copy_list_read_set_count(blocks, set)) > 0
                    || seq_sum(borrows_vals, f_bid_list_set_count(blocks, set)) > 0)
            }
            None => false,
        }
    })
}

/// Positive `bid_list_set_count` is equivalent to `BufferPool::block_list_has_set`.
pub(crate) proof fn lemma_bid_list_set_count_pos_iff(
    blocks: Seq<Option<Block>>,
    list: Seq<BlockId>,
    set: BlockId,
)
    ensures
        bid_list_set_count(blocks, list, set) > 0
            <==> BufferPool::block_list_has_set(blocks, list, set),
{
    if bid_list_set_count(blocks, list, set) > 0 {
        lemma_seq_sum_pos(list, f_block_set_weight(blocks, set));
        let r = choose|r: int|
            0 <= r < list.len() && f_block_set_weight(blocks, set)(#[trigger] list[r]) > 0;
        assert(BufferPool::block_has_set(blocks, list[r], set));
    }
    if BufferPool::block_list_has_set(blocks, list, set) {
        let r = choose|r: int|
            0 <= r < list.len() && BufferPool::block_has_set(blocks, #[trigger] list[r], set);
        lemma_seq_sum_at(list, r, f_block_set_weight(blocks, set));
        assert(f_block_set_weight(blocks, set)(list[r]) == 1nat);
    }
}

/// Positive `copy_list_read_set_count` is equivalent to `BufferPool::task_copies_read_set`.
pub(crate) proof fn lemma_copy_list_read_set_count_pos_iff(
    blocks: Seq<Option<Block>>,
    cs: Seq<Copy>,
    set: BlockId,
)
    ensures
        copy_list_read_set_count(blocks, cs, set) > 0
            <==> BufferPool::task_copies_read_set(blocks, cs, set),
{
    if copy_list_read_set_count(blocks, cs, set) > 0 {
        lemma_seq_sum_pos(cs, f_copy_read_set_count(blocks, set));
        let c = choose|c: int|
            0 <= c < cs.len() && f_copy_read_set_count(blocks, set)(#[trigger] cs[c]) > 0;
        lemma_bid_list_set_count_pos_iff(blocks, cs[c].reads@, set);
        assert(BufferPool::block_list_has_set(blocks, cs[c].reads@, set));
    }
    if BufferPool::task_copies_read_set(blocks, cs, set) {
        let c = choose|c: int|
            0 <= c < cs.len() && BufferPool::block_list_has_set(blocks, (#[trigger] cs[c]).reads@, set);
        lemma_bid_list_set_count_pos_iff(blocks, cs[c].reads@, set);
        lemma_seq_sum_at(cs, c, f_copy_read_set_count(blocks, set));
    }
}

/// Positive total copy read-set count is equivalent to `BufferPool::spec_copies_read_set`.
pub(crate) proof fn lemma_copies_read_set_sum_iff(pool: BufferPool, set: BlockId)
    requires
        pool.workload.copies.wf(),
    ensures
        seq_sum(
            pool.workload.copies.vals_spec(),
            f_copy_list_read_set_count(pool.store.blocks@, set),
        ) > 0 <==> pool.spec_copies_read_set(set),
{
    reveal(BufferPool::spec_copies_read_set);
    pool.workload.copies.lemma_wf_lens();
    let vals = pool.workload.copies.vals_spec();
    let f = f_copy_list_read_set_count(pool.store.blocks@, set);
    if seq_sum(vals, f) > 0 {
        lemma_seq_sum_pos(vals, f);
        let t = choose|t: int| 0 <= t < vals.len() && f(#[trigger] vals[t]) > 0;
        lemma_copy_list_read_set_count_pos_iff(pool.store.blocks@, vals[t]@, set);
        assert(BufferPool::task_copies_read_set(pool.store.blocks@, vals[t]@, set));
    }
    if pool.spec_copies_read_set(set) {
        let t = choose|t: int|
            0 <= t < pool.workload.copies.keys_spec().len()
                && BufferPool::task_copies_read_set(
                    pool.store.blocks@,
                    (#[trigger] vals[t])@,
                    set,
                );
        lemma_copy_list_read_set_count_pos_iff(pool.store.blocks@, vals[t]@, set);
        lemma_seq_sum_at(vals, t, f);
    }
}

/// Positive total borrow read-set count is equivalent to `BufferPool::spec_borrows_read_set`.
pub(crate) proof fn lemma_borrows_read_set_sum_iff(pool: BufferPool, set: BlockId)
    requires
        pool.handoffs.borrows.wf(),
    ensures
        seq_sum(
            pool.handoffs.borrows.vals_spec(),
            f_bid_list_set_count(pool.store.blocks@, set),
        ) > 0 <==> pool.spec_borrows_read_set(set),
{
    reveal(BufferPool::spec_borrows_read_set);
    pool.handoffs.borrows.lemma_wf_lens();
    let vals = pool.handoffs.borrows.vals_spec();
    let f = f_bid_list_set_count(pool.store.blocks@, set);
    if seq_sum(vals, f) > 0 {
        lemma_seq_sum_pos(vals, f);
        let b = choose|b: int| 0 <= b < vals.len() && f(#[trigger] vals[b]) > 0;
        lemma_bid_list_set_count_pos_iff(pool.store.blocks@, vals[b]@, set);
        assert(BufferPool::block_list_has_set(pool.store.blocks@, vals[b]@, set));
    }
    if pool.spec_borrows_read_set(set) {
        let b = choose|b: int|
            0 <= b < pool.handoffs.borrows.keys_spec().len()
                && BufferPool::block_list_has_set(
                    pool.store.blocks@,
                    (#[trigger] vals[b])@,
                    set,
                );
        lemma_bid_list_set_count_pos_iff(pool.store.blocks@, vals[b]@, set);
        lemma_seq_sum_at(vals, b, f);
    }
}

/// Frame helper: when `pre_blocks` and `post_blocks` agree on `block_has_set` for every block
/// `b` and page set `set`, copy and borrow read-set sums are identical.
pub(crate) proof fn lemma_read_set_sums_same_blocks(
    pre_blocks: Seq<Option<Block>>,
    post_blocks: Seq<Option<Block>>,
    copies_vals: Seq<Vec<Copy>>,
    borrows_vals: Seq<Vec<BlockId>>,
    set: BlockId,
)
    requires
        forall|b: BlockId|
            BufferPool::block_has_set(post_blocks, b, set)
                == BufferPool::block_has_set(pre_blocks, b, set),
    ensures
        seq_sum(copies_vals, f_copy_list_read_set_count(post_blocks, set))
            == seq_sum(copies_vals, f_copy_list_read_set_count(pre_blocks, set)),
        seq_sum(borrows_vals, f_bid_list_set_count(post_blocks, set))
            == seq_sum(borrows_vals, f_bid_list_set_count(pre_blocks, set)),
{
    assert forall|i: int| 0 <= i < copies_vals.len() implies
        f_copy_list_read_set_count(post_blocks, set)(#[trigger] copies_vals[i])
            == f_copy_list_read_set_count(pre_blocks, set)(copies_vals[i])
    by {
        let cs = copies_vals[i]@;
        assert forall|c: int| 0 <= c < cs.len() implies
            f_copy_read_set_count(post_blocks, set)(#[trigger] cs[c])
                == f_copy_read_set_count(pre_blocks, set)(cs[c])
        by {
            let reads = cs[c].reads@;
            assert forall|r: int| 0 <= r < reads.len() implies
                f_block_set_weight(post_blocks, set)(#[trigger] reads[r])
                    == f_block_set_weight(pre_blocks, set)(reads[r])
            by {
                assert(BufferPool::block_has_set(post_blocks, reads[r], set)
                    == BufferPool::block_has_set(pre_blocks, reads[r], set));
            };
            lemma_seq_sum_ext(
                reads,
                f_block_set_weight(post_blocks, set),
                f_block_set_weight(pre_blocks, set),
            );
        };
        lemma_seq_sum_ext(
            cs,
            f_copy_read_set_count(post_blocks, set),
            f_copy_read_set_count(pre_blocks, set),
        );
    };
    lemma_seq_sum_ext(
        copies_vals,
        f_copy_list_read_set_count(post_blocks, set),
        f_copy_list_read_set_count(pre_blocks, set),
    );
    assert forall|i: int| 0 <= i < borrows_vals.len() implies
        f_bid_list_set_count(post_blocks, set)(#[trigger] borrows_vals[i])
            == f_bid_list_set_count(pre_blocks, set)(borrows_vals[i])
    by {
        let list = borrows_vals[i]@;
        assert forall|r: int| 0 <= r < list.len() implies
            f_block_set_weight(post_blocks, set)(#[trigger] list[r])
                == f_block_set_weight(pre_blocks, set)(list[r])
        by {
            assert(BufferPool::block_has_set(post_blocks, list[r], set)
                == BufferPool::block_has_set(pre_blocks, list[r], set));
        };
        lemma_seq_sum_ext(
            list,
            f_block_set_weight(post_blocks, set),
            f_block_set_weight(pre_blocks, set),
        );
    };
    lemma_seq_sum_ext(
        borrows_vals,
        f_bid_list_set_count(post_blocks, set),
        f_bid_list_set_count(pre_blocks, set),
    );
}

/// Frame lemma: [`read_sets_inv_fields`] is preserved by any in-place `store.blocks` mutation
/// that keeps every live block's `paged.map(|p| p.set)` unchanged and preserves
/// [`unheld_imported_sound`] for `post_read_sets`.
pub(crate) proof fn lemma_read_sets_inv_blocks_same_set_imp(
    pre_blocks: Vec<Option<Block>>,
    post_blocks: Vec<Option<Block>>,
    copies: DenseMap<(QueueId, RequestId), Vec<Copy>>,
    borrows: DenseMap<(u64, ClientId, OwnerId), Vec<BlockId>>,
    held_ends: Vec<HeldEnd>,
    ledgers: DenseMap<LedgerId, super::arena::Arenas>,
    imported_sources: DenseMap<ImportSourceKey, BlockId>,
    pre_read_sets: ReadSets,
    post_read_sets: ReadSets,
)
    requires
        read_sets_inv_fields(
            pre_blocks,
            copies,
            borrows,
            held_ends,
            ledgers,
            imported_sources,
            pre_read_sets,
        ),
        post_read_sets.copy_counts == pre_read_sets.copy_counts,
        post_read_sets.copy_overflowed == pre_read_sets.copy_overflowed,
        post_read_sets.borrow_counts == pre_read_sets.borrow_counts,
        post_read_sets.borrow_overflowed == pre_read_sets.borrow_overflowed,
        post_read_sets.held_end_sets == pre_read_sets.held_end_sets,
        post_read_sets.held_ends_recheck == pre_read_sets.held_ends_recheck,
        post_blocks@.len() == pre_blocks@.len(),
        forall|b: int| 0 <= b < pre_blocks@.len() ==> {
            &&& (#[trigger] post_blocks@[b]).is_some() == pre_blocks@[b].is_some()
            &&& (pre_blocks@[b].is_some() ==> {
                &&& post_blocks@[b].unwrap().paged.is_some()
                    == pre_blocks@[b].unwrap().paged.is_some()
                &&& (pre_blocks@[b].unwrap().paged.is_some() ==>
                    post_blocks@[b].unwrap().paged.unwrap().set
                        == pre_blocks@[b].unwrap().paged.unwrap().set)
            })
        },
        unheld_imported_sound(post_blocks@, imported_sources, post_read_sets.unheld_imported),
    ensures
        read_sets_inv_fields(
            post_blocks,
            copies,
            borrows,
            held_ends,
            ledgers,
            imported_sources,
            post_read_sets,
        ),
{
    reveal(read_sets_inv_fields);
    reveal(read_sets_sound);
    reveal(held_ends_sound);
    let copies_vals = copies.vals_spec();
    let borrows_vals = borrows.vals_spec();
    assert forall|set: BlockId| {
        &&& seq_sum(copies_vals, f_copy_list_read_set_count(post_blocks@, set))
            == seq_sum(copies_vals, f_copy_list_read_set_count(pre_blocks@, set))
        &&& seq_sum(borrows_vals, f_bid_list_set_count(post_blocks@, set))
            == seq_sum(borrows_vals, f_bid_list_set_count(pre_blocks@, set))
    } by {
        assert forall|b: BlockId|
            BufferPool::block_has_set(post_blocks@, b, set)
                == BufferPool::block_has_set(pre_blocks@, b, set)
        by {
            if (b as int) < pre_blocks@.len() {
                assert(post_blocks@[b as int].is_some() == pre_blocks@[b as int].is_some());
            }
        };
        lemma_read_set_sums_same_blocks(pre_blocks@, post_blocks@, copies_vals, borrows_vals, set);
    };
}

/// Frame lemma: [`read_sets_inv_fields`] is preserved by any in-place `store.blocks` mutation
/// that keeps every live block's `paged.map(|p| p.set)`, `refs`, and `region_spec()` unchanged.
pub(crate) proof fn lemma_read_sets_inv_blocks_same_set(
    pre_blocks: Vec<Option<Block>>,
    post_blocks: Vec<Option<Block>>,
    copies: DenseMap<(QueueId, RequestId), Vec<Copy>>,
    borrows: DenseMap<(u64, ClientId, OwnerId), Vec<BlockId>>,
    held_ends: Vec<HeldEnd>,
    ledgers: DenseMap<LedgerId, super::arena::Arenas>,
    imported_sources: DenseMap<ImportSourceKey, BlockId>,
    read_sets: ReadSets,
)
    requires
        read_sets_inv_fields(
            pre_blocks,
            copies,
            borrows,
            held_ends,
            ledgers,
            imported_sources,
            read_sets,
        ),
        post_blocks@.len() == pre_blocks@.len(),
        forall|b: int| 0 <= b < pre_blocks@.len() ==> {
            &&& (#[trigger] post_blocks@[b]).is_some() == pre_blocks@[b].is_some()
            &&& (pre_blocks@[b].is_some() ==> {
                &&& post_blocks@[b].unwrap().paged.is_some()
                    == pre_blocks@[b].unwrap().paged.is_some()
                &&& (pre_blocks@[b].unwrap().paged.is_some() ==>
                    post_blocks@[b].unwrap().paged.unwrap().set
                        == pre_blocks@[b].unwrap().paged.unwrap().set)
                &&& post_blocks@[b].unwrap().refs == pre_blocks@[b].unwrap().refs
                &&& post_blocks@[b].unwrap().region_spec() == pre_blocks@[b].unwrap().region_spec()
            })
        },
    ensures
        read_sets_inv_fields(
            post_blocks,
            copies,
            borrows,
            held_ends,
            ledgers,
            imported_sources,
            read_sets,
        ),
{
    reveal(read_sets_inv_fields);
    reveal(unheld_imported_sound);
    assert(unheld_imported_sound(post_blocks@, imported_sources, read_sets.unheld_imported)) by {
        assert forall|k: ImportSourceKey|
            #[trigger] imported_sources.dom_spec().contains(k)
        implies {
            let bid = imported_sources.map_view()[k];
            ((bid as int) < post_blocks@.len()
                && post_blocks@[bid as int].is_some()
                && post_blocks@[bid as int].unwrap().refs == 1)
                ==> unheld_imported_has(
                    read_sets.unheld_imported,
                    (k.client, post_blocks@[bid as int].unwrap().region_spec()),
                    k,
                )
        } by {
            let bid = imported_sources.map_view()[k];
            if (bid as int) < post_blocks@.len() && post_blocks@[bid as int].is_some() {
                assert(pre_blocks@[bid as int].is_some());
                assert(post_blocks@[bid as int].unwrap().refs == pre_blocks@[bid as int].unwrap().refs);
                assert(post_blocks@[bid as int].unwrap().region_spec()
                    == pre_blocks@[bid as int].unwrap().region_spec());
            }
        };
    };
    lemma_read_sets_inv_blocks_same_set_imp(
        pre_blocks,
        post_blocks,
        copies,
        borrows,
        held_ends,
        ledgers,
        imported_sources,
        read_sets,
        read_sets,
    );
}

/// Frame lemma: [`read_sets_inv_fields`] is preserved when `store.blocks` allocates or reclaims a
/// single slot `id` that holds zero copy, borrow, and imported-source references (`seq_sum == 0`).
pub(crate) proof fn lemma_read_sets_inv_blocks_unreferenced(
    pre_blocks: Vec<Option<Block>>,
    post_blocks: Vec<Option<Block>>,
    id: BlockId,
    copies: DenseMap<(QueueId, RequestId), Vec<Copy>>,
    borrows: DenseMap<(u64, ClientId, OwnerId), Vec<BlockId>>,
    held_ends: Vec<HeldEnd>,
    ledgers: DenseMap<LedgerId, super::arena::Arenas>,
    imported_sources: DenseMap<ImportSourceKey, BlockId>,
    read_sets: ReadSets,
)
    requires
        read_sets_inv_fields(
            pre_blocks,
            copies,
            borrows,
            held_ends,
            ledgers,
            imported_sources,
            read_sets,
        ),
        forall|b: BlockId| b != id ==> {
            &&& ((b as int) < post_blocks@.len() <==> (b as int) < pre_blocks@.len())
            &&& ((b as int) < pre_blocks@.len() ==> post_blocks@[b as int] == pre_blocks@[b as int])
        },
        seq_sum(copies.vals_spec(), f_copy_list_refs(id)) == 0,
        seq_sum(borrows.vals_spec(), f_vec_bid_refs(id)) == 0,
        imported_sources.wf(),
        seq_sum(imported_sources.vals_spec(), f_bid_count(id)) == 0,
    ensures
        read_sets_inv_fields(
            post_blocks,
            copies,
            borrows,
            held_ends,
            ledgers,
            imported_sources,
            read_sets,
        ),
{
    reveal(read_sets_inv_fields);
    reveal(read_sets_sound);
    reveal(held_ends_sound);
    reveal(unheld_imported_sound);
    let copies_vals = copies.vals_spec();
    let borrows_vals = borrows.vals_spec();
    assert forall|set: BlockId| {
        &&& seq_sum(copies_vals, f_copy_list_read_set_count(post_blocks@, set))
            == seq_sum(copies_vals, f_copy_list_read_set_count(pre_blocks@, set))
        &&& seq_sum(borrows_vals, f_bid_list_set_count(post_blocks@, set))
            == seq_sum(borrows_vals, f_bid_list_set_count(pre_blocks@, set))
    } by {
        assert forall|i: int| 0 <= i < copies_vals.len() implies
            f_copy_list_read_set_count(post_blocks@, set)(#[trigger] copies_vals[i])
                == f_copy_list_read_set_count(pre_blocks@, set)(copies_vals[i])
        by {
            lemma_seq_sum_at(copies_vals, i, f_copy_list_refs(id));
            let cs = copies_vals[i]@;
            assert(copy_list_refs(cs, id) == 0);
            assert forall|c: int| 0 <= c < cs.len() implies
                f_copy_read_set_count(post_blocks@, set)(#[trigger] cs[c])
                    == f_copy_read_set_count(pre_blocks@, set)(cs[c])
            by {
                lemma_seq_sum_at(cs, c, f_copy_refs(id));
                let reads = cs[c].reads@;
                assert(bid_seq_count(reads, id) == 0);
                assert forall|r: int| 0 <= r < reads.len() implies
                    f_block_set_weight(post_blocks@, set)(#[trigger] reads[r])
                        == f_block_set_weight(pre_blocks@, set)(reads[r])
                by {
                    lemma_seq_sum_at(reads, r, f_bid_count(id));
                    assert(reads[r] != id);
                };
                lemma_seq_sum_ext(
                    reads,
                    f_block_set_weight(post_blocks@, set),
                    f_block_set_weight(pre_blocks@, set),
                );
            };
            lemma_seq_sum_ext(
                cs,
                f_copy_read_set_count(post_blocks@, set),
                f_copy_read_set_count(pre_blocks@, set),
            );
        };
        lemma_seq_sum_ext(
            copies_vals,
            f_copy_list_read_set_count(post_blocks@, set),
            f_copy_list_read_set_count(pre_blocks@, set),
        );
        assert forall|i: int| 0 <= i < borrows_vals.len() implies
            f_bid_list_set_count(post_blocks@, set)(#[trigger] borrows_vals[i])
                == f_bid_list_set_count(pre_blocks@, set)(borrows_vals[i])
        by {
            lemma_seq_sum_at(borrows_vals, i, f_vec_bid_refs(id));
            let list = borrows_vals[i]@;
            assert(bid_seq_count(list, id) == 0);
            assert forall|r: int| 0 <= r < list.len() implies
                f_block_set_weight(post_blocks@, set)(#[trigger] list[r])
                    == f_block_set_weight(pre_blocks@, set)(list[r])
            by {
                lemma_seq_sum_at(list, r, f_bid_count(id));
                assert(list[r] != id);
            };
            lemma_seq_sum_ext(
                list,
                f_block_set_weight(post_blocks@, set),
                f_block_set_weight(pre_blocks@, set),
            );
        };
        lemma_seq_sum_ext(
            borrows_vals,
            f_bid_list_set_count(post_blocks@, set),
            f_bid_list_set_count(pre_blocks@, set),
        );
    };
    imported_sources.lemma_wf_lens();
    assert forall|k: ImportSourceKey|
        #[trigger] imported_sources.dom_spec().contains(k)
    implies {
        let bid = imported_sources.map_view()[k];
        ((bid as int) < post_blocks@.len()
            && post_blocks@[bid as int].is_some()
            && post_blocks@[bid as int].unwrap().refs == 1)
            ==> unheld_imported_has(
                read_sets.unheld_imported,
                (k.client, post_blocks@[bid as int].unwrap().region_spec()),
                k,
            )
    } by {
        let bid = imported_sources.map_view()[k];
        let j = choose|j: int|
            0 <= j < imported_sources.keys_spec().len() && imported_sources.keys_spec()[j] == k;
        imported_sources.lemma_map_view_at(j);
        lemma_seq_sum_at(imported_sources.vals_spec(), j, f_bid_count(id));
        assert(bid != id);
    };
}

/// Extracts [`unheld_imported_map_wf`] from [`read_sets_inv_fields`] without revealing the full
/// opaque invariant in large callers such as `reclaim_with`.
pub(crate) proof fn lemma_read_sets_inv_unheld_wf(
    blocks: Vec<Option<Block>>,
    copies: DenseMap<(QueueId, RequestId), Vec<Copy>>,
    borrows: DenseMap<(u64, ClientId, OwnerId), Vec<BlockId>>,
    held_ends: Vec<HeldEnd>,
    ledgers: DenseMap<LedgerId, super::arena::Arenas>,
    imported_sources: DenseMap<ImportSourceKey, BlockId>,
    read_sets: ReadSets,
)
    requires
        read_sets_inv_fields(
            blocks,
            copies,
            borrows,
            held_ends,
            ledgers,
            imported_sources,
            read_sets,
        ),
    ensures
        unheld_imported_map_wf(read_sets.unheld_imported),
{
    reveal(read_sets_inv_fields);
    reveal(unheld_imported_sound);
}

/// Frame lemma for `BufferPool::reclaim_with` (`refs > 1` branch): re-establishes
/// [`read_sets_inv_fields`] after decrementing `blocks[id].refs` from `refs` to `refs - 1` and
/// indexing `id` in `read_sets.unheld_imported` when `refs == 2` and `id` is in `imported_by_block`.
pub(crate) proof fn lemma_read_sets_inv_reclaim_dec(
    pre_blocks: Vec<Option<Block>>,
    post_blocks: Vec<Option<Block>>,
    id: BlockId,
    refs: u32,
    copies: DenseMap<(QueueId, RequestId), Vec<Copy>>,
    borrows: DenseMap<(u64, ClientId, OwnerId), Vec<BlockId>>,
    held_ends: Vec<HeldEnd>,
    ledgers: DenseMap<LedgerId, super::arena::Arenas>,
    imported_sources: DenseMap<ImportSourceKey, BlockId>,
    imported_by_block: DenseMap<BlockId, ImportSourceKey>,
    pre_read_sets: ReadSets,
    post_read_sets: ReadSets,
)
    requires
        read_sets_inv_fields(
            pre_blocks,
            copies,
            borrows,
            held_ends,
            ledgers,
            imported_sources,
            pre_read_sets,
        ),
        imported_by_block_wf(imported_sources.map_view(), imported_by_block),
        refs > 1,
        (id as int) < pre_blocks@.len(),
        pre_blocks@[id as int].is_some(),
        post_blocks@.len() == pre_blocks@.len(),
        forall|b: int| 0 <= b < post_blocks@.len() && b != id as int ==>
            post_blocks@[b] == pre_blocks@[b],
        post_blocks@[id as int].is_some(),
        post_blocks@[id as int].unwrap().refs == refs - 1,
        post_blocks@[id as int].unwrap().paged == pre_blocks@[id as int].unwrap().paged,
        post_blocks@[id as int].unwrap().runs@ == pre_blocks@[id as int].unwrap().runs@,
        post_read_sets.copy_counts == pre_read_sets.copy_counts,
        post_read_sets.copy_overflowed == pre_read_sets.copy_overflowed,
        post_read_sets.borrow_counts == pre_read_sets.borrow_counts,
        post_read_sets.borrow_overflowed == pre_read_sets.borrow_overflowed,
        post_read_sets.held_end_sets == pre_read_sets.held_end_sets,
        post_read_sets.held_ends_recheck == pre_read_sets.held_ends_recheck,
        unheld_imported_map_wf(post_read_sets.unheld_imported),
        forall|bk2: (ClientId, u8), k2: ImportSourceKey|
            #[trigger] unheld_imported_has(pre_read_sets.unheld_imported, bk2, k2)
                ==> unheld_imported_has(post_read_sets.unheld_imported, bk2, k2),
        (refs == 2 && imported_by_block.dom_spec().contains(id)) ==> {
            let k = imported_by_block.map_view()[id];
            unheld_imported_has(
                post_read_sets.unheld_imported,
                (k.client, post_blocks@[id as int].unwrap().region_spec()),
                k,
            )
        },
    ensures
        read_sets_inv_fields(
            post_blocks,
            copies,
            borrows,
            held_ends,
            ledgers,
            imported_sources,
            post_read_sets,
        ),
{
    reveal(read_sets_inv_fields);
    reveal(unheld_imported_sound);
    reveal(imported_by_block_wf);
    assert(unheld_imported_sound(
        post_blocks@,
        imported_sources,
        post_read_sets.unheld_imported,
    )) by {
        assert forall|k2: ImportSourceKey|
            #[trigger] imported_sources.dom_spec().contains(k2)
        implies {
            let b2 = imported_sources.map_view()[k2];
            ((b2 as int) < post_blocks@.len()
                && post_blocks@[b2 as int].is_some()
                && post_blocks@[b2 as int].unwrap().refs == 1)
                ==> unheld_imported_has(
                    post_read_sets.unheld_imported,
                    (k2.client, post_blocks@[b2 as int].unwrap().region_spec()),
                    k2,
                )
        } by {
            let b2 = imported_sources.map_view()[k2];
            if (b2 as int) < post_blocks@.len()
                && post_blocks@[b2 as int].is_some()
                && post_blocks@[b2 as int].unwrap().refs == 1
            {
                if b2 == id {
                    assert(refs == 2);
                    assert(imported_by_block.dom_spec().contains(id));
                    assert(imported_by_block.map_view()[id] == k2);
                } else {
                    assert(post_blocks@[b2 as int] == pre_blocks@[b2 as int]);
                    assert(unheld_imported_has(
                        pre_read_sets.unheld_imported,
                        (k2.client, pre_blocks@[b2 as int].unwrap().region_spec()),
                        k2,
                    ));
                }
            }
        };
    };
    lemma_read_sets_inv_blocks_same_set_imp(
        pre_blocks,
        post_blocks,
        copies,
        borrows,
        held_ends,
        ledgers,
        imported_sources,
        pre_read_sets,
        post_read_sets,
    );
}

/// Frame lemma: [`read_sets_inv_fields`] is preserved whenever `ledgers` preserves
/// `spec_flight_set` for every flight already in flight before the update.
pub(crate) proof fn lemma_held_ends_sound_ledgers_preserved(
    blocks: Vec<Option<Block>>,
    copies: DenseMap<(QueueId, RequestId), Vec<Copy>>,
    borrows: DenseMap<(u64, ClientId, OwnerId), Vec<BlockId>>,
    held_ends: Vec<HeldEnd>,
    pre_ledgers: DenseMap<LedgerId, super::arena::Arenas>,
    post_ledgers: DenseMap<LedgerId, super::arena::Arenas>,
    imported_sources: DenseMap<ImportSourceKey, BlockId>,
    read_sets: ReadSets,
)
    requires
        read_sets_inv_fields(
            blocks,
            copies,
            borrows,
            held_ends,
            pre_ledgers,
            imported_sources,
            read_sets,
        ),
        forall|q: LedgerId, id: u64|
            pre_ledgers.dom_spec().contains(q)
                && (#[trigger] pre_ledgers.map_view()[q].spec_flight_set(id)).is_some()
                ==> post_ledgers.dom_spec().contains(q)
                    && post_ledgers.map_view()[q].spec_flight_set(id)
                        == pre_ledgers.map_view()[q].spec_flight_set(id),
    ensures
        read_sets_inv_fields(
            blocks,
            copies,
            borrows,
            held_ends,
            post_ledgers,
            imported_sources,
            read_sets,
        ),
{
    reveal(read_sets_inv_fields);
    reveal(held_ends_sound);
    let pre_map = pre_ledgers.map_view();
    let post_map = post_ledgers.map_view();
    if !read_sets.held_ends_recheck {
        assert forall|i: int| 0 <= i < held_ends@.len() implies {
            let e = #[trigger] held_ends@[i];
            &&& post_map.dom().contains(e.ledger)
            &&& match post_map[e.ledger].spec_flight_set(e.id) {
                Some(set) => {
                    &&& read_sets.held_end_sets.dom_spec().contains(set)
                    &&& (seq_sum(copies.vals_spec(), f_copy_list_read_set_count(blocks@, set)) > 0
                        || seq_sum(borrows.vals_spec(), f_bid_list_set_count(blocks@, set)) > 0)
                }
                None => false,
            }
        } by {
            let e = held_ends@[i];
            assert(pre_map.dom().contains(e.ledger));
            assert(pre_map[e.ledger].spec_flight_set(e.id).is_some());
            assert(post_map.dom().contains(e.ledger));
            assert(post_map[e.ledger].spec_flight_set(e.id) == pre_map[e.ledger].spec_flight_set(e.id));
        };
    }
}

/// Adds every paged block's page set in `list` to the incremental read-set refcount index `map`,
/// setting `*overflowed = true` if a count would exceed `u64::MAX`.
pub(crate) fn read_set_map_add_bids(
    blocks: &Vec<Option<Block>>,
    list: &Vec<BlockId>,
    map: &mut DenseMap<BlockId, u64>,
    overflowed: &mut bool,
)
    requires
        old(map).wf(),
        read_set_map_pos(*old(map)),
    ensures
        final(map).wf(),
        read_set_map_pos(*final(map)),
        *old(overflowed) ==> *final(overflowed),
        !(*final(overflowed)) ==> forall|s: BlockId|
            #[trigger] read_set_map_count(*final(map), s)
                == read_set_map_count(*old(map), s) + bid_list_set_count(blocks@, list@, s),
{
    if *overflowed {
        return;
    }
    let mut i: usize = 0;
    while i < list.len()
        invariant
            map.wf(),
            read_set_map_pos(*map),
            !*overflowed,
            0 <= i <= list@.len(),
            forall|s: BlockId|
                #[trigger] read_set_map_count(*map, s)
                    == read_set_map_count(*old(map), s)
                        + bid_list_set_count(blocks@, list@.subrange(0, i as int), s),
        decreases list@.len() - i,
    {
        let bid = list[i];
        let ghost pre_map = *map;
        let ghost mut added: Option<BlockId> = None;
        if bid < blocks.len() {
            if let Some(blk) = &blocks[bid] {
                if let Some(paged) = &blk.paged {
                    let set = paged.set;
                    let cur = match map.get(&set) {
                        Some(v) => *v,
                        None => 0u64,
                    };
                    if cur == u64::MAX {
                        *overflowed = true;
                        return;
                    }
                    let _ = map.insert(set, cur + 1);
                    proof {
                        added = Some(set);
                    }
                }
            }
        }
        proof {
            reveal(read_set_map_pos);
            let sub_pre = list@.subrange(0, i as int);
            let sub_post = list@.subrange(0, i as int + 1);
            assert(sub_post =~= sub_pre.push(list@[i as int]));
            assert forall|s: BlockId|
                #[trigger] read_set_map_count(*map, s)
                    == read_set_map_count(*old(map), s) + bid_list_set_count(blocks@, sub_post, s)
            by {
                lemma_seq_sum_push(sub_pre, list@[i as int], f_block_set_weight(blocks@, s));
                assert(read_set_map_count(pre_map, s)
                    == read_set_map_count(*old(map), s) + bid_list_set_count(blocks@, sub_pre, s));
                match added {
                    Some(set) => {
                        if s == set {
                            assert(BufferPool::block_has_set(blocks@, list@[i as int], s));
                            assert(read_set_map_count(*map, s) == read_set_map_count(pre_map, s) + 1);
                        } else {
                            assert(!BufferPool::block_has_set(blocks@, list@[i as int], s));
                            assert(read_set_map_count(*map, s) == read_set_map_count(pre_map, s));
                        }
                    }
                    None => {
                        assert(!BufferPool::block_has_set(blocks@, list@[i as int], s));
                        assert(*map == pre_map);
                    }
                }
            };
        }
        i = i + 1;
    }
    proof {
        assert(list@.subrange(0, list@.len() as int) =~= list@);
    }
}

/// Subtracts every paged block's page set in `list` from `map`, setting `*held_ends_recheck = true`
/// if `overflowed` is set or if any page set tracked in `held_end_sets` drops to count 0.
pub(crate) fn read_set_map_sub_bids(
    blocks: &Vec<Option<Block>>,
    list: &Vec<BlockId>,
    map: &mut DenseMap<BlockId, u64>,
    overflowed: bool,
    held_end_sets: &DenseMap<BlockId, ()>,
    held_ends_recheck: &mut bool,
)
    requires
        old(map).wf(),
        read_set_map_pos(*old(map)),
        held_end_sets.wf(),
        !overflowed ==> forall|s: BlockId|
            #[trigger] read_set_map_count(*old(map), s) >= bid_list_set_count(blocks@, list@, s),
    ensures
        final(map).wf(),
        read_set_map_pos(*final(map)),
        !overflowed ==> forall|s: BlockId|
            #[trigger] read_set_map_count(*final(map), s) + bid_list_set_count(blocks@, list@, s)
                == read_set_map_count(*old(map), s),
        *old(held_ends_recheck) ==> *final(held_ends_recheck),
        !(*final(held_ends_recheck)) ==> (
            !overflowed
            && forall|s: BlockId|
                #[trigger] held_end_sets.dom_spec().contains(s)
                    && read_set_map_count(*final(map), s) == 0
                    ==> read_set_map_count(*old(map), s) == 0
        ),
{
    if overflowed {
        *held_ends_recheck = true;
        return;
    }
    let mut i: usize = 0;
    while i < list.len()
        invariant
            map.wf(),
            read_set_map_pos(*map),
            held_end_sets.wf(),
            !overflowed,
            0 <= i <= list@.len(),
            forall|s: BlockId|
                #[trigger] read_set_map_count(*old(map), s) >= bid_list_set_count(blocks@, list@, s),
            forall|s: BlockId|
                #[trigger] read_set_map_count(*map, s)
                    + bid_list_set_count(blocks@, list@.subrange(0, i as int), s)
                    == read_set_map_count(*old(map), s),
            *old(held_ends_recheck) ==> *held_ends_recheck,
            !(*held_ends_recheck) ==> forall|s: BlockId|
                #[trigger] held_end_sets.dom_spec().contains(s)
                    && read_set_map_count(*map, s) == 0
                    ==> read_set_map_count(*old(map), s) == 0,
        decreases list@.len() - i,
    {
        let bid = list[i];
        let ghost pre_map = *map;
        let ghost mut removed_set: Option<BlockId> = None;
        if bid < blocks.len() {
            if let Some(blk) = &blocks[bid] {
                if let Some(paged) = &blk.paged {
                    let set = paged.set;
                    proof {
                        reveal(read_set_map_pos);
                        let sub_pre = list@.subrange(0, i as int);
                        let sub_rem = list@.subrange(i as int, list@.len() as int);
                        assert(list@ =~= sub_pre + sub_rem);
                        lemma_seq_sum_concat(sub_pre, sub_rem, f_block_set_weight(blocks@, set));
                        lemma_seq_sum_at(sub_rem, 0, f_block_set_weight(blocks@, set));
                        assert(sub_rem[0] == bid);
                        assert(BufferPool::block_has_set(blocks@, bid, set));
                        assert(read_set_map_count(pre_map, set) >= 1);
                        assert(pre_map.dom_spec().contains(set));
                    }
                    let cur = match map.get(&set) {
                        Some(v) => *v,
                        None => 0u64,
                    };
                    if cur > 1 {
                        let _ = map.insert(set, cur - 1);
                    } else {
                        let _ = map.remove(&set);
                        if held_end_sets.contains_key(&set) {
                            *held_ends_recheck = true;
                        }
                    }
                    proof {
                        removed_set = Some(set);
                    }
                }
            }
        }
        proof {
            reveal(read_set_map_pos);
            let sub_pre = list@.subrange(0, i as int);
            let sub_post = list@.subrange(0, i as int + 1);
            assert(sub_post =~= sub_pre.push(list@[i as int]));
            assert forall|s: BlockId|
                #[trigger] read_set_map_count(*map, s) + bid_list_set_count(blocks@, sub_post, s)
                    == read_set_map_count(*old(map), s)
            by {
                lemma_seq_sum_push(sub_pre, list@[i as int], f_block_set_weight(blocks@, s));
                assert(read_set_map_count(pre_map, s) + bid_list_set_count(blocks@, sub_pre, s)
                    == read_set_map_count(*old(map), s));
                match removed_set {
                    Some(set) => {
                        if s == set {
                            assert(BufferPool::block_has_set(blocks@, list@[i as int], s));
                            assert(read_set_map_count(*map, s) + 1 == read_set_map_count(pre_map, s));
                        } else {
                            assert(!BufferPool::block_has_set(blocks@, list@[i as int], s));
                            assert(read_set_map_count(*map, s) == read_set_map_count(pre_map, s));
                        }
                    }
                    None => {
                        assert(!BufferPool::block_has_set(blocks@, list@[i as int], s));
                        assert(*map == pre_map);
                    }
                }
            };
        }
        i = i + 1;
    }
    proof {
        assert(list@.subrange(0, list@.len() as int) =~= list@);
    }
}

/// Adds every copy's `reads` page sets in `copies` to `map`.
pub(crate) fn read_set_map_add_copies(
    blocks: &Vec<Option<Block>>,
    copies: &Vec<Copy>,
    map: &mut DenseMap<BlockId, u64>,
    overflowed: &mut bool,
)
    requires
        old(map).wf(),
        read_set_map_pos(*old(map)),
    ensures
        final(map).wf(),
        read_set_map_pos(*final(map)),
        *old(overflowed) ==> *final(overflowed),
        !(*final(overflowed)) ==> forall|s: BlockId|
            #[trigger] read_set_map_count(*final(map), s)
                == read_set_map_count(*old(map), s) + copy_list_read_set_count(blocks@, copies@, s),
{
    if *overflowed {
        return;
    }
    let mut c: usize = 0;
    while c < copies.len()
        invariant
            map.wf(),
            read_set_map_pos(*map),
            !*overflowed,
            0 <= c <= copies@.len(),
            forall|s: BlockId|
                #[trigger] read_set_map_count(*map, s)
                    == read_set_map_count(*old(map), s)
                        + copy_list_read_set_count(blocks@, copies@.subrange(0, c as int), s),
        decreases copies@.len() - c,
    {
        let ghost pre_map = *map;
        read_set_map_add_bids(blocks, &copies[c].reads, map, overflowed);
        if *overflowed {
            return;
        }
        proof {
            let sub_pre = copies@.subrange(0, c as int);
            let sub_post = copies@.subrange(0, c as int + 1);
            assert(sub_post =~= sub_pre.push(copies@[c as int]));
            assert forall|s: BlockId|
                #[trigger] read_set_map_count(*map, s)
                    == read_set_map_count(*old(map), s)
                        + copy_list_read_set_count(blocks@, sub_post, s)
            by {
                lemma_seq_sum_push(sub_pre, copies@[c as int], f_copy_read_set_count(blocks@, s));
                assert(read_set_map_count(pre_map, s)
                    == read_set_map_count(*old(map), s)
                        + copy_list_read_set_count(blocks@, sub_pre, s));
            };
        }
        c = c + 1;
    }
    proof {
        assert(copies@.subrange(0, copies@.len() as int) =~= copies@);
    }
}

/// Subtracts every copy's `reads` page sets in `copies` from `map`.
pub(crate) fn read_set_map_sub_copies(
    blocks: &Vec<Option<Block>>,
    copies: &Vec<Copy>,
    map: &mut DenseMap<BlockId, u64>,
    overflowed: bool,
    held_end_sets: &DenseMap<BlockId, ()>,
    held_ends_recheck: &mut bool,
)
    requires
        old(map).wf(),
        read_set_map_pos(*old(map)),
        held_end_sets.wf(),
        !overflowed ==> forall|s: BlockId|
            #[trigger] read_set_map_count(*old(map), s)
                >= copy_list_read_set_count(blocks@, copies@, s),
    ensures
        final(map).wf(),
        read_set_map_pos(*final(map)),
        !overflowed ==> forall|s: BlockId|
            #[trigger] read_set_map_count(*final(map), s)
                + copy_list_read_set_count(blocks@, copies@, s)
                == read_set_map_count(*old(map), s),
        *old(held_ends_recheck) ==> *final(held_ends_recheck),
        !(*final(held_ends_recheck)) ==> (
            !overflowed
            && forall|s: BlockId|
                #[trigger] held_end_sets.dom_spec().contains(s)
                    && read_set_map_count(*final(map), s) == 0
                    ==> read_set_map_count(*old(map), s) == 0
        ),
{
    if overflowed {
        *held_ends_recheck = true;
        return;
    }
    let mut c: usize = 0;
    while c < copies.len()
        invariant
            map.wf(),
            read_set_map_pos(*map),
            held_end_sets.wf(),
            !overflowed,
            0 <= c <= copies@.len(),
            forall|s: BlockId|
                #[trigger] read_set_map_count(*old(map), s)
                    >= copy_list_read_set_count(blocks@, copies@, s),
            forall|s: BlockId|
                #[trigger] read_set_map_count(*map, s)
                    + copy_list_read_set_count(blocks@, copies@.subrange(0, c as int), s)
                    == read_set_map_count(*old(map), s),
            *old(held_ends_recheck) ==> *held_ends_recheck,
            !(*held_ends_recheck) ==> forall|s: BlockId|
                #[trigger] held_end_sets.dom_spec().contains(s)
                    && read_set_map_count(*map, s) == 0
                    ==> read_set_map_count(*old(map), s) == 0,
        decreases copies@.len() - c,
    {
        let ghost pre_map = *map;
        proof {
            let sub_pre = copies@.subrange(0, c as int);
            let sub_rem = copies@.subrange(c as int, copies@.len() as int);
            assert(copies@ =~= sub_pre + sub_rem);
            assert forall|s: BlockId|
                #[trigger] read_set_map_count(pre_map, s)
                    >= bid_list_set_count(blocks@, copies@[c as int].reads@, s)
            by {
                lemma_seq_sum_concat(sub_pre, sub_rem, f_copy_read_set_count(blocks@, s));
                lemma_seq_sum_at(sub_rem, 0, f_copy_read_set_count(blocks@, s));
                assert(sub_rem[0] == copies@[c as int]);
                assert(read_set_map_count(pre_map, s)
                    + copy_list_read_set_count(blocks@, sub_pre, s)
                    == read_set_map_count(*old(map), s));
            };
        }
        read_set_map_sub_bids(
            blocks,
            &copies[c].reads,
            map,
            overflowed,
            held_end_sets,
            held_ends_recheck,
        );
        proof {
            let sub_pre = copies@.subrange(0, c as int);
            let sub_post = copies@.subrange(0, c as int + 1);
            assert(sub_post =~= sub_pre.push(copies@[c as int]));
            assert forall|s: BlockId|
                #[trigger] read_set_map_count(*map, s)
                    + copy_list_read_set_count(blocks@, sub_post, s)
                    == read_set_map_count(*old(map), s)
            by {
                lemma_seq_sum_push(sub_pre, copies@[c as int], f_copy_read_set_count(blocks@, s));
                assert(read_set_map_count(pre_map, s)
                    + copy_list_read_set_count(blocks@, sub_pre, s)
                    == read_set_map_count(*old(map), s));
            };
        }
        c = c + 1;
    }
    proof {
        assert(copies@.subrange(0, copies@.len() as int) =~= copies@);
    }
}

/// Helper lemma for [`BufferPool::copies_pop_first`]: re-establishes [`read_sets_sound`] and
/// [`held_ends_sound`] after popping the leading copy from task `cidx` and subtracting its reads
/// from `copy_read_sets`.
pub(crate) proof fn lemma_copies_pop_first_read_sets(
    blocks: Seq<Option<Block>>,
    pre_copies_vals: Seq<Vec<Copy>>,
    post_copies_vals: Seq<Vec<Copy>>,
    cidx: int,
    copy: Copy,
    new_list: Vec<Copy>,
    pre_read_sets: DenseMap<BlockId, u64>,
    post_read_sets: DenseMap<BlockId, u64>,
    overflowed: bool,
    borrows_vals: Seq<Vec<BlockId>>,
    borrow_read_sets: DenseMap<BlockId, u64>,
    borrow_overflowed: bool,
    held_ends: Seq<HeldEnd>,
    held_end_sets: DenseMap<BlockId, ()>,
    pre_recheck: bool,
    post_recheck: bool,
    ledgers: Map<LedgerId, super::arena::Arenas>,
)
    requires
        0 <= cidx < pre_copies_vals.len(),
        pre_copies_vals[cidx]@.len() > 0,
        pre_copies_vals[cidx]@[0] == copy,
        new_list@ =~= pre_copies_vals[cidx]@.remove(0),
        post_copies_vals =~= pre_copies_vals.update(cidx, new_list),
        post_read_sets.wf(),
        read_set_map_pos(post_read_sets),
        read_sets_sound(
            blocks,
            pre_copies_vals,
            pre_read_sets,
            overflowed,
            borrows_vals,
            borrow_read_sets,
            borrow_overflowed,
        ),
        held_ends_sound(
            held_ends,
            held_end_sets,
            pre_recheck,
            ledgers,
            blocks,
            pre_copies_vals,
            borrows_vals,
        ),
        !overflowed ==> forall|s: BlockId|
            #[trigger] read_set_map_count(post_read_sets, s)
                + bid_list_set_count(blocks, copy.reads@, s)
                == read_set_map_count(pre_read_sets, s),
        pre_recheck ==> post_recheck,
        !post_recheck ==> (
            !overflowed
            && forall|s: BlockId|
                #[trigger] held_end_sets.dom_spec().contains(s)
                    && read_set_map_count(post_read_sets, s) == 0
                    ==> read_set_map_count(pre_read_sets, s) == 0
        ),
    ensures
        read_sets_sound(
            blocks,
            post_copies_vals,
            post_read_sets,
            overflowed,
            borrows_vals,
            borrow_read_sets,
            borrow_overflowed,
        ),
        held_ends_sound(
            held_ends,
            held_end_sets,
            post_recheck,
            ledgers,
            blocks,
            post_copies_vals,
            borrows_vals,
        ),
{
    reveal(read_sets_sound);
    reveal(held_ends_sound);
    let pre_list = pre_copies_vals[cidx]@;
    assert forall|set: BlockId|
        seq_sum(post_copies_vals, f_copy_list_read_set_count(blocks, set))
            + copy_read_set_count(blocks, copy, set)
            == seq_sum(pre_copies_vals, f_copy_list_read_set_count(blocks, set))
    by {
        lemma_seq_sum_remove(pre_list, 0, f_copy_read_set_count(blocks, set));
        assert(pre_list.remove(0) =~= new_list@);
        assert(pre_list[0] == copy);
        assert(copy_list_read_set_count(blocks, new_list@, set)
            + copy_read_set_count(blocks, copy, set)
            == copy_list_read_set_count(blocks, pre_list, set));
        lemma_seq_sum_update(
            pre_copies_vals,
            cidx,
            new_list,
            f_copy_list_read_set_count(blocks, set),
        );
    };
    if !overflowed {
        assert forall|set: BlockId|
            #[trigger] read_set_map_count(post_read_sets, set)
                == seq_sum(post_copies_vals, f_copy_list_read_set_count(blocks, set))
        by {
            assert(read_set_map_count(pre_read_sets, set)
                == seq_sum(pre_copies_vals, f_copy_list_read_set_count(blocks, set)));
        };
    }
    if !post_recheck {
        assert(!pre_recheck && !overflowed);
        assert forall|i: int| 0 <= i < held_ends.len() implies {
            let e = #[trigger] held_ends[i];
            &&& ledgers.dom().contains(e.ledger)
            &&& match ledgers[e.ledger].spec_flight_set(e.id) {
                Some(set) => {
                    &&& held_end_sets.dom_spec().contains(set)
                    &&& (seq_sum(post_copies_vals, f_copy_list_read_set_count(blocks, set)) > 0
                        || seq_sum(borrows_vals, f_bid_list_set_count(blocks, set)) > 0)
                }
                None => false,
            }
        } by {
            let e = held_ends[i];
            if let Some(set) = ledgers[e.ledger].spec_flight_set(e.id) {
                assert(held_end_sets.dom_spec().contains(set));
                if seq_sum(pre_copies_vals, f_copy_list_read_set_count(blocks, set)) > 0 {
                    assert(read_set_map_count(pre_read_sets, set) > 0);
                    assert(read_set_map_count(post_read_sets, set) > 0);
                }
            }
        };
    }
}

} // verus!
