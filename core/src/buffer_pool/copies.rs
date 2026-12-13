//! The copies a worker runs: `Clone`, `Load`, `Store` to the host, `Save`
//! and `Restore`, and the `Finish` that ends each.
//!
//! The handler allocates the destination and responds with `Copy` with the runs to
//! read and to write. The copy holds what it reads and what it writes until
//! its `Finish` takes effect, which is when the `completed` of the copy's
//! group has reached the stamp of the `Finish`: the worker has then ended
//! the batch the copy ran with.

use vstd::prelude::*;

#[cfg(verus_keep_ghost)]
use crate::collections::{
    lemma_seq_sum_at, lemma_seq_sum_concat, lemma_seq_sum_le, lemma_seq_sum_push,
    lemma_seq_sum_zero, seq_sum,
};
use crate::key::Key;
use crate::storage::{Cause, Completion, GroupId, Medium, OwnerId, Page, RequestId, Stamps};

#[cfg(verus_keep_ghost)]
use super::ImportSourceKey;
use super::util::{bytes32_eq, div_ceil_u64, medium_eq, sat_add_u32};
use super::{
    BlockId, BufferPool, ClientId, Copy, Deferred, Encoding, Held, Memories, QueueId, Taken,
    Target, Validity,
};
#[cfg(verus_keep_ghost)]
use super::{
    bid_seq_count, block_roles_ok_fields, copies_valid_mem_wf, copy_is_priv_write,
    copy_list_priv_write_refs, copy_list_refs, copy_list_slot_write_refs, copy_priv_write_refs,
    copy_refs, copy_slot_write_refs, f_bid_count, f_copy_list_priv_write_refs,
    f_copy_list_slot_write_refs, f_copy_priv_write_refs, f_copy_refs, f_copy_slot_write_refs,
    f_device_refs, f_entry_device_refs, f_entry_host_refs, f_entry_refs, f_group_commit_refs,
    f_owner_priv_refs, f_owner_refs, f_owner_shared_refs, f_owner_slot_refs, fill_copies_cache_wf,
    held_at, held_dec, held_eq, keeps_pending_commits, lemma_bid_seq_count_suffix_step,
    lemma_copy_list_refs_reverse, lemma_copy_list_write_refs_reverse,
    lemma_roles_ok_drop_ghost_priv,
};

verus! {

/// One key planned for `load`: `(key, cached_host_block, optional_existing_device_block_to_fill)`.
type LoadSource = (Key, BlockId, Option<BlockId>);

/// Planned `load` sources paired with the host/target encoding pair (if any key was planned).
type LoadPlan = (Vec<LoadSource>, Option<(Encoding, Option<Encoding>)>);

/// One key planned for `store`: `(key, device_id, host_region, units, fill_host_or_none, write_parts, class)`.
type StoreSource = (Key, BlockId, u8, u32, Option<BlockId>, Memories, u8);

/// Weight function counting `None` fill entries in `load`'s `sources` list.
#[cfg(verus_keep_ghost)]
spec fn f_is_none_fill() -> spec_fn((Key, BlockId, Option<BlockId>)) -> nat {
    |x: (Key, BlockId, Option<BlockId>)| if x.2.is_none() { 1nat } else { 0nat }
}

/// Number of `None` fill entries in `sources`.
#[cfg(verus_keep_ghost)]
spec fn count_none_fills(s: Seq<(Key, BlockId, Option<BlockId>)>) -> nat {
    seq_sum(s, f_is_none_fill())
}

/// Per-copy cache/storage readiness invariant maintained across [`BufferPool::finished`]'s drain
/// loop so `finish_one_copy` preconditions remain available at default Verus rlimit.
#[cfg(verus_keep_ghost)]
spec fn finished_copy_ready(
    c: Copy,
    cache_vals: Seq<super::Entry>,
    blocks: Seq<Option<super::Block>>,
) -> bool {
    &&& (c.fill ==> match c.to {
        Target::Owner { key: Some(_), .. } =>
            seq_sum(cache_vals, f_entry_device_refs(c.write)) == 1,
        Target::Entry { remote: false, .. } =>
            seq_sum(cache_vals, f_entry_host_refs(c.write)) == 1,
        Target::Memory { .. } => true,
        _ => false,
    })
    &&& match c.to {
        Target::Owner { key, .. } => c.memory.0 != 0
            && (key.is_some() && !c.fill ==> (c.write as int) < blocks.len()
                && blocks[c.write as int].is_some()
                && blocks[c.write as int].unwrap().has_storage_spec()),
        _ => true,
    }
}

/// Preserves the remaining copies' P5 visibility and [`finished_copy_ready`] invariants across one
/// `finish_one_copy` + `drop_copy` iteration of [`BufferPool::finished`]. Isolated in a standalone
/// lemma so `finished` verifies at default Verus rlimit.
#[cfg(verus_keep_ghost)]
proof fn lemma_finished_preserve_remaining(
    pre_copies: Seq<Copy>,
    copies: Seq<Copy>,
    cp: Copy,
    client: ClientId,
    pre_iter_cache: Seq<super::Entry>,
    pre_drop_cache: Seq<super::Entry>,
    post_cache: Seq<super::Entry>,
    pre_iter_blocks: Seq<Option<super::Block>>,
    pre_drop_blocks: Seq<Option<super::Block>>,
    post_blocks: Seq<Option<super::Block>>,
    pre_iter_map: Map<Key, super::Entry>,
    pre_drop_map: Map<Key, super::Entry>,
    post_map: Map<Key, super::Entry>,
    sessions_map: Map<ClientId, u64>,
    pre_iter_gh: spec_fn(BlockId) -> nat,
    pre_drop_gh: spec_fn(BlockId) -> nat,
    post_gh: spec_fn(BlockId) -> nat,
    pre_iter_gp: spec_fn(BlockId) -> nat,
    pre_iter_gc: spec_fn(BlockId) -> nat,
    pre_iter_owners: Seq<super::Owner>,
    pre_iter_groups: Seq<super::Group>,
    pre_iter_holds: Seq<Vec<BlockId>>,
    pre_iter_copies: Seq<Vec<Copy>>,
    pre_iter_imported: Seq<BlockId>,
    orig_gh: spec_fn(BlockId) -> nat,
)
    requires
        pre_copies.len() == copies.len() + 1,
        pre_copies.drop_last() == copies,
        pre_copies.last() == cp,
        forall|b: BlockId| #[trigger] held_at(pre_iter_gh, b) == held_at(orig_gh, b) + copy_list_refs(pre_copies, b),
        forall|b: BlockId| #[trigger] held_at(pre_drop_gh, b) == held_at(pre_iter_gh, b),
        forall|b: BlockId| #[trigger] held_at(post_gh, b) == held_at(orig_gh, b) + copy_list_refs(copies, b),
        forall|b: BlockId| #[trigger] block_roles_ok_fields(
            pre_iter_cache,
            pre_iter_owners,
            pre_iter_groups,
            pre_iter_holds,
            pre_iter_copies,
            pre_iter_imported,
            pre_iter_gh,
            pre_iter_gp,
            pre_iter_gc,
            b,
        ),
        copy_is_priv_write(cp) ==> held_at(pre_iter_gp, cp.write) == 1,
        forall|b: BlockId| (b != cp.write || !copy_is_priv_write(cp)) ==> #[trigger] super::device_copies_kept(
            pre_iter_map,
            pre_drop_map,
            b,
        ),
        forall|b: BlockId| #[trigger] super::device_copies_kept(pre_drop_map, post_map, b),
        forall|b: BlockId| #[trigger] held_at(pre_drop_gh, b) >= 1 ==> {
            &&& (b as int) < pre_drop_blocks.len()
            &&& pre_drop_blocks[b as int].is_some()
            &&& pre_iter_blocks[b as int].is_some()
            &&& pre_drop_blocks[b as int].unwrap().runs@ == pre_iter_blocks[b as int].unwrap().runs@
            &&& pre_drop_blocks[b as int].unwrap().paged == pre_iter_blocks[b as int].unwrap().paged
            &&& ((b != cp.write || cp.fill || !copy_is_priv_write(cp)) ==> {
                &&& seq_sum(pre_drop_cache, f_entry_device_refs(b)) == seq_sum(pre_iter_cache, f_entry_device_refs(b))
                &&& seq_sum(pre_drop_cache, f_entry_host_refs(b)) == seq_sum(pre_iter_cache, f_entry_host_refs(b))
            })
        },
        forall|b: BlockId| #[trigger] held_at(post_gh, b) >= 1 ==> {
            &&& (b as int) < post_blocks.len()
            &&& post_blocks[b as int].is_some()
            &&& pre_drop_blocks[b as int].is_some()
            &&& post_blocks[b as int].unwrap().runs@ == pre_drop_blocks[b as int].unwrap().runs@
            &&& post_blocks[b as int].unwrap().paged == pre_drop_blocks[b as int].unwrap().paged
            &&& seq_sum(post_cache, f_entry_device_refs(b)) == seq_sum(pre_drop_cache, f_entry_device_refs(b))
            &&& seq_sum(post_cache, f_entry_host_refs(b)) == seq_sum(pre_drop_cache, f_entry_host_refs(b))
        },
        forall|k: int| 0 <= k < pre_copies.len() && super::is_load_fill(#[trigger] pre_copies[k])
            ==> super::block_seen_map(pre_iter_map, sessions_map, pre_copies[k].write, client),
        forall|k: int| 0 <= k < pre_copies.len() ==> finished_copy_ready(
            #[trigger] pre_copies[k],
            pre_iter_cache,
            pre_iter_blocks,
        ),
    ensures
        forall|k: int| 0 <= k < copies.len() && super::is_load_fill(#[trigger] copies[k])
            ==> super::block_seen_map(post_map, sessions_map, copies[k].write, client),
        forall|k: int| 0 <= k < copies.len() ==> finished_copy_ready(
            #[trigger] copies[k],
            post_cache,
            post_blocks,
        ),
{
    assert forall|k: int| 0 <= k < copies.len() && super::is_load_fill(#[trigger] copies[k])
    implies super::block_seen_map(post_map, sessions_map, copies[k].write, client)
    by {
        let c = copies[k];
        assert(pre_copies[k] == c);
        if c.write == cp.write && copy_is_priv_write(cp) {
            assert(block_roles_ok_fields(
                pre_iter_cache,
                pre_iter_owners,
                pre_iter_groups,
                pre_iter_holds,
                pre_iter_copies,
                pre_iter_imported,
                pre_iter_gh,
                pre_iter_gp,
                pre_iter_gc,
                cp.write,
            ));
        }
        super::lemma_kept_trans(pre_iter_map, pre_drop_map, post_map, c.write);
        super::lemma_seen_kept(pre_iter_map, post_map, sessions_map, c.write, client);
    };
    assert forall|k: int| 0 <= k < copies.len() implies finished_copy_ready(
        #[trigger] copies[k],
        post_cache,
        post_blocks,
    ) by {
        let c = copies[k];
        assert(pre_copies[k] == c);
        lemma_seq_sum_at(copies, k, f_copy_refs(c.write));
        lemma_seq_sum_push(copies, cp, f_copy_refs(c.write));
        assert(held_at(post_gh, c.write) >= 1);
        assert(held_at(pre_drop_gh, c.write) >= 1);
        assert(held_at(pre_iter_gh, c.write) >= 1);
        assert(seq_sum(post_cache, f_entry_device_refs(c.write))
            == seq_sum(pre_drop_cache, f_entry_device_refs(c.write)));
        assert(seq_sum(post_cache, f_entry_host_refs(c.write))
            == seq_sum(pre_drop_cache, f_entry_host_refs(c.write)));
        assert(post_blocks[c.write as int].is_some());
        assert(post_blocks[c.write as int].unwrap().runs@
            == pre_drop_blocks[c.write as int].unwrap().runs@);
        assert(post_blocks[c.write as int].unwrap().paged
            == pre_drop_blocks[c.write as int].unwrap().paged);
        assert(pre_drop_blocks[c.write as int].unwrap().runs@
            == pre_iter_blocks[c.write as int].unwrap().runs@);
        assert(pre_drop_blocks[c.write as int].unwrap().paged
            == pre_iter_blocks[c.write as int].unwrap().paged);
        if c.fill && c.write == cp.write {
            if !cp.fill && copy_is_priv_write(cp) {
                assert(block_roles_ok_fields(
                    pre_iter_cache,
                    pre_iter_owners,
                    pre_iter_groups,
                    pre_iter_holds,
                    pre_iter_copies,
                    pre_iter_imported,
                    pre_iter_gh,
                    pre_iter_gp,
                    pre_iter_gc,
                    cp.write,
                ));
            }
        }
    };
}

/// A block the cache names has no private or deferred-commit role, so each worker copy that
/// reads only cached blocks meets `hold_copies`'s condition on the blocks worker copies read.
#[cfg(verus_keep_ghost)]
proof fn lemma_cached_reads_unowned(pool: BufferPool, copies: Seq<Copy>)
    requires
        pool.inv(),
        forall|ci: int, ri: int|
            #![trigger copies[ci].reads@[ri]]
            0 <= ci < copies.len() && 0 <= ri < copies[ci].reads@.len()
            ==> seq_sum(pool.store.cache.vals_spec(), f_entry_device_refs(copies[ci].reads@[ri]))
                + seq_sum(pool.store.cache.vals_spec(), f_entry_host_refs(copies[ci].reads@[ri])) > 0,
    ensures
        forall|ci: int, ri: int|
            #![trigger copies[ci].reads@[ri]]
            0 <= ci < copies.len()
                && super::is_worker_copy(copies[ci])
                && 0 <= ri < copies[ci].reads@.len()
            ==> {
                let b = copies[ci].reads@[ri];
                &&& seq_sum(pool.workload.owners.vals_spec(), super::f_owner_priv_refs(b)) == 0
                &&& seq_sum(pool.workload.copies.vals_spec(), super::f_copy_list_priv_write_refs(b)) == 0
                &&& held_at(pool._ghost_priv@, b) == 0
                &&& seq_sum(pool.workload.groups.vals_spec(), super::f_group_commit_refs(b)) == 0
                &&& held_at(pool._ghost_commit@, b) == 0
            },
{
    assert forall|ci: int, ri: int|
        #![trigger copies[ci].reads@[ri]]
        0 <= ci < copies.len()
            && super::is_worker_copy(copies[ci])
            && 0 <= ri < copies[ci].reads@.len()
    implies {
        let b = copies[ci].reads@[ri];
        &&& seq_sum(pool.workload.owners.vals_spec(), super::f_owner_priv_refs(b)) == 0
        &&& seq_sum(pool.workload.copies.vals_spec(), super::f_copy_list_priv_write_refs(b)) == 0
        &&& held_at(pool._ghost_priv@, b) == 0
        &&& seq_sum(pool.workload.groups.vals_spec(), super::f_group_commit_refs(b)) == 0
        &&& held_at(pool._ghost_commit@, b) == 0
    } by {
        assert(block_roles_ok_fields(
            pool.store.cache.vals_spec(),
            pool.workload.owners.vals_spec(),
            pool.workload.groups.vals_spec(),
            pool.store.holds.vals_spec(),
            pool.workload.copies.vals_spec(),
            pool.handoffs.imported_sources.vals_spec(),
            pool._ghost_held@,
            pool._ghost_priv@,
            pool._ghost_commit@,
            copies[ci].reads@[ri],
        ));
    };
}

/// A block the cache names has no private role, so a fill that writes a cached block meets
/// `hold_copies`'s condition on the blocks fills write.
#[cfg(verus_keep_ghost)]
proof fn lemma_cached_fills_unowned(pool: BufferPool, copies: Seq<Copy>)
    requires
        pool.inv(),
        forall|ci: int| 0 <= ci < copies.len() && (#[trigger] copies[ci]).fill
            ==> seq_sum(pool.store.cache.vals_spec(), f_entry_device_refs(copies[ci].write))
                + seq_sum(pool.store.cache.vals_spec(), f_entry_host_refs(copies[ci].write)) > 0,
    ensures
        forall|ci: int| 0 <= ci < copies.len() && (#[trigger] copies[ci]).fill ==> {
            let b = copies[ci].write;
            &&& seq_sum(pool.workload.copies.vals_spec(), super::f_copy_list_priv_write_refs(b)) == 0
            &&& held_at(pool._ghost_priv@, b) == 0
        },
{
    assert forall|ci: int| 0 <= ci < copies.len() && (#[trigger] copies[ci]).fill implies {
        let b = copies[ci].write;
        &&& seq_sum(pool.workload.copies.vals_spec(), super::f_copy_list_priv_write_refs(b)) == 0
        &&& held_at(pool._ghost_priv@, b) == 0
    } by {
        assert(block_roles_ok_fields(
            pool.store.cache.vals_spec(),
            pool.workload.owners.vals_spec(),
            pool.workload.groups.vals_spec(),
            pool.store.holds.vals_spec(),
            pool.workload.copies.vals_spec(),
            pool.handoffs.imported_sources.vals_spec(),
            pool._ghost_held@,
            pool._ghost_priv@,
            pool._ghost_commit@,
            copies[ci].write,
        ));
    };
}

impl BufferPool {
    /// Records the copies the request `task` started. Each holds what it
    /// reads and what it writes until it ends, and what it writes for a
    /// target that exists, in place of no content others read, is private
    /// by it.
    pub(crate) fn hold_copies(&mut self, task: (QueueId, RequestId), copies: Vec<Copy>)
        requires
            old(self).inv(),
            !old(self).workload.copies.dom_spec().contains(task),
            forall|b: BlockId| #[trigger] held_at(old(self)._ghost_held@, b) >= copy_list_refs(copies@, b),
            forall|b: BlockId| #[trigger] held_at(old(self)._ghost_priv@, b)
                >= copy_list_priv_write_refs(copies@, b),
            forall|b: BlockId| #[trigger] (held_at(old(self)._ghost_priv@, b)
                - copy_list_priv_write_refs(copies@, b)) + copy_list_refs(copies@, b)
                <= held_at(old(self)._ghost_held@, b),
            forall|b: BlockId| #[trigger] held_at(old(self)._ghost_commit@, b) + copy_list_refs(copies@, b)
                <= held_at(old(self)._ghost_held@, b),
            forall|b: BlockId| #[trigger] copy_list_slot_write_refs(copies@, b) > 0 ==> (
                copy_list_slot_write_refs(copies@, b) == 1
                && seq_sum(old(self).workload.copies.vals_spec(), f_copy_list_slot_write_refs(b)) == 0
                && seq_sum(old(self).store.cache.vals_spec(), f_entry_device_refs(b)) == 0
                && seq_sum(old(self).store.cache.vals_spec(), f_entry_host_refs(b)) == 0
                && seq_sum(old(self).workload.owners.vals_spec(), f_owner_shared_refs(b)) == 0
                && seq_sum(old(self).workload.owners.vals_spec(), f_owner_priv_refs(b)) == 0
                && seq_sum(old(self).workload.copies.vals_spec(), f_copy_list_priv_write_refs(b)) == 0
                && held_at(old(self)._ghost_priv@, b) == 0
                && seq_sum(old(self).workload.groups.vals_spec(), f_group_commit_refs(b)) == 0
                && held_at(old(self)._ghost_commit@, b) == 0
                && seq_sum(old(self).handoffs.imported_sources.vals_spec(), f_bid_count(b)) == 0
            ),
            forall|ci: int| 0 <= ci < copies@.len() ==> match (#[trigger] copies@[ci]).to {
                Target::Slot { owner } => !copies@[ci].fill && (
                    forall|c2: ClientId, o2: OwnerId|
                        #![trigger old(self).workload.owners.map_view()[(c2, o2)]]
                        old(self).workload.owners.dom_spec().contains((c2, o2))
                            && old(self).workload.owners.map_view()[(c2, o2)].slot == copies@[ci].write
                            ==> c2 == task.0.0 && o2 == owner
                ),
                _ => true,
            },
            forall|ci: int| 0 <= ci < copies@.len() && (#[trigger] copies@[ci]).fill ==> match copies@[ci].to {
                Target::Owner { key: Some(_), .. } =>
                    seq_sum(old(self).store.cache.vals_spec(), f_entry_device_refs(copies@[ci].write)) == 1,
                Target::Entry { remote: false, .. } =>
                    seq_sum(old(self).store.cache.vals_spec(), f_entry_host_refs(copies@[ci].write)) == 1
                        && forall|k: int| 0 <= k < copies@.len()
                            ==> (#[trigger] copies@[k]).deadline.is_none(),
                Target::Memory { .. } => true,
                _ => false,
            },
            forall|ci: int| 0 <= ci < copies@.len() ==> match (#[trigger] copies@[ci]).to {
                Target::Owner { key, .. } => copies@[ci].memory.0 != 0
                    && (key.is_some() && !copies@[ci].fill ==> (copies@[ci].write as int) < old(self).store.blocks@.len()
                        && old(self).store.blocks@[copies@[ci].write as int].is_some()
                        && old(self).store.blocks@[copies@[ci].write as int].unwrap().has_storage_spec()),
                Target::Import { .. } => (copies@[ci].write as int) < old(self).store.blocks@.len()
                    && old(self).store.blocks@[copies@[ci].write as int].is_some()
                    && old(self).store.blocks@[copies@[ci].write as int].unwrap().valid.nonempty_spec()
                    && old(self).store.blocks@[copies@[ci].write as int].unwrap().has_storage_spec(),
                _ => true,
            },
            super::copy_list_fill_disjoint(copies@),
            // Every load fill has no deadline and the task's session sees the block it fills (P5).
            forall|ci: int| 0 <= ci < copies@.len() && super::is_load_fill(#[trigger] copies@[ci])
                ==> copies@[ci].deadline.is_none() && super::block_seen_map(
                    old(self).store.cache.map_view(),
                    old(self).topology.sessions.map_view(),
                    copies@[ci].write,
                    task.0.0,
                ),
            forall|i: int, k: (QueueId, RequestId), j: int|
                #![trigger copies@[i], old(self).workload.copies.map_view()[k]@[j]]
                0 <= i < copies@.len()
                    && old(self).workload.copies.dom_spec().contains(k)
                    && k != task
                    && 0 <= j < old(self).workload.copies.map_view()[k]@.len()
                ==> super::copy_fill_disjoint_pair(copies@[i], old(self).workload.copies.map_view()[k]@[j]),
            forall|ci: int, ri: int|
                #![trigger copies@[ci].reads@[ri]]
                0 <= ci < copies@.len()
                    && super::is_worker_copy(copies@[ci])
                    && 0 <= ri < copies@[ci].reads@.len()
                ==> {
                    let b = copies@[ci].reads@[ri];
                    &&& seq_sum(old(self).workload.owners.vals_spec(), super::f_owner_priv_refs(b)) == 0
                    &&& seq_sum(old(self).workload.copies.vals_spec(), super::f_copy_list_priv_write_refs(b)) == 0
                    &&& held_at(old(self)._ghost_priv@, b) == 0
                    &&& seq_sum(old(self).workload.groups.vals_spec(), super::f_group_commit_refs(b)) == 0
                    &&& held_at(old(self)._ghost_commit@, b) == 0
                },
            forall|ci: int| 0 <= ci < copies@.len() && match (#[trigger] copies@[ci]).to {
                Target::Entry { remote: true, .. } => !copies@[ci].fill,
                _ => false,
            } ==> {
                let b = copies@[ci].write;
                &&& seq_sum(old(self).workload.copies.vals_spec(), super::f_copy_list_priv_write_refs(b)) == 0
                &&& held_at(old(self)._ghost_priv@, b) == 0
            },
            forall|ci: int| 0 <= ci < copies@.len() && (#[trigger] copies@[ci]).fill ==> {
                let b = copies@[ci].write;
                &&& seq_sum(old(self).workload.copies.vals_spec(), super::f_copy_list_priv_write_refs(b)) == 0
                &&& held_at(old(self)._ghost_priv@, b) == 0
            },
            forall|ci: int| 0 <= ci < copies@.len() && super::is_worker_copy(#[trigger] copies@[ci]) ==> {
                &&& old(self).topology.sessions.dom_spec().contains(task.0.0)
                &&& !old(self).handoffs.imports.dom_spec().contains(task)
                &&& forall|k: int| 0 <= k < copies@.len() ==> (#[trigger] copies@[k]).deadline.is_none()
            },
        ensures
            final(self).inv(),
            forall|b: BlockId| #[trigger] held_at(final(self)._ghost_held@, b) + copy_list_refs(copies@, b)
                == held_at(old(self)._ghost_held@, b),
            forall|b: BlockId| #[trigger] held_at(final(self)._ghost_priv@, b)
                + copy_list_priv_write_refs(copies@, b) == held_at(old(self)._ghost_priv@, b),
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            keeps_pending_commits(*old(self), *final(self)),
            super::keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@.len() == old(self).topology.regions@.len(),
            final(self).topology.sessions == old(self).topology.sessions,
            final(self).workload.groups == old(self).workload.groups,
            final(self).workload.owners == old(self).workload.owners,
            final(self).store.cache == old(self).store.cache,
            final(self).handoffs.imported_sources == old(self).handoffs.imported_sources,
            final(self).handoffs.borrows == old(self).handoffs.borrows,
            final(self).paging.placing == old(self).paging.placing,
            final(self).store.blocks@.len() == old(self).store.blocks@.len(),
            forall|b: int| 0 <= b < final(self).store.blocks@.len() ==> {
                &&& final(self).store.blocks@[b].is_some() == old(self).store.blocks@[b].is_some()
                &&& (old(self).store.blocks@[b].is_some() ==> {
                    &&& final(self).store.blocks@[b].unwrap().valid == old(self).store.blocks@[b].unwrap().valid
                    &&& final(self).store.blocks@[b].unwrap().runs@ == old(self).store.blocks@[b].unwrap().runs@
                    &&& final(self).store.blocks@[b].unwrap().paged == old(self).store.blocks@[b].unwrap().paged
                })
            },
            final(self).workload.copies.map_view() =~= old(self).workload.copies.map_view().insert(task, copies),
    {
        let client = task.0.0;
        let mut i: usize = 0;
        while i < copies.len()
            invariant
                self.inv(),
                self._ghost_held@ == old(self)._ghost_held@,
                self._ghost_priv@ == old(self)._ghost_priv@,
                self._ghost_commit@ == old(self)._ghost_commit@,
                super::keeps_outputs(*old(self), *self),
                self.workload.now == old(self).workload.now,
                self.topology.regions@.len() == old(self).topology.regions@.len(),
                self.workload.groups == old(self).workload.groups,
                self.workload.owners == old(self).workload.owners,
                self.store.cache == old(self).store.cache,
                self.workload.copies == old(self).workload.copies,
                self.topology.sessions == old(self).topology.sessions,
                self.handoffs.imports == old(self).handoffs.imports,
                self.handoffs.imported_sources == old(self).handoffs.imported_sources,
                self.handoffs.borrows == old(self).handoffs.borrows,
                self.paging.placing == old(self).paging.placing,
                self.store.blocks@.len() == old(self).store.blocks@.len(),
                forall|b: int| 0 <= b < self.store.blocks@.len() ==> {
                    &&& self.store.blocks@[b].is_some() == old(self).store.blocks@[b].is_some()
                    &&& (old(self).store.blocks@[b].is_some() ==> {
                        &&& self.store.blocks@[b].unwrap().valid == old(self).store.blocks@[b].unwrap().valid
                        &&& self.store.blocks@[b].unwrap().runs@ == old(self).store.blocks@[b].unwrap().runs@
                        &&& self.store.blocks@[b].unwrap().paged == old(self).store.blocks@[b].unwrap().paged
                    })
                },
                0 <= i <= copies@.len(),
            decreases copies@.len() - i,
        {
            if self.live(client, &copies[i]) {
                self.own_block(copies[i].write);
            }
            i = i + 1;
        }
        proof {
            assert forall|b: BlockId| #[trigger] super::copy_list_worker_read_refs(copies@, b) > 0 implies (
                seq_sum(self.workload.owners.vals_spec(), super::f_owner_priv_refs(b)) == 0
                && seq_sum(self.workload.copies.vals_spec(), super::f_copy_list_priv_write_refs(b)) == 0
                && held_at(self._ghost_priv@, b) == 0
                && seq_sum(self.workload.groups.vals_spec(), super::f_group_commit_refs(b)) == 0
                && held_at(self._ghost_commit@, b) == 0
            ) by {
                crate::collections::lemma_seq_sum_pos(copies@, super::f_copy_worker_read_refs(b));
                let ci = choose|ci: int| 0 <= ci < copies@.len() && super::copy_worker_read_refs(copies@[ci], b) > 0;
                assert(super::is_worker_copy(copies@[ci]));
                crate::collections::lemma_seq_sum_pos(copies@[ci].reads@, f_bid_count(b));
                let ri = choose|ri: int| 0 <= ri < copies@[ci].reads@.len() && f_bid_count(b)(copies@[ci].reads@[ri]) > 0;
                assert(copies@[ci].reads@[ri] == b);
            };
            assert forall|b: BlockId| #[trigger] super::copy_list_put_write_refs(copies@, b) > 0 implies (
                seq_sum(self.workload.copies.vals_spec(), super::f_copy_list_priv_write_refs(b)) == 0
                && held_at(self._ghost_priv@, b) == 0
            ) by {
                crate::collections::lemma_seq_sum_pos(copies@, super::f_copy_put_write_refs(b));
                let ci = choose|ci: int| 0 <= ci < copies@.len() && super::copy_put_write_refs(copies@[ci], b) > 0;
                assert(copies@[ci].write == b);
            };
            assert forall|b: BlockId| #[trigger] super::copy_list_fill_write_refs(copies@, b) > 0 implies (
                seq_sum(self.workload.copies.vals_spec(), super::f_copy_list_priv_write_refs(b)) == 0
                && held_at(self._ghost_priv@, b) == 0
            ) by {
                crate::collections::lemma_seq_sum_pos(copies@, super::f_copy_fill_write_refs(b));
                let ci = choose|ci: int| 0 <= ci < copies@.len() && super::copy_fill_write_refs(copies@[ci], b) > 0;
                assert(copies@[ci].fill && copies@[ci].write == b);
            };
        }
        self.copies_insert(task, copies);
    }

    /// A copy of the session `client` ended: it lets go of what it read and
    /// what it wrote.
    pub(crate) fn drop_copy(&mut self, client: ClientId, copy: Copy)
        requires
            old(self).inv(),
            forall|b: BlockId| #[trigger] held_at(old(self)._ghost_held@, b) >= copy_refs(copy, b),
            forall|b: BlockId|
                (if copy_is_priv_write(copy) && b == copy.write {
                    if held_at(old(self)._ghost_priv@, b) >= 1 {
                        (held_at(old(self)._ghost_priv@, b) - 1) as nat
                    } else {
                        0nat
                    }
                } else {
                    held_at(old(self)._ghost_priv@, b)
                }) + copy_refs(copy, b) <= held_at(old(self)._ghost_held@, b),
            forall|b: BlockId| #[trigger] held_at(old(self)._ghost_commit@, b) + copy_refs(copy, b)
                <= held_at(old(self)._ghost_held@, b),
        ensures
            forall|b: BlockId| #[trigger] super::device_copies_kept(old(self).store.cache.map_view(), final(self).store.cache.map_view(), b),
            final(self).topology.sessions == old(self).topology.sessions,
            final(self).handoffs.imports == old(self).handoffs.imports,
            final(self).inv(),
            forall|b: BlockId| #[trigger] held_at(final(self)._ghost_held@, b) + copy_refs(copy, b)
                == held_at(old(self)._ghost_held@, b),
            held_eq(
                final(self)._ghost_priv@,
                if copy_is_priv_write(copy) {
                    held_dec(old(self)._ghost_priv@, copy.write, 1)
                } else {
                    old(self)._ghost_priv@
                },
            ),
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            keeps_pending_commits(*old(self), *final(self)),
            super::keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@.len() == old(self).topology.regions@.len(),
            super::regions_units_le(old(self).topology.regions@, final(self).topology.regions@),
            final(self).workload.groups == old(self).workload.groups,
            final(self).workload.owners == old(self).workload.owners,
            final(self).workload.copies == old(self).workload.copies,
            final(self).handoffs.borrows == old(self).handoffs.borrows,
            final(self).paging.placing == old(self).paging.placing,
            final(self).topology.sessions == old(self).topology.sessions,
            super::blocks_runs_monotone_free(old(self).store.blocks@, final(self).store.blocks@),
            final(self).store.blocks@.len() == old(self).store.blocks@.len(),
            forall|b: BlockId| #[trigger] held_at(final(self)._ghost_held@, b) >= 1 ==> {
                &&& (b as int) < final(self).store.blocks@.len()
                &&& final(self).store.blocks@[b as int].is_some()
                &&& old(self).store.blocks@[b as int].is_some()
                &&& final(self).store.blocks@[b as int].unwrap().valid == old(self).store.blocks@[b as int].unwrap().valid
                &&& final(self).store.blocks@[b as int].unwrap().runs@ == old(self).store.blocks@[b as int].unwrap().runs@
                &&& final(self).store.blocks@[b as int].unwrap().paged == old(self).store.blocks@[b as int].unwrap().paged
                &&& seq_sum(final(self).store.cache.vals_spec(), f_entry_device_refs(b))
                    == seq_sum(old(self).store.cache.vals_spec(), f_entry_device_refs(b))
                &&& seq_sum(final(self).store.cache.vals_spec(), f_entry_host_refs(b))
                    == seq_sum(old(self).store.cache.vals_spec(), f_entry_host_refs(b))
            },
    {
        proof {
            // The cache so far keeps every copy it had.
            super::lemma_kept_refl(self.store.cache.map_view());
        }
        if self.live(client, &copy) {
            self.disown_block(copy.write);
        }
        proof {
            if copy_is_priv_write(copy) {
                let pre_gp = self._ghost_priv@;
                self._ghost_priv = Ghost(held_dec(pre_gp, copy.write, 1));
                lemma_roles_ok_drop_ghost_priv(
                    self.store.cache.vals_spec(),
                    self.workload.owners.vals_spec(),
                    self.workload.groups.vals_spec(),
                    self.store.holds.vals_spec(),
                    self.workload.copies.vals_spec(),
                    self.handoffs.imported_sources.vals_spec(),
                    self._ghost_held@,
                    pre_gp,
                    self._ghost_commit@,
                    copy.write,
                );
            }
            assert forall|b: BlockId| #[trigger] held_at(self._ghost_held@, b) >= 1 implies {
                &&& (b as int) < self.store.blocks@.len()
                &&& self.store.blocks@[b as int].is_some()
                &&& old(self).store.blocks@[b as int].is_some()
                &&& self.store.blocks@[b as int].unwrap().valid == old(self).store.blocks@[b as int].unwrap().valid
                &&& self.store.blocks@[b as int].unwrap().runs@ == old(self).store.blocks@[b as int].unwrap().runs@
                &&& self.store.blocks@[b as int].unwrap().paged == old(self).store.blocks@[b as int].unwrap().paged
                &&& seq_sum(self.store.cache.vals_spec(), f_entry_device_refs(b))
                    == seq_sum(old(self).store.cache.vals_spec(), f_entry_device_refs(b))
                &&& seq_sum(self.store.cache.vals_spec(), f_entry_host_refs(b))
                    == seq_sum(old(self).store.cache.vals_spec(), f_entry_host_refs(b))
            } by {
                self.lemma_held_is_live(b);
                old(self).lemma_held_is_live(b);
            };
        }
        let ghost pre_gh = self._ghost_held@;
        let ghost target_gp = self._ghost_priv@;
        let mut r: usize = 0;
        while r < copy.reads.len()
            invariant
                self.topology.sessions == old(self).topology.sessions,
                self.handoffs.imports == old(self).handoffs.imports,
                self.inv(),
                forall|b: BlockId| #[trigger] super::device_copies_kept(old(self).store.cache.map_view(), self.store.cache.map_view(), b),
                self._ghost_priv@ == target_gp,
                self._ghost_commit@ == old(self)._ghost_commit@,
                keeps_pending_commits(*old(self), *self),
                super::keeps_outputs(*old(self), *self),
                self.workload.now == old(self).workload.now,
                self.topology.regions@.len() == old(self).topology.regions@.len(),
                super::regions_units_le(old(self).topology.regions@, self.topology.regions@),
                self.workload.groups == old(self).workload.groups,
                self.workload.owners == old(self).workload.owners,
                self.workload.copies == old(self).workload.copies,
                self.handoffs.borrows == old(self).handoffs.borrows,
                self.paging.placing == old(self).paging.placing,
                self.topology.sessions == old(self).topology.sessions,
                super::blocks_runs_monotone_free(old(self).store.blocks@, self.store.blocks@),
                self.store.blocks@.len() == old(self).store.blocks@.len(),
                0 <= r <= copy.reads@.len(),
                pre_gh == old(self)._ghost_held@,
                forall|b: BlockId| #[trigger] held_at(pre_gh, b) >= copy_refs(copy, b),
                forall|b: BlockId| #[trigger] held_at(self._ghost_priv@, b) + copy_refs(copy, b)
                    <= held_at(pre_gh, b),
                forall|b: BlockId| #[trigger] held_at(self._ghost_commit@, b) + copy_refs(copy, b)
                    <= held_at(pre_gh, b),
                forall|b: BlockId| #[trigger] held_at(self._ghost_held@, b)
                    + bid_seq_count(copy.reads@.subrange(0, r as int), b)
                    == held_at(pre_gh, b),
                forall|b: BlockId| #[trigger] held_at(self._ghost_held@, b) >= 1 ==> {
                    &&& (b as int) < self.store.blocks@.len()
                    &&& self.store.blocks@[b as int].is_some()
                    &&& old(self).store.blocks@[b as int].is_some()
                    &&& self.store.blocks@[b as int].unwrap().valid == old(self).store.blocks@[b as int].unwrap().valid
                    &&& self.store.blocks@[b as int].unwrap().runs@ == old(self).store.blocks@[b as int].unwrap().runs@
                    &&& self.store.blocks@[b as int].unwrap().paged == old(self).store.blocks@[b as int].unwrap().paged
                    &&& seq_sum(self.store.cache.vals_spec(), f_entry_device_refs(b))
                        == seq_sum(old(self).store.cache.vals_spec(), f_entry_device_refs(b))
                    &&& seq_sum(self.store.cache.vals_spec(), f_entry_host_refs(b))
                        == seq_sum(old(self).store.cache.vals_spec(), f_entry_host_refs(b))
                },
            decreases copy.reads@.len() - r,
        {
            proof {
                let bid_r = copy.reads@[r as int];
                assert(copy.reads@ =~= copy.reads@.subrange(0, r as int) + copy.reads@.subrange(r as int, copy.reads@.len() as int));
                lemma_seq_sum_concat(
                    copy.reads@.subrange(0, r as int),
                    copy.reads@.subrange(r as int, copy.reads@.len() as int),
                    f_bid_count(bid_r),
                );
                lemma_bid_seq_count_suffix_step(copy.reads@, r as int);
                assert(held_at(pre_gh, bid_r) >= copy_refs(copy, bid_r));
                assert(held_at(self._ghost_held@, bid_r) >= 1);
                assert(held_at(self._ghost_priv@, bid_r) < held_at(self._ghost_held@, bid_r));
                assert(held_at(self._ghost_commit@, bid_r) < held_at(self._ghost_held@, bid_r));
            }
            let ghost pre_step_gh = self._ghost_held@;
            let ghost pre_step_blocks = self.store.blocks@;
            let ghost pre_step_cache = self.store.cache.vals_spec();
            let ghost pre_step_map = self.store.cache.map_view();
            self.reclaim(copy.reads[r]);
            proof {
                super::lemma_kept_trans_all(old(self).store.cache.map_view(), pre_step_map, self.store.cache.map_view());
                assert(copy.reads@.subrange(0, r + 1).drop_last() =~= copy.reads@.subrange(0, r as int));
                assert(copy.reads@.subrange(0, r + 1).last() == copy.reads@[r as int]);
                assert forall|b: BlockId| #[trigger] held_at(self._ghost_held@, b)
                    + bid_seq_count(copy.reads@.subrange(0, r + 1), b)
                    == held_at(pre_gh, b)
                by {
                    lemma_seq_sum_push(copy.reads@.subrange(0, r as int), copy.reads@[r as int], f_bid_count(b));
                };
                assert forall|b: BlockId| #[trigger] held_at(self._ghost_held@, b) >= 1 implies {
                    &&& (b as int) < self.store.blocks@.len()
                    &&& self.store.blocks@[b as int].is_some()
                    &&& old(self).store.blocks@[b as int].is_some()
                    &&& self.store.blocks@[b as int].unwrap().valid == old(self).store.blocks@[b as int].unwrap().valid
                    &&& self.store.blocks@[b as int].unwrap().runs@ == old(self).store.blocks@[b as int].unwrap().runs@
                    &&& self.store.blocks@[b as int].unwrap().paged == old(self).store.blocks@[b as int].unwrap().paged
                    &&& seq_sum(self.store.cache.vals_spec(), f_entry_device_refs(b))
                        == seq_sum(old(self).store.cache.vals_spec(), f_entry_device_refs(b))
                    &&& seq_sum(self.store.cache.vals_spec(), f_entry_host_refs(b))
                        == seq_sum(old(self).store.cache.vals_spec(), f_entry_host_refs(b))
                } by {
                    assert(held_at(pre_step_gh, b) >= held_at(self._ghost_held@, b));
                    assert(held_at(pre_step_gh, b) >= 1);
                    assert(pre_step_blocks[b as int].is_some());
                    assert(pre_step_blocks[b as int].unwrap().valid == old(self).store.blocks@[b as int].unwrap().valid);
                    assert(seq_sum(pre_step_cache, f_entry_device_refs(b))
                        == seq_sum(old(self).store.cache.vals_spec(), f_entry_device_refs(b)));
                    assert(seq_sum(pre_step_cache, f_entry_host_refs(b))
                        == seq_sum(old(self).store.cache.vals_spec(), f_entry_host_refs(b)));
                };
            }
            r = r + 1;
        }
        let ghost pre_final_gh = self._ghost_held@;
        let ghost pre_final_blocks = self.store.blocks@;
        let ghost pre_final_cache = self.store.cache.vals_spec();
        let ghost pre_final_map = self.store.cache.map_view();
        proof {
            assert(copy.reads@.subrange(0, copy.reads@.len() as int) =~= copy.reads@);
            assert(held_at(self._ghost_held@, copy.write) >= 1);
            assert(held_at(self._ghost_priv@, copy.write) < held_at(self._ghost_held@, copy.write));
            assert(held_at(self._ghost_commit@, copy.write) < held_at(self._ghost_held@, copy.write));
        }
        self.reclaim(copy.write);
        proof {
            super::lemma_kept_trans_all(old(self).store.cache.map_view(), pre_final_map, self.store.cache.map_view());
            assert forall|b: BlockId| #[trigger] held_at(self._ghost_held@, b) >= 1 implies {
                &&& (b as int) < self.store.blocks@.len()
                &&& self.store.blocks@[b as int].is_some()
                &&& old(self).store.blocks@[b as int].is_some()
                &&& self.store.blocks@[b as int].unwrap().valid == old(self).store.blocks@[b as int].unwrap().valid
                &&& self.store.blocks@[b as int].unwrap().runs@ == old(self).store.blocks@[b as int].unwrap().runs@
                &&& self.store.blocks@[b as int].unwrap().paged == old(self).store.blocks@[b as int].unwrap().paged
                &&& seq_sum(self.store.cache.vals_spec(), f_entry_device_refs(b))
                    == seq_sum(old(self).store.cache.vals_spec(), f_entry_device_refs(b))
                &&& seq_sum(self.store.cache.vals_spec(), f_entry_host_refs(b))
                    == seq_sum(old(self).store.cache.vals_spec(), f_entry_host_refs(b))
            } by {
                assert(held_at(pre_final_gh, b) >= held_at(self._ghost_held@, b));
                assert(held_at(pre_final_gh, b) >= 1);
                assert(pre_final_blocks[b as int].is_some());
                assert(pre_final_blocks[b as int].unwrap().valid == old(self).store.blocks@[b as int].unwrap().valid);
                assert(seq_sum(pre_final_cache, f_entry_device_refs(b))
                    == seq_sum(old(self).store.cache.vals_spec(), f_entry_device_refs(b)));
                assert(seq_sum(pre_final_cache, f_entry_host_refs(b))
                    == seq_sum(old(self).store.cache.vals_spec(), f_entry_host_refs(b)));
            };
        }
    }

    /// Whether a copy reads or writes for the owner: one that writes for a
    /// position of its tables or for its slot, or reads its slot.
    pub(crate) fn copied(&self, client: ClientId, owner: OwnerId) -> (res: bool)
        requires
            self.inv(),
        ensures
            !res && self.workload.owners.dom_spec().contains((client, owner)) ==>
                forall|task: (QueueId, RequestId), j: int|
                    self.workload.copies.dom_spec().contains(task)
                        && task.0.0 == client
                        && 0 <= j < (#[trigger] self.workload.copies.map_view()[task])@.len()
                    ==> match (#[trigger] self.workload.copies.map_view()[task]@[j]).to {
                        Target::Slot { owner: t } => t.0 != owner.0,
                        _ => true,
                    },
    {
        let slot = match self.workload.owners_find(client, owner) {
            Some(idx) => self.workload.owners.val_at(idx).slot,
            None => return false,
        };
        let mut i: usize = 0;
        while i < self.workload.copies.len()
            invariant
                self.inv(),
                0 <= i <= self.workload.copies.keys_spec().len(),
                forall|a: int, b: int|
                    #![trigger self.workload.copies.vals_spec()[a]@[b]]
                    0 <= a < i && self.workload.copies.keys_spec()[a].0.0 == client
                        && 0 <= b < self.workload.copies.vals_spec()[a]@.len()
                    ==> match self.workload.copies.vals_spec()[a]@[b].to {
                        Target::Slot { owner: t } => t.0 != owner.0,
                        _ => true,
                    },
            decreases self.workload.copies.keys_spec().len() - i,
        {
            if self.workload.copies.key_at(i).0.0 == client {
                let list = self.workload.copies.val_at(i);
                let mut j: usize = 0;
                while j < list.len()
                    invariant
                        0 <= j <= list@.len(),
                        i < self.workload.copies.keys_spec().len(),
                        list@ == self.workload.copies.vals_spec()[i as int]@,
                        forall|b: int|
                            #![trigger list@[b]]
                            0 <= b < j ==> match list@[b].to {
                                Target::Slot { owner: t } => t.0 != owner.0,
                                _ => true,
                            },
                    decreases list@.len() - j,
                {
                    let named = match list[j].to {
                        Target::Owner { owner: target, .. } | Target::Slot { owner: target } => {
                            target.0 == owner.0
                        }
                        _ => false,
                    };
                    if named {
                        return true;
                    }
                    let mut r: usize = 0;
                    while r < list[j].reads.len()
                        invariant
                            j < list@.len(),
                            0 <= r <= list@[j as int].reads@.len(),
                        decreases list@[j as int].reads@.len() - r,
                    {
                        if list[j].reads[r] == slot {
                            return true;
                        }
                        r = r + 1;
                    }
                    j = j + 1;
                }
            }
            i = i + 1;
        }
        proof {
            assert forall|task: (QueueId, RequestId), j: int|
                self.workload.copies.dom_spec().contains(task)
                    && task.0.0 == client
                    && 0 <= j < (#[trigger] self.workload.copies.map_view()[task])@.len()
            implies match (#[trigger] self.workload.copies.map_view()[task]@[j]).to {
                Target::Slot { owner: t } => t.0 != owner.0,
                _ => true,
            } by {
                let a = choose|a: int|
                    0 <= a < self.workload.copies.keys_spec().len() && self.workload.copies.keys_spec()[a] == task;
                self.workload.copies.lemma_map_view_at(a);
                assert(self.workload.copies.vals_spec()[a]@[j] == self.workload.copies.map_view()[task]@[j]);
            };
        }
        false
    }

    /// The class of a session that holds stored trajectories (R1).
    fn trajectory(&self, client: ClientId) -> Result<u8, Cause>
        requires
            self.inv(),
    {
        match self.topology.classes_find(client) {
            Some(idx) => Ok(self.topology.classes.val_at(idx).1),
            None => Err(Cause::Class),
        }
    }

    /// The units of a host copy of a block of a class: the configured size,
    /// or the units whose part on one rank holds what the block holds on one
    /// rank (`crate::storage::Region::part_bytes`).
    pub(super) fn host_units(&self, client: ClientId, class: u8, block_id: BlockId) -> Result<(u8, u32), Cause>
        requires
            self.inv(),
    {
        let found = match self.topology.class(client, class) {
            Ok(c) => c,
            Err(e) => return Err(e),
        };
        let (region, units) = match found.host {
            Some(pair) => pair,
            None => return Err(Cause::Class),
        };
        if units > 0 {
            return Ok((region, units));
        }
        let breg = self.store.region(block_id) as usize;
        if breg >= self.topology.regions.len() || (region as usize) >= self.topology.regions.len() {
            return Err(Cause::Class);
        }
        let part = self.topology.regions[breg].part_bytes;
        let dest_part = self.topology.regions[region as usize].part_bytes;
        if dest_part == 0 {
            return Err(Cause::Size);
        }
        let blk_units = self.store.units(block_id) as u64;
        let bytes = match super::util::checked_mul_u64(blk_units, part) {
            Some(b) => b,
            None => return Err(Cause::Size),
        };
        let size = div_ceil_u64(bytes, dest_part);
        if size > u32::MAX as u64 {
            return Err(Cause::Size);
        }
        Ok((region, size as u32))
    }

    /// Whether the owners of a class may be given a host copy written in
    /// `written`, and the encodings its copy names: `None` when the copy is
    /// in the class's own encoding and its bytes are copied as they are.
    fn convertible(
        &self,
        client: ClientId,
        class: u8,
        host_id: BlockId,
        written: Encoding,
    ) -> Result<Option<Encoding>, Cause>
        requires
            self.inv(),
    {
        let found = match self.topology.class(client, class) {
            Ok(c) => c,
            Err(e) => return Err(e),
        };
        if !bytes32_eq(&written.0, &found.tensors) {
            return Err(Cause::Class);
        }
        match found.host {
            Some((own, _)) if own == self.store.region(host_id) => {
                if !bytes32_eq(&written.1, &found.encoding) {
                    Ok(Some((written.1, found.encoding)))
                } else {
                    Ok(None)
                }
            }
            _ => Err(Cause::Class),
        }
    }

    /// R5: a clone is a new private block that the worker fills from the
    /// cached one; the cached block is never given out as private.
    pub(crate) fn clone_block(
        &mut self,
        queue: QueueId,
        id: RequestId,
        owner: OwnerId,
        class: u8,
        at: u32,
        key: Key,
    ) -> (res: Taken)
        requires
            old(self).inv(),
            old(self).topology.sessions.dom_spec().contains(queue.0),
            !old(self).workload.copies.dom_spec().contains((queue, id)),
            !old(self).handoffs.imports.dom_spec().contains((queue, id)),
        ensures
            final(self).inv(),
            held_eq(final(self)._ghost_held@, old(self)._ghost_held@),
            held_eq(final(self)._ghost_priv@, old(self)._ghost_priv@),
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            super::keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@.len() == old(self).topology.regions@.len(),
    {
        let client = queue.0;
        let group = match self.workload.settled(client, owner) {
            Ok(idx) => self.workload.owners.val_at(idx).group,
            Err(c) => return Err(c),
        };
        if let Err(c) = self.topology.class(client, class) {
            return Err(c);
        }
        if !self.free_positions(client, owner, class, at, 1) {
            return Err(Cause::Position);
        }
        // The clone's block is allocated in the class's region: it lies, and is valid, in the
        // region's dedicated memory when it has one, otherwise in the group's memory. A group
        // without the region has no usable copy either.
        let region = match self.workload.region(client, group, class) {
            Ok(r) => r,
            Err(_) => return Err(Cause::Key),
        };
        // The copy holds the block it reads, so no eviction for its destination takes it.
        let source = match self.usable(client, group, class, &key) {
            Some(bid) => bid,
            None => return Err(Cause::Key),
        };
        // The copy reads the source's pages where they lie now: a page another queue pair's
        // workers move is no copy this queue pair can read.
        if self.moved_elsewhere(queue, source) {
            return Err(Cause::Key);
        }
        let from = self.block_stated(source);
        let asked_from = crate::collections::copy_vec(&from);
        let mut stated_keys: Vec<Key> = Vec::new();
        stated_keys.push(key);
        let completion = Completion::Copy {
            group,
            keys: stated_keys,
            from,
            to: Vec::new(),
            encodings: None,
            parts: Vec::new(),
        };

        // The clone is a new page set of the class, each page copying the cached block's page at
        // its index: the copy is stated once its group's allocator placed it.
        let mut asked: Vec<Option<Vec<Page>>> = Vec::new();
        asked.push(Some(asked_from));
        let (blocks, effects) = match self.alloc_pages(
            queue,
            id,
            (owner, group, class, at),
            &asked,
            super::pages::Continuation::Copy { completion },
        ) {
            Some(asked) => asked,
            None => return Err(Cause::Class),
        };
        let write = blocks[0];
        let target = Target::Owner {
            owner,
            class,
            at,
            key: None,
        };
        let own = self.memory(client, group);
        proof {
            let gidx = choose|gi: int|
                0 <= gi < self.workload.groups.keys_spec().len()
                    && self.workload.groups.keys_spec()[gi] == (client, group);
            self.workload.groups.lemma_map_view_at(gidx);
            let m = self.workload.groups.vals_spec()[gidx].memory;
            assert(m < 64);
            assert(((1u64) << (m as u64)) != 0u64) by (bit_vector)
                requires m < 64;
            assert(own.0 != 0);
        }
        let memory = self.lies_in(region, own);
        self.retain_block(source);
        let mut reads: Vec<BlockId> = Vec::new();
        reads.push(source);
        let copy = Copy {
            memory,
            reads,
            write,
            to: target,
            fill: false,
            deadline: None,
        };
        let mut copies: Vec<Copy> = Vec::new();
        copies.push(copy);
        proof {
            assert(blocks@ =~= Seq::empty().push(write));
            assert(copies@[0].reads@ =~= Seq::empty().push(source));
            assert(copies@ =~= Seq::empty().push(copies@[0]));
            assert(copy_is_priv_write(copies@[0]) && !super::copy_is_slot_write(copies@[0]));
            assert forall|b: BlockId| #[trigger] held_at(self._ghost_held@, b)
                == held_at(old(self)._ghost_held@, b) + copy_list_refs(copies@, b)
            by {
                lemma_seq_sum_push(Seq::empty(), write, f_bid_count(b));
                lemma_seq_sum_push(Seq::empty(), source, f_bid_count(b));
                lemma_seq_sum_push(Seq::empty(), copies@[0], f_copy_refs(b));
            };
            assert forall|b: BlockId| #[trigger] held_at(self._ghost_priv@, b)
                == held_at(old(self)._ghost_priv@, b) + copy_list_priv_write_refs(copies@, b)
            by {
                lemma_seq_sum_push(Seq::empty(), write, f_bid_count(b));
                lemma_seq_sum_push(Seq::empty(), copies@[0], f_copy_priv_write_refs(b));
            };
            assert forall|b: BlockId| #[trigger] copy_list_slot_write_refs(copies@, b) == 0 by {
                lemma_seq_sum_push(Seq::empty(), copies@[0], f_copy_slot_write_refs(b));
            };
            assert forall|b: BlockId| #[trigger] held_at(old(self)._ghost_priv@, b) <= held_at(old(self)._ghost_held@, b)
                && held_at(old(self)._ghost_commit@, b) <= held_at(old(self)._ghost_held@, b)
            by {
                assert(block_roles_ok_fields(
                    old(self).store.cache.vals_spec(),
                    old(self).workload.owners.vals_spec(),
                    old(self).workload.groups.vals_spec(),
                    old(self).store.holds.vals_spec(),
                    old(self).workload.copies.vals_spec(),
                    old(self).handoffs.imported_sources.vals_spec(),
                    old(self)._ghost_held@,
                    old(self)._ghost_priv@,
                    old(self)._ghost_commit@,
                    b,
                ));
            };
            assert forall|b: BlockId| #[trigger] held_at(self._ghost_commit@, b) + copy_list_refs(copies@, b)
                <= held_at(self._ghost_held@, b)
            by {
                assert(held_at(old(self)._ghost_priv@, b) <= held_at(old(self)._ghost_held@, b));
            };
            assert(block_roles_ok_fields(
                self.store.cache.vals_spec(),
                self.workload.owners.vals_spec(),
                self.workload.groups.vals_spec(),
                self.store.holds.vals_spec(),
                self.workload.copies.vals_spec(),
                self.handoffs.imported_sources.vals_spec(),
                self._ghost_held@,
                self._ghost_priv@,
                self._ghost_commit@,
                source,
            ));
            assert(copies@[0].reads@[0] == source);
            lemma_cached_reads_unowned(*self, copies@);
        }
        // The copy is held while the cache still names its source, so it reads a shared block;
        // the effects of the pin below then see the copy among the pool's copies.
        self.hold_copies((queue, id), copies);
        // The copy names the source's pages until it ends: the lessee moves none of them.
        self.pin_pages(queue, source);
        self.apply(effects);
        Ok(None)
    }

    /// Whether something fills one of the memories `memory` of the block: a
    /// load, a transfer or a crossing on the device, a store on the host.
    pub(crate) fn filling(&self, block_id: BlockId, memory: Memories) -> (res: bool)
        requires
            self.inv(),
        ensures
            res <==> super::copies_has_fill(self.workload.copies.map_view(), block_id, memory),
    {
        let mut i: usize = 0;
        while i < self.workload.copies.len()
            invariant
                self.inv(),
                0 <= i <= self.workload.copies.keys_spec().len(),
                forall|a: int, b: int|
                    #![trigger self.workload.copies.vals_spec()[a]@[b]]
                    0 <= a < i && 0 <= b < self.workload.copies.vals_spec()[a]@.len() ==> !(
                        self.workload.copies.vals_spec()[a]@[b].fill
                            && self.workload.copies.vals_spec()[a]@[b].write == block_id
                            && self.workload.copies.vals_spec()[a]@[b].memory.meets_spec(memory)
                    ),
            decreases self.workload.copies.keys_spec().len() - i,
        {
            let list = self.workload.copies.val_at(i);
            let mut j: usize = 0;
            while j < list.len()
                invariant
                    self.inv(),
                    i < self.workload.copies.keys_spec().len(),
                    list@ == self.workload.copies.vals_spec()[i as int]@,
                    0 <= j <= list@.len(),
                    forall|b: int|
                        #![trigger list@[b]]
                        0 <= b < j ==> !(
                            list@[b].fill
                                && list@[b].write == block_id
                                && list@[b].memory.meets_spec(memory)
                        ),
                decreases list@.len() - j,
            {
                if list[j].fill && list[j].memory.meets(memory) && list[j].write == block_id {
                    proof {
                        self.workload.copies.lemma_map_view_at(i as int);
                        let k = self.workload.copies.keys_spec()[i as int];
                        assert(self.workload.copies.map_view()[k]@[j as int] == list@[j as int]);
                    }
                    return true;
                }
                j = j + 1;
            }
            i = i + 1;
        }
        proof {
            assert(!super::copies_has_fill(self.workload.copies.map_view(), block_id, memory)) by {
                if super::copies_has_fill(self.workload.copies.map_view(), block_id, memory) {
                    let k = choose|k: (QueueId, RequestId)|
                        self.workload.copies.dom_spec().contains(k)
                            && exists|j: int|
                                0 <= j < self.workload.copies.map_view()[k]@.len()
                                    && self.workload.copies.map_view()[k]@[j].fill
                                    && self.workload.copies.map_view()[k]@[j].write == block_id
                                    && self.workload.copies.map_view()[k]@[j].memory.meets_spec(memory);
                    let j = choose|j: int|
                        0 <= j < self.workload.copies.map_view()[k]@.len()
                            && self.workload.copies.map_view()[k]@[j].fill
                            && self.workload.copies.map_view()[k]@[j].write == block_id
                            && self.workload.copies.map_view()[k]@[j].memory.meets_spec(memory);
                    let idx = choose|idx: int|
                        0 <= idx < self.workload.copies.keys_spec().len()
                            && self.workload.copies.keys_spec()[idx] == k;
                    self.workload.copies.lemma_map_view_at(idx);
                    assert(self.workload.copies.vals_spec()[idx]@[j] == self.workload.copies.map_view()[k]@[j]);
                }
            };
        }
        false
    }

    /// Returns every block of `blocks`, which `obtain` took for a request it cannot serve whole:
    /// each is private to the request and held once by it, so each reclaim frees it.
    /// `held` and `privs` are the reference counts before `obtain` took the blocks.
    pub(super) fn release_obtained(
        &mut self,
        blocks: &Vec<BlockId>,
        Ghost(held): Ghost<spec_fn(BlockId) -> nat>,
        Ghost(privs): Ghost<spec_fn(BlockId) -> nat>,
    )
        requires
            old(self).inv(),
            forall|bid: BlockId| #[trigger] held_at(old(self)._ghost_held@, bid)
                == held_at(held, bid) + bid_seq_count(blocks@, bid),
            forall|bid: BlockId| #[trigger] held_at(old(self)._ghost_priv@, bid)
                == held_at(privs, bid) + bid_seq_count(blocks@, bid),
            forall|bid: BlockId| #[trigger] held_at(privs, bid) <= held_at(held, bid),
            forall|bid: BlockId| #[trigger] held_at(old(self)._ghost_commit@, bid) <= held_at(held, bid),
        ensures
            final(self).inv(),
            final(self).workload.copies == old(self).workload.copies,
            held_eq(final(self)._ghost_held@, held),
            held_eq(final(self)._ghost_priv@, privs),
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            super::keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@.len() == old(self).topology.regions@.len(),
    {
        let ghost after_obt = self._ghost_held@;
        let ghost after_obt_gp = self._ghost_priv@;
        let mut b: usize = 0;
        while b < blocks.len()
            invariant
                self.inv(),
                self.workload.copies == old(self).workload.copies,
                self._ghost_commit@ == old(self)._ghost_commit@,
                super::keeps_outputs(*old(self), *self),
                self.workload.now == old(self).workload.now,
                self.topology.regions@.len() == old(self).topology.regions@.len(),
                0 <= b <= blocks@.len(),
                forall|bid: BlockId| #[trigger] held_at(privs, bid) <= held_at(held, bid),
                forall|bid: BlockId| #[trigger] held_at(old(self)._ghost_commit@, bid) <= held_at(held, bid),
                forall|bid: BlockId| #[trigger] held_at(after_obt, bid)
                    == held_at(held, bid) + bid_seq_count(blocks@, bid),
                forall|bid: BlockId| #[trigger] held_at(after_obt_gp, bid)
                    == held_at(privs, bid) + bid_seq_count(blocks@, bid),
                forall|bid: BlockId| #[trigger] held_at(self._ghost_held@, bid)
                    + bid_seq_count(blocks@.subrange(0, b as int), bid)
                    == held_at(after_obt, bid),
                forall|bid: BlockId| #[trigger] held_at(self._ghost_priv@, bid)
                    + bid_seq_count(blocks@.subrange(0, b as int), bid)
                    == held_at(after_obt_gp, bid),
            decreases blocks@.len() - b,
        {
            proof {
                let bb = blocks@[b as int];
                assert(blocks@ =~= blocks@.subrange(0, b as int) + blocks@.subrange(b as int, blocks@.len() as int));
                lemma_seq_sum_concat(
                    blocks@.subrange(0, b as int),
                    blocks@.subrange(b as int, blocks@.len() as int),
                    f_bid_count(bb),
                );
                lemma_bid_seq_count_suffix_step(blocks@, b as int);
                assert(held_at(self._ghost_held@, bb) >= 1);
                assert(held_at(self._ghost_priv@, bb) >= 1);
                let pre_gp = self._ghost_priv@;
                self._ghost_priv = Ghost(held_dec(pre_gp, bb, 1));
                lemma_roles_ok_drop_ghost_priv(
                    self.store.cache.vals_spec(),
                    self.workload.owners.vals_spec(),
                    self.workload.groups.vals_spec(),
                    self.store.holds.vals_spec(),
                    self.workload.copies.vals_spec(),
                    self.handoffs.imported_sources.vals_spec(),
                    self._ghost_held@,
                    pre_gp,
                    self._ghost_commit@,
                    bb,
                );
                assert(held_at(self._ghost_priv@, bb) < held_at(self._ghost_held@, bb));
                assert(held_at(self._ghost_commit@, bb) < held_at(self._ghost_held@, bb));
            }
            self.reclaim(blocks[b]);
            proof {
                assert(blocks@.subrange(0, b + 1).drop_last() =~= blocks@.subrange(0, b as int));
                assert(blocks@.subrange(0, b + 1).last() == blocks@[b as int]);
                assert forall|bid: BlockId| #[trigger] held_at(self._ghost_held@, bid)
                    + bid_seq_count(blocks@.subrange(0, b + 1), bid)
                    == held_at(after_obt, bid)
                    && held_at(self._ghost_priv@, bid)
                        + bid_seq_count(blocks@.subrange(0, b + 1), bid)
                        == held_at(after_obt_gp, bid)
                by {
                    lemma_seq_sum_push(blocks@.subrange(0, b as int), blocks@[b as int], f_bid_count(bid));
                };
            }
            b = b + 1;
        }
        proof {
            assert(blocks@.subrange(0, blocks@.len() as int) =~= blocks@);
        }
    }

    /// The sources of a load of `keys` of class `class` into `region` of the group's memory
    /// `memory`, in key order up to the first key the load cannot serve: each names the key, the
    /// cached host copy the load reads, and the cached device block of `region` it fills when
    /// that block lacks the content; with the encoding the host copies were written in. Fails
    /// when the first key's host copy cannot convert to the class's encoding.
    fn load_sources(
        &self,
        client: ClientId,
        group: GroupId,
        class: u8,
        region: u8,
        memory: Memories,
        keys: &[Key],
    ) -> (res: Result<LoadPlan, Cause>)
        requires
            self.inv(),
        ensures
            match res {
                Ok((sources, _)) => {
                    &&& forall|s: int|
                        #![trigger sources@[s]]
                        0 <= s < sources@.len() ==> {
                            &&& (sources@[s].1 as int) < self.store.blocks@.len()
                            &&& self.store.blocks@[sources@[s].1 as int].is_some()
                            &&& seq_sum(self.store.cache.vals_spec(), f_entry_host_refs(sources@[s].1)) == 1
                            &&& match sources@[s].2 {
                                Some(fid) => {
                                    &&& !super::copies_has_fill(self.workload.copies.map_view(), fid, memory)
                                    &&& (fid as int) < self.store.blocks@.len()
                                    &&& self.store.blocks@[fid as int].is_some()
                                    &&& seq_sum(self.store.cache.vals_spec(), f_entry_device_refs(fid)) == 1
                                    // The loading session sees the device copy it fills (P5).
                                    &&& super::block_seen_map(self.store.cache.map_view(), self.topology.sessions.map_view(), fid, client)
                                }
                                None => true,
                            }
                        }
                    &&& forall|a: int, b: int|
                        #![trigger sources@[a], sources@[b]]
                        0 <= a < b < sources@.len() ==> match (sources@[a].2, sources@[b].2) {
                            (Some(f1), Some(f2)) => f1 != f2,
                            _ => true,
                        }
                },
                Err(_) => true,
            },
    {
        let my_maker = self.topology.made_by(client);
        proof {
            super::lemma_made_by_visible(self.topology.sessions.map_view(), self.topology.trial.map_view(), client);
        }

        let mut sources: Vec<(Key, BlockId, Option<BlockId>)> = Vec::new();
        let mut encoded: Option<(Encoding, Option<Encoding>)> = None;
        let mut ki: usize = 0;
        while ki < keys.len()
            invariant
                self.inv(),
                super::spec_visible_client(self.topology.sessions.map_view(), my_maker, client),
                0 <= ki <= keys@.len(),
                forall|s: int|
                    #![trigger sources@[s]]
                    0 <= s < sources@.len() ==> {
                        &&& (sources@[s].1 as int) < self.store.blocks@.len()
                        &&& self.store.blocks@[sources@[s].1 as int].is_some()
                        &&& seq_sum(self.store.cache.vals_spec(), f_entry_host_refs(sources@[s].1)) == 1
                        &&& match sources@[s].2 {
                            Some(fid) => {
                                &&& !super::copies_has_fill(self.workload.copies.map_view(), fid, memory)
                                &&& (fid as int) < self.store.blocks@.len()
                                &&& self.store.blocks@[fid as int].is_some()
                                &&& seq_sum(self.store.cache.vals_spec(), f_entry_device_refs(fid)) == 1
                                // The loading session sees the device copy it fills (P5).
                                &&& super::block_seen_map(self.store.cache.map_view(), self.topology.sessions.map_view(), fid, client)
                            }
                            None => true,
                        }
                    },
                forall|a: int, b: int|
                    #![trigger sources@[a], sources@[b]]
                    0 <= a < b < sources@.len() ==> match (sources@[a].2, sources@[b].2) {
                        (Some(f1), Some(f2)) => f1 != f2,
                        _ => true,
                    },
            decreases keys@.len() - ki,
        {
            let key = keys[ki];
            let cidx = match self.store.cache_find(&key) {
                Some(idx) if self.store.cache.val_at(idx).class == class => idx,
                _ => break,
            };
            let (host_id, written) = match self.store.cache.val_at(cidx).host {
                Some((h_id, maker, w))
                    if self.topology.visible(maker, client) && self.loadable(client, group, class, h_id) =>
                {
                    proof {
                        lemma_seq_sum_at(
                            self.store.cache.vals_spec(),
                            cidx as int,
                            f_entry_refs(h_id),
                        );
                        lemma_seq_sum_at(
                            self.store.cache.vals_spec(),
                            cidx as int,
                            f_entry_host_refs(h_id),
                        );
                        assert(block_roles_ok_fields(
                            self.store.cache.vals_spec(),
                            self.workload.owners.vals_spec(),
                            self.workload.groups.vals_spec(),
                            self.store.holds.vals_spec(),
                            self.workload.copies.vals_spec(),
                            self.handoffs.imported_sources.vals_spec(),
                            self._ghost_held@,
                            self._ghost_priv@,
                            self._ghost_commit@,
                            h_id,
                        ));
                        self.lemma_held_is_live(h_id);
                    }
                    (h_id, w)
                }
                _ => break,
            };
            // Find existing device copy in `region`, or an already-published visible copy in its
            // paired shared immutable arena `kv_ro` (rehomed by `rehome_published_block`).
            let immutable_dst = self.immutable_region_for(region);
            let wanted_rep = self.topology.representation(client, class);
            let mut dev_found: Option<(BlockId, Option<u64>)> = None;
            let dev_len = self.store.cache.val_at(cidx).device.len();
            let mut di: usize = 0;
            while di < dev_len
                invariant_except_break
                    dev_found.is_none(),
                invariant
                    self.inv(),
                    cidx < self.store.cache.keys_spec().len(),
                    dev_len == self.store.cache.vals_spec()[cidx as int].device@.len(),
                    0 <= di <= dev_len,
                ensures
                    match dev_found {
                        Some((bid, maker)) => (bid as int) < self.store.blocks@.len()
                            && self.store.blocks@[bid as int].is_some()
                            && seq_sum(self.store.cache.vals_spec(), f_entry_device_refs(bid)) == 1
                            && (super::spec_visible_client(self.topology.sessions.map_view(), maker, client)
                                ==> super::block_seen_map(self.store.cache.map_view(), self.topology.sessions.map_view(), bid, client)),
                        None => true,
                    },
                decreases dev_len - di,
            {
                let (bid, maker) = self.store.cache.val_at(cidx).device[di];
                let in_region = self.store.region(bid) == region;
                let in_immutable_usable = match immutable_dst {
                    Some(dst) => {
                        let held_rep = self.store.encoding(bid);
                        self.store.region(bid) == dst
                            && self.store.valid(bid).meets(memory)
                            && self.topology.visible(maker, client)
                            && bytes32_eq(&held_rep.0, &wanted_rep.0)
                            && bytes32_eq(&held_rep.1, &wanted_rep.1)
                            && !self.block_in_closed_region(bid)
                            && self.block_within_client_mapped(client, bid)
                    }
                    None => false,
                };
                if in_region || in_immutable_usable {
                    proof {
                        lemma_seq_sum_at(
                            self.store.cache.vals_spec()[cidx as int].device@,
                            di as int,
                            f_device_refs(bid),
                        );
                        lemma_seq_sum_at(
                            self.store.cache.vals_spec(),
                            cidx as int,
                            f_entry_refs(bid),
                        );
                        lemma_seq_sum_at(
                            self.store.cache.vals_spec(),
                            cidx as int,
                            f_entry_device_refs(bid),
                        );
                        assert(block_roles_ok_fields(
                            self.store.cache.vals_spec(),
                            self.workload.owners.vals_spec(),
                            self.workload.groups.vals_spec(),
                            self.store.holds.vals_spec(),
                            self.workload.copies.vals_spec(),
                            self.handoffs.imported_sources.vals_spec(),
                            self._ghost_held@,
                            self._ghost_priv@,
                            self._ghost_commit@,
                            bid,
                        ));
                        self.lemma_held_is_live(bid);
                        if super::spec_visible_client(self.topology.sessions.map_view(), maker, client) {
                            super::lemma_seen_unique(self.store.cache, self.topology.sessions.map_view(), cidx as int, di as int, client);
                        }
                    }
                    dev_found = Some((bid, maker));
                    break;
                }
                di = di + 1;
            }
            let fills: Option<BlockId> = match dev_found {
                Some((bid, maker))
                    if !self.store.valid(bid).meets(memory) && maker == my_maker =>
                {
                    if self.filling(bid, memory) {
                        break;
                    }
                    let mut dup_fill = false;
                    let mut si_chk: usize = 0;
                    while si_chk < sources.len()
                        invariant_except_break
                            !dup_fill,
                        invariant
                            0 <= si_chk <= sources@.len(),
                            forall|s: int|
                                #![trigger sources@[s]]
                                0 <= s < si_chk ==> sources@[s].2 != Some(bid),
                        ensures
                            !dup_fill ==> forall|s: int|
                                #![trigger sources@[s]]
                                0 <= s < sources@.len() ==> sources@[s].2 != Some(bid),
                        decreases sources@.len() - si_chk,
                    {
                        if sources[si_chk].2 == Some(bid) {
                            dup_fill = true;
                            break;
                        }
                        si_chk = si_chk + 1;
                    }
                    if dup_fill {
                        break;
                    }
                    Some(bid)
                }
                Some((bid, maker))
                    if self.store.valid(bid).meets(memory) && self.topology.visible(maker, client) =>
                {
                    break;
                }
                _ => None,
            };
            let converted = match self.convertible(client, class, host_id, written) {
                Ok(conv) => conv,
                Err(cause) => {
                    if sources.len() == 0 {
                        return Err(cause);
                    }
                    break;
                }
            };
            match encoded {
                Some((first, _)) => {
                    if !bytes32_eq(&first.0, &written.0) || !bytes32_eq(&first.1, &written.1) {
                        break;
                    }
                }
                None => {
                    encoded = Some((written, converted));
                }
            }
            sources.push((key, host_id, fills));
            ki = ki + 1;
        }
        Ok((sources, encoded))
    }

    #[verifier::spinoff_prover]
    pub(crate) fn load(
        &mut self,
        queue: QueueId,
        id: RequestId,
        owner: OwnerId,
        class: u8,
        at: u32,
        keys: &[Key],
    ) -> (res: Taken)
        requires
            old(self).inv(),
            old(self).topology.sessions.dom_spec().contains(queue.0),
            !old(self).workload.copies.dom_spec().contains((queue, id)),
            !old(self).handoffs.imports.dom_spec().contains((queue, id)),
        ensures
            final(self).inv(),
            held_eq(final(self)._ghost_held@, old(self)._ghost_held@),
            held_eq(final(self)._ghost_priv@, old(self)._ghost_priv@),
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            super::keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@.len() == old(self).topology.regions@.len(),
    {
        let client = queue.0;
        let group = match self.workload.settled(client, owner) {
            Ok(idx) => self.workload.owners.val_at(idx).group,
            Err(c) => return Err(c),
        };
        if let Err(c) = self.topology.class(client, class) {
            return Err(c);
        }
        let region = match self.workload.region(client, group, class) {
            Ok(r) => r,
            Err(c) => return Err(c),
        };
        let own = self.memory(client, group);
        proof {
            let gidx = choose|gi: int|
                0 <= gi < self.workload.groups.keys_spec().len()
                    && self.workload.groups.keys_spec()[gi] == (client, group);
            self.workload.groups.lemma_map_view_at(gidx);
            let m = self.workload.groups.vals_spec()[gidx].memory;
            assert(m < 64);
            assert(((1u64) << (m as u64)) != 0u64) by (bit_vector)
                requires m < 64;
            assert(own.0 != 0);
        }
        // The loaded blocks' runs lie in `region`: in its dedicated memory when it has one,
        // otherwise in the group's memory. That memory is where a loaded block is valid.
        let memory = self.lies_in(region, own);
        let (sources, encoded) = match self.load_sources(client, group, class, region, memory, keys) {
            Ok(found) => found,
            Err(cause) => return Err(cause),
        };
        if sources.len() == 0 {
            return Ok(Some(Completion::Loaded));
        }
        let encodings = match encoded {
            Some((_, conv)) => conv,
            None => None,
        };
        if sources.len() > u32::MAX as usize
            || !self.free_positions(client, owner, class, at, sources.len() as u32)
        {
            return Err(Cause::Position);
        }

        let mut new_count: u32 = 0;
        let mut si: usize = 0;
        while si < sources.len()
            invariant
                self.topology.sessions == old(self).topology.sessions,
                self.handoffs.imports == old(self).handoffs.imports,
                sources@.len() <= u32::MAX as usize,
                0 <= si <= sources@.len(),
                new_count as usize <= si,
                new_count as nat == count_none_fills(sources@.subrange(0, si as int)),
            decreases sources@.len() - si,
        {
            if sources[si].2.is_none() {
                new_count = sat_add_u32(new_count, 1);
            }
            proof {
                assert(sources@.subrange(0, si + 1).drop_last() =~= sources@.subrange(0, si as int));
                assert(sources@.subrange(0, si + 1).last() == sources@[si as int]);
                lemma_seq_sum_push(sources@.subrange(0, si as int), sources@[si as int], f_is_none_fill());
            }
            si = si + 1;
        }
        proof {
            assert(sources@.subrange(0, sources@.len() as int) =~= sources@);
        }

        let paged = match self.topology.class(client, class) {
            Ok(c) => c.context.is_some(),
            Err(e) => return Err(e),
        };
        // What the copies read, as the completion states it, and for each new block the places
        // of the host copy it copies page by page.
        let mut from: Vec<Page> = Vec::new();
        let mut stated: Vec<Key> = Vec::with_capacity(sources.len());
        let mut asked: Vec<Option<Vec<Page>>> = Vec::new();
        let mut si2: usize = 0;
        while si2 < sources.len()
            invariant
                self.topology.sessions == old(self).topology.sessions,
                self.handoffs.imports == old(self).handoffs.imports,
                self.inv(),
                0 <= si2 <= sources@.len(),
                asked@.len() == count_none_fills(sources@.subrange(0, si2 as int)),
            decreases sources@.len() - si2,
        {
            let (key, host_id, fills) = sources[si2];
            stated.push(key);
            let places = self.block_stated(host_id);
            let mut r1: usize = 0;
            while r1 < places.len()
                invariant
                    self.topology.sessions == old(self).topology.sessions,
                    self.handoffs.imports == old(self).handoffs.imports,
                    0 <= r1 <= places@.len(),
                decreases places@.len() - r1,
            {
                from.push(places[r1]);
                r1 = r1 + 1;
            }
            if fills.is_none() {
                asked.push(self.split_place(&places, client, class));
            }
            proof {
                assert(sources@.subrange(0, si2 + 1).drop_last() =~= sources@.subrange(0, si2 as int));
                assert(sources@.subrange(0, si2 + 1).last() == sources@[si2 as int]);
                lemma_seq_sum_push(sources@.subrange(0, si2 as int), sources@[si2 as int], f_is_none_fill());
            }
            si2 = si2 + 1;
        }
        proof {
            assert(sources@.subrange(0, sources@.len() as int) =~= sources@);
        }

        // A context class's new blocks are pages its group's allocator places: the copies are
        // stated once they are placed.
        if new_count > 0 && paged {
            let completion = Completion::Copy { group, keys: stated, from, to: Vec::new(), encodings, parts: Vec::new() };
            let (blocks, effects) = match self.alloc_pages(
                queue,
                id,
                (owner, group, class, at),
                &asked,
                super::pages::Continuation::Copy { completion },
            ) {
                Some(asked) => asked,
                None => return Err(Cause::Class),
            };
            let copies = self.load_copies(&sources, &blocks, (owner, class, at), memory);
            proof {
                assert forall|b: BlockId|
                    (held_at(self._ghost_priv@, b) - copy_list_priv_write_refs(copies@, b)) + copy_list_refs(copies@, b)
                        <= held_at(self._ghost_held@, b)
                    && held_at(self._ghost_commit@, b) + copy_list_refs(copies@, b)
                        <= held_at(self._ghost_held@, b)
                by {
                    assert(block_roles_ok_fields(
                        old(self).store.cache.vals_spec(),
                        old(self).workload.owners.vals_spec(),
                        old(self).workload.groups.vals_spec(),
                        old(self).store.holds.vals_spec(),
                        old(self).workload.copies.vals_spec(),
                        old(self).handoffs.imported_sources.vals_spec(),
                        old(self)._ghost_held@,
                        old(self)._ghost_priv@,
                        old(self)._ghost_commit@,
                        b,
                    ));
                };
                lemma_cached_reads_unowned(*self, copies@);
                lemma_cached_fills_unowned(*self, copies@);
            }
            proof {
                // Each load fill writes a source's device copy, which the loading session sees (P5).
                assert forall|ci: int| 0 <= ci < copies@.len() && super::is_load_fill(#[trigger] copies@[ci])
                implies copies@[ci].deadline.is_none() && super::block_seen_map(
                    self.store.cache.map_view(),
                    self.topology.sessions.map_view(),
                    copies@[ci].write,
                    client,
                ) by {
                    assert(sources@[ci].2 == Some(copies@[ci].write));
                };
            }
            self.hold_copies((queue, id), copies);
            // Pin any already-placed paged block being filled in another memory against compaction.
            let mut fi: usize = 0;
            while fi < sources.len()
                invariant
                    self.inv(),
                    held_eq(self._ghost_held@, old(self)._ghost_held@),
                    held_eq(self._ghost_priv@, old(self)._ghost_priv@),
                    self._ghost_commit@ == old(self)._ghost_commit@,
                    super::keeps_outputs(*old(self), *self),
                    self.workload.now == old(self).workload.now,
                    self.topology.regions@.len() == old(self).topology.regions@.len(),
                    0 <= fi <= sources@.len(),
                decreases sources@.len() - fi,
            {
                if let Some(fid) = sources[fi].2 {
                    let ghost mid = *self;
                    self.pin_copy_write_block(fid);
                    proof {
                        super::invariants::lemma_keeps_outputs_trans(*old(self), mid, *self);
                    }
                }
                fi = fi + 1;
            }
            self.apply(effects);
            return Ok(None);
        }

        // Any other class's new blocks are units of its region.
        self.load_units(
            (queue, id),
            (owner, group, class, at),
            (region, memory, new_count),
            &sources,
            (stated, from, encodings),
        )
    }

    /// The load of `sources` into new units of `region` for the blocks no source fills, as long
    /// as the region's free runs hold them: responds with the copy, or with a shortage after
    /// returning the units it took. `memory` is where the loaded blocks lie.
    #[verifier::spinoff_prover]
    fn load_units(
        &mut self,
        (queue, id): (QueueId, RequestId),
        (owner, group, class, at): (OwnerId, GroupId, u8, u32),
        (region, memory, new_count): (u8, Memories, u32),
        sources: &Vec<LoadSource>,
        (stated, from, encodings): (Vec<Key>, Vec<Page>, Option<Encoding>),
    ) -> (res: Taken)
        requires
            old(self).inv(),
            old(self).topology.sessions.dom_spec().contains(queue.0),
            !old(self).workload.copies.dom_spec().contains((queue, id)),
            !old(self).handoffs.imports.dom_spec().contains((queue, id)),
            memory.0 != 0,
            sources@.len() > 0,
            new_count as nat == count_none_fills(sources@),
            forall|s: int|
                #![trigger sources@[s]]
                0 <= s < sources@.len() ==> {
                    &&& (sources@[s].1 as int) < old(self).store.blocks@.len()
                    &&& old(self).store.blocks@[sources@[s].1 as int].is_some()
                    &&& seq_sum(old(self).store.cache.vals_spec(), f_entry_host_refs(sources@[s].1)) == 1
                    &&& match sources@[s].2 {
                        Some(fid) => {
                            &&& !super::copies_has_fill(old(self).workload.copies.map_view(), fid, memory)
                            &&& (fid as int) < old(self).store.blocks@.len()
                            &&& old(self).store.blocks@[fid as int].is_some()
                            &&& seq_sum(old(self).store.cache.vals_spec(), f_entry_device_refs(fid)) == 1
                            // The loading session sees the device copy it fills (P5).
                            &&& super::block_seen_map(old(self).store.cache.map_view(), old(self).topology.sessions.map_view(), fid, queue.0)
                        }
                        None => true,
                    }
                },
            forall|a: int, b: int|
                #![trigger sources@[a], sources@[b]]
                0 <= a < b < sources@.len() ==> match (sources@[a].2, sources@[b].2) {
                    (Some(f1), Some(f2)) => f1 != f2,
                    _ => true,
                },
        ensures
            final(self).inv(),
            held_eq(final(self)._ghost_held@, old(self)._ghost_held@),
            held_eq(final(self)._ghost_priv@, old(self)._ghost_priv@),
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            super::keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@.len() == old(self).topology.regions@.len(),
    {
        let client = queue.0;
        // Any other class's new blocks are units of its region, as long as its free runs hold
        // them.
        let mut blocks: Vec<BlockId> = Vec::new();
        if new_count > 0 {
            let fixed_size = match self.topology.class(client, class) {
                Ok(c) => c.units,
                Err(e) => return Err(e),
            };
            let size = if fixed_size > 0 {
                fixed_size
            } else {
                let host0 = sources[0].1;
                let hreg = self.store.region(host0) as usize;
                if hreg >= self.topology.regions.len() || (region as usize) >= self.topology.regions.len() {
                    return Err(Cause::Class);
                }
                let dest_part = self.topology.regions[region as usize].part_bytes;
                if dest_part == 0 {
                    return Err(Cause::Size);
                }
                let hpart = self.topology.regions[hreg].part_bytes;
                let hunits = self.store.units(host0) as u64;
                let bytes = match super::util::checked_mul_u64(hunits, hpart) {
                    Some(b) => b,
                    None => return Err(Cause::Size),
                };
                let sz = div_ceil_u64(bytes, dest_part);
                if sz > u32::MAX as u64 {
                    return Err(Cause::Size);
                }
                sz as u32
            };
            let encoding = self.topology.representation(queue.0, class);
            blocks = self.obtain((region, None), class, encoding, new_count, size, Validity::NOWHERE);
            if blocks.len() < new_count as usize {
                proof {
                    assert forall|bid: BlockId|
                        #![trigger held_at(old(self)._ghost_priv@, bid)]
                        #![trigger held_at(old(self)._ghost_commit@, bid)]
                        held_at(old(self)._ghost_priv@, bid) <= held_at(old(self)._ghost_held@, bid)
                            && held_at(old(self)._ghost_commit@, bid) <= held_at(old(self)._ghost_held@, bid)
                    by {
                        assert(block_roles_ok_fields(
                            old(self).store.cache.vals_spec(),
                            old(self).workload.owners.vals_spec(),
                            old(self).workload.groups.vals_spec(),
                            old(self).store.holds.vals_spec(),
                            old(self).workload.copies.vals_spec(),
                            old(self).handoffs.imported_sources.vals_spec(),
                            old(self)._ghost_held@,
                            old(self)._ghost_priv@,
                            old(self)._ghost_commit@,
                            bid,
                        ));
                    };
                }
                self.release_obtained(&blocks, Ghost(old(self)._ghost_held@), Ghost(old(self)._ghost_priv@));
                return Ok(Some(Completion::Shortage { owner: Some(owner), rollback_pages: Vec::new() }));
            }
        }
        proof {
            assert forall|b: BlockId| #[trigger] held_at(self._ghost_held@, b)
                == held_at(old(self)._ghost_held@, b) + bid_seq_count(blocks@, b)
            by {
                if new_count == 0 {
                    assert(blocks@ =~= Seq::<BlockId>::empty());
                }
            };
        }
        let ghost before_copies = self._ghost_held@;
        let copies = self.load_copies(sources, &blocks, (owner, class, at), memory);
        let ghost with_copies = *self;
        let mut to: Vec<Page> = Vec::new();
        let mut c: usize = 0;
        while c < copies.len()
            invariant
                *self == with_copies,
                self.inv(),
                0 <= c <= copies@.len(),
            decreases copies@.len() - c,
        {
            let places = self.block_stated(copies[c].write);
            let mut r2: usize = 0;
            while r2 < places.len()
                invariant
                    0 <= r2 <= places@.len(),
                decreases places@.len() - r2,
            {
                to.push(places[r2]);
                r2 = r2 + 1;
            }
            c = c + 1;
        }
        proof {
            assert forall|b: BlockId|
                (held_at(self._ghost_priv@, b) - copy_list_priv_write_refs(copies@, b)) + copy_list_refs(copies@, b)
                    <= held_at(self._ghost_held@, b)
                && held_at(self._ghost_commit@, b) + copy_list_refs(copies@, b)
                    <= held_at(self._ghost_held@, b)
            by {
                assert(block_roles_ok_fields(
                    old(self).store.cache.vals_spec(),
                    old(self).workload.owners.vals_spec(),
                    old(self).workload.groups.vals_spec(),
                    old(self).store.holds.vals_spec(),
                    old(self).workload.copies.vals_spec(),
                    old(self).handoffs.imported_sources.vals_spec(),
                    old(self)._ghost_held@,
                    old(self)._ghost_priv@,
                    old(self)._ghost_commit@,
                    b,
                ));
            };
            // The copies hold what `load_copies` took on top of the counts before the load.
            assert forall|b: BlockId| #[trigger] held_at(self._ghost_held@, b) >= copy_list_refs(copies@, b) by {
                assert(held_at(before_copies, b) == held_at(old(self)._ghost_held@, b) + bid_seq_count(blocks@, b));
            };
            lemma_cached_reads_unowned(*self, copies@);
            lemma_cached_fills_unowned(*self, copies@);
        }
        proof {
            // Each load fill writes a source's device copy, which the loading session sees (P5).
            assert forall|ci: int| 0 <= ci < copies@.len() && super::is_load_fill(#[trigger] copies@[ci])
            implies copies@[ci].deadline.is_none() && super::block_seen_map(
                self.store.cache.map_view(),
                self.topology.sessions.map_view(),
                copies@[ci].write,
                client,
            ) by {
                assert(sources@[ci].2 == Some(copies@[ci].write));
            };
        }
        self.hold_copies((queue, id), copies);
        // Pin any already-placed paged block being filled in another memory against compaction.
        let mut fi: usize = 0;
        while fi < sources.len()
            invariant
                self.inv(),
                held_eq(self._ghost_held@, old(self)._ghost_held@),
                held_eq(self._ghost_priv@, old(self)._ghost_priv@),
                self._ghost_commit@ == old(self)._ghost_commit@,
                super::keeps_outputs(*old(self), *self),
                self.workload.now == old(self).workload.now,
                self.topology.regions@.len() == old(self).topology.regions@.len(),
                0 <= fi <= sources@.len(),
            decreases sources@.len() - fi,
        {
            if let Some(fid) = sources[fi].2 {
                let ghost mid = *self;
                self.pin_copy_write_block(fid);
                proof {
                    super::invariants::lemma_keeps_outputs_trans(*old(self), mid, *self);
                }
            }
            fi = fi + 1;
        }
        Ok(Some(Completion::Copy {
            group,
            keys: stated,
            from,
            to,
            encodings,
            parts: Vec::new(),
        }))
    }

    /// The copies of a load: one per source, in order, each writing the device block it fills or
    /// the next of `blocks`, and holding the host copy it reads.
    #[verifier::spinoff_prover]
    fn load_copies(
        &mut self,
        sources: &Vec<(Key, BlockId, Option<BlockId>)>,
        blocks: &Vec<BlockId>,
        (owner, class, at): (OwnerId, u8, u32),
        memory: Memories,
    ) -> (copies: Vec<Copy>)
        requires
            old(self).inv(),
            memory.0 != 0,
            blocks@.len() == count_none_fills(sources@),
            forall|j: int| 0 <= j < blocks@.len() ==> {
                let bid = #[trigger] blocks@[j];
                &&& (bid as int) < old(self).store.blocks@.len()
                &&& old(self).store.blocks@[bid as int].is_some()
                &&& old(self).store.blocks@[bid as int].unwrap().has_storage_spec()
            },
            forall|s: int|
                #![trigger sources@[s]]
                0 <= s < sources@.len() ==> {
                    &&& (sources@[s].1 as int) < old(self).store.blocks@.len()
                    &&& old(self).store.blocks@[sources@[s].1 as int].is_some()
                    &&& seq_sum(old(self).store.cache.vals_spec(), f_entry_host_refs(sources@[s].1)) == 1
                    &&& match sources@[s].2 {
                        Some(fid) => {
                            &&& !super::copies_has_fill(old(self).workload.copies.map_view(), fid, memory)
                            &&& (fid as int) < old(self).store.blocks@.len()
                            &&& old(self).store.blocks@[fid as int].is_some()
                            &&& seq_sum(old(self).store.cache.vals_spec(), f_entry_device_refs(fid)) == 1
                        }
                        None => true,
                    }
                },
            forall|a: int, b: int|
                #![trigger sources@[a], sources@[b]]
                0 <= a < b < sources@.len() ==> match (sources@[a].2, sources@[b].2) {
                    (Some(f1), Some(f2)) => f1 != f2,
                    _ => true,
                },
        ensures
            final(self).inv(),
            forall|b: BlockId| #[trigger] held_at(final(self)._ghost_held@, b) + bid_seq_count(blocks@, b)
                == held_at(old(self)._ghost_held@, b) + copy_list_refs(copies@, b),
            final(self)._ghost_priv@ == old(self)._ghost_priv@,
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            forall|b: BlockId| copy_list_priv_write_refs(copies@, b) == bid_seq_count(blocks@, b),
            forall|b: BlockId| copy_list_slot_write_refs(copies@, b) == 0,
            super::keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@.len() == old(self).topology.regions@.len(),
            final(self).workload.copies == old(self).workload.copies,
            final(self).store.cache == old(self).store.cache,
            final(self).workload.owners == old(self).workload.owners,
            final(self).workload.groups == old(self).workload.groups,
            final(self).topology.sessions == old(self).topology.sessions,
            final(self).handoffs.imports == old(self).handoffs.imports,
            final(self).store.blocks@.len() == old(self).store.blocks@.len(),
            forall|b: int| 0 <= b < final(self).store.blocks@.len() ==> {
                &&& final(self).store.blocks@[b].is_some() == old(self).store.blocks@[b].is_some()
                &&& (old(self).store.blocks@[b].is_some() ==> {
                    &&& final(self).store.blocks@[b].unwrap().valid == old(self).store.blocks@[b].unwrap().valid
                    &&& final(self).store.blocks@[b].unwrap().runs@ == old(self).store.blocks@[b].unwrap().runs@
                    &&& final(self).store.blocks@[b].unwrap().paged == old(self).store.blocks@[b].unwrap().paged
                })
            },
            forall|c: int| 0 <= c < copies@.len() ==> {
                let cp = #[trigger] copies@[c];
                &&& cp.memory.0 != 0
                &&& cp.deadline.is_none()
                &&& cp.reads@.len() == 1
                &&& seq_sum(final(self).store.cache.vals_spec(), f_entry_host_refs(cp.reads@[0])) == 1
                &&& match cp.to {
                    Target::Owner { key: Some(_), .. } => true,
                    _ => false,
                }
                &&& (cp.fill ==> seq_sum(final(self).store.cache.vals_spec(), f_entry_device_refs(cp.write)) == 1)
                &&& (cp.fill ==> sources@[c].2 == Some(cp.write))
                &&& (!cp.fill ==> (cp.write as int) < final(self).store.blocks@.len()
                    && final(self).store.blocks@[cp.write as int].is_some()
                    && final(self).store.blocks@[cp.write as int].unwrap().has_storage_spec())
            },
            copies@.len() == sources@.len(),
            super::copy_list_fill_disjoint(copies@),
            forall|i: int, k: (QueueId, RequestId), j: int|
                #![trigger copies@[i], final(self).workload.copies.map_view()[k]@[j]]
                0 <= i < copies@.len()
                    && final(self).workload.copies.dom_spec().contains(k)
                    && 0 <= j < final(self).workload.copies.map_view()[k]@.len()
                ==> super::copy_fill_disjoint_pair(copies@[i], final(self).workload.copies.map_view()[k]@[j]),
    {
        let mut copies: Vec<Copy> = Vec::new();
        let mut bi: usize = 0;
        let mut idx: usize = 0;
        while idx < sources.len()
            invariant
                self.inv(),
                self._ghost_priv@ == old(self)._ghost_priv@,
                self._ghost_commit@ == old(self)._ghost_commit@,
                super::keeps_outputs(*old(self), *self),
                self.workload.now == old(self).workload.now,
                self.topology.regions@.len() == old(self).topology.regions@.len(),
                self.workload.copies == old(self).workload.copies,
                self.store.cache == old(self).store.cache,
                self.workload.owners == old(self).workload.owners,
                self.workload.groups == old(self).workload.groups,
                self.topology.sessions == old(self).topology.sessions,
                self.handoffs.imports == old(self).handoffs.imports,
                self.handoffs.imported_sources == old(self).handoffs.imported_sources,
                self.store.blocks@.len() == old(self).store.blocks@.len(),
                forall|b: int| 0 <= b < self.store.blocks@.len() ==> {
                    &&& self.store.blocks@[b].is_some() == old(self).store.blocks@[b].is_some()
                    &&& (old(self).store.blocks@[b].is_some() ==> {
                        &&& self.store.blocks@[b].unwrap().valid == old(self).store.blocks@[b].unwrap().valid
                        &&& self.store.blocks@[b].unwrap().runs@ == old(self).store.blocks@[b].unwrap().runs@
                        &&& self.store.blocks@[b].unwrap().paged == old(self).store.blocks@[b].unwrap().paged
                    })
                },
                0 <= idx <= sources@.len(),
                copies@.len() == idx,
                0 <= bi <= blocks@.len(),
                blocks@.len() == count_none_fills(sources@),
                forall|s: int| 0 <= s < sources@.len() ==> {
                    &&& ((#[trigger] sources@[s]).1 as int) < old(self).store.blocks@.len()
                    &&& old(self).store.blocks@[sources@[s].1 as int].is_some()
                    &&& seq_sum(old(self).store.cache.vals_spec(), f_entry_host_refs(sources@[s].1)) == 1
                    &&& match sources@[s].2 {
                        Some(fid) => (fid as int) < old(self).store.blocks@.len()
                            && old(self).store.blocks@[fid as int].is_some()
                            && seq_sum(old(self).store.cache.vals_spec(), f_entry_device_refs(fid)) == 1,
                        None => true,
                    }
                },
                bi as nat == count_none_fills(sources@.subrange(0, idx as int)),
                forall|b: BlockId| #[trigger] held_at(self._ghost_held@, b) + bid_seq_count(blocks@.subrange(0, bi as int), b)
                    == held_at(old(self)._ghost_held@, b) + copy_list_refs(copies@, b),
                forall|b: BlockId| copy_list_priv_write_refs(copies@, b) == bid_seq_count(blocks@.subrange(0, bi as int), b),
                forall|b: BlockId| copy_list_slot_write_refs(copies@, b) == 0,
                forall|j: int| 0 <= j < blocks@.len() ==> {
                    let bid = #[trigger] blocks@[j];
                    &&& (bid as int) < self.store.blocks@.len()
                    &&& self.store.blocks@[bid as int].is_some()
                    &&& self.store.blocks@[bid as int].unwrap().has_storage_spec()
                },
                forall|c: int|
                    #![trigger copies@[c]]
                    0 <= c < copies@.len() ==> {
                        &&& copies@[c].fill == sources@[c].2.is_some()
                        &&& copies@[c].memory == memory
                        &&& copies@[c].deadline.is_none()
                        &&& copies@[c].reads@.len() == 1
                        &&& copies@[c].reads@[0] == sources@[c].1
                        &&& seq_sum(self.store.cache.vals_spec(), f_entry_host_refs(copies@[c].reads@[0])) == 1
                        &&& match copies@[c].to {
                            Target::Owner { key: Some(_), .. } => true,
                            _ => false,
                        }
                        &&& (copies@[c].fill ==> sources@[c].2 == Some(copies@[c].write)
                            && seq_sum(self.store.cache.vals_spec(), f_entry_device_refs(copies@[c].write)) == 1)
                        &&& (!copies@[c].fill ==> (copies@[c].write as int) < self.store.blocks@.len()
                            && self.store.blocks@[copies@[c].write as int].is_some()
                            && self.store.blocks@[copies@[c].write as int].unwrap().has_storage_spec())
                    },
            ensures
                idx == sources@.len(),
            decreases sources@.len() - idx,
        {
            let ghost pre_bi = bi;
            let ghost pre_copies = copies@;
            let (key, host_id, fills) = sources[idx];
            let fill = fills.is_some();
            proof {
                assert(sources@[idx as int].1 == host_id);
                assert((host_id as int) < old(self).store.blocks@.len()
                    && old(self).store.blocks@[host_id as int].is_some());
                assert((host_id as int) < self.store.blocks@.len()
                    && self.store.blocks@[host_id as int].is_some());
            }
            let write_id = match fills {
                Some(fid) => {
                    proof {
                        assert(sources@[idx as int].2 == Some(fid));
                        assert((fid as int) < old(self).store.blocks@.len()
                            && old(self).store.blocks@[fid as int].is_some());
                        assert((fid as int) < self.store.blocks@.len()
                            && self.store.blocks@[fid as int].is_some());
                    }
                    self.retain_block(fid);
                    fid
                }
                None => {
                    proof {
                        assert(sources@ =~= sources@.subrange(0, idx as int) + sources@.subrange(idx as int, sources@.len() as int));
                        lemma_seq_sum_concat(
                            sources@.subrange(0, idx as int),
                            sources@.subrange(idx as int, sources@.len() as int),
                            f_is_none_fill(),
                        );
                        assert(sources@.subrange(idx as int, sources@.len() as int)[0] == sources@[idx as int]);
                        assert(f_is_none_fill()(sources@[idx as int]) == 1nat);
                        lemma_seq_sum_at(
                            sources@.subrange(idx as int, sources@.len() as int),
                            0,
                            f_is_none_fill(),
                        );
                        assert(bi < blocks@.len());
                    }
                    if bi >= blocks.len() {
                        break;
                    }
                    let bid = blocks[bi];
                    bi = bi + 1;
                    bid
                }
            };
            self.retain_block(host_id);
            let mut reads: Vec<BlockId> = Vec::new();
            reads.push(host_id);
            let position = sat_add_u32(at, idx as u32);
            let target = Target::Owner {
                owner,
                class,
                at: position,
                key: Some(key),
            };
            let cp = Copy {
                memory,
                reads,
                write: write_id,
                to: target,
                fill,
                deadline: None,
            };
            let ghost pushed_cp = cp;
            copies.push(cp);
            proof {
                assert(sources@.subrange(0, idx as int).push(sources@[idx as int])
                    =~= sources@.subrange(0, idx + 1));
                lemma_seq_sum_push(sources@.subrange(0, idx as int), sources@[idx as int], f_is_none_fill());
                assert(pushed_cp.reads@ =~= Seq::empty().push(host_id));
                if fills.is_none() {
                    assert(blocks@.subrange(0, pre_bi as int).push(write_id)
                        =~= blocks@.subrange(0, bi as int));
                }
                assert(copies@ =~= pre_copies.push(pushed_cp));
                assert(copy_is_priv_write(pushed_cp) == fills.is_none());
                assert(!super::copy_is_slot_write(pushed_cp));
                assert forall|b: BlockId| #[trigger] held_at(self._ghost_held@, b) + bid_seq_count(blocks@.subrange(0, bi as int), b)
                    == held_at(old(self)._ghost_held@, b) + copy_list_refs(copies@, b)
                by {
                    lemma_seq_sum_push(Seq::empty(), host_id, f_bid_count(b));
                    lemma_seq_sum_push(pre_copies, pushed_cp, f_copy_refs(b));
                    if fills.is_none() {
                        lemma_seq_sum_push(blocks@.subrange(0, pre_bi as int), write_id, f_bid_count(b));
                    }
                };
                assert forall|b: BlockId| copy_list_priv_write_refs(copies@, b)
                    == bid_seq_count(blocks@.subrange(0, bi as int), b)
                by {
                    assert(copy_list_priv_write_refs(pre_copies, b)
                        == bid_seq_count(blocks@.subrange(0, pre_bi as int), b));
                    lemma_seq_sum_push(pre_copies, pushed_cp, f_copy_priv_write_refs(b));
                    if fills.is_none() {
                        lemma_seq_sum_push(blocks@.subrange(0, pre_bi as int), write_id, f_bid_count(b));
                    }
                };
                assert forall|b: BlockId| #[trigger] copy_list_slot_write_refs(copies@, b) == 0 by {
                    assert(copy_list_slot_write_refs(pre_copies, b) == 0);
                    lemma_seq_sum_push(pre_copies, pushed_cp, f_copy_slot_write_refs(b));
                };
            }
            idx = idx + 1;
        }
        proof {
            assert(sources@.subrange(0, sources@.len() as int) =~= sources@);
            assert(bi == blocks@.len());
            assert(blocks@.subrange(0, blocks@.len() as int) =~= blocks@);
            assert(super::copy_list_fill_disjoint(copies@)) by {
                assert forall|i: int, j: int|
                    #![trigger copies@[i], copies@[j]]
                    0 <= i < j < copies@.len() implies super::copy_fill_disjoint_pair(copies@[i], copies@[j])
                by {
                    if copies@[i].fill && copies@[j].fill {
                        assert(sources@[i].2 == Some(copies@[i].write));
                        assert(sources@[j].2 == Some(copies@[j].write));
                        assert(copies@[i].write != copies@[j].write);
                    }
                };
            };
            assert forall|i: int, k: (QueueId, RequestId), j: int|
                #![trigger copies@[i], self.workload.copies.map_view()[k]@[j]]
                0 <= i < copies@.len()
                    && self.workload.copies.dom_spec().contains(k)
                    && 0 <= j < self.workload.copies.map_view()[k]@.len()
                implies super::copy_fill_disjoint_pair(copies@[i], self.workload.copies.map_view()[k]@[j])
            by {
                if copies@[i].fill {
                    let fid = copies@[i].write;
                    assert(sources@[i].2 == Some(fid));
                    assert(!super::copies_has_fill(self.workload.copies.map_view(), fid, memory));
                    let other = self.workload.copies.map_view()[k]@[j];
                    if other.fill && other.write == fid && copies@[i].memory.meets_spec(other.memory) {
                        let m0 = memory.0;
                        let om0 = other.memory.0;
                        assert((om0 & m0) == (m0 & om0)) by (bit_vector);
                        assert(other.memory.meets_spec(memory));
                        assert(super::copies_has_fill(self.workload.copies.map_view(), fid, memory));
                    }
                }
            };
        }
        copies
    }

    /// Whether a device copy can supply this group's host store. Tail
    /// selection and the eventual store must apply the same visibility
    /// rules even after another epoch has published the same key.
    fn store_visible(
        &self,
        client: ClientId,
        memory: Memories,
        regions: &[u8],
        bid: BlockId,
        maker: Option<u64>,
    ) -> bool
        requires
            self.inv(),
    {
        super::util::contains_u8(regions, self.store.region(bid))
            && self.store.valid(bid).meets(memory)
            && self.topology.visible(maker, client)
            && !self.block_in_closed_region(bid)
    }

    /// Looks up the cache block occupying a physical page of a group.
    /// The result includes its class and whether the host already has
    /// every part the group would copy. Private (uncached) pages and copies not visible to this
    /// session are omitted; published cached blocks held by running readers are included so
    /// switch-reclaim tail demand, holder identification, and yielding offload see every cached
    /// block past the bound (`DemoteUnheld` filters held blocks by scheduler holder count).
    pub fn cached_page(
        &self,
        client: ClientId,
        group: GroupId,
        arena: u32,
        offset: u64,
    ) -> Option<(Key, u8, bool)>
        requires
            self.inv(),
    {
        let bid = match self.paging.places.get(&(arena, offset)) {
            Some(id) => *id as BlockId,
            None => return None,
        };
        if bid >= self.store.blocks.len() {
            return None;
        }
        let key = match &self.store.blocks[bid] {
            Some(block) => match block.cached {
                Some(key) => key,
                None => return None,
            },
            None => return None,
        };
        let entry = match self.store.cache_get(&key) {
            Some(entry) => entry,
            None => return None,
        };
        let gidx = match self.workload.groups_find(client, group) {
            Some(idx) => idx,
            None => return None,
        };
        let regions = &self.workload.groups.val_at(gidx).regions;
        let class = entry.class as usize;
        if class >= regions.len() {
            return None;
        }
        let memory = self.memory(client, group);
        let mut i = 0usize;
        while i < entry.device.len()
            invariant
                self.inv(),
                class < regions@.len(),
            decreases entry.device@.len() - i,
        {
            let (device, maker) = entry.device[i];
            if device == bid && self.store_visible(client, memory, regions[class].as_slice(), bid, maker) {
                let hosted = match entry.host {
                    Some((host, made, _)) => self.topology.visible(made, client)
                        && self.store.valid(host).meets(self.workload.parts(client, group, entry.class)),
                    None => false,
                };
                return Some((key, entry.class, hosted));
            }
            i = i + 1;
        }
        None
    }

    /// The cached blocks a store of `keys` copies to the host, in key order: for each key with a
    /// device copy that `group` sees in its own regions, the device block, the host region and
    /// units of the copy, the host block it fills when the entry has one that lacks the group's
    /// parts (`None` for a new host block), the parts it writes, and the entry's class. No two
    /// sources fill the same host block, and none fills a block another copy already fills.
    fn store_sources(
        &self,
        client: ClientId,
        group: GroupId,
        gidx: usize,
        memory: Memories,
        maker: Option<u64>,
        keys: &[Key],
    ) -> (sources: Vec<StoreSource>)
        requires
            self.inv(),
            gidx < self.workload.groups.keys_spec().len(),
        ensures
            forall|s: int|
                #![trigger sources@[s]]
                0 <= s < sources@.len() ==> {
                    &&& (sources@[s].1 as int) < self.store.blocks@.len()
                    &&& self.store.blocks@[sources@[s].1 as int].is_some()
                    &&& seq_sum(self.store.cache.vals_spec(), f_entry_device_refs(sources@[s].1)) == 1
                    &&& match sources@[s].4 {
                        Some(hid) => {
                            &&& !super::copies_has_fill(self.workload.copies.map_view(), hid, Memories::ALL)
                            &&& (hid as int) < self.store.blocks@.len()
                            &&& self.store.blocks@[hid as int].is_some()
                            &&& seq_sum(self.store.cache.vals_spec(), f_entry_host_refs(hid)) == 1
                        }
                        None => true,
                    }
                },
            forall|a: int, b: int|
                #![trigger sources@[a], sources@[b]]
                0 <= a < b < sources@.len() ==> match (sources@[a].4, sources@[b].4) {
                    (Some(h1), Some(h2)) => h1 != h2,
                    _ => true,
                },
    {
        // `(key, device_id, host_region, units, fill_host_or_none, write_parts, class)`
        let mut sources: Vec<StoreSource> = Vec::new();
        let mut ki: usize = 0;
        while ki < keys.len()
            invariant
                self.inv(),
                gidx < self.workload.groups.keys_spec().len(),
                0 <= ki <= keys@.len(),
                forall|s: int|
                    #![trigger sources@[s]]
                    0 <= s < sources@.len() ==> {
                        &&& (sources@[s].1 as int) < self.store.blocks@.len()
                        &&& self.store.blocks@[sources@[s].1 as int].is_some()
                        &&& seq_sum(self.store.cache.vals_spec(), f_entry_device_refs(sources@[s].1)) == 1
                        &&& match sources@[s].4 {
                            Some(hid) => {
                                &&& !super::copies_has_fill(self.workload.copies.map_view(), hid, Memories::ALL)
                                &&& (hid as int) < self.store.blocks@.len()
                                &&& self.store.blocks@[hid as int].is_some()
                                &&& seq_sum(self.store.cache.vals_spec(), f_entry_host_refs(hid)) == 1
                            }
                            None => true,
                        }
                    },
                forall|a: int, b: int|
                    #![trigger sources@[a], sources@[b]]
                    0 <= a < b < sources@.len() ==> match (sources@[a].4, sources@[b].4) {
                        (Some(h1), Some(h2)) => h1 != h2,
                        _ => true,
                    },
            decreases keys@.len() - ki,
        {
            let key = keys[ki];
            let cidx = match self.store.cache_find(&key) {
                Some(idx) => idx,
                None => {
                    ki = ki + 1;
                    continue;
                }
            };
            let entry_class = self.store.cache.val_at(cidx).class;
            if (entry_class as usize) >= self.workload.groups.val_at(gidx).regions.len() {
                ki = ki + 1;
                continue;
            }
            // Find a device copy in one of the group's regions for `entry_class`.
            let mut dev_id: Option<BlockId> = None;
            let dev_len = self.store.cache.val_at(cidx).device.len();
            let mut di: usize = 0;
            while di < dev_len
                invariant_except_break
                    dev_id.is_none(),
                invariant
                    self.inv(),
                    gidx < self.workload.groups.keys_spec().len(),
                    cidx < self.store.cache.keys_spec().len(),
                    (entry_class as usize) < self.workload.groups.vals_spec()[gidx as int].regions@.len(),
                    dev_len == self.store.cache.vals_spec()[cidx as int].device@.len(),
                    0 <= di <= dev_len,
                ensures
                    match dev_id {
                        Some(bid) => (bid as int) < self.store.blocks@.len() && self.store.blocks@[bid as int].is_some()
                            && seq_sum(self.store.cache.vals_spec(), f_entry_device_refs(bid)) == 1,
                        None => true,
                    },
                decreases dev_len - di,
            {
                let (bid, dev_maker) = self.store.cache.val_at(cidx).device[di];
                let regions = &self.workload.groups.val_at(gidx).regions[entry_class as usize];
                if self.store_visible(client, memory, regions.as_slice(), bid, dev_maker) {
                    proof {
                        lemma_seq_sum_at(
                            self.store.cache.vals_spec()[cidx as int].device@,
                            di as int,
                            f_device_refs(bid),
                        );
                        lemma_seq_sum_at(
                            self.store.cache.vals_spec(),
                            cidx as int,
                            f_entry_refs(bid),
                        );
                        lemma_seq_sum_at(
                            self.store.cache.vals_spec(),
                            cidx as int,
                            f_entry_device_refs(bid),
                        );
                        assert(block_roles_ok_fields(
                            self.store.cache.vals_spec(),
                            self.workload.owners.vals_spec(),
                            self.workload.groups.vals_spec(),
                            self.store.holds.vals_spec(),
                            self.workload.copies.vals_spec(),
                            self.handoffs.imported_sources.vals_spec(),
                            self._ghost_held@,
                            self._ghost_priv@,
                            self._ghost_commit@,
                            bid,
                        ));
                        self.lemma_held_is_live(bid);
                    }
                    dev_id = Some(bid);
                    break;
                }
                di = di + 1;
            }
            let block_id = match dev_id {
                Some(bid) => bid,
                None => {
                    ki = ki + 1;
                    continue;
                }
            };
            let parts = self.workload.parts(client, group, entry_class);
            let (fill_host, write_parts) = match self.store.cache.val_at(cidx).host {
                None => (None, parts),
                Some((host_id, made, _)) => {
                    let lacking = self.store.valid(host_id).lacking(parts);
                    if lacking.is_empty() || made != maker || self.filling(host_id, Memories::ALL) {
                        ki = ki + 1;
                        continue;
                    }
                    let mut dup_fill = false;
                    let mut si_chk: usize = 0;
                    while si_chk < sources.len()
                        invariant_except_break
                            !dup_fill,
                        invariant
                            0 <= si_chk <= sources@.len(),
                            forall|s: int|
                                #![trigger sources@[s]]
                                0 <= s < si_chk ==> sources@[s].4 != Some(host_id),
                        ensures
                            !dup_fill ==> forall|s: int|
                                #![trigger sources@[s]]
                                0 <= s < sources@.len() ==> sources@[s].4 != Some(host_id),
                        decreases sources@.len() - si_chk,
                    {
                        if sources[si_chk].4 == Some(host_id) {
                            dup_fill = true;
                            break;
                        }
                        si_chk = si_chk + 1;
                    }
                    if dup_fill {
                        ki = ki + 1;
                        continue;
                    }
                    proof {
                        lemma_seq_sum_at(
                            self.store.cache.vals_spec(),
                            cidx as int,
                            f_entry_refs(host_id),
                        );
                        lemma_seq_sum_at(
                            self.store.cache.vals_spec(),
                            cidx as int,
                            f_entry_host_refs(host_id),
                        );
                        assert(block_roles_ok_fields(
                            self.store.cache.vals_spec(),
                            self.workload.owners.vals_spec(),
                            self.workload.groups.vals_spec(),
                            self.store.holds.vals_spec(),
                            self.workload.copies.vals_spec(),
                            self.handoffs.imported_sources.vals_spec(),
                            self._ghost_held@,
                            self._ghost_priv@,
                            self._ghost_commit@,
                            host_id,
                        ));
                        self.lemma_held_is_live(host_id);
                    }
                    (Some(host_id), lacking)
                }
            };
            let (region, units) = match fill_host {
                Some(host_id) => (self.store.region(host_id), self.store.units(host_id)),
                None => match self.host_units(client, entry_class, block_id) {
                    Ok(pair) => pair,
                    Err(_) => {
                        ki = ki + 1;
                        continue;
                    }
                },
            };
            sources.push((key, block_id, region, units, fill_host, write_parts, entry_class));
            ki = ki + 1;
        }
        sources
    }

    #[verifier::spinoff_prover]
    pub(crate) fn store(
        &mut self,
        queue: QueueId,
        id: RequestId,
        group: GroupId,
        keys: &[Key],
        tier: Medium,
        reservation: Option<u64>,
    ) -> (res: Taken)
        requires
            old(self).inv(),
            old(self).topology.sessions.dom_spec().contains(queue.0),
            !old(self).workload.copies.dom_spec().contains((queue, id)),
            !old(self).handoffs.imports.dom_spec().contains((queue, id)),
        ensures
            final(self).inv(),
            held_eq(final(self)._ghost_held@, old(self)._ghost_held@),
            held_eq(final(self)._ghost_priv@, old(self)._ghost_priv@),
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            super::keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@.len() == old(self).topology.regions@.len(),
    {
        let client = queue.0;
        let gidx = match self.workload.groups_find(client, group) {
            Some(i) => i,
            None => return Err(Cause::Group),
        };
        if !medium_eq(tier, Medium::Host) {
            return Err(Cause::Class);
        }
        let memory = self.memory(client, group);
        let maker = self.topology.made_by(client);

        let sources = self.store_sources(client, group, gidx, memory, maker, keys);
        if sources.len() == 0 {
            return Ok(Some(Completion::Stored { keys: Vec::new() }));
        }
        let region = sources[0].2;
        let size = sources[0].3;
        let class = sources[0].6;

        // One request stores blocks of one class, host region and size.
        let mut filtered: Vec<(Key, BlockId, Option<BlockId>, Memories)> = Vec::new();
        let mut new_count: u32 = 0;
        let mut fi: usize = 0;
        let ghost mut filtered_src: Seq<int> = Seq::empty();
        let ghost f_is_new: spec_fn((Key, BlockId, Option<BlockId>, Memories)) -> nat =
            |x: (Key, BlockId, Option<BlockId>, Memories)| if x.2.is_none() { 1nat } else { 0nat };
        while fi < sources.len()
            invariant
                self.topology.sessions == old(self).topology.sessions,
                self.handoffs.imports == old(self).handoffs.imports,
                0 <= fi <= sources@.len(),
                f_is_new == (|x: (Key, BlockId, Option<BlockId>, Memories)| if x.2.is_none() { 1nat } else { 0nat }),
                new_count as nat == seq_sum(filtered@, f_is_new),
                filtered_src.len() == filtered@.len(),
                forall|s: int| 0 <= s < sources@.len() ==> {
                    &&& ((#[trigger] sources@[s]).1 as int) < old(self).store.blocks@.len()
                    &&& old(self).store.blocks@[sources@[s].1 as int].is_some()
                    &&& seq_sum(old(self).store.cache.vals_spec(), f_entry_device_refs(sources@[s].1)) == 1
                    &&& match sources@[s].4 {
                        Some(hid) => (hid as int) < old(self).store.blocks@.len()
                            && old(self).store.blocks@[hid as int].is_some()
                            && seq_sum(old(self).store.cache.vals_spec(), f_entry_host_refs(hid)) == 1,
                        None => true,
                    }
                },
                forall|p: int|
                    #![trigger filtered_src[p]]
                    0 <= p < filtered@.len() ==> {
                        &&& 0 <= filtered_src[p] < fi
                        &&& filtered@[p].1 == sources@[filtered_src[p]].1
                        &&& filtered@[p].2 == sources@[filtered_src[p]].4
                    },
                forall|a: int, b: int|
                    #![trigger filtered_src[a], filtered_src[b]]
                    0 <= a < b < filtered@.len() ==> filtered_src[a] < filtered_src[b],
            decreases sources@.len() - fi,
        {
            let (key, dev_id, other_reg, units, fill_host, write_parts, of_class) = sources[fi];
            if other_reg == region && units == size && of_class == class {
                if fill_host.is_none() {
                    if new_count == u32::MAX {
                        break;
                    }
                    new_count = new_count + 1;
                }
                let ghost pre_f = filtered@;
                let item = (key, dev_id, fill_host, write_parts);
                filtered.push(item);
                proof {
                    assert(f_is_new(item) == (if fill_host.is_none() { 1nat } else { 0nat }));
                    lemma_seq_sum_push(pre_f, item, f_is_new);
                    filtered_src = filtered_src.push(fi as int);
                }
            }
            fi = fi + 1;
        }

        // A host copy takes units of the class's host region, as long as its free runs hold them:
        // those of the store's reservation when it names one, else those no reservation holds.
        let encoding = self.topology.representation(queue.0, class);
        let held_by = match reservation {
            Some(r) => Some((queue.0, r)),
            None => None,
        };
        let blocks = self.obtain((region, held_by), class, encoding, new_count, size, Validity::NOWHERE);
        let ghost after_obt = self._ghost_held@;
        let ghost after_obt_gp = self._ghost_priv@;
        proof {
            assert forall|bid: BlockId| #[trigger] held_at(old(self)._ghost_priv@, bid) <= held_at(old(self)._ghost_held@, bid)
            by {
                assert(block_roles_ok_fields(
                    old(self).store.cache.vals_spec(),
                    old(self).workload.owners.vals_spec(),
                    old(self).workload.groups.vals_spec(),
                    old(self).store.holds.vals_spec(),
                    old(self).workload.copies.vals_spec(),
                    old(self).handoffs.imported_sources.vals_spec(),
                    old(self)._ghost_held@,
                    old(self)._ghost_priv@,
                    old(self)._ghost_commit@,
                    bid,
                ));
            };
            assert forall|bid: BlockId| #[trigger] held_at(old(self)._ghost_commit@, bid) <= held_at(old(self)._ghost_held@, bid)
            by {
                assert(block_roles_ok_fields(
                    old(self).store.cache.vals_spec(),
                    old(self).workload.owners.vals_spec(),
                    old(self).workload.groups.vals_spec(),
                    old(self).store.holds.vals_spec(),
                    old(self).workload.copies.vals_spec(),
                    old(self).handoffs.imported_sources.vals_spec(),
                    old(self)._ghost_held@,
                    old(self)._ghost_priv@,
                    old(self)._ghost_commit@,
                    bid,
                ));
            };
        }
        if blocks.len() < new_count as usize {
            // A shortage returns the units taken, which leaves every count as before the store.
            self.release_obtained(&blocks, Ghost(old(self)._ghost_held@), Ghost(old(self)._ghost_priv@));
            return Ok(Some(Completion::Shortage { owner: None, rollback_pages: Vec::new() }));
        }

        let mut from: Vec<Page> = Vec::new();
        let mut to: Vec<Page> = Vec::new();
        let mut copies: Vec<Copy> = Vec::new();
        let mut written: Vec<u64> = Vec::new();
        let mut stated: Vec<Key> = Vec::with_capacity(filtered.len());
        let mut bi: usize = 0;
        let mut idx: usize = 0;
        while idx < filtered.len()
            invariant
                self.topology.sessions == old(self).topology.sessions,
                self.handoffs.imports == old(self).handoffs.imports,
                self.inv(),
                self._ghost_priv@ == after_obt_gp,
                self._ghost_commit@ == old(self)._ghost_commit@,
                super::keeps_outputs(*old(self), *self),
                self.workload.now == old(self).workload.now,
                self.topology.regions@.len() == old(self).topology.regions@.len(),
                self.workload.copies == old(self).workload.copies,
                self.store.cache == old(self).store.cache,
                self.store.blocks@.len() >= old(self).store.blocks@.len(),
                forall|b: int| 0 <= b < old(self).store.blocks@.len() && old(self).store.blocks@[b].is_some()
                    ==> self.store.blocks@[b].is_some(),
                0 <= idx <= filtered@.len(),
                copies@.len() == idx,
                f_is_new == (|x: (Key, BlockId, Option<BlockId>, Memories)| if x.2.is_none() { 1nat } else { 0nat }),
                blocks@.len() == seq_sum(filtered@, f_is_new),
                blocks@.len() <= usize::MAX,
                bi as nat == seq_sum(filtered@.subrange(0, idx as int), f_is_new),
                0 <= bi <= blocks@.len(),
                filtered_src.len() == filtered@.len(),
                forall|s: int| 0 <= s < sources@.len() ==> {
                    &&& ((#[trigger] sources@[s]).1 as int) < old(self).store.blocks@.len()
                    &&& old(self).store.blocks@[sources@[s].1 as int].is_some()
                    &&& seq_sum(old(self).store.cache.vals_spec(), f_entry_device_refs(sources@[s].1)) == 1
                    &&& match sources@[s].4 {
                        Some(hid) => (hid as int) < old(self).store.blocks@.len()
                            && old(self).store.blocks@[hid as int].is_some()
                            && seq_sum(old(self).store.cache.vals_spec(), f_entry_host_refs(hid)) == 1,
                        None => true,
                    }
                },
                forall|p: int|
                    #![trigger filtered_src[p]]
                    0 <= p < filtered@.len() ==> {
                        &&& 0 <= filtered_src[p] < sources@.len()
                        &&& filtered@[p].1 == sources@[filtered_src[p]].1
                        &&& filtered@[p].2 == sources@[filtered_src[p]].4
                    },
                forall|bid: BlockId| #[trigger] held_at(after_obt, bid)
                    == held_at(old(self)._ghost_held@, bid) + bid_seq_count(blocks@, bid),
                forall|bid: BlockId| #[trigger] held_at(after_obt_gp, bid)
                    == held_at(old(self)._ghost_priv@, bid) + bid_seq_count(blocks@, bid),
                forall|bid: BlockId| #[trigger] held_at(self._ghost_held@, bid)
                    + bid_seq_count(blocks@.subrange(0, bi as int), bid)
                    == held_at(after_obt, bid) + copy_list_refs(copies@, bid),
                forall|bid: BlockId| copy_list_priv_write_refs(copies@, bid)
                    == bid_seq_count(blocks@.subrange(0, bi as int), bid),
                forall|bid: BlockId| copy_list_slot_write_refs(copies@, bid) == 0,
                forall|c: int|
                    #![trigger copies@[c]]
                    0 <= c < copies@.len() ==> {
                        &&& copies@[c].fill == filtered@[c].2.is_some()
                        &&& copies@[c].deadline.is_none()
                        &&& copies@[c].reads@.len() == 1
                        &&& copies@[c].reads@[0] == filtered@[c].1
                        &&& seq_sum(self.store.cache.vals_spec(), f_entry_device_refs(copies@[c].reads@[0])) == 1
                        &&& match copies@[c].to {
                            Target::Entry { remote: false, .. } => true,
                            _ => false,
                        }
                        &&& (copies@[c].fill ==> filtered@[c].2 == Some(copies@[c].write)
                            && seq_sum(self.store.cache.vals_spec(), f_entry_host_refs(copies@[c].write)) == 1)
                    },
            decreases filtered@.len() - idx,
        {
            let ghost pre_bi = bi;
            let ghost pre_copies = copies@;
            let (key, dev_id, fill_host, write_parts) = filtered[idx];
            proof {
                let s_idx = filtered_src[idx as int];
                assert(sources@[s_idx].1 == dev_id);
                assert(sources@[s_idx].4 == fill_host);
            }
            stated.push(key);
            let (write_id, fill) = match fill_host {
                Some(hid) => {
                    self.retain_block(hid);
                    (hid, true)
                }
                None => {
                    proof {
                        let pre_sub = filtered@.subrange(0, idx as int);
                        let suf = filtered@.subrange(idx as int, filtered@.len() as int);
                        assert(filtered@ =~= pre_sub + suf);
                        lemma_seq_sum_concat(pre_sub, suf, f_is_new);
                        crate::collections::lemma_seq_sum_at(suf, 0, f_is_new);
                        assert(suf[0] == filtered@[idx as int]);
                        assert(suf[0].2.is_none());
                        assert(f_is_new(suf[0]) == 1nat);
                        assert(bi < blocks@.len());
                    }
                    let bid = blocks[bi];
                    bi = bi + 1;
                    (bid, false)
                }
            };
            written.push(self.stated_parts(client, group, class, write_parts));
            let druns = self.block_stated(dev_id);
            let mut r1: usize = 0;
            while r1 < druns.len()
                invariant
                    self.topology.sessions == old(self).topology.sessions,
                    self.handoffs.imports == old(self).handoffs.imports,
                    0 <= r1 <= druns@.len(),
                decreases druns@.len() - r1,
            {
                from.push(druns[r1]);
                r1 = r1 + 1;
            }
            let wruns = self.block_stated(write_id);
            let mut r2: usize = 0;
            while r2 < wruns.len()
                invariant
                    self.topology.sessions == old(self).topology.sessions,
                    self.handoffs.imports == old(self).handoffs.imports,
                    0 <= r2 <= wruns@.len(),
                decreases wruns@.len() - r2,
            {
                to.push(wruns[r2]);
                r2 = r2 + 1;
            }
            self.retain_block(dev_id);
            let mut reads: Vec<BlockId> = Vec::new();
            reads.push(dev_id);
            let cp = Copy {
                memory: write_parts,
                reads,
                write: write_id,
                to: Target::Entry { key, remote: false },
                fill,
                deadline: None,
            };
            let ghost pushed_cp = cp;
            copies.push(cp);
            proof {
                assert(filtered@.subrange(0, idx as int).push(filtered@[idx as int])
                    =~= filtered@.subrange(0, idx + 1));
                assert(f_is_new(filtered@[idx as int]) == (if fill_host.is_none() { 1nat } else { 0nat }));
                lemma_seq_sum_push(filtered@.subrange(0, idx as int), filtered@[idx as int], f_is_new);
                assert(pushed_cp.reads@ =~= Seq::empty().push(dev_id));
                if fill_host.is_none() {
                    assert(blocks@.subrange(0, pre_bi as int).push(write_id)
                        =~= blocks@.subrange(0, bi as int));
                }
                assert(copies@ =~= pre_copies.push(pushed_cp));
                assert(copy_is_priv_write(pushed_cp) == fill_host.is_none());
                assert(!super::copy_is_slot_write(pushed_cp));
                assert forall|bid: BlockId| #[trigger] held_at(self._ghost_held@, bid)
                    + bid_seq_count(blocks@.subrange(0, bi as int), bid)
                    == held_at(after_obt, bid) + copy_list_refs(copies@, bid)
                by {
                    lemma_seq_sum_push(Seq::empty(), dev_id, f_bid_count(bid));
                    lemma_seq_sum_push(pre_copies, pushed_cp, f_copy_refs(bid));
                    if fill_host.is_none() {
                        lemma_seq_sum_push(blocks@.subrange(0, pre_bi as int), write_id, f_bid_count(bid));
                    }
                };
                assert forall|bid: BlockId| copy_list_priv_write_refs(copies@, bid)
                    == bid_seq_count(blocks@.subrange(0, bi as int), bid)
                by {
                    assert(copy_list_priv_write_refs(pre_copies, bid)
                        == bid_seq_count(blocks@.subrange(0, pre_bi as int), bid));
                    lemma_seq_sum_push(pre_copies, pushed_cp, f_copy_priv_write_refs(bid));
                    if fill_host.is_none() {
                        lemma_seq_sum_push(blocks@.subrange(0, pre_bi as int), write_id, f_bid_count(bid));
                    }
                };
                assert forall|bid: BlockId| #[trigger] copy_list_slot_write_refs(copies@, bid) == 0 by {
                    assert(copy_list_slot_write_refs(pre_copies, bid) == 0);
                    lemma_seq_sum_push(pre_copies, pushed_cp, f_copy_slot_write_refs(bid));
                };
            }
            idx = idx + 1;
        }
        proof {
            assert(filtered@.subrange(0, filtered@.len() as int) =~= filtered@);
            assert(bi == blocks@.len());
            assert(blocks@.subrange(0, blocks@.len() as int) =~= blocks@);
            assert forall|b: BlockId|
                (held_at(self._ghost_priv@, b) - copy_list_priv_write_refs(copies@, b)) + copy_list_refs(copies@, b)
                    <= held_at(self._ghost_held@, b)
                && held_at(self._ghost_commit@, b) + copy_list_refs(copies@, b)
                    <= held_at(self._ghost_held@, b)
            by {
                assert(block_roles_ok_fields(
                    old(self).store.cache.vals_spec(),
                    old(self).workload.owners.vals_spec(),
                    old(self).workload.groups.vals_spec(),
                    old(self).store.holds.vals_spec(),
                    old(self).workload.copies.vals_spec(),
                    old(self).handoffs.imported_sources.vals_spec(),
                    old(self)._ghost_held@,
                    old(self)._ghost_priv@,
                    old(self)._ghost_commit@,
                    b,
                ));
            };
            assert(super::copy_list_fill_disjoint(copies@)) by {
                assert forall|i: int, j: int|
                    #![trigger copies@[i], copies@[j]]
                    0 <= i < j < copies@.len() implies super::copy_fill_disjoint_pair(copies@[i], copies@[j])
                by {
                    if copies@[i].fill && copies@[j].fill {
                        let si = filtered_src[i];
                        let sj = filtered_src[j];
                        assert(0 <= si < sj < sources@.len());
                        assert(sources@[si].4 == Some(copies@[i].write));
                        assert(sources@[sj].4 == Some(copies@[j].write));
                        assert(copies@[i].write != copies@[j].write);
                    }
                };
            };
            assert forall|i: int, k: (QueueId, RequestId), j: int|
                #![trigger copies@[i], self.workload.copies.map_view()[k]@[j]]
                0 <= i < copies@.len()
                    && self.workload.copies.dom_spec().contains(k)
                    && 0 <= j < self.workload.copies.map_view()[k]@.len()
                implies super::copy_fill_disjoint_pair(copies@[i], self.workload.copies.map_view()[k]@[j])
            by {
                if copies@[i].fill {
                    let si = filtered_src[i];
                    let hid = copies@[i].write;
                    assert(sources@[si].4 == Some(hid));
                    assert(!super::copies_has_fill(self.workload.copies.map_view(), hid, Memories::ALL));
                    let other = self.workload.copies.map_view()[k]@[j];
                    if other.fill && other.write == hid && copies@[i].memory.meets_spec(other.memory) {
                        let cm0 = copies@[i].memory.0;
                        let om0 = other.memory.0;
                        assert((om0 & u64::MAX) != 0u64) by (bit_vector)
                            requires (cm0 & om0) != 0u64;
                        assert(other.memory.meets_spec(Memories::ALL));
                        assert(super::copies_has_fill(self.workload.copies.map_view(), hid, Memories::ALL));
                    }
                }
            };
            lemma_cached_reads_unowned(*self, copies@);
            assert forall|ci: int| 0 <= ci < copies@.len() && (#[trigger] copies@[ci]).fill implies {
                let b = copies@[ci].write;
                &&& seq_sum(self.workload.copies.vals_spec(), super::f_copy_list_priv_write_refs(b)) == 0
                &&& held_at(self._ghost_priv@, b) == 0
            } by {
                let b = copies@[ci].write;
                assert(block_roles_ok_fields(
                    self.store.cache.vals_spec(),
                    self.workload.owners.vals_spec(),
                    self.workload.groups.vals_spec(),
                    self.store.holds.vals_spec(),
                    self.workload.copies.vals_spec(),
                    self.handoffs.imported_sources.vals_spec(),
                    self._ghost_held@,
                    self._ghost_priv@,
                    self._ghost_commit@,
                    b,
                ));
            };
        }
        self.hold_copies((queue, id), copies);
        Ok(Some(Completion::Copy {
            group,
            keys: stated,
            from,
            to,
            encodings: None,
            parts: written,
        }))
    }

    pub(crate) fn save(
        &mut self,
        queue: QueueId,
        id: RequestId,
        owner: OwnerId,
        key: Key,
        units: u32,
    ) -> (res: Taken)
        requires
            old(self).inv(),
            old(self).topology.sessions.dom_spec().contains(queue.0),
            !old(self).workload.copies.dom_spec().contains((queue, id)),
            !old(self).handoffs.imports.dom_spec().contains((queue, id)),
        ensures
            final(self).inv(),
            held_eq(final(self)._ghost_held@, old(self)._ghost_held@),
            held_eq(final(self)._ghost_priv@, old(self)._ghost_priv@),
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            super::keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@.len() == old(self).topology.regions@.len(),
    {
        let client = queue.0;
        let (group, slot) = match self.workload.settled(client, owner) {
            Ok(idx) => {
                let g = self.workload.owners.val_at(idx).group;
                let s = self.workload.owners.val_at(idx).slot;
                proof {
                    lemma_seq_sum_at(self.workload.owners.vals_spec(), idx as int, f_owner_refs(s));
                    lemma_seq_sum_at(self.workload.owners.vals_spec(), idx as int, f_owner_slot_refs(s));
                    self.lemma_held_is_live(s);
                }
                (g, s)
            }
            Err(c) => return Err(c),
        };
        // R1: one save or restore of an owner's slot at a time.
        if self.copied(client, owner) {
            return Err(Cause::Copy);
        }
        let trajectory = match self.trajectory(client) {
            Ok(t) => t,
            Err(c) => return Err(c),
        };
        if let Some(entry) = self.store.cache_get(&key) {
            if entry.host.is_some() || entry.class != trajectory {
                return Err(Cause::Key);
            }
        }
        let region = match self.topology.class(client, trajectory) {
            Ok(c) => match c.host {
                Some((r, _)) => r,
                None => return Err(Cause::Class),
            },
            Err(e) => return Err(e),
        };
        if units == 0 {
            return Err(Cause::Size);
        }

        let parts = self.workload.parts(client, group, trajectory);
        let encoding = self.topology.representation(client, trajectory);
        let mut blocks = self.obtain((region, None), trajectory, encoding, 1, units, Validity::NOWHERE);
        let ghost obt_blocks = blocks@;
        let write = match blocks.pop() {
            Some(bid) => bid,
            None => {
                proof {
                    assert(obt_blocks.len() == 0);
                }
                return Ok(Some(Completion::Shortage { owner: Some(owner), rollback_pages: Vec::new() }));
            }
        };

        let from = self.block_stated(slot);
        let to = self.block_stated(write);
        let target = Target::Entry { key, remote: false };
        self.retain_block(slot);
        let mut reads: Vec<BlockId> = Vec::new();
        reads.push(slot);
        let copy = Copy {
            memory: parts,
            reads,
            write,
            to: target,
            fill: false,
            deadline: None,
        };
        let mut copies: Vec<Copy> = Vec::new();
        copies.push(copy);
        proof {
            assert(obt_blocks =~= Seq::empty().push(write));
            assert(copies@[0].reads@ =~= Seq::empty().push(slot));
            assert(copies@ =~= Seq::empty().push(copies@[0]));
            assert(copy_is_priv_write(copies@[0]) && !super::copy_is_slot_write(copies@[0]));
            assert forall|b: BlockId| #[trigger] held_at(self._ghost_held@, b)
                == held_at(old(self)._ghost_held@, b) + copy_list_refs(copies@, b)
            by {
                lemma_seq_sum_push(Seq::empty(), write, f_bid_count(b));
                lemma_seq_sum_push(Seq::empty(), slot, f_bid_count(b));
                lemma_seq_sum_push(Seq::empty(), copies@[0], f_copy_refs(b));
            };
            assert forall|b: BlockId| #[trigger] held_at(self._ghost_priv@, b)
                == held_at(old(self)._ghost_priv@, b) + copy_list_priv_write_refs(copies@, b)
            by {
                lemma_seq_sum_push(Seq::empty(), write, f_bid_count(b));
                lemma_seq_sum_push(Seq::empty(), copies@[0], f_copy_priv_write_refs(b));
            };
            assert forall|b: BlockId| #[trigger] copy_list_slot_write_refs(copies@, b) == 0 by {
                lemma_seq_sum_push(Seq::empty(), copies@[0], f_copy_slot_write_refs(b));
            };
            assert forall|b: BlockId| #[trigger] held_at(old(self)._ghost_priv@, b) <= held_at(old(self)._ghost_held@, b)
                && held_at(old(self)._ghost_commit@, b) <= held_at(old(self)._ghost_held@, b)
            by {
                assert(block_roles_ok_fields(
                    old(self).store.cache.vals_spec(),
                    old(self).workload.owners.vals_spec(),
                    old(self).workload.groups.vals_spec(),
                    old(self).store.holds.vals_spec(),
                    old(self).workload.copies.vals_spec(),
                    old(self).handoffs.imported_sources.vals_spec(),
                    old(self)._ghost_held@,
                    old(self)._ghost_priv@,
                    old(self)._ghost_commit@,
                    b,
                ));
            };
            assert forall|b: BlockId| #[trigger] held_at(self._ghost_commit@, b) + copy_list_refs(copies@, b)
                <= held_at(self._ghost_held@, b)
            by {
                assert(held_at(old(self)._ghost_priv@, b) <= held_at(old(self)._ghost_held@, b));
            };
            assert(block_roles_ok_fields(
                self.store.cache.vals_spec(),
                self.workload.owners.vals_spec(),
                self.workload.groups.vals_spec(),
                self.store.holds.vals_spec(),
                self.workload.copies.vals_spec(),
                self.handoffs.imported_sources.vals_spec(),
                self._ghost_held@,
                self._ghost_priv@,
                self._ghost_commit@,
                slot,
            ));
        }
        self.hold_copies((queue, id), copies);
        let mut stated_keys: Vec<Key> = Vec::new();
        stated_keys.push(key);
        let mut stated_parts: Vec<u64> = Vec::new();
        stated_parts.push(self.stated_parts(client, group, trajectory, parts));
        Ok(Some(Completion::Copy {
            group,
            keys: stated_keys,
            from,
            to,
            encodings: None,
            parts: stated_parts,
        }))
    }

    #[verifier::spinoff_prover]
    pub(crate) fn restore(
        &mut self,
        queue: QueueId,
        id: RequestId,
        owner: OwnerId,
        key: Key,
    ) -> (res: Taken)
        requires
            old(self).inv(),
            old(self).topology.sessions.dom_spec().contains(queue.0),
            !old(self).workload.copies.dom_spec().contains((queue, id)),
            !old(self).handoffs.imports.dom_spec().contains((queue, id)),
        ensures
            final(self).inv(),
            held_eq(final(self)._ghost_held@, old(self)._ghost_held@),
            held_eq(final(self)._ghost_priv@, old(self)._ghost_priv@),
            held_eq(final(self)._ghost_commit@, old(self)._ghost_commit@),
            super::keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@.len() == old(self).topology.regions@.len(),
    {
        let client = queue.0;
        let ghost mut owner_idx: int = 0;
        let (group, slot) = match self.workload.settled(client, owner) {
            Ok(idx) => {
                let g = self.workload.owners.val_at(idx).group;
                let s = self.workload.owners.val_at(idx).slot;
                proof {
                    owner_idx = idx as int;
                    self.workload.owners.lemma_map_view_at(idx as int);
                    lemma_seq_sum_at(self.workload.owners.vals_spec(), idx as int, f_owner_refs(s));
                    lemma_seq_sum_at(self.workload.owners.vals_spec(), idx as int, f_owner_slot_refs(s));
                    assert(block_roles_ok_fields(
                        self.store.cache.vals_spec(),
                        self.workload.owners.vals_spec(),
                        self.workload.groups.vals_spec(),
                        self.store.holds.vals_spec(),
                        self.workload.copies.vals_spec(),
                        self.handoffs.imported_sources.vals_spec(),
                        self._ghost_held@,
                        self._ghost_priv@,
                        self._ghost_commit@,
                        s,
                    ));
                    self.lemma_held_is_live(s);
                }
                (g, s)
            }
            Err(c) => return Err(c),
        };
        if self.copied(client, owner) {
            return Err(Cause::Copy);
        }
        let trajectory = match self.trajectory(client) {
            Ok(t) => t,
            Err(c) => return Err(c),
        };
        let cidx = match self.store.cache_find(&key) {
            Some(idx) if self.store.cache.val_at(idx).class == trajectory => idx,
            _ => return Err(Cause::Key),
        };
        let (host_id, written) = match self.store.cache.val_at(cidx).host {
            Some((h_id, maker, w))
                if self.topology.visible(maker, client) && self.loadable(client, group, trajectory, h_id) =>
            {
                proof {
                    lemma_seq_sum_at(self.store.cache.vals_spec(), cidx as int, f_entry_refs(h_id));
                    lemma_seq_sum_at(self.store.cache.vals_spec(), cidx as int, f_entry_host_refs(h_id));
                    self.lemma_held_is_live(h_id);
                }
                (h_id, w)
            }
            _ => return Err(Cause::Key),
        };
        let encodings = match self.convertible(client, trajectory, host_id, written) {
            Ok(enc) => enc,
            Err(c) => return Err(c),
        };

        let from = self.block_stated(host_id);
        let to = self.block_stated(slot);
        let target = Target::Slot { owner };
        self.retain_block(host_id);
        self.retain_block(slot);
        let mut reads: Vec<BlockId> = Vec::new();
        reads.push(host_id);
        let copy = Copy {
            memory: Memories::NONE,
            reads,
            write: slot,
            to: target,
            fill: false,
            deadline: None,
        };
        let mut copies: Vec<Copy> = Vec::new();
        copies.push(copy);
        proof {
            assert(copies@[0].reads@ =~= Seq::empty().push(host_id));
            assert(copies@ =~= Seq::empty().push(copies@[0]));
            assert(seq_sum(self.workload.owners.vals_spec(), f_owner_slot_refs(slot)) == 1);
            assert forall|c2: ClientId, o2: OwnerId|
                #![trigger self.workload.owners.map_view()[(c2, o2)]]
                self.workload.owners.dom_spec().contains((c2, o2))
                    && self.workload.owners.map_view()[(c2, o2)].slot == slot
            implies c2 == client && o2 == owner by {
                self.workload.owners.lemma_wf_lens();
                let idx2 = choose|i: int|
                    0 <= i < self.workload.owners.keys_spec().len()
                        && self.workload.owners.keys_spec()[i] == (c2, o2);
                self.workload.owners.lemma_map_view_at(idx2);
                assert(self.workload.owners.keys_spec()[owner_idx] == (client, owner));
                assert(self.workload.owners.vals_spec()[owner_idx].slot == slot);
                if idx2 != owner_idx {
                    let rem = self.workload.owners.vals_spec().remove(owner_idx);
                    crate::collections::lemma_seq_sum_remove(
                        self.workload.owners.vals_spec(),
                        owner_idx,
                        f_owner_slot_refs(slot),
                    );
                    let j2 = if idx2 < owner_idx { idx2 } else { idx2 - 1 };
                    assert(rem[j2] == self.workload.owners.vals_spec()[idx2]);
                    lemma_seq_sum_at(rem, j2, f_owner_slot_refs(slot));
                }
            };
            assert(seq_sum(self.workload.copies.vals_spec(), f_copy_list_slot_write_refs(slot)) == 0) by {
                self.workload.copies.lemma_wf_lens();
                assert forall|ti: int| 0 <= ti < self.workload.copies.vals_spec().len() implies
                    f_copy_list_slot_write_refs(slot)(self.workload.copies.vals_spec()[ti]) == 0
                by {
                    let tk = self.workload.copies.keys_spec()[ti];
                    self.workload.copies.lemma_map_view_at(ti);
                    assert forall|ci: int| 0 <= ci < self.workload.copies.vals_spec()[ti]@.len() implies
                        f_copy_slot_write_refs(slot)(self.workload.copies.vals_spec()[ti]@[ci]) == 0
                    by {
                        let cp = self.workload.copies.vals_spec()[ti]@[ci];
                        if f_copy_slot_write_refs(slot)(cp) > 0 {
                            match cp.to {
                                Target::Slot { owner: ow } => {
                                    assert(self.workload.copies.map_view()[tk]@[ci] == cp);
                                    assert(self.workload.owners.map_view()[(client, owner)].slot == slot);
                                    assert(tk.0.0 == client && ow == owner);
                                }
                                _ => {}
                            }
                        }
                    };
                    lemma_seq_sum_zero(self.workload.copies.vals_spec()[ti]@, f_copy_slot_write_refs(slot));
                };
                lemma_seq_sum_zero(self.workload.copies.vals_spec(), f_copy_list_slot_write_refs(slot));
            };
            assert(super::copy_is_slot_write(copies@[0]) && !copy_is_priv_write(copies@[0]));
            assert forall|b: BlockId| #[trigger] held_at(self._ghost_held@, b)
                == held_at(old(self)._ghost_held@, b) + copy_list_refs(copies@, b)
            by {
                lemma_seq_sum_push(Seq::empty(), host_id, f_bid_count(b));
                lemma_seq_sum_push(Seq::empty(), copies@[0], f_copy_refs(b));
            };
            assert forall|b: BlockId| #[trigger] copy_list_priv_write_refs(copies@, b) == 0 by {
                lemma_seq_sum_push(Seq::empty(), copies@[0], f_copy_priv_write_refs(b));
            };
            assert forall|b: BlockId| #[trigger] copy_list_slot_write_refs(copies@, b)
                == (if b == slot { 1nat } else { 0nat })
            by {
                lemma_seq_sum_push(Seq::empty(), copies@[0], f_copy_slot_write_refs(b));
            };
            assert forall|b: BlockId| #[trigger] held_at(self._ghost_priv@, b) + copy_list_refs(copies@, b)
                <= held_at(self._ghost_held@, b)
            by {
                assert(block_roles_ok_fields(
                    old(self).store.cache.vals_spec(),
                    old(self).workload.owners.vals_spec(),
                    old(self).workload.groups.vals_spec(),
                    old(self).store.holds.vals_spec(),
                    old(self).workload.copies.vals_spec(),
                    old(self).handoffs.imported_sources.vals_spec(),
                    old(self)._ghost_held@,
                    old(self)._ghost_priv@,
                    old(self)._ghost_commit@,
                    b,
                ));
            };
            assert forall|b: BlockId| #[trigger] held_at(self._ghost_commit@, b) + copy_list_refs(copies@, b)
                <= held_at(self._ghost_held@, b)
            by {
                assert(block_roles_ok_fields(
                    old(self).store.cache.vals_spec(),
                    old(self).workload.owners.vals_spec(),
                    old(self).workload.groups.vals_spec(),
                    old(self).store.holds.vals_spec(),
                    old(self).workload.copies.vals_spec(),
                    old(self).handoffs.imported_sources.vals_spec(),
                    old(self)._ghost_held@,
                    old(self)._ghost_priv@,
                    old(self)._ghost_commit@,
                    b,
                ));
            };
            assert(block_roles_ok_fields(
                self.store.cache.vals_spec(),
                self.workload.owners.vals_spec(),
                self.workload.groups.vals_spec(),
                self.store.holds.vals_spec(),
                self.workload.copies.vals_spec(),
                self.handoffs.imported_sources.vals_spec(),
                self._ghost_held@,
                self._ghost_priv@,
                self._ghost_commit@,
                host_id,
            ));
        }
        self.hold_copies((queue, id), copies);
        let ghost mid_restore = *self;
        self.pin_copy_write_block(slot);
        proof {
            super::invariants::lemma_keeps_outputs_trans(*old(self), mid_restore, *self);
        }
        let mut stated_keys: Vec<Key> = Vec::new();
        stated_keys.push(key);
        Ok(Some(Completion::Copy {
            group,
            keys: stated_keys,
            from,
            to,
            encodings,
            parts: Vec::new(),
        }))
    }

    /// One `Finish` ends a copy: R1 refuses one that names no copy a
    /// worker of the session runs, or a copy whose `Finish` waits.
    pub(crate) fn finish(
        &mut self,
        queue: QueueId,
        id: RequestId,
        copy: RequestId,
        ok: bool,
        after: Stamps,
    ) -> (res: Taken)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            held_eq(final(self)._ghost_held@, old(self)._ghost_held@),
            held_eq(final(self)._ghost_priv@, old(self)._ghost_priv@),
            held_eq(final(self)._ghost_commit@, old(self)._ghost_commit@),
            super::keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@.len() == old(self).topology.regions@.len(),
    {
        let run_by_worker = match self.workload.copies_find((queue, copy)) {
            Some(cidx) => {
                let list = self.workload.copies.val_at(cidx);
                let mut all_none = true;
                let mut i: usize = 0;
                while i < list.len()
                    invariant
                        0 <= i <= list@.len(),
                    decreases list@.len() - i,
                {
                    if list[i].deadline.is_some() {
                        all_none = false;
                        break;
                    }
                    i = i + 1;
                }
                all_none
            }
            None => false,
        };
        let mut waits = false;
        let mut gi: usize = 0;
        while gi < self.workload.groups.len() && !waits
            invariant
                self.inv(),
                self._ghost_held@ == old(self)._ghost_held@,
                self._ghost_priv@ == old(self)._ghost_priv@,
                self._ghost_commit@ == old(self)._ghost_commit@,
                super::keeps_outputs(*old(self), *self),
                0 <= gi <= self.workload.groups.keys_spec().len(),
            decreases self.workload.groups.keys_spec().len() - gi,
        {
            let deferred = &self.workload.groups.val_at(gi).deferred;
            let mut di: usize = 0;
            while di < deferred.len()
                invariant
                    0 <= di <= deferred@.len(),
                decreases deferred@.len() - di,
            {
                if let Deferred::Finish {
                    queue: of,
                    copy: other,
                    ..
                } = &deferred[di].1
                {
                    if of.0 == queue.0 && of.1 == queue.1 && other.0 == copy.0 {
                        waits = true;
                        break;
                    }
                }
                di = di + 1;
            }
            gi = gi + 1;
        }
        if !run_by_worker || waits {
            return Err(Cause::Copy);
        }
        if let Err(c) = self.workload.stamped(queue.0, &after) {
            return Err(c);
        }

        proof {
            assert forall|b: BlockId| #[trigger] held_at(self._ghost_priv@, b) <= held_at(self._ghost_held@, b)
            by {
                assert(block_roles_ok_fields(
                    self.store.cache.vals_spec(),
                    self.workload.owners.vals_spec(),
                    self.workload.groups.vals_spec(),
                    self.store.holds.vals_spec(),
                    self.workload.copies.vals_spec(),
                    self.handoffs.imported_sources.vals_spec(),
                    self._ghost_held@,
                    self._ghost_priv@,
                    self._ghost_commit@,
                    b,
                ));
            };
            assert forall|b: BlockId| #[trigger] held_at(self._ghost_commit@, b) <= held_at(self._ghost_held@, b)
            by {
                assert(block_roles_ok_fields(
                    self.store.cache.vals_spec(),
                    self.workload.owners.vals_spec(),
                    self.workload.groups.vals_spec(),
                    self.store.holds.vals_spec(),
                    self.workload.copies.vals_spec(),
                    self.handoffs.imported_sources.vals_spec(),
                    self._ghost_held@,
                    self._ghost_priv@,
                    self._ghost_commit@,
                    b,
                ));
            };
        }
        self.defer(
            queue.0,
            after,
            Deferred::Finish {
                queue,
                request: id,
                copy,
                ok,
                rest: Vec::new(),
            },
        );
        Ok(None)
    }

    /// The end of a copy takes effect (R3: its workers have ended the batch
    /// it ran with). When it failed the destinations retire, nothing is
    /// cached and the positions are free.
    #[verifier::spinoff_prover]
    pub(crate) fn finished(&mut self, queue: QueueId, copy: RequestId, ok: bool) -> (res: Completion)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            held_eq(final(self)._ghost_held@, old(self)._ghost_held@),
            held_eq(final(self)._ghost_priv@, old(self)._ghost_priv@),
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            keeps_pending_commits(*old(self), *final(self)),
            super::keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@.len() == old(self).topology.regions@.len(),
            final(self).workload.groups == old(self).workload.groups,
            final(self).workload.owners.dom_spec() =~= old(self).workload.owners.dom_spec(),
            final(self).handoffs.borrows == old(self).handoffs.borrows,
            final(self).paging.placing == old(self).paging.placing,
            final(self).topology.sessions == old(self).topology.sessions,
            super::blocks_runs_monotone_free(old(self).store.blocks@, final(self).store.blocks@),
            final(self).workload.copies.map_view() =~= old(self).workload.copies.map_view().remove((queue, copy)),
    {
        let client = queue.0;
        let mut copies = match self.copies_remove((queue, copy)) {
            Some(c) => c,
            None => Vec::new(),
        };
        let ghost pre_unpin = *self;
        self.unpin_copy_writes(&copies);
        proof {
            super::invariants::lemma_keeps_outputs_trans(*old(self), pre_unpin, *self);
        }
        let ghost orig_copies = copies@;
        proof {
            assert forall|j: int| 0 <= j < orig_copies.len() implies
                finished_copy_ready(#[trigger] orig_copies[j], self.store.cache.vals_spec(), self.store.blocks@)
            by {
                if old(self).workload.copies.dom_spec().contains((queue, copy)) {
                    old(self).workload.copies.lemma_wf_lens();
                    let cidx = choose|idx: int|
                        0 <= idx < old(self).workload.copies.keys_spec().len()
                            && old(self).workload.copies.keys_spec()[idx] == (queue, copy);
                    old(self).workload.copies.lemma_map_view_at(cidx);
                    assert(old(self).workload.copies.vals_spec()[cidx] == copies);
                    assert(fill_copies_cache_wf(old(self).workload.copies.vals_spec(), old(self).store.cache.vals_spec()));
                    assert(copies_valid_mem_wf(old(self).workload.copies.vals_spec(), old(self).store.blocks@));
                    assert(old(self).workload.copies.vals_spec()[cidx]@[j] == orig_copies[j]);
                } else {
                    assert(orig_copies.len() == 0);
                }
            };
            assert forall|b: BlockId| copy_list_priv_write_refs(orig_copies, b) >= 1 implies
                held_at(old(self)._ghost_priv@, b) == 0 && copy_list_priv_write_refs(orig_copies, b) == 1
            by {
                assert(block_roles_ok_fields(
                    self.store.cache.vals_spec(),
                    self.workload.owners.vals_spec(),
                    self.workload.groups.vals_spec(),
                    self.store.holds.vals_spec(),
                    self.workload.copies.vals_spec(),
                    self.handoffs.imported_sources.vals_spec(),
                    self._ghost_held@,
                    self._ghost_priv@,
                    self._ghost_commit@,
                    b,
                ));
            };
        }
        let mut completion = Completion::Done;
        let mut duplicate = false;

        // Drain copies in original order.
        super::util::vec_reverse(&mut copies);
        proof {
            lemma_copy_list_refs_reverse(orig_copies, copies@);
            lemma_copy_list_write_refs_reverse(orig_copies, copies@);
            assert forall|b: BlockId| #[trigger] held_at(old(self)._ghost_priv@, b) <= held_at(old(self)._ghost_held@, b)
            by {
                assert(block_roles_ok_fields(
                    old(self).store.cache.vals_spec(),
                    old(self).workload.owners.vals_spec(),
                    old(self).workload.groups.vals_spec(),
                    old(self).store.holds.vals_spec(),
                    old(self).workload.copies.vals_spec(),
                    old(self).handoffs.imported_sources.vals_spec(),
                    old(self)._ghost_held@,
                    old(self)._ghost_priv@,
                    old(self)._ghost_commit@,
                    b,
                ));
            };
            assert forall|b: BlockId| #[trigger] held_at(old(self)._ghost_commit@, b) <= held_at(old(self)._ghost_held@, b)
            by {
                assert(block_roles_ok_fields(
                    old(self).store.cache.vals_spec(),
                    old(self).workload.owners.vals_spec(),
                    old(self).workload.groups.vals_spec(),
                    old(self).store.holds.vals_spec(),
                    old(self).workload.copies.vals_spec(),
                    old(self).handoffs.imported_sources.vals_spec(),
                    old(self)._ghost_held@,
                    old(self)._ghost_priv@,
                    old(self)._ghost_commit@,
                    b,
                ));
            };
            assert forall|k: int| 0 <= k < copies@.len() implies
                finished_copy_ready(#[trigger] copies@[k], self.store.cache.vals_spec(), self.store.blocks@)
            by {
                let j = orig_copies.len() - 1 - k;
                assert(copies@[k] == orig_copies[j]);
            };
            // Every load fill of the task's copies writes a device block the task's session sees
            // (P5): the copies were in flight, and only the copies changed since.
            assert forall|k: int| 0 <= k < copies@.len() && super::is_load_fill(#[trigger] copies@[k])
            implies super::block_seen_map(self.store.cache.map_view(), self.topology.sessions.map_view(), copies@[k].write, client)
            by {
                let j = orig_copies.len() - 1 - k;
                assert(copies@[k] == orig_copies[j]);
                if old(self).workload.copies.dom_spec().contains((queue, copy)) {
                    reveal(super::fills_visible_wf);
                    assert(orig_copies == old(self).workload.copies.map_view()[(queue, copy)]@);
                    assert(super::is_load_fill(old(self).workload.copies.map_view()[(queue, copy)]@[j]));
                } else {
                    assert(orig_copies.len() == 0);
                }
            };
        }
        while copies.len() > 0
            invariant
                self.inv(),
                self._ghost_commit@ == old(self)._ghost_commit@,
                keeps_pending_commits(*old(self), *self),
                super::keeps_outputs(*old(self), *self),
                self.workload.now == old(self).workload.now,
                self.topology.regions@.len() == old(self).topology.regions@.len(),
                self.workload.groups == old(self).workload.groups,
                self.workload.owners.dom_spec() =~= old(self).workload.owners.dom_spec(),
                self.handoffs.borrows == old(self).handoffs.borrows,
                self.paging.placing == old(self).paging.placing,
                self.topology.sessions == old(self).topology.sessions,
                super::blocks_runs_monotone_free(old(self).store.blocks@, self.store.blocks@),
                self.workload.copies.map_view() =~= old(self).workload.copies.map_view().remove((queue, copy)),
                forall|b: BlockId| #[trigger] held_at(old(self)._ghost_priv@, b) <= held_at(old(self)._ghost_held@, b),
                forall|b: BlockId| #[trigger] held_at(old(self)._ghost_commit@, b) <= held_at(old(self)._ghost_held@, b),
                forall|b: BlockId| #[trigger] held_at(self._ghost_held@, b)
                    == held_at(old(self)._ghost_held@, b) + copy_list_refs(copies@, b),
                forall|b: BlockId| #[trigger] held_at(self._ghost_priv@, b)
                    == held_at(old(self)._ghost_priv@, b) + copy_list_priv_write_refs(copies@, b),
                forall|k: int| 0 <= k < copies@.len() && super::is_load_fill(#[trigger] copies@[k])
                    ==> super::block_seen_map(self.store.cache.map_view(), self.topology.sessions.map_view(), copies@[k].write, client),
                forall|k: int| 0 <= k < copies@.len() ==> finished_copy_ready(
                    #[trigger] copies@[k],
                    self.store.cache.vals_spec(),
                    self.store.blocks@,
                ),
            ensures
                copies@.len() == 0,
            decreases copies@.len(),
        {
            let ghost pre_copies = copies@;
            let ghost pre_gp = self._ghost_priv@;
            let cp = match copies.pop() {
                Some(c) => c,
                None => break,
            };
            proof {
                assert(pre_copies.drop_last() =~= copies@);
                assert(pre_copies.last() == cp);
                assert forall|b: BlockId|
                    copy_list_refs(pre_copies, b) == copy_list_refs(copies@, b) + copy_refs(cp, b)
                    && copy_list_priv_write_refs(pre_copies, b)
                        == copy_list_priv_write_refs(copies@, b) + copy_priv_write_refs(cp, b)
                    && copy_list_priv_write_refs(copies@, b) <= copy_list_refs(copies@, b)
                by {
                    lemma_seq_sum_push(copies@, cp, f_copy_refs(b));
                    lemma_seq_sum_push(copies@, cp, f_copy_priv_write_refs(b));
                    lemma_seq_sum_le(copies@, f_copy_priv_write_refs(b), f_copy_refs(b));
                };
                assert(held_at(self._ghost_held@, cp.write) >= 1);
                self.lemma_held_is_live(cp.write);
                if copy_is_priv_write(cp) {
                    assert(copy_priv_write_refs(cp, cp.write) == 1);
                    assert(block_roles_ok_fields(
                        self.store.cache.vals_spec(),
                        self.workload.owners.vals_spec(),
                        self.workload.groups.vals_spec(),
                        self.store.holds.vals_spec(),
                        self.workload.copies.vals_spec(),
                        self.handoffs.imported_sources.vals_spec(),
                        self._ghost_held@,
                        self._ghost_priv@,
                        self._ghost_commit@,
                        cp.write,
                    ));
                    assert(held_at(self._ghost_priv@, cp.write) == 1);
                    assert(held_at(old(self)._ghost_priv@, cp.write) == 0);
                    assert(copy_list_priv_write_refs(copies@, cp.write) == 0);
                }
            }
            let ghost pre_iter_cache = self.store.cache.vals_spec();
            let ghost pre_iter_blocks = self.store.blocks@;
            let ghost pre_iter_gh = self._ghost_held@;
            let ghost pre_iter_gp = self._ghost_priv@;
            let ghost pre_iter_owners = self.workload.owners.vals_spec();
            let ghost pre_iter_groups = self.workload.groups.vals_spec();
            let ghost pre_iter_holds = self.store.holds.vals_spec();
            let ghost pre_iter_copies = self.workload.copies.vals_spec();
            let ghost pre_iter_imported = self.handoffs.imported_sources.vals_spec();
            let ghost pre_iter_gc = self._ghost_commit@;
            let ghost pre_iter_map = self.store.cache.map_view();
            proof {
                assert(pre_copies[pre_copies.len() - 1] == cp);
                super::lemma_kept_refl(pre_iter_map);
            }
            if ok {
                let (comp, is_dup) = self.finish_one_copy(client, &cp, duplicate);
                completion = comp;
                duplicate = is_dup;
            }
            let ghost pre_drop_cache = self.store.cache.vals_spec();
            let ghost pre_drop_blocks = self.store.blocks@;
            let ghost pre_drop_gh = self._ghost_held@;
            let ghost pre_drop_map = self.store.cache.map_view();
            proof {
                if !ok {
                    assert forall|b: BlockId| #[trigger] held_at(pre_drop_gh, b) >= 1 implies {
                        &&& (b as int) < pre_drop_blocks.len()
                        &&& pre_drop_blocks[b as int].is_some()
                        &&& pre_iter_blocks[b as int].is_some()
                    } by {
                        self.lemma_held_is_live(b);
                    };
                }
                assert forall|b: BlockId|
                    (if copy_is_priv_write(cp) && b == cp.write {
                        if held_at(self._ghost_priv@, b) >= 1 {
                            (held_at(self._ghost_priv@, b) - 1) as nat
                        } else {
                            0nat
                        }
                    } else {
                        held_at(self._ghost_priv@, b)
                    }) + copy_refs(cp, b) <= held_at(self._ghost_held@, b)
                    && held_at(self._ghost_commit@, b) + copy_refs(cp, b)
                        <= held_at(self._ghost_held@, b)
                by {
                    lemma_seq_sum_le(copies@, f_copy_priv_write_refs(b), f_copy_refs(b));
                    assert(copy_list_priv_write_refs(copies@, b) <= copy_list_refs(copies@, b));
                };
            }
            self.drop_copy(client, cp);
            proof {
                lemma_finished_preserve_remaining(
                    pre_copies,
                    copies@,
                    cp,
                    client,
                    pre_iter_cache,
                    pre_drop_cache,
                    self.store.cache.vals_spec(),
                    pre_iter_blocks,
                    pre_drop_blocks,
                    self.store.blocks@,
                    pre_iter_map,
                    pre_drop_map,
                    self.store.cache.map_view(),
                    self.topology.sessions.map_view(),
                    pre_iter_gh,
                    pre_drop_gh,
                    self._ghost_held@,
                    pre_iter_gp,
                    pre_iter_gc,
                    pre_iter_owners,
                    pre_iter_groups,
                    pre_iter_holds,
                    pre_iter_copies,
                    pre_iter_imported,
                    old(self)._ghost_held@,
                );
            }
        }
        proof {
            assert(copies@.len() == 0);
            assert forall|b: BlockId| #[trigger] held_at(self._ghost_held@, b)
                == held_at(old(self)._ghost_held@, b)
                && held_at(self._ghost_priv@, b) == held_at(old(self)._ghost_priv@, b)
            by {
                assert(copy_list_refs(copies@, b) == 0);
                assert(copy_list_priv_write_refs(copies@, b) == 0);
            };
        }
        completion
    }

    /// Apply one completed copy's effects before releasing its references.
    #[verifier::spinoff_prover]
    fn finish_one_copy(
        &mut self,
        client: ClientId,
        cp: &Copy,
        duplicate: bool,
    ) -> (res: (Completion, bool))
        requires
            old(self).inv(),
            (cp.write as int) < old(self).store.blocks@.len(),
            old(self).store.blocks@[cp.write as int].is_some(),
            cp.fill ==> match cp.to {
                Target::Owner { key: Some(_), .. } =>
                    seq_sum(old(self).store.cache.vals_spec(), f_entry_device_refs(cp.write)) == 1,
                Target::Entry { remote: false, .. } =>
                    seq_sum(old(self).store.cache.vals_spec(), f_entry_host_refs(cp.write)) == 1,
                Target::Memory { .. } => true,
                _ => false,
            },
            match cp.to {
                Target::Owner { key, .. } => cp.memory.0 != 0
                    && (key.is_some() && !cp.fill ==> old(self).store.blocks@[cp.write as int].unwrap().has_storage_spec()),
                _ => true,
            },
            copy_is_priv_write(*cp) ==> held_at(old(self)._ghost_priv@, cp.write) == 1,
            // The session of the loading queue pair sees the device copy a load fills (P5).
            match cp.to {
                Target::Owner { key: Some(_), .. } => cp.fill ==> super::block_seen_map(
                    old(self).store.cache.map_view(),
                    old(self).topology.sessions.map_view(),
                    cp.write,
                    client,
                ),
                _ => true,
            },
        ensures
            final(self).topology.sessions == old(self).topology.sessions,
            // Every device copy stays, except the one the block a private copy wrote may gain (P5).
            forall|b: BlockId| (b != cp.write || !copy_is_priv_write(*cp)) ==> #[trigger] super::device_copies_kept(
                old(self).store.cache.map_view(),
                final(self).store.cache.map_view(),
                b,
            ),
            final(self).inv(),
            held_eq(final(self)._ghost_held@, old(self)._ghost_held@),
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            keeps_pending_commits(*old(self), *final(self)),
            super::keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@.len() == old(self).topology.regions@.len(),
            final(self).workload.groups == old(self).workload.groups,
            final(self).workload.owners.dom_spec() =~= old(self).workload.owners.dom_spec(),
            final(self).workload.copies == old(self).workload.copies,
            final(self).handoffs.borrows == old(self).handoffs.borrows,
            final(self).paging.placing == old(self).paging.placing,
            final(self).topology.sessions == old(self).topology.sessions,
            super::blocks_runs_monotone_free(old(self).store.blocks@, final(self).store.blocks@),
            final(self).store.blocks@.len() == old(self).store.blocks@.len(),
            forall|b: BlockId| b != cp.write ==>
                held_at(final(self)._ghost_priv@, b) == held_at(old(self)._ghost_priv@, b),
            held_at(final(self)._ghost_priv@, cp.write) <= held_at(old(self)._ghost_priv@, cp.write),
            !copy_is_priv_write(*cp) ==>
                held_at(final(self)._ghost_priv@, cp.write) == held_at(old(self)._ghost_priv@, cp.write),
            forall|b: BlockId| #[trigger] held_at(final(self)._ghost_held@, b) >= 1 ==> {
                &&& (b as int) < final(self).store.blocks@.len()
                &&& final(self).store.blocks@[b as int].is_some()
                &&& old(self).store.blocks@[b as int].is_some()
                &&& final(self).store.blocks@[b as int].unwrap().runs@
                    == old(self).store.blocks@[b as int].unwrap().runs@
                &&& final(self).store.blocks@[b as int].unwrap().paged
                    == old(self).store.blocks@[b as int].unwrap().paged
                &&& ((b != cp.write || cp.fill || !copy_is_priv_write(*cp)) ==> {
                    &&& seq_sum(final(self).store.cache.vals_spec(), f_entry_device_refs(b))
                        == seq_sum(old(self).store.cache.vals_spec(), f_entry_device_refs(b))
                    &&& seq_sum(final(self).store.cache.vals_spec(), f_entry_host_refs(b))
                        == seq_sum(old(self).store.cache.vals_spec(), f_entry_host_refs(b))
                })
            },
    {
        proof {
            // The cache so far keeps every copy it had.
            super::lemma_kept_refl(self.store.cache.map_view());
        }
        let memory = cp.memory;
        match cp.to {
            Target::Owner {
                owner,
                class,
                at,
                key,
            } => {
                let (held, comp, is_dup) = match key {
                    None => {
                        proof {
                            assert(!cp.fill);
                            assert(copy_is_priv_write(*cp));
                        }
                        self.set_block_valid(cp.write, Validity::In(memory));
                        (Held::Private(cp.write), Completion::Cloned, false)
                    }
                    Some(k) => self.loaded(client, cp, (k, class), memory, duplicate),
                };
                let ghost mid_blocks = self.store.blocks@;
                let ghost mid_cache = self.store.cache.vals_spec();
                let ghost mid_map = self.store.cache.map_view();
                self.attach_finished_held(client, owner, class, at, held);
                // Non-trial host loads in dual-arena mode (`[rw, ro]`) publish asynchronously
                // into the immutable partner arena via `Move`, matching `commit` so reloaded
                // prefix blocks receive read-only protection and free their mutable pages while
                // trial loads remain isolated in `arena_rw`.
                if key.is_some()
                    && !cp.fill
                    && matches!(held, Held::Shared(_))
                    && self.topology.made_by(client).is_none()
                {
                    self.publish_block_if_dual(owner, class, at, cp.write);
                }
                proof {
                    assert forall|b: BlockId| (b != cp.write || !copy_is_priv_write(*cp)) implies #[trigger] super::device_copies_kept(
                        old(self).store.cache.map_view(),
                        self.store.cache.map_view(),
                        b,
                    ) by {
                        super::lemma_kept_trans(old(self).store.cache.map_view(), mid_map, self.store.cache.map_view(), b);
                    };
                    assert forall|b: BlockId| #[trigger] held_at(self._ghost_held@, b) >= 1 implies {
                        &&& (b as int) < self.store.blocks@.len()
                        &&& self.store.blocks@[b as int].is_some()
                        &&& old(self).store.blocks@[b as int].is_some()
                        &&& self.store.blocks@[b as int].unwrap().runs@ == old(self).store.blocks@[b as int].unwrap().runs@
                        &&& self.store.blocks@[b as int].unwrap().paged == old(self).store.blocks@[b as int].unwrap().paged
                        &&& ((b != cp.write || cp.fill || !copy_is_priv_write(*cp)) ==> {
                            &&& seq_sum(self.store.cache.vals_spec(), f_entry_device_refs(b))
                                == seq_sum(old(self).store.cache.vals_spec(), f_entry_device_refs(b))
                            &&& seq_sum(self.store.cache.vals_spec(), f_entry_host_refs(b))
                                == seq_sum(old(self).store.cache.vals_spec(), f_entry_host_refs(b))
                        })
                    } by {
                        old(self).lemma_held_is_live(b);
                        self.lemma_held_is_live(b);
                        assert(mid_blocks[b as int].is_some());
                        assert(mid_blocks[b as int].unwrap().runs@ == old(self).store.blocks@[b as int].unwrap().runs@);
                        assert(mid_blocks[b as int].unwrap().paged == old(self).store.blocks@[b as int].unwrap().paged);
                        assert(seq_sum(self.store.cache.vals_spec(), f_entry_device_refs(b))
                            == seq_sum(mid_cache, f_entry_device_refs(b)));
                        assert(seq_sum(self.store.cache.vals_spec(), f_entry_host_refs(b))
                            == seq_sum(mid_cache, f_entry_host_refs(b)));
                    };
                }
                (comp, is_dup)
            }
            Target::Entry { key, remote: false } => {
                let comp = self.stored(client, cp, key);
                proof {
                    assert forall|b: BlockId| #[trigger] held_at(self._ghost_held@, b) >= 1 implies {
                        &&& (b as int) < self.store.blocks@.len()
                        &&& self.store.blocks@[b as int].is_some()
                        &&& old(self).store.blocks@[b as int].is_some()
                        &&& self.store.blocks@[b as int].unwrap().runs@ == old(self).store.blocks@[b as int].unwrap().runs@
                        &&& self.store.blocks@[b as int].unwrap().paged == old(self).store.blocks@[b as int].unwrap().paged
                        &&& ((b != cp.write || cp.fill || !copy_is_priv_write(*cp)) ==> {
                            &&& seq_sum(self.store.cache.vals_spec(), f_entry_device_refs(b))
                                == seq_sum(old(self).store.cache.vals_spec(), f_entry_device_refs(b))
                            &&& seq_sum(self.store.cache.vals_spec(), f_entry_host_refs(b))
                                == seq_sum(old(self).store.cache.vals_spec(), f_entry_host_refs(b))
                        })
                    } by {
                        old(self).lemma_held_is_live(b);
                        self.lemma_held_is_live(b);
                        if b != cp.write {
                            assert(held_at(self._ghost_priv@, b) == held_at(old(self)._ghost_priv@, b));
                            assert(seq_sum(self.store.cache.vals_spec(), f_entry_device_refs(b))
                                == seq_sum(old(self).store.cache.vals_spec(), f_entry_device_refs(b)));
                            assert(seq_sum(self.store.cache.vals_spec(), f_entry_host_refs(b))
                                == seq_sum(old(self).store.cache.vals_spec(), f_entry_host_refs(b)));
                        } else if !cp.fill {
                            assert(copy_is_priv_write(*cp));
                        }
                    };
                }
                (comp, false)
            }
            Target::Slot { .. } => {
                proof {
                    assert forall|b: BlockId| #[trigger] held_at(self._ghost_held@, b) >= 1 implies {
                        &&& (b as int) < self.store.blocks@.len()
                        &&& self.store.blocks@[b as int].is_some()
                        &&& old(self).store.blocks@[b as int].is_some()
                    } by {
                        old(self).lemma_held_is_live(b);
                    };
                }
                (Completion::Restored, false)
            }
            Target::Swap { owner, class, at, key } => {
                self.finish_swap_copy((client, owner), (class, at), cp, duplicate, key)
            }
            Target::Entry { remote: true, .. }
            | Target::Import { .. }
            | Target::Memory { .. } => {
                proof {
                    assert forall|b: BlockId| #[trigger] held_at(self._ghost_held@, b) >= 1 implies {
                        &&& (b as int) < self.store.blocks@.len()
                        &&& self.store.blocks@[b as int].is_some()
                        &&& old(self).store.blocks@[b as int].is_some()
                    } by {
                        old(self).lemma_held_is_live(b);
                    };
                }
                (Completion::Done, false)
            }
        }
    }

    /// Completes the `Target::Swap` branch of [`Self::finish_one_copy`] in its own solver query.
    #[verifier::spinoff_prover]
    fn finish_swap_copy(
        &mut self,
        (client, owner): (ClientId, OwnerId),
        (class, at): (u8, u32),
        cp: &Copy,
        duplicate: bool,
        key: Option<super::ImportSourceKey>,
    ) -> (res: (Completion, bool))
        requires
            old(self).inv(),
            (cp.write as int) < old(self).store.blocks@.len(),
            old(self).store.blocks@[cp.write as int].is_some(),
            cp.to == (Target::Swap { owner, class, at, key }),
            !cp.fill,
            copy_is_priv_write(*cp) ==> held_at(old(self)._ghost_priv@, cp.write) == 1,
        ensures
            final(self).topology.sessions == old(self).topology.sessions,
            forall|b: BlockId| (b != cp.write || !copy_is_priv_write(*cp)) ==> #[trigger] super::device_copies_kept(
                old(self).store.cache.map_view(),
                final(self).store.cache.map_view(),
                b,
            ),
            final(self).inv(),
            held_eq(final(self)._ghost_held@, old(self)._ghost_held@),
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            keeps_pending_commits(*old(self), *final(self)),
            super::keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@.len() == old(self).topology.regions@.len(),
            final(self).workload.groups == old(self).workload.groups,
            final(self).workload.owners.dom_spec() =~= old(self).workload.owners.dom_spec(),
            final(self).workload.copies == old(self).workload.copies,
            final(self).handoffs.borrows == old(self).handoffs.borrows,
            final(self).paging.placing == old(self).paging.placing,
            super::blocks_runs_monotone_free(old(self).store.blocks@, final(self).store.blocks@),
            final(self).store.blocks@.len() == old(self).store.blocks@.len(),
            forall|b: BlockId| b != cp.write ==>
                held_at(final(self)._ghost_priv@, b) == held_at(old(self)._ghost_priv@, b),
            held_at(final(self)._ghost_priv@, cp.write) <= held_at(old(self)._ghost_priv@, cp.write),
            !copy_is_priv_write(*cp) ==>
                held_at(final(self)._ghost_priv@, cp.write) == held_at(old(self)._ghost_priv@, cp.write),
            forall|b: BlockId| #[trigger] held_at(final(self)._ghost_held@, b) >= 1 ==> {
                &&& (b as int) < final(self).store.blocks@.len()
                &&& final(self).store.blocks@[b as int].is_some()
                &&& old(self).store.blocks@[b as int].is_some()
                &&& final(self).store.blocks@[b as int].unwrap().runs@
                    == old(self).store.blocks@[b as int].unwrap().runs@
                &&& final(self).store.blocks@[b as int].unwrap().paged
                    == old(self).store.blocks@[b as int].unwrap().paged
                &&& ((b != cp.write || cp.fill || !copy_is_priv_write(*cp)) ==> {
                    &&& seq_sum(final(self).store.cache.vals_spec(), f_entry_device_refs(b))
                        == seq_sum(old(self).store.cache.vals_spec(), f_entry_device_refs(b))
                    &&& seq_sum(final(self).store.cache.vals_spec(), f_entry_host_refs(b))
                        == seq_sum(old(self).store.cache.vals_spec(), f_entry_host_refs(b))
                })
            },
    {
        proof {
            super::lemma_kept_refl(self.store.cache.map_view());
        }
        let memory = cp.memory;
        // The swap's copy landed: the host block holds the device block's bytes in the
        // host parts the copy wrote, and the lent owner's position names it from now on,
        // the session's one host copy of a shared block or the owner's own of a private
        // one; the position's device block goes with the reference the position held. An
        // owner whose lend ended meanwhile is gone, and the host block goes with the copy.
        if memory.0 != 0
            && self.lies_on_host(cp.write)
            && self.handoffs.lends.contains_key(&(client, owner))
            && self.topology.sessions_find(client).is_some()
        {
            proof {
                assert(copy_is_priv_write(*cp));
                assert(block_roles_ok_fields(
                    self.store.cache.vals_spec(),
                    self.workload.owners.vals_spec(),
                    self.workload.groups.vals_spec(),
                    self.store.holds.vals_spec(),
                    self.workload.copies.vals_spec(),
                    self.handoffs.imported_sources.vals_spec(),
                    self._ghost_held@,
                    self._ghost_priv@,
                    self._ghost_commit@,
                    cp.write,
                ));
            }
            self.set_block_valid(cp.write, Validity::In(memory));
            let held = match key {
                Some(source) if source.client == client => {
                    Held::Shared(self.swap_source(source, cp.write))
                }
                _ => {
                    if cp.reads.len() > 0 && self.store.committed(cp.reads[0]) {
                        self.set_block_committed(cp.write);
                    }
                    Held::Private(cp.write)
                }
            };
            self.attach_finished_held(client, owner, class, at, held);
        }
        proof {
            assert forall|b: BlockId| #[trigger] held_at(self._ghost_held@, b) >= 1 implies {
                &&& (b as int) < self.store.blocks@.len()
                &&& self.store.blocks@[b as int].is_some()
                &&& old(self).store.blocks@[b as int].is_some()
            } by {
                old(self).lemma_held_is_live(b);
                self.lemma_held_is_live(b);
            };
        }
        (Completion::Done, duplicate)
    }

    /// Inserts `held` into `(client, owner)`'s `class` table at `at`, reclaiming any displaced entry.
    #[verifier::spinoff_prover]
    fn attach_finished_held(
        &mut self,
        client: ClientId,
        owner: OwnerId,
        class: u8,
        at: u32,
        held: Held,
    )
        requires
            old(self).inv(),
            (held.block_id_spec() as int) < old(self).store.blocks@.len(),
            old(self).store.blocks@[held.block_id_spec() as int].is_some(),
            match held {
                Held::Private(b) => held_at(old(self)._ghost_priv@, b) >= 1
                    && old(self).store.blocks@[b as int].unwrap().valid.nonempty_spec(),
                Held::Shared(b) => (seq_sum(old(self).store.cache.vals_spec(), f_entry_device_refs(b)) == 1
                    // `client`'s session sees the block's device copy (P5).
                    && super::block_seen_map(old(self).store.cache.map_view(), old(self).topology.sessions.map_view(), b, client))
                    // Or a session-scoped host copy of `client`'s (`Target::Swap`).
                    || exists|k: ImportSourceKey|
                        old(self).handoffs.imported_sources.dom_spec().contains(k)
                            && (#[trigger] old(self).handoffs.imported_sources.map_view()[k]) == b
                            && k.client == client,
            },
        ensures
            final(self).topology.sessions == old(self).topology.sessions,
            forall|b: BlockId| #[trigger] super::device_copies_kept(old(self).store.cache.map_view(), final(self).store.cache.map_view(), b),
            final(self).inv(),
            held_eq(final(self)._ghost_held@, old(self)._ghost_held@),
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            keeps_pending_commits(*old(self), *final(self)),
            super::keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@.len() == old(self).topology.regions@.len(),
            final(self).workload.groups == old(self).workload.groups,
            final(self).workload.owners.dom_spec() =~= old(self).workload.owners.dom_spec(),
            final(self).workload.copies == old(self).workload.copies,
            final(self).handoffs.borrows == old(self).handoffs.borrows,
            final(self).paging.placing == old(self).paging.placing,
            final(self).topology.sessions == old(self).topology.sessions,
            super::blocks_runs_monotone_free(old(self).store.blocks@, final(self).store.blocks@),
            final(self).store.blocks@.len() == old(self).store.blocks@.len(),
            forall|b: BlockId| b != held.block_id_spec() ==>
                held_at(final(self)._ghost_priv@, b) == held_at(old(self)._ghost_priv@, b),
            held_at(final(self)._ghost_priv@, held.block_id_spec())
                <= held_at(old(self)._ghost_priv@, held.block_id_spec()),
            held is Shared ==> final(self)._ghost_priv@ == old(self)._ghost_priv@,
            forall|b: BlockId| #[trigger] held_at(final(self)._ghost_held@, b) >= 1 ==> {
                &&& (b as int) < final(self).store.blocks@.len()
                &&& final(self).store.blocks@[b as int].is_some()
                &&& old(self).store.blocks@[b as int].is_some()
                &&& final(self).store.blocks@[b as int].unwrap().runs@
                    == old(self).store.blocks@[b as int].unwrap().runs@
                &&& final(self).store.blocks@[b as int].unwrap().paged
                    == old(self).store.blocks@[b as int].unwrap().paged
                &&& seq_sum(final(self).store.cache.vals_spec(), f_entry_device_refs(b))
                    == seq_sum(old(self).store.cache.vals_spec(), f_entry_device_refs(b))
                &&& seq_sum(final(self).store.cache.vals_spec(), f_entry_host_refs(b))
                    == seq_sum(old(self).store.cache.vals_spec(), f_entry_host_refs(b))
            },
    {
        proof {
            // The cache so far keeps every copy it had.
            super::lemma_kept_refl(self.store.cache.map_view());
        }
        if let Some(oidx) = self.workload.owners_find(client, owner) {
            // Host isolation (P9): a block in host memory enters a lent owner's table alone.
            if (class as usize) < self.workload.owners.val_at(oidx).tables.len()
                && self.may_name(client, owner, held.block_id())
            {
                let ghost pre_owners = self.workload.owners;
                self.retain_block(held.block_id());
                if held.is_private() {
                    self.own_block(held.block_id());
                }
                proof {
                    assert(self.workload.owners == pre_owners);
                }
                if let Some(prev) = self.owner_table_insert(oidx, class, at, held) {
                    if prev.is_private() {
                        self.disown_block(prev.block_id());
                    }
                    let ghost pre_rec_blocks = self.store.blocks@;
                    let ghost pre_rec_cache = self.store.cache.vals_spec();
                    let ghost pre_rec_map = self.store.cache.map_view();
                    self.reclaim(prev.block_id());
                    proof {
                        super::lemma_kept_trans_all(old(self).store.cache.map_view(), pre_rec_map, self.store.cache.map_view());
                        assert forall|b: BlockId| #[trigger] held_at(self._ghost_held@, b) >= 1 implies {
                            &&& (b as int) < self.store.blocks@.len()
                            &&& self.store.blocks@[b as int].is_some()
                            &&& old(self).store.blocks@[b as int].is_some()
                            &&& self.store.blocks@[b as int].unwrap().runs@
                                == old(self).store.blocks@[b as int].unwrap().runs@
                            &&& self.store.blocks@[b as int].unwrap().paged
                                == old(self).store.blocks@[b as int].unwrap().paged
                            &&& seq_sum(self.store.cache.vals_spec(), f_entry_device_refs(b))
                                == seq_sum(old(self).store.cache.vals_spec(), f_entry_device_refs(b))
                            &&& seq_sum(self.store.cache.vals_spec(), f_entry_host_refs(b))
                                == seq_sum(old(self).store.cache.vals_spec(), f_entry_host_refs(b))
                        } by {
                            old(self).lemma_held_is_live(b);
                            assert(pre_rec_cache == old(self).store.cache.vals_spec());
                            assert(pre_rec_blocks[b as int].is_some());
                            assert(pre_rec_blocks[b as int].unwrap().runs@
                                == old(self).store.blocks@[b as int].unwrap().runs@);
                            assert(pre_rec_blocks[b as int].unwrap().paged
                                == old(self).store.blocks@[b as int].unwrap().paged);
                        };
                    }
                }
            }
        }
        proof {
            assert forall|b: BlockId| #[trigger] held_at(self._ghost_held@, b) >= 1 implies {
                &&& (b as int) < self.store.blocks@.len()
                &&& self.store.blocks@[b as int].is_some()
                &&& old(self).store.blocks@[b as int].is_some()
            } by {
                old(self).lemma_held_is_live(b);
                self.lemma_held_is_live(b);
            };
        }
    }

    /// A load's copy ended well: what the owner's table gets (without retaining for the owner yet),
    /// and the response of its `Finish`.
    fn loaded(
        &mut self,
        client: ClientId,
        copy: &Copy,
        (key, class): (Key, u8),
        memory: Memories,
        duplicate: bool,
    ) -> (res: (Held, Completion, bool))
        requires
            old(self).inv(),
            memory.0 != 0,
            (copy.write as int) < old(self).store.blocks@.len(),
            old(self).store.blocks@[copy.write as int].is_some(),
            copy.fill ==> seq_sum(old(self).store.cache.vals_spec(), f_entry_device_refs(copy.write)) == 1,
            !copy.fill ==> held_at(old(self)._ghost_priv@, copy.write) >= 1
                && old(self).store.blocks@[copy.write as int].unwrap().has_storage_spec(),
            copy.fill ==> super::block_seen_map(
                old(self).store.cache.map_view(),
                old(self).topology.sessions.map_view(),
                copy.write,
                client,
            ),
        ensures
            forall|b: BlockId| (b != copy.write || copy.fill) ==> #[trigger] super::device_copies_kept(old(self).store.cache.map_view(), final(self).store.cache.map_view(), b),
            final(self).topology.sessions == old(self).topology.sessions,
            final(self).inv(),
            held_eq(final(self)._ghost_held@, old(self)._ghost_held@),
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            keeps_pending_commits(*old(self), *final(self)),
            super::keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@.len() == old(self).topology.regions@.len(),
            final(self).workload.groups == old(self).workload.groups,
            final(self).workload.owners == old(self).workload.owners,
            final(self).workload.copies == old(self).workload.copies,
            final(self).handoffs.borrows == old(self).handoffs.borrows,
            final(self).paging.placing == old(self).paging.placing,
            final(self).store.blocks@.len() == old(self).store.blocks@.len(),
            forall|b: int| 0 <= b < final(self).store.blocks@.len() ==> {
                &&& final(self).store.blocks@[b].is_some() == old(self).store.blocks@[b].is_some()
                &&& (old(self).store.blocks@[b].is_some() ==> {
                    &&& final(self).store.blocks@[b].unwrap().runs@ == old(self).store.blocks@[b].unwrap().runs@
                    &&& final(self).store.blocks@[b].unwrap().paged == old(self).store.blocks@[b].unwrap().paged
                })
            },
            forall|b: BlockId| b != copy.write ==>
                seq_sum(final(self).store.cache.vals_spec(), f_entry_device_refs(b))
                    == seq_sum(old(self).store.cache.vals_spec(), f_entry_device_refs(b))
                && seq_sum(final(self).store.cache.vals_spec(), f_entry_host_refs(b))
                    == seq_sum(old(self).store.cache.vals_spec(), f_entry_host_refs(b)),
            copy.fill ==> {
                &&& final(self)._ghost_priv@ == old(self)._ghost_priv@
                &&& final(self).store.cache == old(self).store.cache
            },
            res.0.block_id_spec() == copy.write,
            match res.0 {
                Held::Private(b) => {
                    &&& b == copy.write
                    &&& !copy.fill
                    &&& held_at(final(self)._ghost_priv@, b) >= 1
                    &&& final(self).store.blocks@[b as int].unwrap().valid.nonempty_spec()
                    &&& final(self)._ghost_priv@ == old(self)._ghost_priv@
                }
                Held::Shared(b) => {
                    &&& b == copy.write
                    &&& seq_sum(final(self).store.cache.vals_spec(), f_entry_device_refs(b)) == 1
                    // `client`'s session sees the block's one device copy (P5).
                    &&& super::block_seen_map(
                        final(self).store.cache.map_view(),
                        final(self).topology.sessions.map_view(),
                        b,
                        client,
                    )
                    &&& (if copy.fill {
                        final(self)._ghost_priv@ == old(self)._ghost_priv@
                    } else {
                        held_eq(final(self)._ghost_priv@, held_dec(old(self)._ghost_priv@, b, 1))
                    })
                }
            },
    {
        proof {
            // The cache so far keeps every copy it had.
            super::lemma_kept_refl(self.store.cache.map_view());
        }
        let response = if duplicate {
            Completion::Duplicate
        } else {
            Completion::Loaded
        };
        if copy.fill {
            let cur_v = self.store.valid(copy.write);
            let v = cur_v.and(memory);
            proof {
                if cur_v.nonempty_spec() {
                    match cur_v {
                        Validity::Everywhere => {}
                        Validity::In(m) => {
                            let a = m.0;
                            let b = memory.0;
                            assert((a | b) != 0u64) by (bit_vector)
                                requires a != 0u64;
                        }
                    }
                }
            }
            self.set_block_valid(copy.write, v);
            return (Held::Shared(copy.write), response, duplicate);
        }

        self.set_block_valid(copy.write, Validity::In(memory));
        let region = self.store.region(copy.write);
        let maker = self.topology.made_by(client);
        proof {
            // The copy this session makes is one it sees (P5).
            super::lemma_made_by_visible(self.topology.sessions.map_view(), self.topology.trial.map_view(), client);
        }
        let cidx = self.cache_ensure(key, class, 0);
        if self.entry_has_copy_for(client, cidx, region, copy.write) {
            // R4: the key gained a device block meanwhile; this block stays private to the owner,
            // its loaded bytes final: it is marked committed (`Block::committed`).
            self.set_block_committed(copy.write);
            return (Held::Private(copy.write), Completion::Duplicate, true);
        }
        // The block is shared on the device and pinned for the owner.
        self.retain_block(copy.write);
        proof {
            self.store.cache.lemma_wf_lens();
            assert forall|d: int|
                0 <= d < self.store.cache.vals_spec()[cidx as int].device@.len()
            implies {
                let ob = (#[trigger] self.store.cache.vals_spec()[cidx as int].device@[d]).0;
                self.store.blocks@[ob as int].unwrap().region_spec()
                    != self.store.blocks@[copy.write as int].unwrap().region_spec()
            } by {
                let ob = self.store.cache.vals_spec()[cidx as int].device@[d].0;
                assert((ob as int) < self.store.blocks@.len() && self.store.blocks@[ob as int].is_some());
                assert(self.store.region_spec(ob) != region);
                assert(self.store.blocks@[ob as int].unwrap().region_spec() == self.store.region_spec(ob));
                assert(self.store.blocks@[copy.write as int].unwrap().region_spec() == region);
            };
        }
        let ghost mid_map = self.store.cache.map_view();
        self.cache_push_device(cidx, copy.write, maker);
        proof {
            assert forall|b: BlockId| b != copy.write implies #[trigger] super::device_copies_kept(
                old(self).store.cache.map_view(),
                self.store.cache.map_view(),
                b,
            ) by {
                super::lemma_kept_trans(old(self).store.cache.map_view(), mid_map, self.store.cache.map_view(), b);
            };
        }
        self.set_block_cached(copy.write, Some(key));
        (Held::Shared(copy.write), response, duplicate)
    }

    /// A store's or a save's copy ended well.
    fn stored(&mut self, client: ClientId, copy: &Copy, key: Key) -> (res: Completion)
        requires
            old(self).inv(),
            (copy.write as int) < old(self).store.blocks@.len(),
            old(self).store.blocks@[copy.write as int].is_some(),
            copy.fill ==> seq_sum(old(self).store.cache.vals_spec(), f_entry_host_refs(copy.write)) == 1,
            !copy.fill ==> held_at(old(self)._ghost_priv@, copy.write) >= 1,
        ensures
            final(self).topology.sessions == old(self).topology.sessions,
            forall|b: BlockId| #[trigger] super::device_copies_kept(old(self).store.cache.map_view(), final(self).store.cache.map_view(), b),
            final(self).inv(),
            held_eq(final(self)._ghost_held@, old(self)._ghost_held@),
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            keeps_pending_commits(*old(self), *final(self)),
            super::keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@.len() == old(self).topology.regions@.len(),
            final(self).workload.groups == old(self).workload.groups,
            final(self).workload.owners == old(self).workload.owners,
            final(self).workload.copies == old(self).workload.copies,
            final(self).handoffs.borrows == old(self).handoffs.borrows,
            final(self).paging.placing == old(self).paging.placing,
            final(self).store.blocks@.len() == old(self).store.blocks@.len(),
            forall|b: int| 0 <= b < final(self).store.blocks@.len() ==> {
                &&& final(self).store.blocks@[b].is_some() == old(self).store.blocks@[b].is_some()
                &&& (old(self).store.blocks@[b].is_some() ==> {
                    &&& final(self).store.blocks@[b].unwrap().runs@ == old(self).store.blocks@[b].unwrap().runs@
                    &&& final(self).store.blocks@[b].unwrap().paged == old(self).store.blocks@[b].unwrap().paged
                })
            },
            forall|b: BlockId| b != copy.write ==>
                held_at(final(self)._ghost_priv@, b) == held_at(old(self)._ghost_priv@, b)
                && seq_sum(final(self).store.cache.vals_spec(), f_entry_device_refs(b))
                    == seq_sum(old(self).store.cache.vals_spec(), f_entry_device_refs(b))
                && seq_sum(final(self).store.cache.vals_spec(), f_entry_host_refs(b))
                    == seq_sum(old(self).store.cache.vals_spec(), f_entry_host_refs(b)),
            held_at(final(self)._ghost_priv@, copy.write) <= held_at(old(self)._ghost_priv@, copy.write),
            copy.fill ==> {
                &&& final(self)._ghost_priv@ == old(self)._ghost_priv@
                &&& final(self).store.cache == old(self).store.cache
            },
    {
        proof {
            // The cache so far keeps every copy it had.
            super::lemma_kept_refl(self.store.cache.map_view());
        }
        let is_save = copy.reads.len() > 0 && self.store.class(copy.reads[0]).is_none();
        let response = if is_save {
            Completion::Saved
        } else {
            Completion::Stored { keys: Vec::new() }
        };
        if copy.fill {
            let cur_v = self.store.valid(copy.write);
            let mem = copy.memory;
            let v = cur_v.and(mem);
            proof {
                if cur_v.nonempty_spec() {
                    match cur_v {
                        Validity::Everywhere => {}
                        Validity::In(m) => {
                            let a = m.0;
                            let b = mem.0;
                            assert((a | b) != 0u64) by (bit_vector)
                                requires a != 0u64;
                        }
                    }
                }
            }
            self.set_block_valid(copy.write, v);
            return response;
        }
        let class = match self.store.class(copy.write) {
            Some(c) => c,
            None => return Completion::Done,
        };
        let written: Encoding = match self.topology.class(client, class) {
            Ok(found) => (found.tensors, found.encoding),
            Err(_) => return Completion::Done,
        };
        let maker = self.topology.made_by(client);
        let cidx = self.cache_ensure(key, class, 0);
        if self.store.cache.val_at(cidx).host.is_none() {
            self.retain_block(copy.write);
            let ghost mid_map = self.store.cache.map_view();
            self.cache_set_host(cidx, Some((copy.write, maker, written)));
            proof {
                super::lemma_kept_trans_all(old(self).store.cache.map_view(), mid_map, self.store.cache.map_view());
            }
            self.set_block_cached(copy.write, Some(key));
            self.set_block_valid(copy.write, Validity::In(copy.memory));
        }
        response
    }
}

} // verus!
