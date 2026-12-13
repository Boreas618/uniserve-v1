//! Swapping a lent owner's blocks out to host memory ([`crate::storage::Request::SwapOut`]).
//!
//! A cross-layout switch hands a running request over to the next epoch by a lend that the next
//! epoch's import reads by position. When the switch is short of device memory, the request's
//! KV goes to host memory rather than being dropped: the lent owner keeps its table, and each
//! position's block moves from a device arena to a host region the class binds. The import that
//! then reads the lend reads host blocks instead of device pages, and copies them host-to-device
//! into the next epoch's layout; there is one import path whatever medium the lend lies in.
//!
//! - **Private blocks** (a running request's tail among them) are copied into a private host
//!   block of the owner's class ([`Target::Swap`] with no key).
//! - **Shared blocks** are deduplicated per session: the host copy of a device block is indexed
//!   in `imported_sources` under the block's identity and the owner's session, group and class
//!   (`source_client == client`), and every swapped owner of the session that shares the block
//!   pins that one host block. A position whose block already has such a host copy mounts it at
//!   once; any other copies it ([`Target::Swap`] with the key) and registers it when the copy
//!   lands.
//!
//! The copies are worker copies, as a `Store`'s are: the pool responds with `Completion::Copy`,
//! the owner's group copies each device block into its host block, and a `Finish` ends them; the
//! positions take their host blocks when the `Finish` takes effect (`BufferPool::finished`). The
//! engine's worker starts the copies with a later batch of the group, within the batch's copy
//! budget, on its host tier's copy stream beside the batch's forward: nothing orders them against
//! the forward, which reads none of the pages they write, and no thread waits on them apart from
//! the batch's end, which covers them. Only a lent owner holds a host block
//! ([`host_blocks_lent_wf`]), so no step's kernel ever reads one.

use vstd::prelude::*;

use crate::storage::{Cause, Completion, Medium, OwnerId, Page, RequestId};

use super::util::medium_eq;
use super::{
    BlockId, BufferPool, ClientId, Copy, ImportSourceKey, QueueId, Taken, Target, Validity,
};
#[cfg(verus_keep_ghost)]
use super::{
    bid_seq_count, block_on_host, block_roles_ok_fields, copy_is_priv_write,
    copy_list_priv_write_refs, copy_list_refs, copy_list_slot_write_refs, copy_priv_write_refs,
    f_bid_count, f_copy_priv_write_refs, f_copy_refs, f_copy_slot_write_refs, held_at, held_eq,
};
#[cfg(verus_keep_ghost)]
use crate::collections::{lemma_seq_sum_at, lemma_seq_sum_push, seq_sum};

verus! {

/// The reservation the host blocks of `class` take their units from, as `reservations`
/// (`(class, reservation)`) names it.
fn reservation_of(reservations: &[(u8, u64)], class: u8) -> (res: Option<u64>) {
    let mut i: usize = 0;
    while i < reservations.len()
        invariant
            0 <= i <= reservations@.len(),
        decreases reservations@.len() - i,
    {
        if reservations[i].0 == class {
            return Some(reservations[i].1);
        }
        i = i + 1;
    }
    None
}

/// One position of a swap's plan: the class and position, the device block it names, the host
/// region and units of its class's host copy, the host parts the copy writes, and for a shared
/// block the key of its session's host copy with whether that copy already exists.
pub(crate) struct SwapItem {
    pub(crate) class: u8,
    pub(crate) at: u32,
    pub(crate) source: BlockId,
    pub(crate) region: u8,
    pub(crate) units: u32,
    pub(crate) parts: super::Memories,
    pub(crate) key: Option<ImportSourceKey>,
    pub(crate) reused: bool,
}

/// Every block an owner's table names at a position is live: the entry is one of the block's
/// principal references.
pub(crate) proof fn lemma_owner_entries_live(pool: BufferPool)
    requires
        pool.struct_inv(),
        pool.refs_balanced(),
    ensures
        forall|o: (ClientId, crate::storage::OwnerId), c: int, p: u32|
            pool.workload.owners.dom_spec().contains(o)
                && 0 <= c < pool.workload.owners.map_view()[o].tables@.len()
                && (#[trigger] super::table_lookup_spec(pool.workload.owners.map_view()[o].tables@[c]@, p)).is_some()
                ==> {
                    let b = super::table_lookup_spec(pool.workload.owners.map_view()[o].tables@[c]@, p).unwrap().block_id_spec();
                    &&& (b as int) < pool.store.blocks@.len()
                    &&& pool.store.blocks@[b as int].is_some()
                },
{
    assert forall|o: (ClientId, crate::storage::OwnerId), c: int, p: u32|
        pool.workload.owners.dom_spec().contains(o)
            && 0 <= c < pool.workload.owners.map_view()[o].tables@.len()
            && (#[trigger] super::table_lookup_spec(pool.workload.owners.map_view()[o].tables@[c]@, p)).is_some()
        implies {
            let b = super::table_lookup_spec(pool.workload.owners.map_view()[o].tables@[c]@, p).unwrap().block_id_spec();
            &&& (b as int) < pool.store.blocks@.len()
            &&& pool.store.blocks@[b as int].is_some()
        }
    by {
        pool.workload.owners.lemma_wf_lens();
        let oi = choose|oi: int| 0 <= oi < pool.workload.owners.keys_spec().len()
            && pool.workload.owners.keys_spec()[oi] == o;
        pool.workload.owners.lemma_map_view_at(oi);
        let owner = pool.workload.owners.vals_spec()[oi];
        let table = owner.tables@[c]@;
        let h = super::table_lookup_spec(table, p).unwrap();
        let b = h.block_id_spec();
        let i = choose|i: int| 0 <= i < table.len() && (#[trigger] table[i]).0 == p;
        assert(table[i].1 == h);
        lemma_seq_sum_at(table, i, super::f_held_refs(b));
        lemma_seq_sum_at(owner.tables@, c, super::f_owner_table_refs(b));
        lemma_seq_sum_at(pool.workload.owners.vals_spec(), oi, super::f_owner_refs(b));
        pool.lemma_held_is_live(b);
    };
}

/// [`super::host_blocks_lent_wf`] carries from `pre` to `post` over a change that keeps every
/// owner, lend and region tier, and keeps the runs of every block live in both: every block an
/// owner names was live in `pre` and lies where it lay.
pub(crate) proof fn lemma_host_lent_frame(pre: BufferPool, post: BufferPool)
    requires
        pre.struct_inv(),
        pre.refs_balanced(),
        super::host_blocks_lent_wf(
            pre.workload.owners.map_view(),
            pre.handoffs.lends.dom_spec(),
            pre.store.blocks@,
            pre.topology.regions@,
        ),
        post.workload.owners.map_view() == pre.workload.owners.map_view(),
        post.handoffs.lends.dom_spec() == pre.handoffs.lends.dom_spec(),
        super::regions_tiers_kept(pre.topology.regions@, post.topology.regions@),
        forall|b: int| 0 <= b < post.store.blocks@.len() && (#[trigger] post.store.blocks@[b]).is_some()
            && b < pre.store.blocks@.len() && pre.store.blocks@[b].is_some()
            ==> post.store.blocks@[b].unwrap().paged.is_none() == pre.store.blocks@[b].unwrap().paged.is_none()
                && (post.store.blocks@[b].unwrap().runs@.len() > 0 && post.store.blocks@[b].unwrap().paged.is_none() ==> {
                    &&& pre.store.blocks@[b].unwrap().runs@.len() > 0
                    &&& post.store.blocks@[b].unwrap().runs@[0] == pre.store.blocks@[b].unwrap().runs@[0]
                }),
    ensures
        super::host_blocks_lent_wf(
            post.workload.owners.map_view(),
            post.handoffs.lends.dom_spec(),
            post.store.blocks@,
            post.topology.regions@,
        ),
{
    lemma_owner_entries_live(pre);
    let owners = pre.workload.owners.map_view();
    assert forall|o: (ClientId, crate::storage::OwnerId), c: int, p: u32|
        owners.dom().contains(o)
            && #[trigger] super::owner_names_host(owners[o], c, p, post.store.blocks@, post.topology.regions@)
        implies pre.handoffs.lends.dom_spec().contains(o) || (
            owners.dom().contains(o)
                && super::owner_names_host(owners[o], c, p, pre.store.blocks@, pre.topology.regions@)
                && (pre.handoffs.lends.dom_spec().contains(o) ==> pre.handoffs.lends.dom_spec().contains(o))
        )
    by {
        let b = super::table_lookup_spec(owners[o].tables@[c]@, p).unwrap().block_id_spec();
        assert(pre.workload.owners.map_view() == owners);
        assert((b as int) < pre.store.blocks@.len() && pre.store.blocks@[b as int].is_some());
        let blk = pre.store.blocks@[b as int].unwrap();
        // A live block's runs lie in regions of the pool (`Block::wf`).
        assert(blk.wf(pre.topology.regions@));
        let r = blk.runs@[0].region as int;
        assert(post.topology.regions@[r].tier == pre.topology.regions@[r].tier);
    };
    super::lemma_host_blocks_lent(
        owners,
        pre.handoffs.lends.dom_spec(),
        pre.store.blocks@,
        pre.topology.regions@,
        post.workload.owners.map_view(),
        post.handoffs.lends.dom_spec(),
        post.store.blocks@,
        post.topology.regions@,
    );
}

/// [`super::host_blocks_lent_wf`] carries from `pre` to `post` over a change of block metadata
/// alone (references, validity, keys, ownership, commitment): every block keeps its liveness, its
/// runs and whether it is paged, and every owner, lend and region stays.
pub(crate) proof fn lemma_host_lent_meta(pre: BufferPool, post: BufferPool)
    requires
        pre.struct_inv(),
        super::host_blocks_lent_wf(
            pre.workload.owners.map_view(),
            pre.handoffs.lends.dom_spec(),
            pre.store.blocks@,
            pre.topology.regions@,
        ),
        post.workload.owners.map_view() == pre.workload.owners.map_view(),
        post.handoffs.lends.dom_spec() == pre.handoffs.lends.dom_spec(),
        super::regions_tiers_kept(pre.topology.regions@, post.topology.regions@),
        post.store.blocks@.len() == pre.store.blocks@.len(),
        forall|b: int| 0 <= b < post.store.blocks@.len() ==> {
            &&& (#[trigger] post.store.blocks@[b]).is_some() == pre.store.blocks@[b].is_some()
            &&& (pre.store.blocks@[b].is_some() ==> {
                &&& post.store.blocks@[b].unwrap().runs@ == pre.store.blocks@[b].unwrap().runs@
                &&& post.store.blocks@[b].unwrap().paged.is_none() == pre.store.blocks@[b].unwrap().paged.is_none()
            })
        },
    ensures
        super::host_blocks_lent_wf(
            post.workload.owners.map_view(),
            post.handoffs.lends.dom_spec(),
            post.store.blocks@,
            post.topology.regions@,
        ),
{
    let owners = pre.workload.owners.map_view();
    assert forall|o: (ClientId, crate::storage::OwnerId), c: int, p: u32|
        owners.dom().contains(o)
            && #[trigger] super::owner_names_host(owners[o], c, p, post.store.blocks@, post.topology.regions@)
        implies pre.handoffs.lends.dom_spec().contains(o) || (
            owners.dom().contains(o)
                && super::owner_names_host(owners[o], c, p, pre.store.blocks@, pre.topology.regions@)
                && (pre.handoffs.lends.dom_spec().contains(o) ==> pre.handoffs.lends.dom_spec().contains(o))
        )
    by {
        let b = super::table_lookup_spec(owners[o].tables@[c]@, p).unwrap().block_id_spec();
        assert(post.store.blocks@[b as int].is_some());
        let blk = pre.store.blocks@[b as int].unwrap();
        // A live block's runs lie in regions of the pool (`Block::wf`).
        assert(blk.wf(pre.topology.regions@));
        let r = blk.runs@[0].region as int;
        assert(post.topology.regions@[r].tier == pre.topology.regions@[r].tier);
    };
    super::lemma_host_blocks_lent(
        owners,
        pre.handoffs.lends.dom_spec(),
        pre.store.blocks@,
        pre.topology.regions@,
        post.workload.owners.map_view(),
        post.handoffs.lends.dom_spec(),
        post.store.blocks@,
        post.topology.regions@,
    );
}

impl BufferPool {
    /// Whether block `bid` is live and lies in a host region ([`block_on_host`]).
    pub(crate) open spec fn on_host_spec(&self, bid: BlockId) -> bool {
        &&& (bid as int) < self.store.blocks@.len()
        &&& self.store.blocks@[bid as int].is_some()
        &&& block_on_host(self.store.blocks@[bid as int].unwrap(), self.topology.regions@)
    }

    /// Whether block `bid` is live and lies in a host region ([`block_on_host`]).
    pub(crate) fn lies_on_host(&self, bid: BlockId) -> (res: bool)
        ensures
            res <==> self.on_host_spec(bid),
    {
        if bid >= self.store.blocks.len() {
            return false;
        }
        match &self.store.blocks[bid] {
            Some(block) => {
                if block.paged.is_some() || block.runs.len() == 0 {
                    return false;
                }
                let region = block.runs[0].region() as usize;
                region < self.topology.regions.len()
                    && medium_eq(self.topology.regions[region].tier, Medium::Host)
            }
            None => false,
        }
    }

    /// Whether owner `owner` of `client` may name block `bid` under host isolation
    /// ([`host_blocks_lent_wf`]): a block lying in a host region is named by a lent owner alone.
    pub(crate) fn may_name(&self, client: ClientId, owner: OwnerId, bid: BlockId) -> (res: bool)
        requires
            self.struct_inv(),
        ensures
            res ==> (self.on_host_spec(bid) ==> self.handoffs.lends.dom_spec().contains((client, owner))),
    {
        !self.lies_on_host(bid) || self.handoffs.lends.contains_key(&(client, owner))
    }

    /// The session's one host copy of a shared device block, which a landed swap copy wrote into
    /// `write` ([`Target::Swap`] with `key`): the copy `key` already names when another swap of
    /// the session registered one meanwhile, otherwise `write`, which the session's import index
    /// holds from now on. Returns the block the owner's position pins.
    pub(crate) fn swap_source(&mut self, key: ImportSourceKey, write: BlockId) -> (res: BlockId)
        requires
            old(self).inv(),
            old(self).topology.sessions.dom_spec().contains(key.client),
            held_at(old(self)._ghost_held@, write) >= 1,
            held_at(old(self)._ghost_priv@, write) >= 1,
            (write as int) < old(self).store.blocks@.len(),
            old(self).store.blocks@[write as int].is_some(),
            old(self).store.blocks@[write as int].unwrap().valid.nonempty_spec(),
            old(self).store.blocks@[write as int].unwrap().has_storage_spec(),
        ensures
            final(self).inv(),
            held_eq(final(self)._ghost_held@, old(self)._ghost_held@),
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            forall|b: BlockId| b != write ==>
                held_at(final(self)._ghost_priv@, b) == held_at(old(self)._ghost_priv@, b),
            held_at(final(self)._ghost_priv@, write) <= held_at(old(self)._ghost_priv@, write),
            final(self).handoffs.imported_sources.dom_spec().contains(key),
            final(self).handoffs.imported_sources.map_view()[key] == res,
            (res as int) < final(self).store.blocks@.len(),
            final(self).store.blocks@[res as int].is_some(),
            super::keeps_pending_commits(*old(self), *final(self)),
            super::keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@ == old(self).topology.regions@,
            final(self).workload.groups == old(self).workload.groups,
            final(self).workload.owners == old(self).workload.owners,
            final(self).store.cache == old(self).store.cache,
            final(self).workload.copies == old(self).workload.copies,
            final(self).topology.sessions == old(self).topology.sessions,
            final(self).handoffs.borrows == old(self).handoffs.borrows,
            final(self).handoffs.lends == old(self).handoffs.lends,
            final(self).paging.placing == old(self).paging.placing,
            final(self).store.blocks@.len() == old(self).store.blocks@.len(),
            forall|b: int| 0 <= b < final(self).store.blocks@.len() ==> {
                &&& final(self).store.blocks@[b].is_some() == old(self).store.blocks@[b].is_some()
                &&& (old(self).store.blocks@[b].is_some() ==> {
                    &&& final(self).store.blocks@[b].unwrap().runs@ == old(self).store.blocks@[b].unwrap().runs@
                    &&& final(self).store.blocks@[b].unwrap().paged == old(self).store.blocks@[b].unwrap().paged
                    &&& final(self).store.blocks@[b].unwrap().valid == old(self).store.blocks@[b].unwrap().valid
                })
            },
    {
        if let Some(iidx) = self.handoffs.imported_sources_find(&key) {
            let found = *self.handoffs.imported_sources.val_at(iidx);
            proof {
                reveal(super::imported_sources_wf);
                self.handoffs.imported_sources.lemma_wf_lens();
                assert(super::imported_entry_wf(
                    self.handoffs.imported_sources.keys_spec()[iidx as int],
                    found,
                    self.store.blocks@,
                    self.workload.owners.map_view(),
                    self.topology.sessions.map_view(),
                ));
            }
            return found;
        }
        proof {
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
                write,
            ));
            // The swap's copy has left the copies: its private write is the token it held, which
            // the import index's reference takes over.
            let pre_gp = self._ghost_priv@;
            self._ghost_priv = Ghost(super::held_dec(pre_gp, write, 1));
            super::lemma_roles_ok_drop_ghost_priv(
                self.store.cache.vals_spec(),
                self.workload.owners.vals_spec(),
                self.workload.groups.vals_spec(),
                self.store.holds.vals_spec(),
                self.workload.copies.vals_spec(),
                self.handoffs.imported_sources.vals_spec(),
                self._ghost_held@,
                pre_gp,
                self._ghost_commit@,
                write,
            );
        }
        self.retain_block(write);
        self.imported_sources_insert(key, write);
        write
    }

    /// Whether something reads the lend of owner `owner` of `client`, or a swap of it runs: an
    /// import of this pool that names it as its lender, a borrow of another host's server, or a
    /// swap copy that writes for it.
    pub(super) fn lend_read(&self, client: ClientId, owner: OwnerId) -> bool
        requires
            self.inv(),
    {
        let mut i: usize = 0;
        while i < self.handoffs.imports.len()
            invariant
                self.inv(),
                0 <= i <= self.handoffs.imports.keys_spec().len(),
            decreases self.handoffs.imports.keys_spec().len() - i,
        {
            let lender = &self.handoffs.imports.val_at(i).lender;
            if lender.endpoint.is_none() && lender.session == client && lender.owner.0 == owner.0 {
                return true;
            }
            i = i + 1;
        }
        let mut f: usize = 0;
        while f < self.handoffs.follows.len()
            invariant
                self.inv(),
                0 <= f <= self.handoffs.follows.keys_spec().len(),
            decreases self.handoffs.follows.keys_spec().len() - f,
        {
            let lender = &self.handoffs.follows.val_at(f).lender;
            if lender.endpoint.is_none() && lender.session == client && lender.owner.0 == owner.0 {
                return true;
            }
            f = f + 1;
        }
        let mut b: usize = 0;
        while b < self.handoffs.borrows.len()
            invariant
                self.inv(),
                0 <= b <= self.handoffs.borrows.keys_spec().len(),
            decreases self.handoffs.borrows.keys_spec().len() - b,
        {
            let key = self.handoffs.borrows.key_at(b);
            if key.1 == client && key.2.0 == owner.0 {
                return true;
            }
            b = b + 1;
        }
        self.swapping(client, owner)
    }

    /// Whether a swap copy of owner `owner` of `client` runs ([`Target::Swap`]): an import of its
    /// lend must wait until the copies landed, for it reads the pages the lend names.
    pub(crate) fn swapping(&self, client: ClientId, owner: OwnerId) -> bool
        requires
            self.inv(),
    {
        let mut c: usize = 0;
        while c < self.workload.copies.len()
            invariant
                self.inv(),
                0 <= c <= self.workload.copies.keys_spec().len(),
            decreases self.workload.copies.keys_spec().len() - c,
        {
            if self.workload.copies.key_at(c).0.0 == client {
                let list = self.workload.copies.val_at(c);
                let mut j: usize = 0;
                while j < list.len()
                    invariant
                        0 <= j <= list@.len(),
                    decreases list@.len() - j,
                {
                    if let Target::Swap { owner: of, .. } = list[j].to {
                        if of.0 == owner.0 {
                            return true;
                        }
                    }
                    j = j + 1;
                }
            }
            c = c + 1;
        }
        false
    }

    /// The plan of a swap of owner `owner` of `client` in group `group`: one item per position
    /// whose block does not lie in a host region yet, in the order of the owner's tables.
    /// Refused with `Cause::Class` when a class binds no host region or no host parts.
    fn swap_plan(
        &self,
        client: ClientId,
        owner: OwnerId,
        group: crate::storage::GroupId,
    ) -> (res: Result<Vec<SwapItem>, Cause>)
        requires
            self.inv(),
        ensures
            match res {
                Ok(items) => forall|j: int| 0 <= j < items@.len() ==> {
                    let item = #[trigger] items@[j];
                    &&& (item.source as int) < self.store.blocks@.len()
                    &&& self.store.blocks@[item.source as int].is_some()
                    &&& item.parts.0 != 0
                    &&& match item.key {
                        Some(key) => key.client == client,
                        None => !item.reused,
                    }
                },
                Err(_) => true,
            },
    {
        let mut items: Vec<SwapItem> = Vec::new();
        let oidx = match self.workload.owners_find(client, owner) {
            Some(idx) => idx,
            None => return Ok(items),
        };
        let tables = &self.workload.owners.val_at(oidx).tables;
        let mut c: usize = 0;
        while c < tables.len() && c < 256
            invariant
                self.inv(),
                oidx < self.workload.owners.keys_spec().len(),
                tables@ == self.workload.owners.vals_spec()[oidx as int].tables@,
                0 <= c <= tables@.len(),
                forall|j: int| 0 <= j < items@.len() ==> {
                    let item = #[trigger] items@[j];
                    &&& (item.source as int) < self.store.blocks@.len()
                    &&& self.store.blocks@[item.source as int].is_some()
                    &&& item.parts.0 != 0
                    &&& match item.key {
                        Some(key) => key.client == client,
                        None => !item.reused,
                    }
                },
            decreases tables@.len() - c,
        {
            let table = &tables[c];
            let class = c as u8;
            let mut k: usize = 0;
            while k < table.len()
                invariant
                    self.inv(),
                    oidx < self.workload.owners.keys_spec().len(),
                    tables@ == self.workload.owners.vals_spec()[oidx as int].tables@,
                    c < tables@.len(),
                    table@ == tables@[c as int]@,
                    0 <= k <= table@.len(),
                    forall|j: int| 0 <= j < items@.len() ==> {
                        let item = #[trigger] items@[j];
                        &&& (item.source as int) < self.store.blocks@.len()
                        &&& self.store.blocks@[item.source as int].is_some()
                        &&& item.parts.0 != 0
                        &&& match item.key {
                            Some(key) => key.client == client,
                            None => !item.reused,
                        }
                    },
                decreases table@.len() - k,
            {
                let (at, ref held) = table[k];
                let source = held.block_id();
                proof {
                    self.workload.owners.lemma_wf_lens();
                    lemma_seq_sum_at(table@, k as int, super::f_held_refs(source));
                    lemma_seq_sum_at(tables@, c as int, super::f_owner_table_refs(source));
                    lemma_seq_sum_at(self.workload.owners.vals_spec(), oidx as int, super::f_owner_refs(source));
                    self.lemma_held_is_live(source);
                }
                if !self.lies_on_host(source) {
                    let (region, units) = match self.host_units(client, class, source) {
                        Ok(pair) => pair,
                        Err(cause) => return Err(cause),
                    };
                    let parts = self.workload.parts(client, group, class);
                    if parts.is_empty() {
                        return Err(Cause::Class);
                    }
                    // A shared block's host copy is the session's one copy of it, by the block's
                    // identity; a private block's is the owner's own.
                    let uid = self.store.uid(source);
                    let key = if !held.is_private() && uid != 0 {
                        Some(ImportSourceKey { client, group, class, source_client: client, source_uid: uid })
                    } else {
                        None
                    };
                    let reused = match key {
                        Some(found) => self.handoffs.imported_sources_find(&found).is_some(),
                        None => false,
                    };
                    items.push(SwapItem { class, at, source, region, units, parts, key, reused });
                }
                k = k + 1;
            }
            c = c + 1;
        }
        Ok(items)
    }

    /// Mounts at each reused position of `items` its session's host copy, which another swap of
    /// the session made: the position's device block goes with the reference it held.
    fn mount_swapped(&mut self, client: ClientId, owner: OwnerId, items: &Vec<SwapItem>)
        requires
            old(self).inv(),
            forall|j: int| 0 <= j < items@.len() ==> match (#[trigger] items@[j]).key {
                Some(key) => key.client == client,
                None => !items@[j].reused,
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
        let mut runs: Vec<Page> = Vec::new();
        let mut ri: usize = 0;
        while ri < items.len()
            invariant
                self.inv(),
                held_eq(self._ghost_held@, old(self)._ghost_held@),
                held_eq(self._ghost_priv@, old(self)._ghost_priv@),
                self._ghost_commit@ == old(self)._ghost_commit@,
                super::keeps_outputs(*old(self), *self),
                self.workload.now == old(self).workload.now,
                self.topology.regions@.len() == old(self).topology.regions@.len(),
                0 <= ri <= items@.len(),
                forall|j: int| 0 <= j < items@.len() ==> match (#[trigger] items@[j]).key {
                    Some(key) => key.client == client,
                    None => !items@[j].reused,
                },
            decreases items@.len() - ri,
        {
            if items[ri].reused {
                if let Some(key) = items[ri].key {
                    self.mount_imported_reused(client, owner, items[ri].class, items[ri].at, key, &mut runs);
                }
            }
            ri = ri + 1;
        }
    }

    /// See [`crate::storage::Request::SwapOut`]: the host blocks of a class `reservations` names
    /// take their units from that reservation of the session's alone.
    #[verifier::spinoff_prover]
    pub(crate) fn swap_out(
        &mut self,
        queue: QueueId,
        id: RequestId,
        owner: OwnerId,
        reservations: &[(u8, u64)],
    ) -> (res: Taken)
        requires
            old(self).inv(),
            !old(self).workload.copies.dom_spec().contains((queue, id)),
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
        let group = match self.workload.owners_find(client, owner) {
            Some(idx) => self.workload.owners.val_at(idx).group,
            None => return Err(Cause::Owner),
        };
        if self.handoffs.lends_find(client, owner).is_none() {
            return Err(Cause::Owner);
        }
        self.cancel_placing_reads(client, owner);
        if self.lend_read(client, owner) {
            return Err(Cause::Copy);
        }
        let items = match self.swap_plan(client, owner, group) {
            Ok(items) => items,
            Err(cause) => return Err(cause),
        };

        proof {
            assert forall|b: BlockId|
                #[trigger] held_at(old(self)._ghost_priv@, b) <= held_at(old(self)._ghost_held@, b)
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
            assert forall|b: BlockId|
                #[trigger] held_at(old(self)._ghost_commit@, b) <= held_at(old(self)._ghost_held@, b)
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
        }

        // Every host block first, all or none: a host region short of room for one copy leaves
        // the owner as it was.
        let ghost pre_swap_copies = self.workload.copies;
        let mut taken: Vec<BlockId> = Vec::new();
        let mut ti: usize = 0;
        while ti < items.len()
            invariant
                self.inv(),
                self._ghost_commit@ == old(self)._ghost_commit@,
                super::keeps_outputs(*old(self), *self),
                self.workload.now == old(self).workload.now,
                self.topology.regions@.len() == old(self).topology.regions@.len(),
                self.workload.copies == pre_swap_copies,
                !self.workload.copies.dom_spec().contains((queue, id)),
                0 <= ti <= items@.len(),
                forall|b: BlockId| #[trigger] held_at(self._ghost_held@, b)
                    == held_at(old(self)._ghost_held@, b) + bid_seq_count(taken@, b),
                forall|b: BlockId| #[trigger] held_at(self._ghost_priv@, b)
                    == held_at(old(self)._ghost_priv@, b) + bid_seq_count(taken@, b),
                forall|b: BlockId| #[trigger] held_at(old(self)._ghost_priv@, b) <= held_at(old(self)._ghost_held@, b),
                forall|b: BlockId| #[trigger] held_at(old(self)._ghost_commit@, b) <= held_at(old(self)._ghost_held@, b),
                forall|j: int| 0 <= j < taken@.len() ==> {
                    let bid = #[trigger] taken@[j];
                    &&& (bid as int) < self.store.blocks@.len()
                    &&& self.store.blocks@[bid as int].is_some()
                    &&& self.store.blocks@[bid as int].unwrap().has_storage_spec()
                },
            decreases items@.len() - ti,
        {
            if !items[ti].reused {
                let encoding = self.topology.representation(client, items[ti].class);
                let held_by = match reservation_of(reservations, items[ti].class) {
                    Some(number) => Some((client, number)),
                    None => None,
                };
                let got = self.obtain(
                    (items[ti].region, held_by),
                    items[ti].class,
                    encoding,
                    1,
                    items[ti].units,
                    Validity::NOWHERE,
                );
                if got.len() < 1 {
                    let mut gone = taken;
                    let ghost pre = gone@;
                    let mut gi: usize = 0;
                    while gi < got.len()
                        invariant
                            0 <= gi <= got@.len(),
                            gone@ == pre + got@.subrange(0, gi as int),
                        decreases got@.len() - gi,
                    {
                        gone.push(got[gi]);
                        gi = gi + 1;
                        proof {
                            assert(pre + got@.subrange(0, gi as int)
                                =~= (pre + got@.subrange(0, gi - 1)).push(got@[gi - 1]));
                        }
                    }
                    proof {
                        assert(got@.subrange(0, got@.len() as int) =~= got@);
                        assert forall|b: BlockId| #[trigger] held_at(self._ghost_held@, b)
                            == held_at(old(self)._ghost_held@, b) + bid_seq_count(gone@, b)
                        by {
                            crate::collections::lemma_seq_sum_concat(pre, got@, f_bid_count(b));
                        };
                        assert forall|b: BlockId| #[trigger] held_at(self._ghost_priv@, b)
                            == held_at(old(self)._ghost_priv@, b) + bid_seq_count(gone@, b)
                        by {
                            crate::collections::lemma_seq_sum_concat(pre, got@, f_bid_count(b));
                        };
                    }
                    self.release_obtained(&gone, Ghost(old(self)._ghost_held@), Ghost(old(self)._ghost_priv@));
                    return Ok(Some(Completion::Shortage { owner: Some(owner), rollback_pages: Vec::new() }));
                }
                let ghost pre = taken@;
                let host = got[0];
                taken.push(host);
                proof {
                    assert(got@.len() == 1);
                    assert(got@ =~= Seq::<BlockId>::empty().push(host));
                    assert(taken@ =~= pre.push(host));
                    assert forall|b: BlockId| #[trigger] held_at(self._ghost_held@, b)
                        == held_at(old(self)._ghost_held@, b) + bid_seq_count(taken@, b)
                    by {
                        lemma_seq_sum_push(pre, host, f_bid_count(b));
                        lemma_seq_sum_push(Seq::<BlockId>::empty(), host, f_bid_count(b));
                        assert(bid_seq_count(got@, b) == bid_seq_count(Seq::<BlockId>::empty().push(host), b));
                    };
                    assert forall|b: BlockId| #[trigger] held_at(self._ghost_priv@, b)
                        == held_at(old(self)._ghost_priv@, b) + bid_seq_count(taken@, b)
                    by {
                        lemma_seq_sum_push(pre, host, f_bid_count(b));
                        lemma_seq_sum_push(Seq::<BlockId>::empty(), host, f_bid_count(b));
                        assert(bid_seq_count(got@, b) == bid_seq_count(Seq::<BlockId>::empty().push(host), b));
                    };
                }
            }
            ti = ti + 1;
        }

        // Each other position copies its device block into its host block.
        let mut from: Vec<Page> = Vec::new();
        let mut to: Vec<Page> = Vec::new();
        let mut parts: Vec<u64> = Vec::new();
        let mut copies: Vec<Copy> = Vec::new();
        let mut bi: usize = 0;
        let mut ci: usize = 0;
        while ci < items.len()
            invariant
                self.inv(),
                !self.workload.copies.dom_spec().contains((queue, id)),
                self._ghost_commit@ == old(self)._ghost_commit@,
                super::keeps_outputs(*old(self), *self),
                self.workload.now == old(self).workload.now,
                self.topology.regions@.len() == old(self).topology.regions@.len(),
                0 <= ci <= items@.len(),
                0 <= bi <= taken@.len(),
                forall|b: BlockId| #[trigger] held_at(self._ghost_held@, b)
                    + bid_seq_count(taken@.subrange(0, bi as int), b)
                    == held_at(old(self)._ghost_held@, b) + bid_seq_count(taken@, b) + copy_list_refs(copies@, b),
                forall|b: BlockId| #[trigger] held_at(self._ghost_priv@, b)
                    == held_at(old(self)._ghost_priv@, b) + bid_seq_count(taken@, b),
                forall|b: BlockId| copy_list_priv_write_refs(copies@, b)
                    == bid_seq_count(taken@.subrange(0, bi as int), b),
                forall|b: BlockId| copy_list_slot_write_refs(copies@, b) == 0,
                forall|b: BlockId| #[trigger] held_at(old(self)._ghost_priv@, b) <= held_at(old(self)._ghost_held@, b),
                forall|b: BlockId| #[trigger] held_at(old(self)._ghost_commit@, b) <= held_at(old(self)._ghost_held@, b),
                forall|j: int| 0 <= j < taken@.len() ==> {
                    let bid = #[trigger] taken@[j];
                    &&& (bid as int) < self.store.blocks@.len()
                    &&& self.store.blocks@[bid as int].is_some()
                    &&& self.store.blocks@[bid as int].unwrap().has_storage_spec()
                },
                forall|k: int| 0 <= k < copies@.len() ==> {
                    &&& !(#[trigger] copies@[k]).fill
                    &&& copies@[k].deadline.is_none()
                    &&& copies@[k].memory.0 != 0
                    &&& copies@[k].to is Swap
                },
                forall|j: int| 0 <= j < items@.len() ==> (#[trigger] items@[j]).parts.0 != 0,
            decreases items@.len() - ci,
        {
            if !items[ci].reused && bi < taken.len() {
                let ghost pre_copies = copies@;
                let pre_bi = bi;
                let host = taken[bi];
                bi = bi + 1;
                let source = items[ci].source;
                if source < self.store.blocks.len() && self.store.blocks[source].is_some() {
                    let druns = self.block_stated(source);
                    let mut r1: usize = 0;
                    while r1 < druns.len()
                        invariant
                            0 <= r1 <= druns@.len(),
                        decreases druns@.len() - r1,
                    {
                        from.push(druns[r1]);
                        r1 = r1 + 1;
                    }
                    let hruns = self.block_stated(host);
                    let mut r2: usize = 0;
                    while r2 < hruns.len()
                        invariant
                            0 <= r2 <= hruns@.len(),
                        decreases hruns@.len() - r2,
                    {
                        to.push(hruns[r2]);
                        r2 = r2 + 1;
                    }
                    parts.push(self.stated_parts(client, group, items[ci].class, items[ci].parts));
                    self.retain_block(source);
                    let mut reads: Vec<BlockId> = Vec::new();
                    reads.push(source);
                    let cp = Copy {
                        memory: items[ci].parts,
                        reads,
                        write: host,
                        to: Target::Swap {
                            owner,
                            class: items[ci].class,
                            at: items[ci].at,
                            key: items[ci].key,
                        },
                        fill: false,
                        deadline: None,
                    };
                    let ghost pushed = cp;
                    copies.push(cp);
                    proof {
                        assert(pushed.reads@ =~= Seq::empty().push(source));
                        assert(copies@ =~= pre_copies.push(pushed));
                        assert(copy_is_priv_write(pushed));
                        assert(!super::copy_is_slot_write(pushed));
                        assert(taken@.subrange(0, pre_bi as int).push(host) =~= taken@.subrange(0, bi as int));
                        assert forall|b: BlockId| #[trigger] held_at(self._ghost_held@, b)
                            + bid_seq_count(taken@.subrange(0, bi as int), b)
                            == held_at(old(self)._ghost_held@, b) + bid_seq_count(taken@, b) + copy_list_refs(copies@, b)
                        by {
                            lemma_seq_sum_push(Seq::empty(), source, f_bid_count(b));
                            lemma_seq_sum_push(pre_copies, pushed, f_copy_refs(b));
                            lemma_seq_sum_push(taken@.subrange(0, pre_bi as int), host, f_bid_count(b));
                        };
                        assert forall|b: BlockId| copy_list_priv_write_refs(copies@, b)
                            == bid_seq_count(taken@.subrange(0, bi as int), b)
                        by {
                            assert(copy_list_priv_write_refs(pre_copies, b)
                                == bid_seq_count(taken@.subrange(0, pre_bi as int), b));
                            lemma_seq_sum_push(pre_copies, pushed, f_copy_priv_write_refs(b));
                            lemma_seq_sum_push(taken@.subrange(0, pre_bi as int), host, f_bid_count(b));
                        };
                        assert forall|b: BlockId| copy_list_slot_write_refs(copies@, b) == 0 by {
                            assert(copy_list_slot_write_refs(pre_copies, b) == 0);
                            lemma_seq_sum_push(pre_copies, pushed, f_copy_slot_write_refs(b));
                        };
                    }
                } else {
                    // The plan named only live blocks, and nothing since released one; a source
                    // gone here leaves its host block unused, given back below.
                    bi = pre_bi;
                }
            }
            ci = ci + 1;
        }

        // Host blocks no copy took (none, as the plan stands) go back.
        let mut rest: Vec<BlockId> = Vec::new();
        let mut li: usize = bi;
        while li < taken.len()
            invariant
                bi <= li <= taken@.len(),
                rest@ == taken@.subrange(bi as int, li as int),
            decreases taken@.len() - li,
        {
            rest.push(taken[li]);
            li = li + 1;
            proof {
                assert(taken@.subrange(bi as int, li as int)
                    =~= taken@.subrange(bi as int, li - 1).push(taken@[li - 1]));
            }
        }
        // What the copies hold and what they write privately, beside what the swap holds besides.
        let ghost kept_held = |b: BlockId| held_at(old(self)._ghost_held@, b) + copy_list_refs(copies@, b);
        let ghost kept_priv = |b: BlockId| held_at(old(self)._ghost_priv@, b) + copy_list_priv_write_refs(copies@, b);
        proof {
            assert(taken@ =~= taken@.subrange(0, bi as int) + rest@);
            assert forall|b: BlockId|
                #[trigger] held_at(self._ghost_held@, b) == held_at(kept_held, b) + bid_seq_count(rest@, b)
                && held_at(self._ghost_priv@, b) == held_at(kept_priv, b) + bid_seq_count(rest@, b)
                && held_at(kept_priv, b) <= held_at(kept_held, b)
                && held_at(old(self)._ghost_commit@, b) <= held_at(kept_held, b)
            by {
                crate::collections::lemma_seq_sum_concat(taken@.subrange(0, bi as int), rest@, f_bid_count(b));
                crate::collections::lemma_seq_sum_le(copies@, f_copy_priv_write_refs(b), f_copy_refs(b));
                assert(held_at(old(self)._ghost_priv@, b) <= held_at(old(self)._ghost_held@, b));
                assert(held_at(old(self)._ghost_commit@, b) <= held_at(old(self)._ghost_held@, b));
            };
            assert forall|b: BlockId| #[trigger] held_at(self._ghost_priv@, b)
                == held_at(kept_priv, b) + bid_seq_count(rest@, b)
            by {
                assert(held_at(self._ghost_held@, b) == held_at(kept_held, b) + bid_seq_count(rest@, b));
            };
            assert forall|b: BlockId| #[trigger] held_at(kept_priv, b) <= held_at(kept_held, b) by {
                assert(held_at(self._ghost_held@, b) == held_at(kept_held, b) + bid_seq_count(rest@, b));
            };
            assert forall|b: BlockId| #[trigger] held_at(old(self)._ghost_commit@, b) <= held_at(kept_held, b) by {
                assert(held_at(self._ghost_held@, b) == held_at(kept_held, b) + bid_seq_count(rest@, b));
            };
        }
        self.release_obtained(&rest, Ghost(kept_held), Ghost(kept_priv));

        if copies.len() == 0 {
            proof {
                assert forall|b: BlockId| #[trigger] held_at(self._ghost_held@, b) == held_at(old(self)._ghost_held@, b)
                    && held_at(self._ghost_priv@, b) == held_at(old(self)._ghost_priv@, b)
                by {
                    assert(copies@ =~= Seq::<Copy>::empty());
                };
                assert forall|b: BlockId| #[trigger] held_at(self._ghost_priv@, b) == held_at(old(self)._ghost_priv@, b) by {
                    assert(held_at(self._ghost_held@, b) == held_at(old(self)._ghost_held@, b));
                };
            }
            self.mount_swapped(client, owner, &items);
            return Ok(Some(Completion::Done));
        }
        proof {
            // No copy fills, and none is a worker's: the copies write private host blocks and read
            // the owner's device blocks, a lend's, as an import does.
            assert(super::copy_list_fill_disjoint(copies@));
            assert forall|i: int, k: (QueueId, RequestId), j: int|
                #![trigger copies@[i], self.workload.copies.map_view()[k]@[j]]
                0 <= i < copies@.len()
                    && self.workload.copies.dom_spec().contains(k)
                    && k != (queue, id)
                    && 0 <= j < self.workload.copies.map_view()[k]@.len()
                implies super::copy_fill_disjoint_pair(copies@[i], self.workload.copies.map_view()[k]@[j])
            by {
                assert(!copies@[i].fill);
            };
            assert forall|b: BlockId| #[trigger] (held_at(self._ghost_priv@, b)
                - copy_list_priv_write_refs(copies@, b)) + copy_list_refs(copies@, b)
                <= held_at(self._ghost_held@, b)
            by {
                assert(held_at(old(self)._ghost_priv@, b) <= held_at(old(self)._ghost_held@, b));
            };
        }
        self.hold_copies((queue, id), copies);
        self.mount_swapped(client, owner, &items);
        Ok(Some(Completion::Copy {
            group,
            keys: Vec::new(),
            from,
            to,
            encodings: None,
            parts,
        }))
    }
}

} // verus!
