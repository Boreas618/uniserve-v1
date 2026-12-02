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
    lemma_seq_sum_at, lemma_seq_sum_concat, lemma_seq_sum_push, seq_sum,
};
use crate::key::Key;
use crate::storage::{Cause, Completion, GroupId, Medium, OwnerId, Page, RequestId, Stamps};

use super::util::{bytes32_eq, div_ceil_u64, medium_eq, sat_add_u32};
use super::{
    BlockId, BufferPool, ClientId, Copy, Deferred, Encoding, Held, Memories, QueueId, Taken,
    Target, Validity,
};
#[cfg(verus_keep_ghost)]
use super::{
    bid_seq_count, copy_list_refs, copy_refs, f_bid_count, f_copy_refs, f_device_refs,
    f_entry_refs, f_owner_refs, held_at, held_eq, lemma_bid_seq_count_suffix_step,
    lemma_copy_list_refs_reverse,
};

verus! {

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

impl BufferPool {
    /// Records the copies the request `task` started. Each holds what it
    /// reads and what it writes until it ends, and what it writes for a
    /// target that exists, in place of no content others read, is private
    /// by it.
    pub(crate) fn hold_copies(&mut self, task: (QueueId, RequestId), copies: Vec<Copy>)
        requires
            old(self).inv(),
            !old(self).copies.dom_spec().contains(task),
            forall|b: BlockId| #[trigger] held_at(old(self).ghost_held@, b) >= copy_list_refs(copies@, b),
            super::copy_list_fill_disjoint(copies@),
            forall|i: int, k: (QueueId, RequestId), j: int|
                #![trigger copies@[i], old(self).copies.map_view()[k]@[j]]
                0 <= i < copies@.len()
                    && old(self).copies.dom_spec().contains(k)
                    && k != task
                    && 0 <= j < old(self).copies.map_view()[k]@.len()
                ==> super::copy_fill_disjoint_pair(copies@[i], old(self).copies.map_view()[k]@[j]),
        ensures
            final(self).inv(),
            forall|b: BlockId| #[trigger] held_at(final(self).ghost_held@, b) + copy_list_refs(copies@, b)
                == held_at(old(self).ghost_held@, b),
            super::keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
            final(self).groups == old(self).groups,
            final(self).copies.map_view() =~= old(self).copies.map_view().insert(task, copies),
    {
        let client = task.0.0;
        let mut i: usize = 0;
        while i < copies.len()
            invariant
                self.inv(),
                self.ghost_held@ == old(self).ghost_held@,
                super::keeps_outputs(*old(self), *self),
                self.now == old(self).now,
                self.regions@.len() == old(self).regions@.len(),
                self.groups == old(self).groups,
                self.copies == old(self).copies,
                0 <= i <= copies@.len(),
            decreases copies@.len() - i,
        {
            let mut r: usize = 0;
            while r < copies[i].reads.len()
                invariant
                    self.inv(),
                    self.ghost_held@ == old(self).ghost_held@,
                    super::keeps_outputs(*old(self), *self),
                    self.now == old(self).now,
                    self.regions@.len() == old(self).regions@.len(),
                    self.groups == old(self).groups,
                    self.copies == old(self).copies,
                    i < copies@.len(),
                    0 <= r <= copies@[i as int].reads@.len(),
                decreases copies@[i as int].reads@.len() - r,
            {
                r = r + 1;
            }
            if self.live(client, &copies[i]) {
                self.own_block(copies[i].write);
            }
            i = i + 1;
        }
        self.copies_insert(task, copies);
    }

    /// A copy of the session `client` ended: it lets go of what it read and
    /// what it wrote.
    pub(crate) fn drop_copy(&mut self, client: ClientId, copy: Copy)
        requires
            old(self).inv(),
            forall|b: BlockId| #[trigger] held_at(old(self).ghost_held@, b) >= copy_refs(copy, b),
        ensures
            final(self).inv(),
            forall|b: BlockId| #[trigger] held_at(final(self).ghost_held@, b) + copy_refs(copy, b)
                == held_at(old(self).ghost_held@, b),
            super::keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
            final(self).groups == old(self).groups,
            final(self).copies == old(self).copies,
    {
        if self.live(client, &copy) {
            self.disown_block(copy.write);
        }
        let ghost pre_gh = self.ghost_held@;
        let mut r: usize = 0;
        while r < copy.reads.len()
            invariant
                self.inv(),
                super::keeps_outputs(*old(self), *self),
                self.now == old(self).now,
                self.regions@.len() == old(self).regions@.len(),
                self.groups == old(self).groups,
                self.copies == old(self).copies,
                0 <= r <= copy.reads@.len(),
                pre_gh == old(self).ghost_held@,
                forall|b: BlockId| #[trigger] held_at(pre_gh, b) >= copy_refs(copy, b),
                forall|b: BlockId| #[trigger] held_at(self.ghost_held@, b)
                    + bid_seq_count(copy.reads@.subrange(0, r as int), b)
                    == held_at(pre_gh, b),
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
                assert(held_at(self.ghost_held@, bid_r) >= 1);
            }
            self.reclaim(copy.reads[r]);
            proof {
                assert(copy.reads@.subrange(0, r + 1).drop_last() =~= copy.reads@.subrange(0, r as int));
                assert(copy.reads@.subrange(0, r + 1).last() == copy.reads@[r as int]);
                assert forall|b: BlockId| #[trigger] held_at(self.ghost_held@, b)
                    + bid_seq_count(copy.reads@.subrange(0, r + 1), b)
                    == held_at(pre_gh, b)
                by {
                    lemma_seq_sum_push(copy.reads@.subrange(0, r as int), copy.reads@[r as int], f_bid_count(b));
                };
            }
            r = r + 1;
        }
        proof {
            assert(copy.reads@.subrange(0, copy.reads@.len() as int) =~= copy.reads@);
            assert(held_at(self.ghost_held@, copy.write) >= 1);
        }
        self.reclaim(copy.write);
    }

    /// Whether a copy reads or writes for the owner: one that writes for a
    /// position of its tables or for its slot, or reads its slot.
    pub(crate) fn copied(&self, client: ClientId, owner: OwnerId) -> bool
        requires
            self.inv(),
    {
        let slot = match self.owners_find(client, owner) {
            Some(idx) => self.owners.val_at(idx).slot,
            None => return false,
        };
        let mut i: usize = 0;
        while i < self.copies.len()
            invariant
                self.inv(),
                0 <= i <= self.copies.keys_spec().len(),
            decreases self.copies.keys_spec().len() - i,
        {
            if self.copies.key_at(i).0.0 == client {
                let list = self.copies.val_at(i);
                let mut j: usize = 0;
                while j < list.len()
                    invariant
                        0 <= j <= list@.len(),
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
        false
    }

    /// The class of a session that holds stored trajectories (R1).
    fn trajectory(&self, client: ClientId) -> Result<u8, Cause>
        requires
            self.inv(),
    {
        match self.classes_find(client) {
            Some(idx) => Ok(self.classes.val_at(idx).1),
            None => Err(Cause::Class),
        }
    }

    /// The units of a host copy of a block of a class: the configured size,
    /// or the units whose part on one rank holds what the block holds on one
    /// rank (`crate::storage::Region::part_bytes`).
    fn host_units(&self, client: ClientId, class: u8, block_id: BlockId) -> Result<(u8, u32), Cause>
        requires
            self.inv(),
    {
        let found = match self.class(client, class) {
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
        let breg = self.block_region(block_id) as usize;
        if breg >= self.regions.len() || (region as usize) >= self.regions.len() {
            return Err(Cause::Class);
        }
        let part = self.regions[breg].part_bytes;
        let dest_part = self.regions[region as usize].part_bytes;
        if dest_part == 0 {
            return Err(Cause::Size);
        }
        let blk_units = self.block_units(block_id) as u64;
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
        let found = match self.class(client, class) {
            Ok(c) => c,
            Err(e) => return Err(e),
        };
        if !bytes32_eq(&written.0, &found.tensors) {
            return Err(Cause::Class);
        }
        match found.host {
            Some((own, _)) if own == self.block_region(host_id) => {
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
            !old(self).copies.dom_spec().contains((queue, id)),
        ensures
            final(self).inv(),
            held_eq(final(self).ghost_held@, old(self).ghost_held@),
            super::keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
    {
        let client = queue.0;
        let group = match self.settled(client, owner) {
            Ok(idx) => self.owners.val_at(idx).group,
            Err(c) => return Err(c),
        };
        if let Err(c) = self.class(client, class) {
            return Err(c);
        }
        if !self.free_positions(client, owner, class, at, 1) {
            return Err(Cause::Position);
        }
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
        asked.push(Some(self.block_stated(source)));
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
        if blocks.len() == 0 {
            self.apply(effects);
            return Err(Cause::Size);
        }
        let write = blocks[0];
        let target = Target::Owner {
            owner,
            class,
            at,
            key: None,
        };
        let memory = self.memory(client, group);
        self.retain_block(source);
        // The copy names the source's pages until it ends: the lessee moves none of them.
        self.pin_pages(queue, source);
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
            assert forall|b: BlockId| #[trigger] held_at(self.ghost_held@, b) >= copy_list_refs(copies@, b)
                && held_at(self.ghost_held@, b) == held_at(old(self).ghost_held@, b) + copy_list_refs(copies@, b)
            by {
                lemma_seq_sum_push(Seq::empty(), write, f_bid_count(b));
                lemma_seq_sum_push(Seq::empty(), source, f_bid_count(b));
                lemma_seq_sum_push(Seq::empty(), copies@[0], f_copy_refs(b));
            };
        }
        self.hold_copies((queue, id), copies);
        self.apply(effects);
        Ok(None)
    }

    /// Whether something fills one of the memories `memory` of the block: a
    /// load, a transfer or a crossing on the device, a store on the host.
    pub(crate) fn filling(&self, block_id: BlockId, memory: Memories) -> (res: bool)
        requires
            self.inv(),
        ensures
            res <==> super::copies_has_fill(self.copies.map_view(), block_id, memory),
    {
        let mut i: usize = 0;
        while i < self.copies.len()
            invariant
                self.inv(),
                0 <= i <= self.copies.keys_spec().len(),
                forall|a: int, b: int|
                    #![trigger self.copies.vals_spec()[a]@[b]]
                    0 <= a < i && 0 <= b < self.copies.vals_spec()[a]@.len() ==> !(
                        self.copies.vals_spec()[a]@[b].fill
                            && self.copies.vals_spec()[a]@[b].write == block_id
                            && self.copies.vals_spec()[a]@[b].memory.meets_spec(memory)
                    ),
            decreases self.copies.keys_spec().len() - i,
        {
            let list = self.copies.val_at(i);
            let mut j: usize = 0;
            while j < list.len()
                invariant
                    self.inv(),
                    i < self.copies.keys_spec().len(),
                    list@ == self.copies.vals_spec()[i as int]@,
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
                        self.copies.lemma_map_view_at(i as int);
                        let k = self.copies.keys_spec()[i as int];
                        assert(self.copies.map_view()[k]@[j as int] == list@[j as int]);
                    }
                    return true;
                }
                j = j + 1;
            }
            i = i + 1;
        }
        proof {
            assert(!super::copies_has_fill(self.copies.map_view(), block_id, memory)) by {
                if super::copies_has_fill(self.copies.map_view(), block_id, memory) {
                    let k = choose|k: (QueueId, RequestId)|
                        self.copies.dom_spec().contains(k)
                            && exists|j: int|
                                0 <= j < self.copies.map_view()[k]@.len()
                                    && self.copies.map_view()[k]@[j].fill
                                    && self.copies.map_view()[k]@[j].write == block_id
                                    && self.copies.map_view()[k]@[j].memory.meets_spec(memory);
                    let j = choose|j: int|
                        0 <= j < self.copies.map_view()[k]@.len()
                            && self.copies.map_view()[k]@[j].fill
                            && self.copies.map_view()[k]@[j].write == block_id
                            && self.copies.map_view()[k]@[j].memory.meets_spec(memory);
                    let idx = choose|idx: int|
                        0 <= idx < self.copies.keys_spec().len()
                            && self.copies.keys_spec()[idx] == k;
                    self.copies.lemma_map_view_at(idx);
                    assert(self.copies.vals_spec()[idx]@[j] == self.copies.map_view()[k]@[j]);
                }
            };
        }
        false
    }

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
            !old(self).copies.dom_spec().contains((queue, id)),
        ensures
            final(self).inv(),
            held_eq(final(self).ghost_held@, old(self).ghost_held@),
            super::keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
    {
        let client = queue.0;
        let group = match self.settled(client, owner) {
            Ok(idx) => self.owners.val_at(idx).group,
            Err(c) => return Err(c),
        };
        if let Err(c) = self.class(client, class) {
            return Err(c);
        }
        let region = match self.region(client, group, class) {
            Ok(r) => r,
            Err(c) => return Err(c),
        };
        let memory = self.memory(client, group);
        let my_maker = self.made_by(client);

        let mut sources: Vec<(Key, BlockId, Option<BlockId>)> = Vec::new();
        let mut skip: Vec<BlockId> = Vec::new();
        let mut encoded: Option<(Encoding, Option<Encoding>)> = None;
        let mut ki: usize = 0;
        while ki < keys.len()
            invariant
                self.inv(),
                self.ghost_held@ == old(self).ghost_held@,
                self.blocks@ == old(self).blocks@,
                super::keeps_outputs(*old(self), *self),
                self.copies == old(self).copies,
                0 <= ki <= keys@.len(),
                forall|s: int|
                    #![trigger sources@[s]]
                    0 <= s < sources@.len() ==> {
                        &&& (sources@[s].1 as int) < self.blocks@.len()
                        &&& self.blocks@[sources@[s].1 as int].is_some()
                        &&& match sources@[s].2 {
                            Some(fid) => {
                                &&& !super::copies_has_fill(self.copies.map_view(), fid, memory)
                                &&& (fid as int) < self.blocks@.len()
                                &&& self.blocks@[fid as int].is_some()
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
            let cidx = match self.cache_find(&key) {
                Some(idx) if self.cache.val_at(idx).class == class => idx,
                _ => break,
            };
            let (host_id, written) = match self.cache.val_at(cidx).host {
                Some((h_id, maker, w))
                    if self.visible(maker, client) && self.loadable(client, group, class, h_id) =>
                {
                    proof {
                        lemma_seq_sum_at(
                            self.cache.vals_spec(),
                            cidx as int,
                            f_entry_refs(h_id),
                        );
                        self.lemma_held_is_live(h_id);
                    }
                    (h_id, w)
                }
                _ => break,
            };
            // Find existing device copy in `region`, if any.
            let mut dev_found: Option<(BlockId, Option<u64>)> = None;
            let dev_len = self.cache.val_at(cidx).device.len();
            let mut di: usize = 0;
            while di < dev_len
                invariant_except_break
                    dev_found.is_none(),
                invariant
                    self.inv(),
                    self.ghost_held@ == old(self).ghost_held@,
                    self.blocks@ == old(self).blocks@,
                    super::keeps_outputs(*old(self), *self),
                    self.copies == old(self).copies,
                    cidx < self.cache.keys_spec().len(),
                    dev_len == self.cache.vals_spec()[cidx as int].device@.len(),
                    0 <= di <= dev_len,
                ensures
                    match dev_found {
                        Some((bid, _)) => (bid as int) < self.blocks@.len() && self.blocks@[bid as int].is_some(),
                        None => true,
                    },
                decreases dev_len - di,
            {
                let (bid, maker) = self.cache.val_at(cidx).device[di];
                if self.block_region(bid) == region {
                    proof {
                        lemma_seq_sum_at(
                            self.cache.vals_spec()[cidx as int].device@,
                            di as int,
                            f_device_refs(bid),
                        );
                        lemma_seq_sum_at(
                            self.cache.vals_spec(),
                            cidx as int,
                            f_entry_refs(bid),
                        );
                        self.lemma_held_is_live(bid);
                    }
                    dev_found = Some((bid, maker));
                    break;
                }
                di = di + 1;
            }
            let fills: Option<BlockId> = match dev_found {
                Some((bid, maker))
                    if !self.block_valid(bid).meets(memory) && maker == my_maker =>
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
                    if self.block_valid(bid).meets(memory) && self.visible(maker, client) =>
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
            skip.push(host_id);
            if let Some(fill_id) = fills {
                skip.push(fill_id);
            }
            sources.push((key, host_id, fills));
            ki = ki + 1;
        }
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

        let paged = match self.class(client, class) {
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
            self.hold_copies((queue, id), copies);
            self.apply(effects);
            return Ok(None);
        }

        // Any other class's new blocks are units of its region, as long as its free runs hold
        // them.
        let mut blocks: Vec<BlockId> = Vec::new();
        if new_count > 0 {
            let fixed_size = match self.class(client, class) {
                Ok(c) => c.units,
                Err(e) => return Err(e),
            };
            let size = if fixed_size > 0 {
                fixed_size
            } else {
                let host0 = sources[0].1;
                let hreg = self.block_region(host0) as usize;
                if hreg >= self.regions.len() || (region as usize) >= self.regions.len() {
                    return Err(Cause::Class);
                }
                let dest_part = self.regions[region as usize].part_bytes;
                if dest_part == 0 {
                    return Err(Cause::Size);
                }
                let hpart = self.regions[hreg].part_bytes;
                let hunits = self.block_units(host0) as u64;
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
            blocks = self.obtain(region, class, new_count, size, Validity::NOWHERE);
            if blocks.len() < new_count as usize {
                let ghost after_obt = self.ghost_held@;
                let mut b: usize = 0;
                while b < blocks.len()
                    invariant
                        self.inv(),
                        super::keeps_outputs(*old(self), *self),
                        self.now == old(self).now,
                        self.regions@.len() == old(self).regions@.len(),
                        0 <= b <= blocks@.len(),
                        forall|bid: BlockId| #[trigger] held_at(after_obt, bid)
                            == held_at(old(self).ghost_held@, bid) + bid_seq_count(blocks@, bid),
                        forall|bid: BlockId| #[trigger] held_at(self.ghost_held@, bid)
                            + bid_seq_count(blocks@.subrange(0, b as int), bid)
                            == held_at(after_obt, bid),
                    decreases blocks@.len() - b,
                {
                    proof {
                        assert(blocks@ =~= blocks@.subrange(0, b as int) + blocks@.subrange(b as int, blocks@.len() as int));
                        lemma_seq_sum_concat(
                            blocks@.subrange(0, b as int),
                            blocks@.subrange(b as int, blocks@.len() as int),
                            f_bid_count(blocks@[b as int]),
                        );
                        lemma_bid_seq_count_suffix_step(blocks@, b as int);
                        assert(held_at(self.ghost_held@, blocks@[b as int]) >= 1);
                    }
                    self.reclaim(blocks[b]);
                    proof {
                        assert(blocks@.subrange(0, b + 1).drop_last() =~= blocks@.subrange(0, b as int));
                        assert(blocks@.subrange(0, b + 1).last() == blocks@[b as int]);
                        assert forall|bid: BlockId| #[trigger] held_at(self.ghost_held@, bid)
                            + bid_seq_count(blocks@.subrange(0, b + 1), bid)
                            == held_at(after_obt, bid)
                        by {
                            lemma_seq_sum_push(blocks@.subrange(0, b as int), blocks@[b as int], f_bid_count(bid));
                        };
                    }
                    b = b + 1;
                }
                proof {
                    assert(blocks@.subrange(0, blocks@.len() as int) =~= blocks@);
                }
                return Ok(Some(Completion::Shortage { owner: Some(owner) }));
            }
        }
        let copies = self.load_copies(&sources, &blocks, (owner, class, at), memory);
        let mut to: Vec<Page> = Vec::new();
        let mut c: usize = 0;
        while c < copies.len()
            invariant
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
        self.hold_copies((queue, id), copies);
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
    fn load_copies(
        &mut self,
        sources: &Vec<(Key, BlockId, Option<BlockId>)>,
        blocks: &Vec<BlockId>,
        (owner, class, at): (OwnerId, u8, u32),
        memory: Memories,
    ) -> (copies: Vec<Copy>)
        requires
            old(self).inv(),
            blocks@.len() == count_none_fills(sources@),
            forall|s: int|
                #![trigger sources@[s]]
                0 <= s < sources@.len() ==> {
                    &&& (sources@[s].1 as int) < old(self).blocks@.len()
                    &&& old(self).blocks@[sources@[s].1 as int].is_some()
                    &&& match sources@[s].2 {
                        Some(fid) => {
                            &&& !super::copies_has_fill(old(self).copies.map_view(), fid, memory)
                            &&& (fid as int) < old(self).blocks@.len()
                            &&& old(self).blocks@[fid as int].is_some()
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
            forall|b: BlockId| #[trigger] held_at(final(self).ghost_held@, b) + bid_seq_count(blocks@, b)
                == held_at(old(self).ghost_held@, b) + copy_list_refs(copies@, b),
            super::keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
            final(self).copies == old(self).copies,
            super::copy_list_fill_disjoint(copies@),
            forall|i: int, k: (QueueId, RequestId), j: int|
                #![trigger copies@[i], final(self).copies.map_view()[k]@[j]]
                0 <= i < copies@.len()
                    && final(self).copies.dom_spec().contains(k)
                    && 0 <= j < final(self).copies.map_view()[k]@.len()
                ==> super::copy_fill_disjoint_pair(copies@[i], final(self).copies.map_view()[k]@[j]),
    {
        let mut copies: Vec<Copy> = Vec::new();
        let mut bi: usize = 0;
        let mut idx: usize = 0;
        while idx < sources.len()
            invariant
                self.inv(),
                super::keeps_outputs(*old(self), *self),
                self.now == old(self).now,
                self.regions@.len() == old(self).regions@.len(),
                self.copies == old(self).copies,
                self.blocks@.len() == old(self).blocks@.len(),
                forall|b: int| 0 <= b < self.blocks@.len() ==>
                    self.blocks@[b].is_some() == old(self).blocks@[b].is_some(),
                0 <= idx <= sources@.len(),
                copies@.len() == idx,
                0 <= bi <= blocks@.len(),
                blocks@.len() == count_none_fills(sources@),
                forall|s: int| 0 <= s < sources@.len() ==> {
                    &&& ((#[trigger] sources@[s]).1 as int) < old(self).blocks@.len()
                    &&& old(self).blocks@[sources@[s].1 as int].is_some()
                    &&& match sources@[s].2 {
                        Some(fid) => (fid as int) < old(self).blocks@.len()
                            && old(self).blocks@[fid as int].is_some(),
                        None => true,
                    }
                },
                bi as nat == count_none_fills(sources@.subrange(0, idx as int)),
                forall|b: BlockId| #[trigger] held_at(self.ghost_held@, b) + bid_seq_count(blocks@.subrange(0, bi as int), b)
                    == held_at(old(self).ghost_held@, b) + copy_list_refs(copies@, b),
                forall|c: int|
                    #![trigger copies@[c]]
                    0 <= c < copies@.len() ==> {
                        &&& copies@[c].fill == sources@[c].2.is_some()
                        &&& copies@[c].memory == memory
                        &&& (copies@[c].fill ==> sources@[c].2 == Some(copies@[c].write))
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
                assert((host_id as int) < old(self).blocks@.len()
                    && old(self).blocks@[host_id as int].is_some());
                assert((host_id as int) < self.blocks@.len()
                    && self.blocks@[host_id as int].is_some());
            }
            let write_id = match fills {
                Some(fid) => {
                    proof {
                        assert(sources@[idx as int].2 == Some(fid));
                        assert((fid as int) < old(self).blocks@.len()
                            && old(self).blocks@[fid as int].is_some());
                        assert((fid as int) < self.blocks@.len()
                            && self.blocks@[fid as int].is_some());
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
                assert forall|b: BlockId| #[trigger] held_at(self.ghost_held@, b) + bid_seq_count(blocks@.subrange(0, bi as int), b)
                    == held_at(old(self).ghost_held@, b) + copy_list_refs(copies@, b)
                by {
                    lemma_seq_sum_push(Seq::empty(), host_id, f_bid_count(b));
                    lemma_seq_sum_push(pre_copies, pushed_cp, f_copy_refs(b));
                    if fills.is_none() {
                        lemma_seq_sum_push(blocks@.subrange(0, pre_bi as int), write_id, f_bid_count(b));
                    }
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
                #![trigger copies@[i], self.copies.map_view()[k]@[j]]
                0 <= i < copies@.len()
                    && self.copies.dom_spec().contains(k)
                    && 0 <= j < self.copies.map_view()[k]@.len()
                implies super::copy_fill_disjoint_pair(copies@[i], self.copies.map_view()[k]@[j])
            by {
                if copies@[i].fill {
                    let fid = copies@[i].write;
                    assert(sources@[i].2 == Some(fid));
                    assert(!super::copies_has_fill(self.copies.map_view(), fid, memory));
                    let other = self.copies.map_view()[k]@[j];
                    if other.fill && other.write == fid && copies@[i].memory.meets_spec(other.memory) {
                        let m0 = memory.0;
                        let om0 = other.memory.0;
                        assert((om0 & m0) == (m0 & om0)) by (bit_vector);
                        assert(other.memory.meets_spec(memory));
                        assert(super::copies_has_fill(self.copies.map_view(), fid, memory));
                    }
                }
            };
        }
        copies
    }

    pub(crate) fn store(
        &mut self,
        queue: QueueId,
        id: RequestId,
        group: GroupId,
        keys: &[Key],
        tier: Medium,
    ) -> (res: Taken)
        requires
            old(self).inv(),
            !old(self).copies.dom_spec().contains((queue, id)),
        ensures
            final(self).inv(),
            held_eq(final(self).ghost_held@, old(self).ghost_held@),
            super::keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
    {
        let client = queue.0;
        let gidx = match self.groups_find(client, group) {
            Some(i) => i,
            None => return Err(Cause::Group),
        };
        if !medium_eq(tier, Medium::Host) {
            return Err(Cause::Class);
        }
        let memory = self.memory(client, group);
        let maker = self.made_by(client);

        // `(key, device_id, host_region, units, fill_host_or_none, write_parts, class)`
        let mut sources: Vec<(Key, BlockId, u8, u32, Option<BlockId>, Memories, u8)> = Vec::new();
        let mut ki: usize = 0;
        while ki < keys.len()
            invariant
                self.inv(),
                self.ghost_held@ == old(self).ghost_held@,
                self.blocks@ == old(self).blocks@,
                super::keeps_outputs(*old(self), *self),
                self.copies == old(self).copies,
                gidx < self.groups.keys_spec().len(),
                0 <= ki <= keys@.len(),
                forall|s: int|
                    #![trigger sources@[s]]
                    0 <= s < sources@.len() ==> {
                        &&& (sources@[s].1 as int) < self.blocks@.len()
                        &&& self.blocks@[sources@[s].1 as int].is_some()
                        &&& match sources@[s].4 {
                            Some(hid) => {
                                &&& !super::copies_has_fill(self.copies.map_view(), hid, Memories::ALL)
                                &&& (hid as int) < self.blocks@.len()
                                &&& self.blocks@[hid as int].is_some()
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
            let cidx = match self.cache_find(&key) {
                Some(idx) => idx,
                None => {
                    ki = ki + 1;
                    continue;
                }
            };
            let entry_class = self.cache.val_at(cidx).class;
            if (entry_class as usize) >= self.groups.val_at(gidx).regions.len() {
                ki = ki + 1;
                continue;
            }
            // Find a device copy in one of the group's regions for `entry_class`.
            let mut dev_id: Option<BlockId> = None;
            let dev_len = self.cache.val_at(cidx).device.len();
            let mut di: usize = 0;
            while di < dev_len
                invariant_except_break
                    dev_id.is_none(),
                invariant
                    self.inv(),
                    self.ghost_held@ == old(self).ghost_held@,
                    self.blocks@ == old(self).blocks@,
                    super::keeps_outputs(*old(self), *self),
                    self.copies == old(self).copies,
                    gidx < self.groups.keys_spec().len(),
                    cidx < self.cache.keys_spec().len(),
                    (entry_class as usize) < self.groups.vals_spec()[gidx as int].regions@.len(),
                    dev_len == self.cache.vals_spec()[cidx as int].device@.len(),
                    0 <= di <= dev_len,
                ensures
                    match dev_id {
                        Some(bid) => (bid as int) < self.blocks@.len() && self.blocks@[bid as int].is_some(),
                        None => true,
                    },
                decreases dev_len - di,
            {
                let (bid, dev_maker) = self.cache.val_at(cidx).device[di];
                let breg = self.block_region(bid);
                let in_own = super::util::contains_u8(
                    self.groups.val_at(gidx).regions[entry_class as usize].as_slice(),
                    breg,
                );
                if in_own && self.block_valid(bid).meets(memory) && self.visible(dev_maker, client) {
                    proof {
                        lemma_seq_sum_at(
                            self.cache.vals_spec()[cidx as int].device@,
                            di as int,
                            f_device_refs(bid),
                        );
                        lemma_seq_sum_at(
                            self.cache.vals_spec(),
                            cidx as int,
                            f_entry_refs(bid),
                        );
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
            let parts = self.parts(client, group, entry_class);
            let (fill_host, write_parts) = match self.cache.val_at(cidx).host {
                None => (None, parts),
                Some((host_id, made, _)) => {
                    let lacking = self.block_valid(host_id).lacking(parts);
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
                            self.cache.vals_spec(),
                            cidx as int,
                            f_entry_refs(host_id),
                        );
                        self.lemma_held_is_live(host_id);
                    }
                    (Some(host_id), lacking)
                }
            };
            let (region, units) = match fill_host {
                Some(host_id) => (self.block_region(host_id), self.block_units(host_id)),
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
        if sources.len() == 0 {
            return Ok(Some(Completion::Stored { keys: Vec::new() }));
        }
        let region = sources[0].2;
        let size = sources[0].3;
        let class = sources[0].6;

        // One request stores blocks of one class, host region and size.
        let mut filtered: Vec<(Key, BlockId, Option<BlockId>, Memories)> = Vec::new();
        let mut skip: Vec<BlockId> = Vec::new();
        let mut new_count: u32 = 0;
        let mut fi: usize = 0;
        let ghost mut filtered_src: Seq<int> = Seq::empty();
        while fi < sources.len()
            invariant
                0 <= fi <= sources@.len(),
                filtered_src.len() == filtered@.len(),
                forall|s: int| 0 <= s < sources@.len() ==> {
                    &&& ((#[trigger] sources@[s]).1 as int) < old(self).blocks@.len()
                    &&& old(self).blocks@[sources@[s].1 as int].is_some()
                    &&& match sources@[s].4 {
                        Some(hid) => (hid as int) < old(self).blocks@.len()
                            && old(self).blocks@[hid as int].is_some(),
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
                skip.push(dev_id);
                if let Some(hid) = fill_host {
                    skip.push(hid);
                } else {
                    new_count = sat_add_u32(new_count, 1);
                }
                filtered.push((key, dev_id, fill_host, write_parts));
                proof {
                    filtered_src = filtered_src.push(fi as int);
                }
            }
            fi = fi + 1;
        }

        // A host copy takes units of the class's host region, as long as its free runs hold them.
        let blocks = self.obtain(region, class, new_count, size, Validity::NOWHERE);
        let ghost after_obt = self.ghost_held@;
        if blocks.len() < new_count as usize {
            let mut b: usize = 0;
            while b < blocks.len()
                invariant
                    self.inv(),
                    super::keeps_outputs(*old(self), *self),
                    self.now == old(self).now,
                    self.regions@.len() == old(self).regions@.len(),
                    self.copies == old(self).copies,
                    0 <= b <= blocks@.len(),
                    forall|bid: BlockId| #[trigger] held_at(after_obt, bid)
                        == held_at(old(self).ghost_held@, bid) + bid_seq_count(blocks@, bid),
                    forall|bid: BlockId| #[trigger] held_at(self.ghost_held@, bid)
                        + bid_seq_count(blocks@.subrange(0, b as int), bid)
                        == held_at(after_obt, bid),
                decreases blocks@.len() - b,
            {
                proof {
                    assert(blocks@ =~= blocks@.subrange(0, b as int) + blocks@.subrange(b as int, blocks@.len() as int));
                    lemma_seq_sum_concat(
                        blocks@.subrange(0, b as int),
                        blocks@.subrange(b as int, blocks@.len() as int),
                        f_bid_count(blocks@[b as int]),
                    );
                    lemma_bid_seq_count_suffix_step(blocks@, b as int);
                    assert(held_at(self.ghost_held@, blocks@[b as int]) >= 1);
                }
                self.reclaim(blocks[b]);
                proof {
                    assert(blocks@.subrange(0, b + 1).drop_last() =~= blocks@.subrange(0, b as int));
                    assert(blocks@.subrange(0, b + 1).last() == blocks@[b as int]);
                    assert forall|bid: BlockId| #[trigger] held_at(self.ghost_held@, bid)
                        + bid_seq_count(blocks@.subrange(0, b + 1), bid)
                        == held_at(after_obt, bid)
                    by {
                        lemma_seq_sum_push(blocks@.subrange(0, b as int), blocks@[b as int], f_bid_count(bid));
                    };
                }
                b = b + 1;
            }
            proof {
                assert(blocks@.subrange(0, blocks@.len() as int) =~= blocks@);
            }
            return Ok(Some(Completion::Shortage { owner: None }));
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
                self.inv(),
                super::keeps_outputs(*old(self), *self),
                self.now == old(self).now,
                self.regions@.len() == old(self).regions@.len(),
                self.copies == old(self).copies,
                self.blocks@.len() >= old(self).blocks@.len(),
                forall|b: int| 0 <= b < old(self).blocks@.len() && old(self).blocks@[b].is_some()
                    ==> self.blocks@[b].is_some(),
                0 <= idx <= filtered@.len(),
                copies@.len() == idx,
                0 <= bi <= blocks@.len(),
                filtered_src.len() == filtered@.len(),
                forall|s: int| 0 <= s < sources@.len() ==> {
                    &&& ((#[trigger] sources@[s]).1 as int) < old(self).blocks@.len()
                    &&& old(self).blocks@[sources@[s].1 as int].is_some()
                    &&& match sources@[s].4 {
                        Some(hid) => (hid as int) < old(self).blocks@.len()
                            && old(self).blocks@[hid as int].is_some(),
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
                    == held_at(old(self).ghost_held@, bid) + bid_seq_count(blocks@, bid),
                forall|bid: BlockId| #[trigger] held_at(self.ghost_held@, bid)
                    + bid_seq_count(blocks@.subrange(0, bi as int), bid)
                    == held_at(after_obt, bid) + copy_list_refs(copies@, bid),
                forall|c: int|
                    #![trigger copies@[c]]
                    0 <= c < copies@.len() ==> {
                        &&& copies@[c].fill == filtered@[c].2.is_some()
                        &&& (copies@[c].fill ==> filtered@[c].2 == Some(copies@[c].write))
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
                    if bi >= blocks.len() {
                        break;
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
                assert(pushed_cp.reads@ =~= Seq::empty().push(dev_id));
                if fill_host.is_none() {
                    assert(blocks@.subrange(0, pre_bi as int).push(write_id)
                        =~= blocks@.subrange(0, bi as int));
                }
                assert forall|bid: BlockId| #[trigger] held_at(self.ghost_held@, bid)
                    + bid_seq_count(blocks@.subrange(0, bi as int), bid)
                    == held_at(after_obt, bid) + copy_list_refs(copies@, bid)
                by {
                    lemma_seq_sum_push(Seq::empty(), dev_id, f_bid_count(bid));
                    lemma_seq_sum_push(pre_copies, pushed_cp, f_copy_refs(bid));
                    if fill_host.is_none() {
                        lemma_seq_sum_push(blocks@.subrange(0, pre_bi as int), write_id, f_bid_count(bid));
                    }
                };
            }
            idx = idx + 1;
        }
        while bi < blocks.len()
            invariant
                self.inv(),
                super::keeps_outputs(*old(self), *self),
                self.now == old(self).now,
                self.regions@.len() == old(self).regions@.len(),
                self.copies == old(self).copies,
                0 <= bi <= blocks@.len(),
                forall|bid: BlockId| #[trigger] held_at(after_obt, bid)
                    == held_at(old(self).ghost_held@, bid) + bid_seq_count(blocks@, bid),
                forall|bid: BlockId| #[trigger] held_at(self.ghost_held@, bid)
                    + bid_seq_count(blocks@.subrange(0, bi as int), bid)
                    == held_at(after_obt, bid) + copy_list_refs(copies@, bid),
            decreases blocks@.len() - bi,
        {
            proof {
                assert(blocks@ =~= blocks@.subrange(0, bi as int) + blocks@.subrange(bi as int, blocks@.len() as int));
                lemma_seq_sum_concat(
                    blocks@.subrange(0, bi as int),
                    blocks@.subrange(bi as int, blocks@.len() as int),
                    f_bid_count(blocks@[bi as int]),
                );
                lemma_bid_seq_count_suffix_step(blocks@, bi as int);
                assert(held_at(self.ghost_held@, blocks@[bi as int]) >= 1);
            }
            self.reclaim(blocks[bi]);
            proof {
                assert(blocks@.subrange(0, bi + 1).drop_last() =~= blocks@.subrange(0, bi as int));
                assert(blocks@.subrange(0, bi + 1).last() == blocks@[bi as int]);
                assert forall|bid: BlockId| #[trigger] held_at(self.ghost_held@, bid)
                    + bid_seq_count(blocks@.subrange(0, bi + 1), bid)
                    == held_at(after_obt, bid) + copy_list_refs(copies@, bid)
                by {
                    lemma_seq_sum_push(blocks@.subrange(0, bi as int), blocks@[bi as int], f_bid_count(bid));
                };
            }
            bi = bi + 1;
        }
        proof {
            assert(blocks@.subrange(0, blocks@.len() as int) =~= blocks@);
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
                #![trigger copies@[i], self.copies.map_view()[k]@[j]]
                0 <= i < copies@.len()
                    && self.copies.dom_spec().contains(k)
                    && 0 <= j < self.copies.map_view()[k]@.len()
                implies super::copy_fill_disjoint_pair(copies@[i], self.copies.map_view()[k]@[j])
            by {
                if copies@[i].fill {
                    let si = filtered_src[i];
                    let hid = copies@[i].write;
                    assert(sources@[si].4 == Some(hid));
                    assert(!super::copies_has_fill(self.copies.map_view(), hid, Memories::ALL));
                    let other = self.copies.map_view()[k]@[j];
                    if other.fill && other.write == hid && copies@[i].memory.meets_spec(other.memory) {
                        let cm0 = copies@[i].memory.0;
                        let om0 = other.memory.0;
                        assert((om0 & u64::MAX) != 0u64) by (bit_vector)
                            requires (cm0 & om0) != 0u64;
                        assert(other.memory.meets_spec(Memories::ALL));
                        assert(super::copies_has_fill(self.copies.map_view(), hid, Memories::ALL));
                    }
                }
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
            !old(self).copies.dom_spec().contains((queue, id)),
        ensures
            final(self).inv(),
            held_eq(final(self).ghost_held@, old(self).ghost_held@),
            super::keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
    {
        let client = queue.0;
        let (group, slot) = match self.settled(client, owner) {
            Ok(idx) => {
                let g = self.owners.val_at(idx).group;
                let s = self.owners.val_at(idx).slot;
                proof {
                    lemma_seq_sum_at(self.owners.vals_spec(), idx as int, f_owner_refs(s));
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
        if let Some(entry) = self.cache_get(&key) {
            if entry.host.is_some() || entry.class != trajectory {
                return Err(Cause::Key);
            }
        }
        let region = match self.class(client, trajectory) {
            Ok(c) => match c.host {
                Some((r, _)) => r,
                None => return Err(Cause::Class),
            },
            Err(e) => return Err(e),
        };
        if units == 0 {
            return Err(Cause::Size);
        }

        let parts = self.parts(client, group, trajectory);
        let mut blocks = self.obtain(region, trajectory, 1, units, Validity::NOWHERE);
        let ghost obt_blocks = blocks@;
        let write = match blocks.pop() {
            Some(bid) => bid,
            None => {
                proof {
                    assert(obt_blocks.len() == 0);
                }
                return Ok(Some(Completion::Shortage { owner: Some(owner) }));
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
            assert forall|b: BlockId| #[trigger] held_at(self.ghost_held@, b)
                == held_at(old(self).ghost_held@, b) + copy_list_refs(copies@, b)
            by {
                lemma_seq_sum_push(Seq::empty(), write, f_bid_count(b));
                lemma_seq_sum_push(Seq::empty(), slot, f_bid_count(b));
                lemma_seq_sum_push(Seq::empty(), copies@[0], f_copy_refs(b));
            };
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

    pub(crate) fn restore(
        &mut self,
        queue: QueueId,
        id: RequestId,
        owner: OwnerId,
        key: Key,
    ) -> (res: Taken)
        requires
            old(self).inv(),
            !old(self).copies.dom_spec().contains((queue, id)),
        ensures
            final(self).inv(),
            held_eq(final(self).ghost_held@, old(self).ghost_held@),
            super::keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
    {
        let client = queue.0;
        let (group, slot) = match self.settled(client, owner) {
            Ok(idx) => {
                let g = self.owners.val_at(idx).group;
                let s = self.owners.val_at(idx).slot;
                proof {
                    lemma_seq_sum_at(self.owners.vals_spec(), idx as int, f_owner_refs(s));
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
        let cidx = match self.cache_find(&key) {
            Some(idx) if self.cache.val_at(idx).class == trajectory => idx,
            _ => return Err(Cause::Key),
        };
        let (host_id, written) = match self.cache.val_at(cidx).host {
            Some((h_id, maker, w))
                if self.visible(maker, client) && self.loadable(client, group, trajectory, h_id) =>
            {
                proof {
                    lemma_seq_sum_at(self.cache.vals_spec(), cidx as int, f_entry_refs(h_id));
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
            assert forall|b: BlockId| #[trigger] held_at(self.ghost_held@, b)
                == held_at(old(self).ghost_held@, b) + copy_list_refs(copies@, b)
            by {
                lemma_seq_sum_push(Seq::empty(), host_id, f_bid_count(b));
                lemma_seq_sum_push(Seq::empty(), copies@[0], f_copy_refs(b));
            };
        }
        self.hold_copies((queue, id), copies);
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
            held_eq(final(self).ghost_held@, old(self).ghost_held@),
            super::keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
    {
        let run_by_worker = match self.copies_find((queue, copy)) {
            Some(cidx) => {
                let list = self.copies.val_at(cidx);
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
        while gi < self.groups.len() && !waits
            invariant
                self.inv(),
                self.ghost_held@ == old(self).ghost_held@,
                super::keeps_outputs(*old(self), *self),
                0 <= gi <= self.groups.keys_spec().len(),
            decreases self.groups.keys_spec().len() - gi,
        {
            let deferred = &self.groups.val_at(gi).deferred;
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
        if let Err(c) = self.stamped(queue.0, &after) {
            return Err(c);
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
    pub(crate) fn finished(&mut self, queue: QueueId, copy: RequestId, ok: bool) -> (res: Completion)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            held_eq(final(self).ghost_held@, old(self).ghost_held@),
            super::keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
            final(self).groups == old(self).groups,
    {
        let client = queue.0;
        let mut copies = match self.copies_remove((queue, copy)) {
            Some(c) => c,
            None => Vec::new(),
        };
        let ghost orig_copies = copies@;
        let mut completion = Completion::Done;
        let mut duplicate = false;

        // Drain copies in original order.
        super::util::vec_reverse(&mut copies);
        proof {
            lemma_copy_list_refs_reverse(orig_copies, copies@);
        }
        while copies.len() > 0
            invariant
                self.inv(),
                super::keeps_outputs(*old(self), *self),
                self.now == old(self).now,
                self.regions@.len() == old(self).regions@.len(),
                self.groups == old(self).groups,
                forall|b: BlockId| #[trigger] held_at(self.ghost_held@, b)
                    == held_at(old(self).ghost_held@, b) + copy_list_refs(copies@, b),
            ensures
                copies@.len() == 0,
            decreases copies@.len(),
        {
            let ghost pre_copies = copies@;
            let cp = match copies.pop() {
                Some(c) => c,
                None => break,
            };
            proof {
                assert(pre_copies.drop_last() =~= copies@);
                assert(pre_copies.last() == cp);
                assert(held_at(self.ghost_held@, cp.write) >= 1);
                self.lemma_held_is_live(cp.write);
            }
            let memory = cp.memory;
            if ok {
                completion = match cp.to {
                    Target::Owner {
                        owner,
                        class,
                        at,
                        key,
                    } => {
                        let (held, comp, is_dup) = match key {
                            None => {
                                self.set_block_valid(cp.write, Validity::In(memory));
                                (Held::Private(cp.write), Completion::Cloned, false)
                            }
                            Some(k) => self.loaded(client, &cp, (k, class), memory, duplicate),
                        };
                        duplicate = is_dup;
                        if let Some(oidx) = self.owners_find(client, owner) {
                            if (class as usize) < self.owners.val_at(oidx).tables.len() {
                                let ghost pre_owners = self.owners;
                                self.retain_block(held.block_id());
                                if held.is_private() {
                                    self.own_block(held.block_id());
                                }
                                proof {
                                    assert(self.owners == pre_owners);
                                }
                                if let Some(prev) = self.owner_table_insert(oidx, class, at, held) {
                                    if prev.is_private() {
                                        self.disown_block(prev.block_id());
                                    }
                                    self.reclaim(prev.block_id());
                                }
                            }
                        }
                        comp
                    }
                    Target::Entry { key, .. } => {
                        duplicate = false;
                        self.stored(client, &cp, key)
                    }
                    Target::Slot { .. } => {
                        duplicate = false;
                        Completion::Restored
                    }
                    Target::Import { .. } | Target::Memory { .. } => {
                        duplicate = false;
                        Completion::Done
                    }
                };
            }
            self.drop_copy(client, cp);
        }
        proof {
            assert(copies@.len() == 0);
            assert forall|b: BlockId| #[trigger] held_at(self.ghost_held@, b)
                == held_at(old(self).ghost_held@, b)
            by {
                assert(copy_list_refs(copies@, b) == 0);
            };
        }
        completion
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
            (copy.write as int) < old(self).blocks@.len(),
            old(self).blocks@[copy.write as int].is_some(),
        ensures
            final(self).inv(),
            held_eq(final(self).ghost_held@, old(self).ghost_held@),
            super::keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
            final(self).groups == old(self).groups,
            final(self).blocks@.len() == old(self).blocks@.len(),
            forall|b: int| 0 <= b < final(self).blocks@.len() ==>
                final(self).blocks@[b].is_some() == old(self).blocks@[b].is_some(),
            res.0.block_id_spec() == copy.write,
    {
        let response = if duplicate {
            Completion::Duplicate
        } else {
            Completion::Loaded
        };
        if copy.fill {
            let v = self.block_valid(copy.write).and(memory);
            self.set_block_valid(copy.write, v);
            return (Held::Shared(copy.write), response, duplicate);
        }

        self.set_block_valid(copy.write, Validity::In(memory));
        let region = self.block_region(copy.write);
        let maker = self.made_by(client);
        let cidx = self.cache_ensure(key, class, 0);
        if self.entry_copy_in_at(cidx, region).is_some() {
            // R4: the key gained a device block meanwhile; this block stays private to the owner.
            return (Held::Private(copy.write), Completion::Duplicate, true);
        }
        // The block is shared on the device and pinned for the owner.
        self.retain_block(copy.write);
        self.cache_push_device(cidx, copy.write, maker);
        self.set_block_cached(copy.write, Some(key));
        (Held::Shared(copy.write), response, duplicate)
    }

    /// A store's or a save's copy ended well.
    fn stored(&mut self, client: ClientId, copy: &Copy, key: Key) -> (res: Completion)
        requires
            old(self).inv(),
            (copy.write as int) < old(self).blocks@.len(),
            old(self).blocks@[copy.write as int].is_some(),
        ensures
            final(self).inv(),
            held_eq(final(self).ghost_held@, old(self).ghost_held@),
            super::keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
            final(self).groups == old(self).groups,
    {
        let is_save = copy.reads.len() > 0 && self.block_class(copy.reads[0]).is_none();
        let response = if is_save {
            Completion::Saved
        } else {
            Completion::Stored { keys: Vec::new() }
        };
        if copy.fill {
            let v = self.block_valid(copy.write).and(copy.memory);
            self.set_block_valid(copy.write, v);
            return response;
        }
        let class = match self.block_class(copy.write) {
            Some(c) => c,
            None => return Completion::Done,
        };
        let written: Encoding = match self.class(client, class) {
            Ok(found) => (found.tensors, found.encoding),
            Err(_) => return Completion::Done,
        };
        let maker = self.made_by(client);
        let cidx = self.cache_ensure(key, class, 0);
        if self.cache.val_at(cidx).host.is_none() {
            self.retain_block(copy.write);
            self.cache_set_host(cidx, Some((copy.write, maker, written)));
            self.set_block_cached(copy.write, Some(key));
            self.set_block_valid(copy.write, Validity::In(copy.memory));
        }
        response
    }
}

} // verus!
