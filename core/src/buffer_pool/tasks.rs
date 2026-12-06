//! Tasks: the copies the Transfer Server and the connector run. An import
//! fills an owner's blocks from a lend (`lends`), a crossing (`Replicate`) brings a block
//! into the memories another group reads it in, a prefetch brings keys into
//! the host tier, a put writes host copies to the remote store.
//!
//! A task is the copies of one request. They hold their blocks until the
//! task has ended (R9), whatever became of the request: responded at its
//! deadline, its owner detached, its session closed. The buffer pool lists
//! the tasks to start and to stop; whoever runs them reports each key done
//! and the task's end.

use vstd::prelude::*;

#[cfg(verus_keep_ghost)]
use crate::collections::{
    lemma_seq_sum_at, lemma_seq_sum_concat, lemma_seq_sum_eq, lemma_seq_sum_ext, lemma_seq_sum_le,
    lemma_seq_sum_push, lemma_seq_sum_remove, lemma_seq_sum_update, lemma_seq_sum_zero, seq_sum,
};
use crate::key::Key;
use crate::storage::{Cause, Completion, GroupId, OwnerId, RequestId, Stamps};

use super::util::{clone_vec_u8, contains_u8, div_ceil_u64, sat_add_u64, sort_deadline_tasks};
use super::{
    BlockId, BufferPool, ClientId, Copy, Deadline, Deferred, Encoding, Held, Memories, QueueId,
    Taken, Target, Validity,
};
#[cfg(verus_keep_ghost)]
use super::{
    bid_seq_count, block_refs_ok_fields, block_roles_ok_fields, copies_valid_mem_wf,
    copy_is_priv_write, copy_list_priv_write_refs, copy_list_refs, copy_list_slot_write_refs,
    copy_priv_write_refs, copy_refs, deferred_refs, f_bid_count, f_copy_list_priv_write_refs,
    f_copy_list_refs, f_copy_list_slot_write_refs, f_copy_priv_write_refs, f_copy_refs,
    f_copy_slot_write_refs, f_entry_host_refs, f_entry_refs, f_held_refs, f_owner_refs,
    f_owner_table_refs, fill_copies_cache_wf, held_at, held_dec, held_eq, held_map_add,
    keeps_pending_commits, lemma_bid_seq_count_suffix_step, lemma_copy_list_refs_reverse,
    lemma_copy_list_write_refs_reverse, lemma_roles_ok_drop_ghost_priv, roles_ok_fields,
    slot_copies_wf, table_has_pos,
};

verus! {

/// Places as a completion states them.
pub(crate) type Runs = Vec<crate::storage::Page>;

/// Whether `tasks` lists `task`.
fn lists_task(tasks: &[(QueueId, RequestId)], task: (QueueId, RequestId)) -> bool {
    let mut i: usize = 0;
    while i < tasks.len()
        invariant
            0 <= i <= tasks@.len(),
        decreases tasks@.len() - i,
    {
        let other = tasks[i];
        if other.0.0 == task.0.0 && other.0.1 == task.0.1 && other.1.0 == task.1.0 {
            return true;
        }
        i = i + 1;
    }
    false
}

impl BufferPool {
    /// What a task copies: per copy, the key it is for if any, the runs it
    /// reads and writes, where the content it reads is valid and the
    /// memories it writes. An import's copies are stated apart
    /// ([`BufferPool::import_work`]).
    pub fn work(
        &self,
        task: (QueueId, RequestId),
    ) -> Vec<(Option<Key>, Runs, Runs, Validity, Memories)>
        requires
            self.inv(),
    {
        let mut out: Vec<(Option<Key>, Runs, Runs, Validity, Memories)> = Vec::new();
        let cidx = match self.copies_find(task) {
            Some(i) => i,
            None => return out,
        };
        let copies = self.copies.val_at(cidx);
        let mut i: usize = 0;
        while i < copies.len()
            invariant
                self.inv(),
                0 <= i <= copies@.len(),
            decreases copies@.len() - i,
        {
            let copy = &copies[i];
            let key = match copy.to {
                Target::Entry { key, .. } => Some(key),
                _ => None,
            };
            if let Target::Memory { from, .. } = copy.to {
                if copy.reads.len() > 0 {
                    let block_id = copy.reads[0];
                    let stated = self.block_stated(block_id);
                    let mut reads: Runs = Vec::new();
                    let mut writes: Runs = Vec::new();
                    let mut k: usize = 0;
                    while k < stated.len()
                        invariant
                            self.inv(),
                            0 <= k <= stated@.len(),
                        decreases stated@.len() - k,
                    {
                        let r = stated[k];
                        if r.arena == from as u32 {
                            reads.push(r);
                        }
                        if r.arena <= 255 && self.lies_in(r.arena as u8, copy.memory).meets(copy.memory) {
                            writes.push(r);
                        }
                        k = k + 1;
                    }
                    let source = self
                        .block_valid(block_id)
                        .within(self.lies_in(from, Memories::ALL));
                    out.push((key, reads, writes, source, copy.memory));
                    i = i + 1;
                    continue;
                }
            }
            let (reads, memories) = if copy.reads.len() > 0 {
                let bid = copy.reads[0];
                (self.block_stated(bid), self.block_valid(bid))
            } else {
                (Vec::new(), Validity::NOWHERE)
            };
            out.push((key, reads, self.block_stated(copy.write), memories, copy.memory));
            i = i + 1;
        }
        out
    }

    /// The earliest deadline of a task not yet told to stop, in nanoseconds
    /// of the host's monotonic clock: the time at which [`BufferPool::tick`]
    /// next has something to do. `None` when no task has one.
    pub fn next_deadline(&self) -> Option<u64>
        requires
            self.inv(),
    {
        let mut best = self.next_lease();
        let mut i: usize = 0;
        while i < self.copies.len()
            invariant
                self.inv(),
                0 <= i <= self.copies.keys_spec().len(),
            decreases self.copies.keys_spec().len() - i,
        {
            let list = self.copies.val_at(i);
            if list.len() > 0 {
                if let Some(dl) = list[0].deadline {
                    if let Some(t) = dl.at() {
                        best = match best {
                            Some(b) if b <= t => Some(b),
                            _ => Some(t),
                        };
                    }
                }
            }
            i = i + 1;
        }
        best
    }

    /// Whether a task other than those of `beside` is outstanding: started and not ended, or not
    /// yet passed to whoever runs it, or to stop. A restart in place waits until none is; the
    /// tasks `beside` are those whose end whoever runs them can no longer hear ([`Self::lost`]),
    /// which the restart passes on with the blocks their copies hold.
    pub fn tasks(&self, beside: &[(QueueId, RequestId)]) -> bool
        requires
            self.inv(),
    {
        if !self.started.is_empty() || !self.stopped.is_empty() {
            return true;
        }
        let mut i: usize = 0;
        while i < self.copies.len()
            invariant
                self.inv(),
                0 <= i <= self.copies.keys_spec().len(),
            decreases self.copies.keys_spec().len() - i,
        {
            if lists_task(beside, *self.copies.key_at(i)) {
                i = i + 1;
                continue;
            }
            let list = self.copies.val_at(i);
            let mut j: usize = 0;
            while j < list.len()
                invariant
                    0 <= j <= list@.len(),
                decreases list@.len() - j,
            {
                if list[j].deadline.is_some() {
                    return true;
                }
                j = j + 1;
            }
            i = i + 1;
        }
        false
    }

    /// The memories a group reads a class in: those of its regions and of
    /// its receiving regions of the class.
    fn reading(&self, client: ClientId, group: GroupId, class: u8) -> Memories
        requires
            self.inv(),
    {
        let gidx = match self.groups_find(client, group) {
            Some(i) => i,
            None => return Memories::NONE,
        };
        let own = Memories::one(self.groups.val_at(gidx).memory);
        let mut acc = Memories::NONE;
        if (class as usize) < self.groups.val_at(gidx).regions.len() {
            let list = &self.groups.val_at(gidx).regions[class as usize];
            let mut i: usize = 0;
            while i < list.len()
                invariant
                    self.inv(),
                    0 <= i <= list@.len(),
                decreases list@.len() - i,
            {
                acc = acc.union(self.lies_in(list[i], own));
                i = i + 1;
            }
        }
        if (class as usize) < self.groups.val_at(gidx).receives.len() {
            let list = &self.groups.val_at(gidx).receives[class as usize];
            let mut i: usize = 0;
            while i < list.len()
                invariant
                    self.inv(),
                    0 <= i <= list@.len(),
                decreases list@.len() - i,
            {
                acc = acc.union(self.lies_in(list[i], own));
                i = i + 1;
            }
        }
        acc
    }

    /// A block's runs that a group reads the class in: those in its regions
    /// and receiving regions of the class, in the order the block holds them.
    fn read_runs(&self, client: ClientId, group: GroupId, class: u8, block_id: BlockId) -> Runs
        requires
            self.inv(),
    {
        let mut out: Runs = Vec::new();
        let gidx = match self.groups_find(client, group) {
            Some(i) => i,
            None => return out,
        };
        let stated = self.block_stated(block_id);
        let mut i: usize = 0;
        while i < stated.len()
            invariant
                self.inv(),
                gidx < self.groups.keys_spec().len(),
                0 <= i <= stated@.len(),
            decreases stated@.len() - i,
        {
            let r = stated[i];
            let region = if r.arena <= 255 { r.arena as u8 } else { 255 };
            let in_reg = (class as usize) < self.groups.val_at(gidx).regions.len()
                && contains_u8(self.groups.val_at(gidx).regions[class as usize].as_slice(), region);
            let in_rec = (class as usize) < self.groups.val_at(gidx).receives.len()
                && contains_u8(self.groups.val_at(gidx).receives[class as usize].as_slice(), region);
            if in_reg || in_rec {
                out.push(r);
            }
            i = i + 1;
        }
        out
    }

    /// `Replicate`: the block at an owner's position is to be valid in the
    /// memories `group` reads its class in.
    pub(crate) fn replicate(
        &mut self,
        queue: QueueId,
        id: RequestId,
        (owner, class, at): (OwnerId, u8, u32),
        from: u8,
        group: GroupId,
        after: Stamps,
    ) -> (res: Taken)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            held_eq(final(self).ghost_held@, old(self).ghost_held@),
            held_eq(final(self).ghost_priv@, old(self).ghost_priv@),
            held_eq(final(self).ghost_commit@, old(self).ghost_commit@),
            super::keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
    {
        let client = queue.0;
        let oidx = match self.settled(client, owner) {
            Ok(i) => i,
            Err(c) => return Err(c),
        };
        let writer = self.owners.val_at(oidx).group;
        if let Err(c) = self.class(client, class) {
            return Err(c);
        }
        if let Err(c) = self.stamped(client, &after) {
            return Err(c);
        }
        if (class as usize) >= self.owners.val_at(oidx).tables.len() {
            return Err(Cause::Position);
        }
        let (block_id, private) =
            match super::table_get(self.owners.val_at(oidx).tables[class as usize].as_slice(), at) {
                Some(Held::Private(bid)) => (bid, true),
                Some(Held::Shared(bid)) => (bid, false),
                None => return Err(Cause::Position),
            };
        proof {
            self.owners.lemma_map_view_at(oidx as int);
            let tbl = self.owners.vals_spec()[oidx as int].tables@[class as int]@;
            assert(table_has_pos(tbl, at));
            let t_idx = choose|ti: int| 0 <= ti < tbl.len() && (#[trigger] tbl[ti]).0 == at;
            assert(tbl[t_idx].1.block_id_spec() == block_id);
            lemma_seq_sum_at(tbl, t_idx, f_held_refs(block_id));
            lemma_seq_sum_at(
                self.owners.vals_spec()[oidx as int].tables@,
                class as int,
                f_owner_table_refs(block_id),
            );
            lemma_seq_sum_at(self.owners.vals_spec(), oidx as int, f_owner_refs(block_id));
            self.lemma_held_is_live(block_id);
        }
        let ridx = match self.groups_find(client, group) {
            Some(i) => i,
            None => return Err(Cause::Group),
        };
        if self.replicating(client, owner, Some((class, at, group))) {
            return Err(Cause::Position);
        }
        let regions = if (class as usize) < self.groups.val_at(ridx).regions.len() {
            clone_vec_u8(&self.groups.val_at(ridx).regions[class as usize])
        } else {
            Vec::new()
        };
        let receives = if (class as usize) < self.groups.val_at(ridx).receives.len() {
            clone_vec_u8(&self.groups.val_at(ridx).receives[class as usize])
        } else {
            Vec::new()
        };
        let reader_memory = Memories::one(self.groups.val_at(ridx).memory);
        let blk_regions = self.block_regions(block_id);
        if !contains_u8(blk_regions.as_slice(), from)
            || (regions.len() == 0 && receives.len() == 0)
        {
            return Err(Cause::Class);
        }

        // R8: a shared block is the entry's device copy, which an epoch on
        // trial fills in no memory unless that epoch made it.
        if !private {
            if let Some(key) = self.block_cached(block_id) {
                if let Some(entry) = self.cache_get(&key) {
                    let mut found_maker: Option<Option<u64>> = None;
                    let mut di: usize = 0;
                    while di < entry.device.len()
                        invariant
                            0 <= di <= entry.device@.len(),
                        decreases entry.device@.len() - di,
                    {
                        if entry.device[di].0 == block_id {
                            found_maker = Some(entry.device[di].1);
                            break;
                        }
                        di = di + 1;
                    }
                    if let Some(maker) = found_maker {
                        if maker != self.made_by(client) {
                            return Err(Cause::Key);
                        }
                    }
                }
            }
        }

        // A9: a private block allocated over regions of several memories
        // holds its content in the memory of the run its writer wrote.
        let own = self.memory(client, writer);
        let written = match self.groups_find(client, writer) {
            Some(widx) if (class as usize) < self.groups.val_at(widx).regions.len() => {
                clone_vec_u8(&self.groups.val_at(widx).regions[class as usize])
            }
            _ => Vec::new(),
        };
        let mut valid = self.block_valid(block_id);
        let from_mem = self.lies_in(from, own);
        if private
            && contains_u8(written.as_slice(), from)
            && self.spread(written.as_slice(), own).count() > 1
            && !self.filling(block_id, from_mem)
        {
            let ghost prev_valid = valid;
            valid = valid.and(from_mem);
            proof {
                if prev_valid.nonempty_spec() {
                    match prev_valid {
                        Validity::Everywhere => {}
                        Validity::In(m) => {
                            let a = m.0;
                            let b = from_mem.0;
                            assert((a | b) != 0u64) by (bit_vector)
                                requires a != 0u64;
                        }
                    }
                }
            }
        }
        // R11: the run read lies in a memory that holds the block.
        if !valid.meets(self.lies_in(from, own)) {
            return Err(Cause::Class);
        }

        // R5: target memories the group reads the class in that do not hold the block.
        let targets = valid.lacking(self.reading(client, group, class));
        // The bytes of one rank's part of what the block holds in region `from`.
        let stated = self.block_stated(block_id);
        let mut bytes: u64 = 0;
        let mut si: usize = 0;
        while si < stated.len()
            invariant
                0 <= si <= stated@.len(),
            decreases stated@.len() - si,
        {
            if stated[si].arena == from as u32 {
                bytes = super::util::sat_add_u64(bytes, stated[si].bytes);
            }
            si = si + 1;
        }
        if (from as usize) >= self.regions.len() {
            return Err(Cause::Class);
        }

        let mut taken: Vec<(u8, u32)> = Vec::new();
        let target_list = targets.each_vec();
        let mut ti: usize = 0;
        while ti < target_list.len()
            invariant
                self.inv(),
                super::keeps_outputs(*old(self), *self),
                0 <= ti <= target_list@.len(),
            decreases target_list@.len() - ti,
        {
            let memory = target_list[ti];
            let mut has_run = false;
            let mut ri: usize = 0;
            while ri < blk_regions.len()
                invariant
                    self.inv(),
                    super::keeps_outputs(*old(self), *self),
                    0 <= ri <= blk_regions@.len(),
                decreases blk_regions@.len() - ri,
            {
                if self.lies_in(blk_regions[ri], memory).0 == memory.0 {
                    has_run = true;
                    break;
                }
                ri = ri + 1;
            }
            if has_run {
                ti = ti + 1;
                continue;
            }
            let mut rec_reg: Option<u8> = None;
            let mut rj: usize = 0;
            while rj < receives.len()
                invariant
                    self.inv(),
                    super::keeps_outputs(*old(self), *self),
                    0 <= rj <= receives@.len(),
                decreases receives@.len() - rj,
            {
                if self.lies_in(receives[rj], reader_memory).0 == memory.0 {
                    rec_reg = Some(receives[rj]);
                    break;
                }
                rj = rj + 1;
            }
            let region = match rec_reg {
                Some(r) => r,
                None => return Err(Cause::Class),
            };
            if (region as usize) >= self.regions.len() {
                return Err(Cause::Class);
            }
            let part_bytes = self.regions[region as usize].part_bytes;
            if part_bytes == 0 {
                return Err(Cause::Size);
            }
            let sz = div_ceil_u64(bytes, part_bytes);
            if sz > u32::MAX as u64 {
                return Err(Cause::Size);
            }
            let size = sz as u32;
            // A receiving region's run takes its free units: the crossing waits for none.
            if size > 0 && !self.regions[region as usize].holds_free_run(size) {
                return Ok(Some(Completion::Shortage { owner: Some(owner) }));
            }
            taken.push((region, size));
            ti = ti + 1;
        }

        self.set_block_valid(block_id, valid);
        if taken.len() > 0 {
            let mut tk: usize = 0;
            while tk < taken.len()
                invariant
                    self.inv(),
                    self.ghost_held@ == old(self).ghost_held@,
                    self.ghost_priv@ == old(self).ghost_priv@,
                    self.ghost_commit@ == old(self).ghost_commit@,
                    super::keeps_outputs(*old(self), *self),
                    self.now == old(self).now,
                    self.regions@.len() == old(self).regions@.len(),
                    (block_id as int) < self.blocks@.len(),
                    self.blocks@[block_id as int].is_some(),
                    0 <= tk <= taken@.len(),
                decreases taken@.len() - tk,
            {
                let region = taken[tk].0;
                let size = taken[tk].1;
                if size > 0 {
                    let _ = self.take_and_append_run(block_id, region, size);
                }
                tk = tk + 1;
            }
        }
        if targets.is_empty() {
            let pages = self.read_runs(client, group, class, block_id);
            return Ok(Some(Completion::Replicated { pages }));
        }
        self.responses_insert((queue, id), Vec::new());

        // The crossing holds the block while it waits, as a release does.
        self.retain_block(block_id);
        let crossing = Deferred::Replicate {
            queue,
            request: id,
            owner,
            class,
            at,
            block: block_id,
            from,
            to: group,
            rest: Vec::new(),
        };
        proof {
            assert forall|b: BlockId| #[trigger] held_at(self.ghost_priv@, b) + deferred_refs(crossing, b)
                <= held_at(self.ghost_held@, b)
            by {
                assert(block_roles_ok_fields(
                    old(self).cache.vals_spec(),
                    old(self).owners.vals_spec(),
                    old(self).groups.vals_spec(),
                    old(self).holds.vals_spec(),
                    old(self).copies.vals_spec(),
                    old(self).imported_sources.vals_spec(),
                    old(self).ghost_held@,
                    old(self).ghost_priv@,
                    old(self).ghost_commit@,
                    b,
                ));
            };
            assert forall|b: BlockId| #[trigger] held_at(self.ghost_commit@, b) + deferred_refs(crossing, b)
                <= held_at(self.ghost_held@, b)
            by {
                assert(block_roles_ok_fields(
                    old(self).cache.vals_spec(),
                    old(self).owners.vals_spec(),
                    old(self).groups.vals_spec(),
                    old(self).holds.vals_spec(),
                    old(self).copies.vals_spec(),
                    old(self).imported_sources.vals_spec(),
                    old(self).ghost_held@,
                    old(self).ghost_priv@,
                    old(self).ghost_commit@,
                    b,
                ));
            };
            assert(super::deferred_item_wf(
                self.owners.vals_spec(),
                self.owners.map_view(),
                self.blocks@,
                crossing,
            ));
        }
        self.defer(client, after, crossing);
        Ok(None)
    }

    /// A crossing comes due: every stamp it waited for is reached.
    /// Returns the crossing when it must wait for another fill to end.
    pub(crate) fn cross(&mut self, work: Deferred) -> (res: Option<Deferred>)
        requires
            old(self).inv(),
            work is Replicate,
            forall|b: BlockId| #[trigger] held_at(old(self).ghost_held@, b) >= deferred_refs(work, b),
            forall|b: BlockId| #[trigger] held_at(old(self).ghost_priv@, b) + deferred_refs(work, b)
                <= held_at(old(self).ghost_held@, b),
            forall|b: BlockId| #[trigger] held_at(old(self).ghost_commit@, b) + deferred_refs(work, b)
                <= held_at(old(self).ghost_held@, b),
        ensures
            final(self).inv(),
            forall|b: BlockId| #[trigger] held_at(final(self).ghost_held@, b) + deferred_refs(work, b)
                == held_at(old(self).ghost_held@, b)
                    + match res { Some(w) => deferred_refs(w, b), None => 0nat },
            held_eq(final(self).ghost_priv@, old(self).ghost_priv@),
            final(self).ghost_commit@ == old(self).ghost_commit@,
            keeps_pending_commits(*old(self), *final(self)),
            super::keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
            final(self).groups == old(self).groups,
            match res {
                Some(Deferred::Replicate { rest, .. }) => rest@.len() == 0,
                None => true,
                _ => false,
            },
    {
        let (queue, request, owner, class, at, block_id, from, to) = match work {
            Deferred::Replicate {
                queue,
                request,
                owner,
                class,
                at,
                block,
                from,
                to,
                ..
            } => (queue, request, owner, class, at, block, from, to),
            _ => return None,
        };
        proof {
            assert(held_at(self.ghost_held@, block_id) >= 1);
            self.lemma_held_is_live(block_id);
        }
        let client = queue.0;
        let reading = self.reading(client, to, class);
        let reading_list = reading.each_vec();
        let mut filled = false;
        let mut ri: usize = 0;
        while ri < reading_list.len()
            invariant_except_break
                !filled,
            invariant
                self.inv(),
                self.ghost_held@ == old(self).ghost_held@,
                self.blocks@ == old(self).blocks@,
                super::keeps_outputs(*old(self), *self),
                self.copies == old(self).copies,
                0 <= ri <= reading_list@.len(),
                forall|r: int|
                    0 <= r < ri ==> !super::copies_has_fill(self.copies.map_view(), block_id, #[trigger] reading_list@[r]),
            ensures
                !filled ==> forall|r: int|
                    0 <= r < reading_list@.len() ==> !super::copies_has_fill(self.copies.map_view(), block_id, #[trigger] reading_list@[r]),
            decreases reading_list@.len() - ri,
        {
            if self.filling(block_id, reading_list[ri]) {
                filled = true;
                break;
            }
            ri = ri + 1;
        }
        if filled {
            return Some(Deferred::Replicate {
                queue,
                request,
                owner,
                class,
                at,
                block: block_id,
                from,
                to,
                rest: Vec::new(),
            });
        }
        proof {
            assert(!super::copies_has_fill(self.copies.map_view(), block_id, reading)) by {
                if super::copies_has_fill(self.copies.map_view(), block_id, reading) {
                    let k = choose|k: (QueueId, RequestId)|
                        self.copies.dom_spec().contains(k)
                            && exists|j: int|
                                0 <= j < self.copies.map_view()[k]@.len()
                                    && self.copies.map_view()[k]@[j].fill
                                    && self.copies.map_view()[k]@[j].write == block_id
                                    && self.copies.map_view()[k]@[j].memory.meets_spec(reading);
                    let j = choose|j: int|
                        0 <= j < self.copies.map_view()[k]@.len()
                            && self.copies.map_view()[k]@[j].fill
                            && self.copies.map_view()[k]@[j].write == block_id
                            && self.copies.map_view()[k]@[j].memory.meets_spec(reading);
                    let other = self.copies.map_view()[k]@[j];
                    assert forall|r: int| 0 <= r < reading_list@.len() implies !reading_list@[r].meets_spec(other.memory) by {
                        if reading_list@[r].meets_spec(other.memory) {
                            let om0 = other.memory.0;
                            let rl0 = reading_list@[r].0;
                            assert((om0 & rl0) == (rl0 & om0)) by (bit_vector);
                            assert(self.copies.map_view()[k]@[j] == other);
                            assert(self.copies.map_view()[k]@[j].memory.meets_spec(reading_list@[r]));
                            assert(super::copies_has_fill(self.copies.map_view(), block_id, reading_list@[r]));
                        }
                    };
                    assert(!reading.meets_spec(other.memory));
                    let om0 = other.memory.0;
                    let r0 = reading.0;
                    assert((om0 & r0) == (r0 & om0)) by (bit_vector);
                }
            };
        }

        let ghost mut held_oidx: int = 0;
        let ghost mut held_h: Held = Held::Private(0);
        let held = match self.owners_find(client, owner) {
            Some(oidx) if (class as usize) < self.owners.val_at(oidx).tables.len() => {
                proof {
                    // The owner's tables are sorted, so `table_get` answers the spec lookup.
                    self.owners.lemma_map_view_at(oidx as int);
                    let okey = self.owners.keys_spec()[oidx as int];
                    assert(super::table_sorted(self.owners.map_view()[okey].tables@[class as int]@));
                }
                match super::table_get(self.owners.val_at(oidx).tables[class as usize].as_slice(), at) {
                    Some(h) => {
                        proof {
                            held_oidx = oidx as int;
                            held_h = h;
                        }
                        h.block_id() == block_id
                    }
                    None => false,
                }
            }
            _ => false,
        };
        let targets = self.block_valid(block_id).lacking(reading);
        let task_taken = self.copies_find((queue, request)).is_some();
        if !held || targets.is_empty() || task_taken {
            let _ = self.responses_remove((queue, request));
            let completion = if held && targets.is_empty() {
                Completion::Replicated {
                    pages: self.read_runs(client, to, class, block_id),
                }
            } else {
                Completion::Failed
            };
            self.reclaim(block_id);
            self.complete(queue, request, completion);
            return None;
        }
        proof {
            assert(
                seq_sum(self.owners.vals_spec(), super::f_owner_priv_refs(block_id)) >= 1
                    || seq_sum(self.owners.vals_spec(), super::f_owner_shared_refs(block_id)) >= 1
            ) by {
                let tbl = self.owners.vals_spec()[held_oidx].tables@[class as int]@;
                // The spec lookup's own index for `at` holds `held_h`, which names `block_id`.
                assert(super::table_lookup_spec(tbl, at) == Some(held_h));
                let pos_idx = choose|i: int| 0 <= i < tbl.len() && (#[trigger] tbl[i]).0 == at;
                assert(tbl[pos_idx].1 == held_h && held_h.block_id_spec() == block_id);
                match tbl[pos_idx].1 {
                    Held::Private(_) => {
                        lemma_seq_sum_at(tbl, pos_idx, super::f_held_priv_refs(block_id));
                        lemma_seq_sum_at(
                            self.owners.vals_spec()[held_oidx].tables@,
                            class as int,
                            super::f_owner_table_priv_refs(block_id),
                        );
                        lemma_seq_sum_at(
                            self.owners.vals_spec(),
                            held_oidx,
                            super::f_owner_priv_refs(block_id),
                        );
                    }
                    Held::Shared(_) => {
                        lemma_seq_sum_at(tbl, pos_idx, super::f_held_shared_refs(block_id));
                        lemma_seq_sum_at(
                            self.owners.vals_spec()[held_oidx].tables@,
                            class as int,
                            super::f_owner_table_shared_refs(block_id),
                        );
                        lemma_seq_sum_at(
                            self.owners.vals_spec(),
                            held_oidx,
                            super::f_owner_shared_refs(block_id),
                        );
                    }
                }
            };
            assert(block_roles_ok_fields(
                self.cache.vals_spec(),
                self.owners.vals_spec(),
                self.groups.vals_spec(),
                self.holds.vals_spec(),
                self.copies.vals_spec(),
                self.imported_sources.vals_spec(),
                self.ghost_held@,
                self.ghost_priv@,
                self.ghost_commit@,
                block_id,
            ));
        }

        let deadline = Some(Deadline::At(sat_add_u64(self.now, self.limits.0)));
        let target = Target::Memory {
            owner,
            class,
            at,
            group: to,
            from,
        };
        let target_list = targets.each_vec();
        let mut copies: Vec<Copy> = Vec::with_capacity(target_list.len());
        let mut ti: usize = 0;
        while ti < target_list.len()
            invariant
                self.inv(),
                self.ghost_priv@ == old(self).ghost_priv@,
                self.ghost_commit@ == old(self).ghost_commit@,
                self.owners == old(self).owners,
                self.cache == old(self).cache,
                keeps_pending_commits(*old(self), *self),
                super::keeps_outputs(*old(self), *self),
                self.now == old(self).now,
                self.regions@.len() == old(self).regions@.len(),
                self.groups == old(self).groups,
                self.copies == old(self).copies,
                (block_id as int) < self.blocks@.len(),
                self.blocks@[block_id as int].is_some(),
                0 <= ti <= target_list@.len(),
                copies@.len() == ti,
                forall|b: BlockId| #[trigger] held_at(self.ghost_held@, b)
                    == held_at(old(self).ghost_held@, b) + copy_list_refs(copies@, b),
                forall|c: int|
                    #![trigger copies@[c]]
                    0 <= c < copies@.len() ==> {
                        &&& copies@[c].fill
                        &&& copies@[c].write == block_id
                        &&& copies@[c].memory == target_list@[c]
                        &&& copies@[c].to == target
                    },
            decreases target_list@.len() - ti,
        {
            let ghost pre_copies = copies@;
            self.retain_block(block_id);
            self.retain_block(block_id);
            let mut reads: Vec<BlockId> = Vec::new();
            reads.push(block_id);
            let cp = Copy {
                memory: target_list[ti],
                reads,
                write: block_id,
                to: target,
                fill: true,
                deadline,
            };
            let ghost pushed_cp = cp;
            copies.push(cp);
            proof {
                assert(pushed_cp.reads@ =~= Seq::empty().push(block_id));
                assert forall|b: BlockId| #[trigger] held_at(self.ghost_held@, b)
                    == held_at(old(self).ghost_held@, b) + copy_list_refs(copies@, b)
                by {
                    lemma_seq_sum_push(Seq::empty(), block_id, f_bid_count(b));
                    lemma_seq_sum_push(pre_copies, pushed_cp, f_copy_refs(b));
                };
            }
            ti = ti + 1;
        }
        proof {
            assert(super::copy_list_fill_disjoint(copies@)) by {
                assert forall|i: int, j: int|
                    #![trigger copies@[i], copies@[j]]
                    0 <= i < j < copies@.len() implies super::copy_fill_disjoint_pair(copies@[i], copies@[j])
                by {
                    assert(!target_list@[i].meets_spec(target_list@[j]));
                };
            };
            assert forall|i: int, k: (QueueId, RequestId), j: int|
                #![trigger copies@[i], self.copies.map_view()[k]@[j]]
                0 <= i < copies@.len()
                    && self.copies.dom_spec().contains(k)
                    && 0 <= j < self.copies.map_view()[k]@.len()
                implies super::copy_fill_disjoint_pair(copies@[i], self.copies.map_view()[k]@[j])
            by {
                let other = self.copies.map_view()[k]@[j];
                if other.fill && other.write == block_id && copies@[i].memory.meets_spec(other.memory) {
                    let cm = copies@[i].memory.0;
                    let om = other.memory.0;
                    let t0 = targets.0;
                    let r0 = reading.0;
                    assert((om & r0) != 0u64) by (bit_vector)
                        requires (cm & om) != 0u64, (t0 & cm) == cm, (r0 & t0) == t0;
                    assert(other.memory.meets_spec(reading));
                    assert(super::copies_has_fill(self.copies.map_view(), block_id, reading));
                }
            };
            assert forall|b: BlockId|
                copy_list_priv_write_refs(copies@, b) == 0
                    && copy_list_slot_write_refs(copies@, b) == 0
                    && super::copy_list_worker_read_refs(copies@, b) == 0
                    && super::copy_list_put_write_refs(copies@, b) == 0
            by {
                lemma_seq_sum_zero(copies@, f_copy_priv_write_refs(b));
                lemma_seq_sum_zero(copies@, f_copy_slot_write_refs(b));
                lemma_seq_sum_zero(copies@, super::f_copy_worker_read_refs(b));
                lemma_seq_sum_zero(copies@, super::f_copy_put_write_refs(b));
            };
            assert forall|b: BlockId| #[trigger] super::copy_list_fill_write_refs(copies@, b) > 0 implies (
                seq_sum(self.copies.vals_spec(), super::f_copy_list_priv_write_refs(b)) == 0
                && held_at(self.ghost_priv@, b) == 0
            ) by {
                if b != block_id {
                    lemma_seq_sum_zero(copies@, super::f_copy_fill_write_refs(b));
                }
            };
            assert forall|b: BlockId| #[trigger] held_at(self.ghost_priv@, b) + copy_list_refs(copies@, b)
                <= held_at(self.ghost_held@, b)
            by {
                assert(block_roles_ok_fields(
                    old(self).cache.vals_spec(),
                    old(self).owners.vals_spec(),
                    old(self).groups.vals_spec(),
                    old(self).holds.vals_spec(),
                    old(self).copies.vals_spec(),
                    old(self).imported_sources.vals_spec(),
                    old(self).ghost_held@,
                    old(self).ghost_priv@,
                    old(self).ghost_commit@,
                    b,
                ));
            };
            assert forall|b: BlockId| #[trigger] held_at(self.ghost_commit@, b) + copy_list_refs(copies@, b)
                <= held_at(self.ghost_held@, b)
            by {
                assert(block_roles_ok_fields(
                    old(self).cache.vals_spec(),
                    old(self).owners.vals_spec(),
                    old(self).groups.vals_spec(),
                    old(self).holds.vals_spec(),
                    old(self).copies.vals_spec(),
                    old(self).imported_sources.vals_spec(),
                    old(self).ghost_held@,
                    old(self).ghost_priv@,
                    old(self).ghost_commit@,
                    b,
                ));
            };
            assert forall|ci: int| 0 <= ci < copies@.len() && (#[trigger] copies@[ci]).fill implies {
                let b = copies@[ci].write;
                &&& seq_sum(self.copies.vals_spec(), super::f_copy_list_priv_write_refs(b)) == 0
                &&& held_at(self.ghost_priv@, b) == 0
            } by {
                assert(copies@[ci].write == block_id);
                assert(block_roles_ok_fields(
                    self.cache.vals_spec(),
                    self.owners.vals_spec(),
                    self.groups.vals_spec(),
                    self.holds.vals_spec(),
                    self.copies.vals_spec(),
                    self.imported_sources.vals_spec(),
                    self.ghost_held@,
                    self.ghost_priv@,
                    self.ghost_commit@,
                    block_id,
                ));
            };
        }
        self.hold_copies((queue, request), copies);
        // Release the `Deferred::Replicate` holder reference; the task's copies hold it now.
        self.reclaim(block_id);
        self.responses_ensure_empty((queue, request));
        self.started.push_back((queue, request));
        None
    }

    /// A crossing's task ended (A5).
    fn replicated(
        &mut self,
        client: ClientId,
        copies: &[Copy],
        (owner, class, at): (OwnerId, u8, u32),
        group: GroupId,
        ok: bool,
    ) -> (res: Completion)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).ghost_held@ == old(self).ghost_held@,
            final(self).ghost_priv@ == old(self).ghost_priv@,
            final(self).ghost_commit@ == old(self).ghost_commit@,
            super::keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
    {
        if copies.len() == 0 {
            return Completion::Failed;
        }
        let block_id = copies[0].write;
        if ok {
            let mut i: usize = 0;
            while i < copies.len()
                invariant
                    self.inv(),
                    self.ghost_held@ == old(self).ghost_held@,
                    self.ghost_priv@ == old(self).ghost_priv@,
                    self.ghost_commit@ == old(self).ghost_commit@,
                    super::keeps_outputs(*old(self), *self),
                    self.now == old(self).now,
                    self.regions@.len() == old(self).regions@.len(),
                    0 <= i <= copies@.len(),
                decreases copies@.len() - i,
            {
                let cur_v = self.block_valid(copies[i].write);
                let mem = copies[i].memory;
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
                self.set_block_valid(copies[i].write, v);
                i = i + 1;
            }
        }
        let held = match self.owners_find(client, owner) {
            Some(oidx) if (class as usize) < self.owners.val_at(oidx).tables.len() => {
                match super::table_get(self.owners.val_at(oidx).tables[class as usize].as_slice(), at) {
                    Some(h) => h.block_id() == block_id,
                    None => false,
                }
            }
            _ => false,
        };
        if ok && held {
            Completion::Replicated {
                pages: self.read_runs(client, group, class, block_id),
            }
        } else {
            Completion::Failed
        }
    }

    /// Whether a prefetch in flight brings the key.
    fn fetching(&self, key: &Key) -> bool
        requires
            self.inv(),
    {
        let mut i: usize = 0;
        while i < self.copies.len()
            invariant
                self.inv(),
                0 <= i <= self.copies.keys_spec().len(),
            decreases self.copies.keys_spec().len() - i,
        {
            let list = self.copies.val_at(i);
            let mut j: usize = 0;
            while j < list.len()
                invariant
                    0 <= j <= list@.len(),
                decreases list@.len() - j,
            {
                if list[j].deadline.is_some() && list[j].reads.len() == 0 {
                    if let Target::Entry {
                        key: other,
                        remote: false,
                    } = list[j].to
                    {
                        if super::util::key_eq(&other, key) {
                            return true;
                        }
                    }
                }
                j = j + 1;
            }
            i = i + 1;
        }
        false
    }

    /// `Prefetch`: brings leading keys not on the host into new host blocks.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn prefetch(
        &mut self,
        queue: QueueId,
        id: RequestId,
        group: GroupId,
        class: u8,
        units: u32,
        keys: &[Key],
        deadline: u64,
    ) -> (res: Taken)
        requires
            old(self).inv(),
            !old(self).copies.dom_spec().contains((queue, id)),
        ensures
            final(self).inv(),
            held_eq(final(self).ghost_held@, old(self).ghost_held@),
            held_eq(final(self).ghost_priv@, old(self).ghost_priv@),
            final(self).ghost_commit@ == old(self).ghost_commit@,
            super::keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
    {
        let (region, fixed) = match self.class(queue.0, class) {
            Ok(c) => match c.host {
                Some(pair) => pair,
                None => return Err(Cause::Class),
            },
            Err(e) => return Err(e),
        };
        if self.groups_find(queue.0, group).is_none() {
            return Err(Cause::Group);
        }
        let size = if fixed == 0 && units > 0 {
            units
        } else if fixed > 0 && units == 0 {
            fixed
        } else {
            return Err(Cause::Size);
        };
        let parts = self.parts(queue.0, group, class);

        let mut found: Vec<Key> = Vec::new();
        let mut skip: Vec<BlockId> = Vec::new();
        let mut wanted: Vec<Key> = Vec::new();
        let mut ki: usize = 0;
        while ki < keys.len()
            invariant
                self.inv(),
                self.ghost_held@ == old(self).ghost_held@,
                self.ghost_priv@ == old(self).ghost_priv@,
                self.ghost_commit@ == old(self).ghost_commit@,
                self.copies == old(self).copies,
                super::keeps_outputs(*old(self), *self),
                0 <= ki <= keys@.len(),
            decreases keys@.len() - ki,
        {
            let key = keys[ki];
            let mut matched_host = false;
            let mut should_break = false;
            if let Some(entry) = self.cache_get(&key) {
                if entry.class != class {
                    should_break = true;
                } else if let Some((host_id, maker, _)) = entry.host {
                    let holds = self.loadable(queue.0, group, class, host_id);
                    if wanted.len() > 0 || !self.visible(maker, queue.0) || !holds {
                        should_break = true;
                    } else {
                        found.push(key);
                        skip.push(host_id);
                        matched_host = true;
                    }
                }
            }
            if should_break {
                break;
            }
            if matched_host {
                ki = ki + 1;
                continue;
            }
            if self.fetching(&key) {
                break;
            }
            wanted.push(key);
            ki = ki + 1;
        }

        // The leading keys the host region's free runs hold blocks for are fetched.
        let count = if wanted.len() > u32::MAX as usize {
            u32::MAX
        } else {
            wanted.len() as u32
        };
        let encoding = self.representation(queue.0, class);
        let blocks = self.obtain(region, class, encoding, count, size, Validity::NOWHERE);
        let ghost after_obt = self.ghost_held@;
        let ghost after_obt_gp = self.ghost_priv@;

        let mut copies: Vec<Copy> = Vec::new();
        let n = if wanted.len() < blocks.len() {
            wanted.len()
        } else {
            blocks.len()
        };
        let mut ci: usize = 0;
        while ci < n
            invariant
                0 <= ci <= n,
                n <= wanted@.len(),
                n <= blocks@.len(),
                copies@.len() == ci,
                forall|c: int| 0 <= c < copies@.len() ==> {
                    let cp = #[trigger] copies@[c];
                    &&& !cp.fill
                    &&& cp.deadline.is_some()
                    &&& match cp.to {
                        Target::Entry { remote: false, .. } => true,
                        _ => false,
                    }
                },
                forall|b: BlockId| copy_list_refs(copies@, b) == bid_seq_count(blocks@.subrange(0, ci as int), b),
                forall|b: BlockId| copy_list_priv_write_refs(copies@, b) == bid_seq_count(blocks@.subrange(0, ci as int), b),
                forall|b: BlockId| copy_list_slot_write_refs(copies@, b) == 0,
            decreases n - ci,
        {
            let ghost pre_copies = copies@;
            let bid_ci = blocks[ci];
            let cp = Copy {
                memory: parts,
                reads: Vec::new(),
                write: bid_ci,
                to: Target::Entry {
                    key: wanted[ci],
                    remote: false,
                },
                fill: false,
                deadline: Some(Deadline::At(deadline)),
            };
            let ghost pushed_cp = cp;
            copies.push(cp);
            proof {
                assert(blocks@.subrange(0, ci as int).push(bid_ci) =~= blocks@.subrange(0, ci + 1));
                assert(pushed_cp.reads@ =~= Seq::empty());
                assert forall|b: BlockId|
                    #[trigger] copy_list_refs(copies@, b) == bid_seq_count(blocks@.subrange(0, ci + 1), b)
                by {
                    assert(copy_list_refs(pre_copies, b) == bid_seq_count(blocks@.subrange(0, ci as int), b));
                    assert(copy_refs(pushed_cp, b) == (if bid_ci == b { 1nat } else { 0nat }));
                    lemma_seq_sum_push(pre_copies, pushed_cp, f_copy_refs(b));
                    lemma_seq_sum_push(blocks@.subrange(0, ci as int), bid_ci, f_bid_count(b));
                };
                assert forall|b: BlockId|
                    #[trigger] copy_list_priv_write_refs(copies@, b) == bid_seq_count(blocks@.subrange(0, ci + 1), b)
                by {
                    assert(copy_list_priv_write_refs(pre_copies, b) == bid_seq_count(blocks@.subrange(0, ci as int), b));
                    assert(copy_priv_write_refs(pushed_cp, b) == (if bid_ci == b { 1nat } else { 0nat }));
                    lemma_seq_sum_push(pre_copies, pushed_cp, f_copy_priv_write_refs(b));
                    lemma_seq_sum_push(blocks@.subrange(0, ci as int), bid_ci, f_bid_count(b));
                };
                assert forall|b: BlockId|
                    #[trigger] copy_list_slot_write_refs(copies@, b) == 0
                by {
                    assert(copy_list_slot_write_refs(pre_copies, b) == 0);
                    assert(super::copy_slot_write_refs(pushed_cp, b) == 0);
                    lemma_seq_sum_push(pre_copies, pushed_cp, f_copy_slot_write_refs(b));
                };
            }
            ci = ci + 1;
        }
        // Reclaim any extra blocks beyond `n` (impossible in practice, safe in proof).
        proof {
            assert forall|b: BlockId| #[trigger] held_at(old(self).ghost_priv@, b) <= held_at(old(self).ghost_held@, b)
            by {
                assert(block_roles_ok_fields(
                    old(self).cache.vals_spec(),
                    old(self).owners.vals_spec(),
                    old(self).groups.vals_spec(),
                    old(self).holds.vals_spec(),
                    old(self).copies.vals_spec(),
                    old(self).imported_sources.vals_spec(),
                    old(self).ghost_held@,
                    old(self).ghost_priv@,
                    old(self).ghost_commit@,
                    b,
                ));
            };
            assert forall|b: BlockId| #[trigger] held_at(old(self).ghost_commit@, b) <= held_at(old(self).ghost_held@, b)
            by {
                assert(block_roles_ok_fields(
                    old(self).cache.vals_spec(),
                    old(self).owners.vals_spec(),
                    old(self).groups.vals_spec(),
                    old(self).holds.vals_spec(),
                    old(self).copies.vals_spec(),
                    old(self).imported_sources.vals_spec(),
                    old(self).ghost_held@,
                    old(self).ghost_priv@,
                    old(self).ghost_commit@,
                    b,
                ));
            };
        }
        let mut extra = n;
        while extra < blocks.len()
            invariant
                self.inv(),
                self.ghost_commit@ == old(self).ghost_commit@,
                super::keeps_outputs(*old(self), *self),
                self.now == old(self).now,
                self.regions@.len() == old(self).regions@.len(),
                self.copies == old(self).copies,
                n <= extra <= blocks@.len(),
                forall|b: BlockId| #[trigger] held_at(old(self).ghost_priv@, b) <= held_at(old(self).ghost_held@, b),
                forall|b: BlockId| #[trigger] held_at(old(self).ghost_commit@, b) <= held_at(old(self).ghost_held@, b),
                forall|b: BlockId| copy_list_refs(copies@, b) == bid_seq_count(blocks@.subrange(0, n as int), b),
                forall|b: BlockId| copy_list_priv_write_refs(copies@, b) == bid_seq_count(blocks@.subrange(0, n as int), b),
                forall|b: BlockId| #[trigger] held_at(after_obt, b)
                    == held_at(old(self).ghost_held@, b) + bid_seq_count(blocks@, b),
                forall|b: BlockId| #[trigger] held_at(after_obt_gp, b)
                    == held_at(old(self).ghost_priv@, b) + bid_seq_count(blocks@, b),
                forall|b: BlockId| #[trigger] held_at(self.ghost_held@, b)
                    + bid_seq_count(blocks@.subrange(0, extra as int), b)
                    == held_at(after_obt, b) + copy_list_refs(copies@, b),
                forall|b: BlockId| #[trigger] held_at(self.ghost_priv@, b)
                    + bid_seq_count(blocks@.subrange(0, extra as int), b)
                    == held_at(after_obt_gp, b) + copy_list_priv_write_refs(copies@, b),
            decreases blocks@.len() - extra,
        {
            proof {
                let bx = blocks@[extra as int];
                assert(blocks@ =~= blocks@.subrange(0, extra as int) + blocks@.subrange(extra as int, blocks@.len() as int));
                lemma_seq_sum_concat(
                    blocks@.subrange(0, extra as int),
                    blocks@.subrange(extra as int, blocks@.len() as int),
                    f_bid_count(bx),
                );
                lemma_bid_seq_count_suffix_step(blocks@, extra as int);
                assert(held_at(self.ghost_held@, bx) >= 1);
                assert(held_at(self.ghost_priv@, bx) >= 1);
                let pre_gp = self.ghost_priv@;
                self.ghost_priv = Ghost(held_dec(pre_gp, bx, 1));
                lemma_roles_ok_drop_ghost_priv(
                    self.cache.vals_spec(),
                    self.owners.vals_spec(),
                    self.groups.vals_spec(),
                    self.holds.vals_spec(),
                    self.copies.vals_spec(),
                    self.imported_sources.vals_spec(),
                    self.ghost_held@,
                    pre_gp,
                    self.ghost_commit@,
                    bx,
                );
                assert(copy_list_priv_write_refs(copies@, bx) == copy_list_refs(copies@, bx));
                assert(held_at(self.ghost_priv@, bx) < held_at(self.ghost_held@, bx));
                assert(held_at(self.ghost_commit@, bx) < held_at(self.ghost_held@, bx));
            }
            self.reclaim(blocks[extra]);
            proof {
                assert(blocks@.subrange(0, extra + 1).drop_last() =~= blocks@.subrange(0, extra as int));
                assert(blocks@.subrange(0, extra + 1).last() == blocks@[extra as int]);
                assert forall|b: BlockId| #[trigger] held_at(self.ghost_held@, b)
                    + bid_seq_count(blocks@.subrange(0, extra + 1), b)
                    == held_at(after_obt, b) + copy_list_refs(copies@, b)
                    && held_at(self.ghost_priv@, b)
                        + bid_seq_count(blocks@.subrange(0, extra + 1), b)
                        == held_at(after_obt_gp, b) + copy_list_priv_write_refs(copies@, b)
                by {
                    lemma_seq_sum_push(blocks@.subrange(0, extra as int), blocks@[extra as int], f_bid_count(b));
                };
            }
            extra = extra + 1;
        }
        proof {
            assert(blocks@.subrange(0, blocks@.len() as int) =~= blocks@);
            assert forall|b: BlockId|
                super::copy_list_worker_read_refs(copies@, b) == 0
                && super::copy_list_put_write_refs(copies@, b) == 0
                && super::copy_list_fill_write_refs(copies@, b) == 0
            by {
                lemma_seq_sum_zero(copies@, super::f_copy_worker_read_refs(b));
                lemma_seq_sum_zero(copies@, super::f_copy_put_write_refs(b));
                lemma_seq_sum_zero(copies@, super::f_copy_fill_write_refs(b));
            };
            assert forall|b: BlockId|
                #[trigger] held_at(self.ghost_held@, b) == held_at(old(self).ghost_held@, b) + copy_list_refs(copies@, b)
                && held_at(self.ghost_priv@, b) == held_at(old(self).ghost_priv@, b) + copy_list_priv_write_refs(copies@, b)
                && (held_at(self.ghost_priv@, b) - copy_list_priv_write_refs(copies@, b)) + copy_list_refs(copies@, b)
                    <= held_at(self.ghost_held@, b)
                && held_at(self.ghost_commit@, b) + copy_list_refs(copies@, b)
                    <= held_at(self.ghost_held@, b)
            by {
                assert(block_roles_ok_fields(
                    old(self).cache.vals_spec(),
                    old(self).owners.vals_spec(),
                    old(self).groups.vals_spec(),
                    old(self).holds.vals_spec(),
                    old(self).copies.vals_spec(),
                    old(self).imported_sources.vals_spec(),
                    old(self).ghost_held@,
                    old(self).ghost_priv@,
                    old(self).ghost_commit@,
                    b,
                ));
            };
        }
        if copies.len() == 0 {
            let found_u32 = if found.len() > u32::MAX as usize {
                u32::MAX
            } else {
                found.len() as u32
            };
            return Ok(Some(Completion::Prefetched {
                found: found_u32,
            }));
        }

        self.hold_copies((queue, id), copies);
        self.responses_insert((queue, id), found);
        self.started.push_back((queue, id));
        Ok(None)
    }

    /// `Store` to the remote store.
    pub(crate) fn put(&mut self, queue: QueueId, id: RequestId, keys: &[Key]) -> (res: Taken)
        requires
            old(self).inv(),
            !old(self).copies.dom_spec().contains((queue, id)),
        ensures
            final(self).inv(),
            held_eq(final(self).ghost_held@, old(self).ghost_held@),
            held_eq(final(self).ghost_priv@, old(self).ghost_priv@),
            held_eq(final(self).ghost_commit@, old(self).ghost_commit@),
            super::keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
    {
        let deadline = Some(Deadline::At(sat_add_u64(self.now, self.limits.1)));
        let mut copies: Vec<Copy> = Vec::new();
        let mut ki: usize = 0;
        while ki < keys.len()
            invariant
                self.inv(),
                self.ghost_priv@ == old(self).ghost_priv@,
                self.ghost_commit@ == old(self).ghost_commit@,
                super::keeps_outputs(*old(self), *self),
                self.now == old(self).now,
                self.regions@.len() == old(self).regions@.len(),
                self.cache == old(self).cache,
                self.copies == old(self).copies,
                deadline.is_some(),
                0 <= ki <= keys@.len(),
                forall|b: BlockId| #[trigger] held_at(self.ghost_held@, b)
                    == held_at(old(self).ghost_held@, b) + copy_list_refs(copies@, b),
                forall|c: int| 0 <= c < copies@.len() ==> {
                    let cp = #[trigger] copies@[c];
                    &&& !cp.fill
                    &&& seq_sum(self.cache.vals_spec(), super::f_entry_host_refs(cp.write)) == 1
                    &&& cp.deadline.is_some()
                    &&& match cp.to {
                        Target::Entry { key: k, remote: true } =>
                            self.cache.dom_spec().contains(k)
                                && match self.cache.map_view()[k].host {
                                    Some((hid, maker, _)) => hid == cp.write && maker.is_none()
                                        && seq_sum(self.cache.vals_spec(), super::f_entry_host_refs(hid)) == 1,
                                    None => false,
                                },
                        _ => false,
                    }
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
            let entry = self.cache.val_at(cidx);
            let ghost host_entry = *entry;
            let host_id = if !entry.remote {
                match entry.host {
                    Some((hid, None, _)) => {
                        proof {
                            self.cache.lemma_map_view_at(cidx as int);
                            lemma_seq_sum_at(self.cache.vals_spec(), cidx as int, f_entry_refs(hid));
                            lemma_seq_sum_at(self.cache.vals_spec(), cidx as int, super::f_entry_host_refs(hid));
                            assert(block_roles_ok_fields(
                                self.cache.vals_spec(),
                                self.owners.vals_spec(),
                                self.groups.vals_spec(),
                                self.holds.vals_spec(),
                                self.copies.vals_spec(),
                                self.imported_sources.vals_spec(),
                                self.ghost_held@,
                                self.ghost_priv@,
                                self.ghost_commit@,
                                hid,
                            ));
                            self.lemma_held_is_live(hid);
                        }
                        hid
                    }
                    _ => {
                        ki = ki + 1;
                        continue;
                    }
                }
            } else {
                ki = ki + 1;
                continue;
            };
            // Check whether any active or newly built copy is already putting `key`.
            let mut putting = false;
            let mut ci: usize = 0;
            while ci < self.copies.len() && !putting
                invariant
                    self.inv(),
                    super::keeps_outputs(*old(self), *self),
                    self.cache == old(self).cache,
                    self.copies == old(self).copies,
                    0 <= ci <= self.copies.keys_spec().len(),
                decreases self.copies.keys_spec().len() - ci,
            {
                let list = self.copies.val_at(ci);
                let mut cj: usize = 0;
                while cj < list.len()
                    invariant
                        0 <= cj <= list@.len(),
                    decreases list@.len() - cj,
                {
                    if let Target::Entry {
                        key: other,
                        remote: true,
                    } = list[cj].to
                    {
                        if super::util::key_eq(&other, &key) {
                            putting = true;
                            break;
                        }
                    }
                    cj = cj + 1;
                }
                ci = ci + 1;
            }
            let mut li: usize = 0;
            while li < copies.len() && !putting
                invariant
                    0 <= li <= copies@.len(),
                decreases copies@.len() - li,
            {
                if let Target::Entry {
                    key: other,
                    remote: true,
                } = copies[li].to
                {
                    if super::util::key_eq(&other, &key) {
                        putting = true;
                        break;
                    }
                }
                li = li + 1;
            }
            if putting {
                ki = ki + 1;
                continue;
            }
            let ghost pre_copies = copies@;
            self.retain_block(host_id);
            self.retain_block(host_id);
            let mut reads: Vec<BlockId> = Vec::new();
            reads.push(host_id);
            let cp = Copy {
                memory: Memories::NONE,
                reads,
                write: host_id,
                to: Target::Entry { key, remote: true },
                fill: false,
                deadline,
            };
            let ghost pushed_cp = cp;
            copies.push(cp);
            proof {
                assert(pushed_cp.reads@ =~= Seq::empty().push(host_id));
                assert forall|b: BlockId| #[trigger] held_at(self.ghost_held@, b)
                    == held_at(old(self).ghost_held@, b) + copy_list_refs(copies@, b)
                by {
                    lemma_seq_sum_push(Seq::empty(), host_id, f_bid_count(b));
                    lemma_seq_sum_push(pre_copies, pushed_cp, f_copy_refs(b));
                };
                // The new `Put` writes the host copy it reads: the entry's sole host reference,
                // made by no trial epoch.
                self.cache.lemma_map_view_at(cidx as int);
                assert(self.cache.dom_spec().contains(key));
                assert(self.cache.map_view()[key] == host_entry);
                assert(host_entry.host.unwrap().0 == host_id && host_entry.host.unwrap().1.is_none());
                lemma_seq_sum_at(self.cache.vals_spec(), cidx as int, super::f_entry_host_refs(host_id));
                assert(block_roles_ok_fields(
                    self.cache.vals_spec(),
                    self.owners.vals_spec(),
                    self.groups.vals_spec(),
                    self.holds.vals_spec(),
                    self.copies.vals_spec(),
                    self.imported_sources.vals_spec(),
                    self.ghost_held@,
                    self.ghost_priv@,
                    self.ghost_commit@,
                    host_id,
                ));
                assert(copies@.last() == pushed_cp);
                assert forall|c: int| 0 <= c < copies@.len() - 1 implies #[trigger] copies@[c] == pre_copies[c] by {};
            }
            ki = ki + 1;
        }
        if copies.len() == 0 {
            return Ok(Some(Completion::Stored { keys: Vec::new() }));
        }

        proof {
            assert forall|b: BlockId|
                copy_list_priv_write_refs(copies@, b) == 0
                    && copy_list_slot_write_refs(copies@, b) == 0
            by {
                lemma_seq_sum_zero(copies@, f_copy_priv_write_refs(b));
                lemma_seq_sum_zero(copies@, f_copy_slot_write_refs(b));
            };
            assert forall|b: BlockId| #[trigger] held_at(self.ghost_priv@, b) + copy_list_refs(copies@, b)
                <= held_at(self.ghost_held@, b)
            by {
                assert(block_roles_ok_fields(
                    old(self).cache.vals_spec(),
                    old(self).owners.vals_spec(),
                    old(self).groups.vals_spec(),
                    old(self).holds.vals_spec(),
                    old(self).copies.vals_spec(),
                    old(self).imported_sources.vals_spec(),
                    old(self).ghost_held@,
                    old(self).ghost_priv@,
                    old(self).ghost_commit@,
                    b,
                ));
            };
            assert forall|b: BlockId| #[trigger] held_at(self.ghost_commit@, b) + copy_list_refs(copies@, b)
                <= held_at(self.ghost_held@, b)
            by {
                assert(block_roles_ok_fields(
                    old(self).cache.vals_spec(),
                    old(self).owners.vals_spec(),
                    old(self).groups.vals_spec(),
                    old(self).holds.vals_spec(),
                    old(self).copies.vals_spec(),
                    old(self).imported_sources.vals_spec(),
                    old(self).ghost_held@,
                    old(self).ghost_priv@,
                    old(self).ghost_commit@,
                    b,
                ));
            };
            assert forall|ci: int| 0 <= ci < copies@.len() && match (#[trigger] copies@[ci]).to {
                Target::Entry { remote: true, .. } => !copies@[ci].fill,
                _ => false,
            } implies {
                let b = copies@[ci].write;
                &&& seq_sum(self.copies.vals_spec(), super::f_copy_list_priv_write_refs(b)) == 0
                &&& held_at(self.ghost_priv@, b) == 0
            } by {
                let b = copies@[ci].write;
                assert(block_roles_ok_fields(
                    self.cache.vals_spec(),
                    self.owners.vals_spec(),
                    self.groups.vals_spec(),
                    self.holds.vals_spec(),
                    self.copies.vals_spec(),
                    self.imported_sources.vals_spec(),
                    self.ghost_held@,
                    self.ghost_priv@,
                    self.ghost_commit@,
                    b,
                ));
            };
        }
        self.hold_copies((queue, id), copies);
        self.responses_insert((queue, id), Vec::new());
        self.started.push_back((queue, id));
        Ok(None)
    }

    /// Records one completed prefetch or store copy in the cache and response list while the
    /// task's response entry is still live.
    fn done_record_cache(
        &mut self,
        task: (QueueId, RequestId),
        write: BlockId,
        memory: Memories,
        key: Key,
        remote: bool,
        tokens: u16,
    )
        requires
            old(self).inv(),
            held_at(old(self).ghost_held@, write) >= 1,
            (write as int) < old(self).blocks@.len(),
            old(self).blocks@[write as int].is_some(),
            !remote ==> held_at(old(self).ghost_priv@, write) == 1,
        ensures
            final(self).inv(),
            held_eq(final(self).ghost_held@, old(self).ghost_held@),
            held_eq(final(self).ghost_commit@, old(self).ghost_commit@),
            final(self).ghost_closing@ == old(self).ghost_closing@,
            forall|b: BlockId|
                b != write ==> held_at(final(self).ghost_priv@, b)
                    == held_at(old(self).ghost_priv@, b),
            held_at(final(self).ghost_priv@, write) <= held_at(old(self).ghost_priv@, write),
            remote ==> held_at(final(self).ghost_priv@, write)
                == held_at(old(self).ghost_priv@, write),
            super::keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
            final(self).copies == old(self).copies,
    {
        if self.responses_find(task).is_none() {
            return;
        }
        let class = self.block_class(write);
        let written: Option<(u8, Encoding)> = match class {
            Some(c) => match self.class(task.0.0, c) {
                Ok(found) => Some((c, (found.tensors, found.encoding))),
                Err(_) => None,
            },
            None => None,
        };
        let done_ok = match self.cache_find(&key) {
            Some(eidx) if remote => {
                let same = match self.cache.val_at(eidx).host {
                    Some((hid, _, _)) => hid == write,
                    None => false,
                };
                if same {
                    self.cache_mark_remote(eidx);
                }
                same
            }
            None if remote => false,
            Some(eidx) => {
                let entry_class = self.cache.val_at(eidx).class;
                let has_host = self.cache.val_at(eidx).host.is_some();
                if !has_host && class == Some(entry_class) {
                    match written {
                        Some((_, encoding)) => {
                            self.retain_block(write);
                            self.cache_set_host(eidx, Some((write, None, encoding)));
                            self.set_block_cached(write, Some(key));
                            self.set_block_valid(write, Validity::In(memory));
                            true
                        }
                        None => false,
                    }
                } else {
                    let (maker, holds) = match self.cache.val_at(eidx).host {
                        Some((hid, m, _)) => (m, self.block_valid(hid).holds(memory)),
                        None => (None, false),
                    };
                    class == Some(entry_class) && self.visible(maker, task.0.0) && holds
                }
            }
            None => match written {
                None => false,
                Some((c, encoding)) => {
                    self.retain_block(write);
                    self.set_block_cached(write, Some(key));
                    self.set_block_valid(write, Validity::In(memory));
                    let eidx = self.cache_ensure(key, c, tokens);
                    self.cache_set_host(eidx, Some((write, None, encoding)));
                    true
                }
            },
        };
        if done_ok {
            if let Some(ridx) = self.responses_find(task) {
                self.responses_push(ridx, key);
            }
        }
    }

    /// The next key of a prefetch or of a put is done.
    #[verifier::spinoff_prover]
    pub fn done(&mut self, task: (QueueId, RequestId), tokens: u16)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            super::keeps_held(*old(self), *final(self)),
            super::keeps_outputs(*old(self), *final(self)),
            final(self).now_spec() == old(self).now_spec(),
            final(self).num_regions_spec() == old(self).num_regions_spec(),
    {
        let cidx = match self.copies_find(task) {
            Some(i) => i,
            None => return,
        };
        if self.copies.val_at(cidx).len() == 0 {
            return;
        }
        let is_tier_task = match self.copies.val_at(cidx)[0].to {
            Target::Entry { .. } => self.copies.val_at(cidx)[0].deadline.is_some(),
            _ => false,
        };
        if !is_tier_task {
            return;
        }
        let (copy, last) = self.copies_pop_first(cidx);
        proof {
            assert(held_at(self.ghost_held@, copy.write) >= 1);
            self.lemma_held_is_live(copy.write);
            assert(fill_copies_cache_wf(old(self).copies.vals_spec(), old(self).cache.vals_spec()));
            assert(copy == old(self).copies.vals_spec()[cidx as int]@[0]);
            assert(copy.deadline.is_some());
            assert(!copy.fill);
        }
        let (key, remote) = match copy.to {
            Target::Entry { key, remote } => (key, remote),
            _ => {
                proof {
                    assert forall|b: BlockId|
                        (if copy_is_priv_write(copy) && b == copy.write {
                            if held_at(self.ghost_priv@, b) >= 1 {
                                (held_at(self.ghost_priv@, b) - 1) as nat
                            } else {
                                0nat
                            }
                        } else {
                            held_at(self.ghost_priv@, b)
                        }) + copy_refs(copy, b) <= held_at(self.ghost_held@, b)
                        && held_at(self.ghost_commit@, b) + copy_refs(copy, b)
                            <= held_at(self.ghost_held@, b)
                    by {
                        assert(block_roles_ok_fields(
                            old(self).cache.vals_spec(),
                            old(self).owners.vals_spec(),
                            old(self).groups.vals_spec(),
                            old(self).holds.vals_spec(),
                            old(self).copies.vals_spec(),
                            old(self).imported_sources.vals_spec(),
                            old(self).ghost_held@,
                            old(self).ghost_priv@,
                            old(self).ghost_commit@,
                            b,
                        ));
                    };
                }
                self.drop_copy(task.0.0, copy);
                return;
            }
        };
        proof {
            if !remote {
                assert(copy_is_priv_write(copy));
                assert(copy_priv_write_refs(copy, copy.write) == 1);
                assert(block_roles_ok_fields(
                    self.cache.vals_spec(),
                    self.owners.vals_spec(),
                    self.groups.vals_spec(),
                    self.holds.vals_spec(),
                    self.copies.vals_spec(),
                    self.imported_sources.vals_spec(),
                    self.ghost_held@,
                    self.ghost_priv@,
                    self.ghost_commit@,
                    copy.write,
                ));
                assert(held_at(old(self).ghost_priv@, copy.write) == 0);
                assert(held_at(self.ghost_priv@, copy.write) == 1);
            }
        }

        // A task responded at its deadline caches nothing more.
        self.done_record_cache(task, copy.write, copy.memory, key, remote, tokens);
        proof {
            assert forall|b: BlockId|
                (if copy_is_priv_write(copy) && b == copy.write {
                    if held_at(self.ghost_priv@, b) >= 1 {
                        (held_at(self.ghost_priv@, b) - 1) as nat
                    } else {
                        0nat
                    }
                } else {
                    held_at(self.ghost_priv@, b)
                }) + copy_refs(copy, b) <= held_at(self.ghost_held@, b)
                && held_at(self.ghost_commit@, b) + copy_refs(copy, b)
                    <= held_at(self.ghost_held@, b)
            by {
                assert(block_roles_ok_fields(
                    old(self).cache.vals_spec(),
                    old(self).owners.vals_spec(),
                    old(self).groups.vals_spec(),
                    old(self).holds.vals_spec(),
                    old(self).copies.vals_spec(),
                    old(self).imported_sources.vals_spec(),
                    old(self).ghost_held@,
                    old(self).ghost_priv@,
                    old(self).ghost_commit@,
                    b,
                ));
            };
        }
        self.drop_copy(task.0.0, copy);
        proof {
            assert(held_eq(self.ghost_priv@, old(self).ghost_priv@));
        }

        if last {
            let _removed_empty = self.copies_remove(task);
            proof {
                if _removed_empty.is_some() {
                    let cs = _removed_empty.unwrap();
                    assert(cs@.len() == 0);
                }
            }
            if let Some(keys) = self.responses_remove(task) {
                let completion = if remote {
                    Completion::Stored { keys }
                } else {
                    let n = if keys.len() > u32::MAX as usize {
                        u32::MAX
                    } else {
                        keys.len() as u32
                    };
                    Completion::Prefetched { found: n }
                };
                self.complete(task.0, task.1, completion);
            }
        }
    }

    /// A5: a task is over and touches its blocks no more. R9: what it held
    /// is released now.
    pub fn ended(&mut self, task: (QueueId, RequestId), ok: bool)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            super::keeps_held(*old(self), *final(self)),
            super::keeps_outputs(*old(self), *final(self)),
            final(self).now_spec() == old(self).now_spec(),
            final(self).num_regions_spec() == old(self).num_regions_spec(),
    {
        let mut copies = match self.copies_remove(task) {
            Some(c) => c,
            None => return,
        };
        proof {
            old(self).copies.lemma_wf_lens();
            assert(old(self).copies.dom_spec().contains(task));
            let cidx = choose|idx: int|
                0 <= idx < old(self).copies.keys_spec().len()
                    && old(self).copies.keys_spec()[idx] == task;
            old(self).copies.lemma_map_view_at(cidx);
            assert(old(self).copies.vals_spec()[cidx] == copies);
            assert forall|ci: int| 0 <= ci < copies@.len() implies {
                &&& held_at(self.ghost_held@, (#[trigger] copies@[ci]).write) >= 1
                &&& (copies@[ci].to is Import ==> {
                    &&& !copies@[ci].fill
                    &&& (copies@[ci].write as int) < self.blocks@.len()
                    &&& self.blocks@[copies@[ci].write as int].is_some()
                    &&& self.blocks@[copies@[ci].write as int].unwrap().valid.nonempty_spec()
                    &&& self.blocks@[copies@[ci].write as int].unwrap().has_storage_spec()
                })
            } by {
                let w = copies@[ci].write;
                lemma_seq_sum_at(copies@, ci, f_copy_refs(w));
                assert(fill_copies_cache_wf(old(self).copies.vals_spec(), old(self).cache.vals_spec()));
                assert(copies_valid_mem_wf(old(self).copies.vals_spec(), old(self).blocks@));
                assert(old(self).copies.vals_spec()[cidx]@[ci] == copies@[ci]);
            };
            assert forall|b: BlockId| copy_list_priv_write_refs(copies@, b) >= 1 implies
                held_at(old(self).ghost_priv@, b) == 0 && copy_list_priv_write_refs(copies@, b) == 1
            by {
                assert(block_roles_ok_fields(
                    self.cache.vals_spec(),
                    self.owners.vals_spec(),
                    self.groups.vals_spec(),
                    self.holds.vals_spec(),
                    self.copies.vals_spec(),
                    self.imported_sources.vals_spec(),
                    self.ghost_held@,
                    self.ghost_priv@,
                    self.ghost_commit@,
                    b,
                ));
            };
        }
        let response = self.responses_remove(task);
        let completion: Option<Completion> = if self.imports_find(task).is_some() {
            let comp = self.imported(task, copies.as_slice(), ok);
            if let Some(trace) = self.traces_remove(task) {
                self.spans.push_back(super::SpanEvent::End { trace });
            }
            if response.is_some() {
                comp
            } else {
                None
            }
        } else if copies.len() > 0 {
            match copies[0].to {
                Target::Memory {
                    owner,
                    class,
                    at,
                    group,
                    ..
                } => {
                    let had_response = response.is_some();
                    let comp = self.replicated(
                        task.0.0,
                        copies.as_slice(),
                        (owner, class, at),
                        group,
                        ok,
                    );
                    if had_response {
                        Some(comp)
                    } else {
                        None
                    }
                }
                Target::Entry { remote: true, .. } => match response {
                    Some(keys) => Some(Completion::Stored { keys }),
                    None => None,
                },
                Target::Entry { remote: false, .. } => match response {
                    Some(keys) => {
                        let n = if keys.len() > u32::MAX as usize {
                            u32::MAX
                        } else {
                            keys.len() as u32
                        };
                        Some(Completion::Prefetched { found: n })
                    }
                    None => None,
                },
                _ => None,
            }
        } else {
            None
        };

        let ghost orig_copies = copies@;
        super::util::vec_reverse(&mut copies);
        proof {
            lemma_copy_list_refs_reverse(orig_copies, copies@);
            lemma_copy_list_write_refs_reverse(orig_copies, copies@);
            assert forall|b: BlockId| #[trigger] held_at(old(self).ghost_priv@, b) <= held_at(old(self).ghost_held@, b)
            by {
                assert(block_roles_ok_fields(
                    old(self).cache.vals_spec(),
                    old(self).owners.vals_spec(),
                    old(self).groups.vals_spec(),
                    old(self).holds.vals_spec(),
                    old(self).copies.vals_spec(),
                    old(self).imported_sources.vals_spec(),
                    old(self).ghost_held@,
                    old(self).ghost_priv@,
                    old(self).ghost_commit@,
                    b,
                ));
            };
            assert forall|b: BlockId| #[trigger] held_at(old(self).ghost_commit@, b) <= held_at(old(self).ghost_held@, b)
            by {
                assert(block_roles_ok_fields(
                    old(self).cache.vals_spec(),
                    old(self).owners.vals_spec(),
                    old(self).groups.vals_spec(),
                    old(self).holds.vals_spec(),
                    old(self).copies.vals_spec(),
                    old(self).imported_sources.vals_spec(),
                    old(self).ghost_held@,
                    old(self).ghost_priv@,
                    old(self).ghost_commit@,
                    b,
                ));
            };
            assert forall|b: BlockId|
                held_at(old(self).ghost_priv@, b) <= #[trigger] held_at(self.ghost_priv@, b)
                && held_at(self.ghost_priv@, b)
                    <= held_at(old(self).ghost_priv@, b) + copy_list_priv_write_refs(copies@, b)
            by {
                if copy_list_priv_write_refs(orig_copies, b) >= 1 {
                    assert(held_at(old(self).ghost_priv@, b) == 0);
                }
            };
        }
        while copies.len() > 0
            invariant
                self.inv(),
                self.ghost_commit@ == old(self).ghost_commit@,
                super::keeps_outputs(*old(self), *self),
                self.now == old(self).now,
                self.regions@.len() == old(self).regions@.len(),
                forall|b: BlockId| #[trigger] held_at(old(self).ghost_priv@, b) <= held_at(old(self).ghost_held@, b),
                forall|b: BlockId| #[trigger] held_at(old(self).ghost_commit@, b) <= held_at(old(self).ghost_held@, b),
                forall|b: BlockId| copy_list_priv_write_refs(copies@, b) >= 1
                    ==> held_at(old(self).ghost_priv@, b) == 0,
                forall|b: BlockId| #[trigger] held_at(self.ghost_held@, b)
                    == held_at(old(self).ghost_held@, b) + copy_list_refs(copies@, b),
                forall|b: BlockId|
                    held_at(old(self).ghost_priv@, b) <= #[trigger] held_at(self.ghost_priv@, b)
                    && held_at(self.ghost_priv@, b)
                        <= held_at(old(self).ghost_priv@, b) + copy_list_priv_write_refs(copies@, b),
            decreases copies@.len(),
        {
            let ghost pre_copies = copies@;
            if let Some(cp) = copies.pop() {
                proof {
                    assert(pre_copies.drop_last() =~= copies@);
                    assert(pre_copies.last() == cp);
                    assert forall|b: BlockId|
                        copy_list_refs(pre_copies, b) == copy_list_refs(copies@, b) + copy_refs(cp, b)
                        && copy_list_priv_write_refs(pre_copies, b)
                            == copy_list_priv_write_refs(copies@, b) + copy_priv_write_refs(cp, b)
                    by {
                        lemma_seq_sum_push(copies@, cp, f_copy_refs(b));
                        lemma_seq_sum_push(copies@, cp, f_copy_priv_write_refs(b));
                    };
                    if copy_is_priv_write(cp) {
                        assert(copy_list_priv_write_refs(pre_copies, cp.write) >= 1);
                        assert(held_at(old(self).ghost_priv@, cp.write) == 0);
                    }
                    assert forall|b: BlockId|
                        (if copy_is_priv_write(cp) && b == cp.write {
                            if held_at(self.ghost_priv@, b) >= 1 {
                                (held_at(self.ghost_priv@, b) - 1) as nat
                            } else {
                                0nat
                            }
                        } else {
                            held_at(self.ghost_priv@, b)
                        }) + copy_refs(cp, b) <= held_at(self.ghost_held@, b)
                    by {
                        lemma_seq_sum_le(copies@, f_copy_priv_write_refs(b), f_copy_refs(b));
                        assert(copy_list_priv_write_refs(copies@, b) <= copy_list_refs(copies@, b));
                    };
                    assert forall|b: BlockId|
                        #[trigger] held_at(self.ghost_commit@, b) + copy_refs(cp, b)
                            <= held_at(self.ghost_held@, b)
                    by {};
                }
                self.drop_copy(task.0.0, cp);
            }
        }
        proof {
            assert forall|b: BlockId|
                #[trigger] held_at(self.ghost_priv@, b) == held_at(old(self).ghost_priv@, b)
            by {
                assert(copy_list_priv_write_refs(copies@, b) == 0);
            };
        }
        if let Some(comp) = completion {
            self.complete(task.0, task.1, comp);
        }
        self.sweep();
        self.settle();
    }

    /// Tells the buffer pool the time. A task past its deadline is told to stop.
    pub fn tick(&mut self, now: u64) -> (changed: bool)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            super::keeps_held(*old(self), *final(self)),
            super::keeps_outputs(*old(self), *final(self)),
            final(self).now_spec() == now,
            final(self).num_regions_spec() == old(self).num_regions_spec(),
    {
        self.now = now;
        let expired = self.expire_lends(now);
        let mut due: Vec<(u64, ((u32, u16), u64))> = Vec::new();
        let mut i: usize = 0;
        while i < self.copies.len()
            invariant
                self.inv(),
                held_eq(self.ghost_held@, old(self).ghost_held@),
                held_eq(self.ghost_priv@, old(self).ghost_priv@),
                held_eq(self.ghost_commit@, old(self).ghost_commit@),
                super::keeps_outputs(*old(self), *self),
                self.now == now,
                self.regions@.len() == old(self).regions@.len(),
                0 <= i <= self.copies.keys_spec().len(),
            decreases self.copies.keys_spec().len() - i,
        {
            let task = *self.copies.key_at(i);
            let list = self.copies.val_at(i);
            if list.len() > 0 {
                if let Some(dl) = list[0].deadline {
                    if let Some(t) = dl.at() {
                        if t <= now {
                            due.push((t, (task.0, task.1.0)));
                        }
                    }
                }
            }
            i = i + 1;
        }
        sort_deadline_tasks(&mut due);
        let passed = due.len() > 0;

        let mut di: usize = 0;
        while di < due.len()
            invariant
                self.inv(),
                held_eq(self.ghost_held@, old(self).ghost_held@),
                held_eq(self.ghost_priv@, old(self).ghost_priv@),
                held_eq(self.ghost_commit@, old(self).ghost_commit@),
                super::keeps_outputs(*old(self), *self),
                self.now == now,
                self.regions@.len() == old(self).regions@.len(),
                0 <= di <= due@.len(),
            decreases due@.len() - di,
        {
            self.pass_deadline((due[di].1.0, RequestId(due[di].1.1)));
            di = di + 1;
        }
        // The pages of a lend whose lease passed return now.
        self.return_due();
        passed || expired
    }

    /// The executor of the started task `task` was lost before it reported the task's end:
    /// whoever runs the task can no longer hear when it stops touching its blocks, as when its
    /// connection to the host that copies it failed. The task failed. Its deadline passes now,
    /// as at a [`Self::tick`] past it: it is told to stop, and its request is answered with what
    /// was found. An import, which only its end answers otherwise, is answered `Failed` now and
    /// its owner takes requests again; the blocks the import wrote never enter the owner's
    /// table. R9: the task's copies keep every block they read and write, which no other request
    /// is given, until its end is reported ([`Self::ended`]), which may never come. A task
    /// already past its deadline or answered changes no more.
    pub fn lost(&mut self, task: (QueueId, RequestId))
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            super::keeps_held(*old(self), *final(self)),
            super::keeps_outputs(*old(self), *final(self)),
            final(self).now_spec() == old(self).now_spec(),
            final(self).num_regions_spec() == old(self).num_regions_spec(),
    {
        let cidx = match self.copies_find(task) {
            Some(i) => i,
            None => return,
        };
        let list = self.copies.val_at(cidx);
        let due = list.len() > 0 && match list[0].deadline {
            Some(dl) => dl.at().is_some(),
            None => false,
        };
        if due {
            self.pass_deadline(task);
        }
        if self.imports_find(task).is_some() {
            let response = self.responses_remove(task);
            let none: Vec<Copy> = Vec::new();
            let completion = self.imported(task, none.as_slice(), false);
            proof {
                assert forall|b: BlockId| #[trigger] held_at(self.ghost_priv@, b)
                    == held_at(old(self).ghost_priv@, b)
                by {
                    assert(copy_list_priv_write_refs(none@, b) == 0);
                };
            }
            if let Some(trace) = self.traces_remove(task) {
                self.spans.push_back(super::SpanEvent::End { trace });
            }
            if response.is_some() {
                if let Some(comp) = completion {
                    self.complete(task.0, task.1, comp);
                }
            }
            self.settle();
        }
    }

    /// The deadline of `task` passes: the task is told to stop, and its request is answered with
    /// what was found, except an import's, which its end answers. Its copies keep their blocks
    /// until it ends (R9).
    fn pass_deadline(&mut self, task: (QueueId, RequestId))
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).ghost_held@ == old(self).ghost_held@,
            final(self).ghost_priv@ == old(self).ghost_priv@,
            final(self).ghost_commit@ == old(self).ghost_commit@,
            super::keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
    {
        let cidx = match self.copies_find(task) {
            Some(idx) => idx,
            None => return,
        };
        if self.copies.val_at(cidx).len() == 0 || self.copies.val_at(cidx)[0].deadline.is_none() {
            return;
        }
        let ghost pre_copies_vals = self.copies.vals_spec();
        let ghost pre_copies_map = self.copies.map_view();
        let mut list: Vec<Copy> = Vec::new();
        self.copies.swap_val(cidx, &mut list);
        let ghost orig_list = list@;
        let list_len = list.len();
        let mut j: usize = 0;
        while j < list_len
            invariant
                list_len == list@.len(),
                list_len == orig_list.len(),
                0 <= j <= list_len,
                forall|k: int| 0 <= k < list@.len() ==> {
                    &&& (#[trigger] list@[k]).fill == orig_list[k].fill
                    &&& list@[k].write == orig_list[k].write
                    &&& list@[k].reads == orig_list[k].reads
                    &&& list@[k].memory == orig_list[k].memory
                    &&& list@[k].to == orig_list[k].to
                },
                forall|k: int| 0 <= k < j ==> (#[trigger] list@[k]).deadline == Some(Deadline::Passed),
            decreases list_len - j,
        {
            list[j].deadline = Some(Deadline::Passed);
            j = j + 1;
        }
        let target = if list_len > 0 {
            Some(list[0].to)
        } else {
            None
        };
        let ghost new_list = list;
        self.copies.swap_val(cidx, &mut list);
        proof {
            assert(self.copies.vals_spec() =~= pre_copies_vals.update(cidx as int, new_list));
            assert forall|b: BlockId| #[trigger] block_refs_ok_fields(
                self.blocks@,
                self.ghost_held@,
                self.cache.vals_spec(),
                self.owners.vals_spec(),
                self.groups.vals_spec(),
                self.holds.vals_spec(),
                self.borrows.vals_spec(),
                self.placing.vals_spec(),
                self.copies.vals_spec(),
                self.imported_sources.vals_spec(),
                b,
            ) by {
                assert(block_refs_ok_fields(
                    self.blocks@,
                    self.ghost_held@,
                    self.cache.vals_spec(),
                    self.owners.vals_spec(),
                    self.groups.vals_spec(),
                    self.holds.vals_spec(),
                    self.borrows.vals_spec(),
                    self.placing.vals_spec(),
                    pre_copies_vals,
                    self.imported_sources.vals_spec(),
                    b,
                ));
                assert forall|k: int| 0 <= k < orig_list.len() implies
                    f_copy_refs(b)(new_list@[k]) == f_copy_refs(b)(orig_list[k])
                by {};
                lemma_seq_sum_eq(new_list@, orig_list, f_copy_refs(b));
                lemma_seq_sum_update(pre_copies_vals, cidx as int, new_list, f_copy_list_refs(b));
            };
            assert(roles_ok_fields(
                self.cache.vals_spec(),
                self.owners.vals_spec(),
                self.groups.vals_spec(),
                self.holds.vals_spec(),
                self.copies.vals_spec(),
                self.imported_sources.vals_spec(),
                self.ghost_held@,
                self.ghost_priv@,
                self.ghost_commit@,
            )) by {
                assert forall|b: BlockId| #[trigger] block_roles_ok_fields(
                    self.cache.vals_spec(),
                    self.owners.vals_spec(),
                    self.groups.vals_spec(),
                    self.holds.vals_spec(),
                    self.copies.vals_spec(),
                    self.imported_sources.vals_spec(),
                    self.ghost_held@,
                    self.ghost_priv@,
                    self.ghost_commit@,
                    b,
                ) by {
                    assert(block_roles_ok_fields(
                        self.cache.vals_spec(),
                        self.owners.vals_spec(),
                        self.groups.vals_spec(),
                        self.holds.vals_spec(),
                        pre_copies_vals,
                        self.imported_sources.vals_spec(),
                        self.ghost_held@,
                        self.ghost_priv@,
                        self.ghost_commit@,
                        b,
                    ));
                    assert forall|k: int| 0 <= k < orig_list.len() implies
                        f_copy_priv_write_refs(b)(new_list@[k]) == f_copy_priv_write_refs(b)(orig_list[k])
                        && f_copy_slot_write_refs(b)(new_list@[k]) == f_copy_slot_write_refs(b)(orig_list[k])
                        && super::f_copy_worker_read_refs(b)(new_list@[k]) == super::f_copy_worker_read_refs(b)(orig_list[k])
                        && super::f_copy_put_write_refs(b)(new_list@[k]) == super::f_copy_put_write_refs(b)(orig_list[k])
                        && super::f_copy_fill_write_refs(b)(new_list@[k]) == super::f_copy_fill_write_refs(b)(orig_list[k])
                    by {
                        assert(pre_copies_map[task]@ == orig_list);
                        assert(orig_list[0].deadline.is_some());
                        assert(!super::is_worker_copy(orig_list[k]));
                        assert(!super::is_worker_copy(new_list@[k]));
                    };
                    lemma_seq_sum_eq(new_list@, orig_list, f_copy_priv_write_refs(b));
                    lemma_seq_sum_eq(new_list@, orig_list, f_copy_slot_write_refs(b));
                    lemma_seq_sum_eq(new_list@, orig_list, super::f_copy_worker_read_refs(b));
                    lemma_seq_sum_eq(new_list@, orig_list, super::f_copy_put_write_refs(b));
                    lemma_seq_sum_eq(new_list@, orig_list, super::f_copy_fill_write_refs(b));
                    lemma_seq_sum_update(pre_copies_vals, cidx as int, new_list, f_copy_list_priv_write_refs(b));
                    lemma_seq_sum_update(pre_copies_vals, cidx as int, new_list, f_copy_list_slot_write_refs(b));
                    lemma_seq_sum_update(pre_copies_vals, cidx as int, new_list, super::f_copy_list_worker_read_refs(b));
                    lemma_seq_sum_update(pre_copies_vals, cidx as int, new_list, super::f_copy_list_put_write_refs(b));
                    lemma_seq_sum_update(pre_copies_vals, cidx as int, new_list, super::f_copy_list_fill_write_refs(b));
                };
            };
            assert(super::sessions_meta_wf(
                self.sessions.map_view(),
                self.trial.map_view(),
                self.groups.map_view(),
                self.owners.map_view(),
                self.copies.map_view(),
                self.imports.dom_spec(),
                self.ghost_closing@,
            )) by {
                assert(self.copies.map_view() =~= pre_copies_map.insert(task, new_list));
                assert forall|tk: (QueueId, RequestId), ci: int|
                    self.copies.dom_spec().contains(tk)
                        && 0 <= ci < (#[trigger] self.copies.map_view()[tk])@.len()
                        && super::is_worker_copy((#[trigger] self.copies.map_view()[tk]@[ci]))
                implies {
                    &&& self.sessions.dom_spec().contains(tk.0.0)
                    &&& !self.imports.dom_spec().contains(tk)
                    &&& forall|k: int| 0 <= k < self.copies.map_view()[tk]@.len()
                        ==> (#[trigger] self.copies.map_view()[tk]@[k]).deadline.is_none()
                } by {
                    if tk == task {
                        assert(self.copies.map_view()[tk]@[ci].deadline.is_some());
                    } else {
                        assert(self.copies.map_view()[tk] == pre_copies_map[tk]);
                    }
                };
            };
            assert(slot_copies_wf(self.copies.map_view(), self.owners.map_view())) by {
                assert(self.copies.map_view() =~= pre_copies_map.insert(task, new_list));
                assert forall|tk: (QueueId, RequestId), ci: int|
                    self.copies.dom_spec().contains(tk)
                        && 0 <= ci < (#[trigger] self.copies.map_view()[tk])@.len()
                implies {
                    let cp = (#[trigger] self.copies.map_view()[tk]@[ci]);
                    match cp.to {
                        Target::Slot { owner } => {
                            &&& !cp.fill
                            &&& forall|c2: ClientId, o2: OwnerId|
                                #![trigger self.owners.map_view()[(c2, o2)]]
                                self.owners.dom_spec().contains((c2, o2))
                                    && self.owners.map_view()[(c2, o2)].slot == cp.write
                                    ==> c2 == tk.0.0 && o2 == owner
                        }
                        _ => true,
                    }
                } by {
                    if tk == task {
                        old(self).copies.lemma_map_view_at(cidx as int);
                        assert(pre_copies_map[task]@[ci].to == new_list@[ci].to);
                        assert(pre_copies_map[task]@[ci].fill == new_list@[ci].fill);
                        assert(pre_copies_map[task]@[ci].write == new_list@[ci].write);
                    }
                };
            };
            assert(fill_copies_cache_wf(self.copies.vals_spec(), self.cache.vals_spec())) by {
                assert forall|ti: int, ci: int|
                    0 <= ti < self.copies.vals_spec().len()
                        && 0 <= ci < (#[trigger] self.copies.vals_spec()[ti])@.len()
                implies {
                    let cp = (#[trigger] self.copies.vals_spec()[ti]@[ci]);
                    cp.fill ==> match cp.to {
                        Target::Owner { key: Some(_), .. } =>
                            seq_sum(self.cache.vals_spec(), super::f_entry_device_refs(cp.write)) == 1,
                        Target::Entry { remote: false, .. } =>
                            seq_sum(self.cache.vals_spec(), f_entry_host_refs(cp.write)) == 1
                                && forall|k: int| 0 <= k < self.copies.vals_spec()[ti]@.len()
                                    ==> (#[trigger] self.copies.vals_spec()[ti]@[k]).deadline.is_none(),
                        Target::Memory { .. } => true,
                        _ => false,
                    }
                } by {
                    if ti == cidx as int {
                        let orig_cp = pre_copies_vals[cidx as int]@[ci];
                        assert(orig_cp.fill == new_list@[ci].fill);
                        assert(orig_cp.to == new_list@[ci].to);
                        assert(orig_cp.write == new_list@[ci].write);
                        if orig_cp.fill {
                            match orig_cp.to {
                                Target::Entry { remote: false, .. } => {
                                    assert(pre_copies_vals[cidx as int]@[0].deadline.is_none());
                                }
                                _ => {}
                            }
                        }
                    } else {
                        assert(self.copies.vals_spec()[ti] == pre_copies_vals[ti]);
                    }
                };
            };
            assert(copies_valid_mem_wf(self.copies.vals_spec(), self.blocks@)) by {
                assert forall|ti: int, ci: int|
                    0 <= ti < self.copies.vals_spec().len()
                        && 0 <= ci < (#[trigger] self.copies.vals_spec()[ti])@.len()
                implies {
                    let cp = (#[trigger] self.copies.vals_spec()[ti]@[ci]);
                    match cp.to {
                        Target::Owner { key, .. } => {
                            &&& cp.memory.0 != 0
                            &&& (key.is_some() && !cp.fill ==> (cp.write as int) < self.blocks@.len()
                                && self.blocks@[cp.write as int].is_some()
                                && self.blocks@[cp.write as int].unwrap().has_storage_spec())
                        }
                        Target::Import { .. } => {
                            &&& (cp.write as int) < self.blocks@.len()
                            &&& self.blocks@[cp.write as int].is_some()
                            &&& self.blocks@[cp.write as int].unwrap().valid.nonempty_spec()
                        }
                        _ => true,
                    }
                } by {
                    if ti == cidx as int {
                        let orig_cp = pre_copies_vals[cidx as int]@[ci];
                        assert(orig_cp.to == new_list@[ci].to);
                        assert(orig_cp.memory == new_list@[ci].memory);
                        assert(orig_cp.fill == new_list@[ci].fill);
                        assert(orig_cp.write == new_list@[ci].write);
                    } else {
                        assert(self.copies.vals_spec()[ti] == pre_copies_vals[ti]);
                    }
                };
            };

            // A load fill is a worker copy, whose whole list has no deadline; this list's first
            // copy had one, so it holds no load fill and every load fill stays visible (P5).
            let tkey = old(self).copies.keys_spec()[cidx as int];
            old(self).copies.lemma_map_view_at(cidx as int);
            assert(pre_copies_map[tkey] == pre_copies_vals[cidx as int]);
            assert(orig_list == pre_copies_map[tkey]@);
            assert forall|j: int| 0 <= j < new_list@.len() implies !super::is_load_fill(#[trigger] new_list@[j]) by {
                if super::is_load_fill(new_list@[j]) {
                    assert(new_list@[j].fill == orig_list[j].fill && new_list@[j].to == orig_list[j].to);
                    reveal(super::fills_visible_wf);
                    assert(orig_list[j].deadline.is_none());
                    assert(super::is_worker_copy(pre_copies_map[tkey]@[j]));
                    assert(pre_copies_map[tkey]@[0].deadline.is_none());
                }
            };
            super::lemma_fills_visible_no_fills(
                pre_copies_map,
                self.cache.map_view(),
                self.sessions.map_view(),
                tkey,
                new_list,
            );
            assert(self.copies.map_view() =~= pre_copies_map.insert(tkey, new_list));
        }
        let completion = match target {
            Some(Target::Entry { remote: true, .. }) => match self.responses_remove(task) {
                Some(keys) => Some(Completion::Stored { keys }),
                None => None,
            },
            Some(Target::Memory { .. }) => match self.responses_remove(task) {
                Some(_) => Some(Completion::Failed),
                None => None,
            },
            Some(Target::Entry { remote: false, .. }) => match self.responses_remove(task) {
                Some(keys) => {
                    let n = if keys.len() > u32::MAX as usize {
                        u32::MAX
                    } else {
                        keys.len() as u32
                    };
                    Some(Completion::Prefetched { found: n })
                }
                None => None,
            },
            _ => None,
        };
        self.stopped.push_back(task);
        if let Some(comp) = completion {
            self.complete(task.0, task.1, comp);
        }
    }
}

} // verus!
