//! What the buffer pool states about itself: what each block is observed
//! as ([`BlockState`], the first row that applies), what waits, and whether
//! its tables are consistent.

use std::collections::BTreeMap;
use vstd::prelude::*;

#[cfg(verus_keep_ghost)]
use crate::collections::{lemma_seq_sum_push, seq_sum};
use crate::key::Key;
use crate::storage::{
    BlockCount, BlockState, BufferPoolListing, CopyListing, GroupId, GroupListing, Medium, OwnerId,
    Waiting,
};

use super::util::{
    block_state_eq, block_state_min, block_state_rank, contains_u8, medium_eq, push_u64,
    sat_add_u32, sat_add_u64, sort_u32_pairs, sort_u64_pairs,
};
use super::{BlockId, BufferPool, ClientId, Copy, Deferred, Held, Target};

verus! {

/// Whether a copy writes a block that its holders keep reading: one more
/// memory of a block, or the remote store.
pub(crate) fn written_in_place(copy: &Copy) -> bool {
    if copy.fill {
        return true;
    }
    match copy.to {
        Target::Entry { remote: true, .. } => true,
        _ => false,
    }
}

/// Records one reference to `block_id` in the linear scan table indexed by `BlockId`.
fn scan_record(
    states: &mut Vec<Option<(BlockState, u32)>>,
    block_id: BlockId,
    observed: BlockState,
)
    ensures
        final(states)@.len() == old(states)@.len(),
{
    if block_id >= states.len() {
        return;
    }
    let next = match states[block_id] {
        None => (observed, 1u32),
        Some((prev_st, prev_cnt)) => (block_state_min(prev_st, observed), sat_add_u32(prev_cnt, 1)),
    };
    states.set(block_id, Some(next));
}

/// Whether `counts[bid]` matches `target(bid)` with saturating `u32::MAX` semantics and
/// zero count for every out-of-bounds `BlockId`.
spec fn count_matches_at(
    counts: Seq<u32>,
    target: spec_fn(BlockId) -> nat,
    bid: BlockId,
) -> bool {
    if (bid as int) < counts.len() {
        &&& (counts[bid as int] == 0 <==> target(bid) == 0)
        &&& (counts[bid as int] < u32::MAX ==> counts[bid as int] as nat == target(bid))
    } else {
        target(bid) == 0
    }
}

/// Pointwise saturating refcount agreement between `counts` and `target`.
spec fn counts_match(counts: Seq<u32>, target: spec_fn(BlockId) -> nat) -> bool {
    forall|bid: BlockId| #[trigger] count_matches_at(counts, target, bid)
}

/// Increments `counts[bid]` by 1 (saturating at `u32::MAX`), failing if `bid >= counts.len()`.
fn count_inc(counts: &mut Vec<u32>, bid: BlockId) -> (res: Result<(), String>)
    ensures
        match res {
            Ok(()) => {
                &&& (bid as int) < old(counts)@.len()
                &&& final(counts)@.len() == old(counts)@.len()
                &&& final(counts)@[bid as int] as int == if old(counts)@[bid as int] as int + 1
                    > u32::MAX as int
                {
                    u32::MAX as int
                } else {
                    old(counts)@[bid as int] as int + 1
                }
                &&& forall|b: int|
                    0 <= b < old(counts)@.len() && b != bid as int
                        ==> final(counts)@[b] == old(counts)@[b]
            },
            Err(_) => true,
        },
{
    if bid >= counts.len() {
        return Err("a holder references a block not in the image".to_owned());
    }
    let next = sat_add_u32(counts[bid], 1);
    counts.set(bid, next);
    Ok(())
}

/// Preserves `counts_match` across a single saturating increment at `id`.
proof fn lemma_counts_match_inc(
    old_counts: Seq<u32>,
    new_counts: Seq<u32>,
    id: BlockId,
    old_f: spec_fn(BlockId) -> nat,
    new_f: spec_fn(BlockId) -> nat,
)
    requires
        counts_match(old_counts, old_f),
        (id as int) < old_counts.len(),
        new_counts.len() == old_counts.len(),
        new_counts[id as int] as int == if old_counts[id as int] as int + 1 > u32::MAX as int {
            u32::MAX as int
        } else {
            old_counts[id as int] as int + 1
        },
        forall|b: int|
            0 <= b < old_counts.len() && b != id as int ==> new_counts[b] == old_counts[b],
        forall|bid: BlockId| #[trigger] new_f(bid) == old_f(bid) + (if bid == id { 1nat } else { 0nat }),
    ensures
        counts_match(new_counts, new_f),
{
    assert forall|bid: BlockId| #[trigger] count_matches_at(new_counts, new_f, bid) by {
        assert(count_matches_at(old_counts, old_f, bid));
    };
}

/// Extensionality for `counts_match`.
proof fn lemma_counts_match_ext(
    counts: Seq<u32>,
    f: spec_fn(BlockId) -> nat,
    g: spec_fn(BlockId) -> nat,
)
    requires
        counts_match(counts, f),
        forall|bid: BlockId| #[trigger] f(bid) == g(bid),
    ensures
        counts_match(counts, g),
{
    assert forall|bid: BlockId| #[trigger] count_matches_at(counts, g, bid) by {
        assert(count_matches_at(counts, f, bid));
    };
}

/// Adds every `BlockId` in `ids` into `counts`, proving exact `bid_seq_count` contribution.
#[allow(unused_variables)]
fn count_bids(
    counts: &mut Vec<u32>,
    ids: &Vec<BlockId>,
    base: Ghost<spec_fn(BlockId) -> nat>,
) -> (res: Result<(), String>)
    requires
        counts_match(old(counts)@, base@),
    ensures
        match res {
            Ok(()) => {
                &&& final(counts)@.len() == old(counts)@.len()
                &&& counts_match(
                    final(counts)@,
                    |bid: BlockId| base@(bid) + super::bid_seq_count(ids@, bid),
                )
            },
            Err(_) => true,
        },
{
    proof {
        let f0 = |bid: BlockId| base@(bid) + super::bid_seq_count(ids@.subrange(0, 0), bid);
        assert forall|bid: BlockId| #[trigger] base@(bid) == f0(bid) by {
            assert(ids@.subrange(0, 0) =~= Seq::<BlockId>::empty());
        };
        lemma_counts_match_ext(counts@, base@, f0);
    }
    let mut i: usize = 0;
    while i < ids.len()
        invariant
            0 <= i <= ids@.len(),
            counts@.len() == old(counts)@.len(),
            counts_match(
                counts@,
                |bid: BlockId| base@(bid) + super::bid_seq_count(ids@.subrange(0, i as int), bid),
            ),
        decreases ids@.len() - i,
    {
        let bid = ids[i];
        let ghost pre_counts = counts@;
        let ghost pre_f =
            |b: BlockId| base@(b) + super::bid_seq_count(ids@.subrange(0, i as int), b);
        let ghost next_f =
            |b: BlockId| base@(b) + super::bid_seq_count(ids@.subrange(0, (i + 1) as int), b);
        count_inc(counts, bid)?;
        proof {
            assert(ids@.subrange(0, i as int).push(bid) =~= ids@.subrange(0, (i + 1) as int));
            assert forall|b: BlockId|
                #[trigger] next_f(b) == pre_f(b) + (if b == bid { 1nat } else { 0nat })
            by {
                lemma_seq_sum_push(ids@.subrange(0, i as int), bid, super::f_bid_count(b));
            };
            lemma_counts_match_inc(pre_counts, counts@, bid, pre_f, next_f);
        }
        i = i + 1;
    }
    proof {
        let f_end =
            |b: BlockId| base@(b) + super::bid_seq_count(ids@.subrange(0, ids@.len() as int), b);
        let f_full = |b: BlockId| base@(b) + super::bid_seq_count(ids@, b);
        assert(ids@.subrange(0, ids@.len() as int) =~= ids@);
        lemma_counts_match_ext(counts@, f_end, f_full);
    }
    Ok(())
}

impl BufferPool {
    /// The epoch of a session, while it is open.
    pub fn epoch(&self, client: ClientId) -> Option<u64>
        requires
            self.inv(),
    {
        match self.sessions_find(client) {
            Some(idx) => Some(*self.sessions.val_at(idx)),
            None => None,
        }
    }

    /// The name of a region, by a number the pool gave it.
    pub fn region_name(&self, region: u8) -> &str
        requires
            self.inv(),
    {
        if (region as usize) < self.regions.len() {
            self.regions[region as usize].name.as_str()
        } else {
            ""
        }
    }

    /// The bytes of one rank's part of a unit of region `region`, by the number the pool gave it:
    /// a block of a unit region lies at a multiple of them. 0 for a number the pool gives no
    /// region.
    pub fn part_bytes(&self, region: u8) -> u64
        requires
            self.inv(),
    {
        if (region as usize) < self.regions.len() {
            self.regions[region as usize].part_bytes
        } else {
            0
        }
    }

    /// The host and the part index of the host part numbered `memory`; `None` for a memory.
    pub(crate) fn host_part(&self, memory: u8) -> Option<(&str, u32)>
        requires
            self.inv(),
    {
        if (memory as usize) >= self.memories.len() {
            return None;
        }
        match &self.memories[memory as usize] {
            (host, Some(part)) => Some((host.as_str(), *part)),
            (_, None) => None,
        }
    }

    /// Evicts the copies an epoch made whose update was rolled back, as far
    /// as nothing else holds them: no epoch can use them.
    pub(crate) fn sweep(&mut self)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            super::held_eq(final(self).ghost_held@, old(self).ghost_held@),
            super::keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
    {
        let mut copies: Vec<(Key, u8)> = Vec::new();
        let mut i: usize = 0;
        while i < self.cache.len()
            invariant
                self.inv(),
                self.ghost_held@ == old(self).ghost_held@,
                super::keeps_outputs(*old(self), *self),
                0 <= i <= self.cache.keys_spec().len(),
            decreases self.cache.keys_spec().len() - i,
        {
            let key = *self.cache.key_at(i);
            let entry = self.cache.val_at(i);
            let mut di: usize = 0;
            while di < entry.device.len()
                invariant
                    self.inv(),
                    self.ghost_held@ == old(self).ghost_held@,
                    super::keeps_outputs(*old(self), *self),
                    0 <= di <= entry.device@.len(),
                decreases entry.device@.len() - di,
            {
                let (bid, maker) = entry.device[di];
                if let Some(ep) = maker {
                    if self.trial_find(ep).is_none() {
                        copies.push((key, self.block_region(bid)));
                    }
                }
                di = di + 1;
            }
            if let Some((hid, Some(ep), _)) = entry.host {
                if self.trial_find(ep).is_none() {
                    copies.push((key, self.block_region(hid)));
                }
            }
            i = i + 1;
        }
        let mut ci: usize = 0;
        while ci < copies.len()
            invariant
                self.inv(),
                super::held_eq(self.ghost_held@, old(self).ghost_held@),
                super::keeps_outputs(*old(self), *self),
                self.now == old(self).now,
                self.regions@.len() == old(self).regions@.len(),
                0 <= ci <= copies@.len(),
            decreases copies@.len() - ci,
        {
            let (key, region) = copies[ci];
            let _ = self.evict_in(&key, region);
            ci = ci + 1;
        }
    }

    /// Whether a crossing of the owner waits or runs.
    pub(crate) fn replicating(
        &self,
        client: ClientId,
        owner: OwnerId,
        entry: Option<(u8, u32, GroupId)>,
    ) -> bool
        requires
            self.inv(),
    {
        let mut gi: usize = 0;
        while gi < self.groups.len()
            invariant
                self.inv(),
                0 <= gi <= self.groups.keys_spec().len(),
            decreases self.groups.keys_spec().len() - gi,
        {
            if self.groups.key_at(gi).0 == client {
                let deferred = &self.groups.val_at(gi).deferred;
                let mut di: usize = 0;
                while di < deferred.len()
                    invariant
                        0 <= di <= deferred@.len(),
                    decreases deferred@.len() - di,
                {
                    if let Deferred::Replicate {
                        owner: other,
                        class,
                        at,
                        to,
                        ..
                    } = &deferred[di].1
                    {
                        let match_entry = match entry {
                            None => true,
                            Some((ec, ea, eg)) => ec == *class && ea == *at && eg.0 == to.0,
                        };
                        if other.0 == owner.0 && match_entry {
                            return true;
                        }
                    }
                    di = di + 1;
                }
            }
            gi = gi + 1;
        }
        let mut ci: usize = 0;
        while ci < self.copies.len()
            invariant
                self.inv(),
                0 <= ci <= self.copies.keys_spec().len(),
            decreases self.copies.keys_spec().len() - ci,
        {
            if self.copies.key_at(ci).0.0 == client {
                let list = self.copies.val_at(ci);
                let mut cj: usize = 0;
                while cj < list.len()
                    invariant
                        0 <= cj <= list@.len(),
                    decreases list@.len() - cj,
                {
                    if let Target::Memory {
                        owner: other,
                        class,
                        at,
                        group,
                        ..
                    } = list[cj].to
                    {
                        let match_entry = match entry {
                            None => true,
                            Some((ec, ea, eg)) => ec == class && ea == at && eg.0 == group.0,
                        };
                        if other.0 == owner.0 && match_entry {
                            return true;
                        }
                    }
                    cj = cj + 1;
                }
            }
            ci = ci + 1;
        }
        false
    }

    /// What the pool holds on each of its tiers (device, then host).
    pub fn holdings(&self) -> Vec<(Medium, Vec<Key>, u64)>
        requires
            self.inv(),
    {
        let mut block_regions: Vec<u8> = Vec::new();
        let mut gi: usize = 0;
        while gi < self.groups.len()
            invariant
                self.inv(),
                0 <= gi <= self.groups.keys_spec().len(),
            decreases self.groups.keys_spec().len() - gi,
        {
            let grp = self.groups.val_at(gi);
            let mut ci: usize = 0;
            while ci < grp.regions.len()
                invariant
                    0 <= ci <= grp.regions@.len(),
                decreases grp.regions@.len() - ci,
            {
                let rlist = &grp.regions[ci];
                let mut rj: usize = 0;
                while rj < rlist.len()
                    invariant
                        0 <= rj <= rlist@.len(),
                    decreases rlist@.len() - rj,
                {
                    if !contains_u8(block_regions.as_slice(), rlist[rj]) {
                        block_regions.push(rlist[rj]);
                    }
                    rj = rj + 1;
                }
                ci = ci + 1;
            }
            gi = gi + 1;
        }

        let tiers: [Medium; 2] = [Medium::Device, Medium::Host];
        let mut out: Vec<(Medium, Vec<Key>, u64)> = Vec::with_capacity(2);
        let mut ti: usize = 0;
        while ti < 2
            invariant
                self.inv(),
                0 <= ti <= 2,
            decreases 2 - ti,
        {
            let tier = tiers[ti];
            let mut capacity: u64 = 0;
            let mut ri: usize = 0;
            while ri < self.regions.len()
                invariant
                    self.inv(),
                    0 <= ri <= self.regions@.len(),
                decreases self.regions@.len() - ri,
            {
                let holds = medium_eq(tier, Medium::Host)
                    || contains_u8(block_regions.as_slice(), ri as u8);
                if medium_eq(self.regions[ri].tier, tier)
                    && !self.regions[ri].is_closed()
                    && holds
                {
                    capacity = sat_add_u64(capacity, self.regions[ri].units() as u64);
                }
                ri = ri + 1;
            }

            // The keys are listed in their cache order.
            let mut keys: Vec<Key> = Vec::new();
            let mut ki: usize = 0;
            while ki < self.cache.len()
                invariant
                    self.inv(),
                    0 <= ki <= self.cache.keys_spec().len(),
                decreases self.cache.keys_spec().len() - ki,
            {
                let key = *self.cache.key_at(ki);
                let entry = self.cache.val_at(ki);
                let include = if medium_eq(tier, Medium::Device) {
                    let mut any = false;
                    let mut d: usize = 0;
                    while d < entry.device.len()
                        invariant
                            0 <= d <= entry.device@.len(),
                        decreases entry.device@.len() - d,
                    {
                        if entry.device[d].1.is_none() {
                            any = true;
                            break;
                        }
                        d = d + 1;
                    }
                    any
                } else {
                    match entry.host {
                        Some((_, None, _)) => true,
                        _ => false,
                    }
                };
                if include {
                    keys.push(key);
                }
                ki = ki + 1;
            }
            out.push((tier, keys, capacity));
            ti = ti + 1;
        }
        out
    }

    /// Whether a copy of the session `client` makes the block it writes private.
    pub(crate) fn live(&self, client: ClientId, copy: &Copy) -> bool
        requires
            self.struct_inv(),
    {
        self.target_exists(client, &copy.to) && !written_in_place(copy)
    }

    /// Whether what a copy writes for still exists.
    fn target_exists(&self, client: ClientId, target: &Target) -> bool
        requires
            self.struct_inv(),
    {
        match *target {
            Target::Owner { owner, .. }
            | Target::Slot { owner }
            | Target::Import { owner, .. }
            | Target::Memory { owner, .. } => self.owners_find(client, owner).is_some(),
            Target::Entry { .. } => true,
        }
    }

    /// By a scan of every holder: per `BlockId`, the cached key and owning ref count.
    fn holders(&self) -> (Vec<Option<Key>>, Vec<u32>)
        requires
            self.struct_inv(),
    {
        let n = self.blocks.len();
        let mut cached: Vec<Option<Key>> = Vec::with_capacity(n);
        let mut owned: Vec<u32> = Vec::with_capacity(n);
        let mut z: usize = 0;
        while z < n
            invariant
                0 <= z <= n,
                cached@.len() == z,
                owned@.len() == z,
            decreases n - z,
        {
            cached.push(None);
            owned.push(0);
            z = z + 1;
        }

        let mut ci: usize = 0;
        while ci < self.cache.len()
            invariant
                self.struct_inv(),
                cached@.len() == n,
                0 <= ci <= self.cache.keys_spec().len(),
            decreases self.cache.keys_spec().len() - ci,
        {
            let key = *self.cache.key_at(ci);
            let entry = self.cache.val_at(ci);
            let mut di: usize = 0;
            while di < entry.device.len()
                invariant
                    cached@.len() == n,
                    0 <= di <= entry.device@.len(),
                decreases entry.device@.len() - di,
            {
                let bid = entry.device[di].0;
                if bid < cached.len() {
                    cached[bid] = Some(key);
                }
                di = di + 1;
            }
            if let Some((hid, _, _)) = entry.host {
                if hid < cached.len() {
                    cached[hid] = Some(key);
                }
            }
            ci = ci + 1;
        }

        let mut oi: usize = 0;
        while oi < self.owners.len()
            invariant
                self.struct_inv(),
                owned@.len() == n,
                0 <= oi <= self.owners.keys_spec().len(),
            decreases self.owners.keys_spec().len() - oi,
        {
            let owner = self.owners.val_at(oi);
            if owner.slot < owned.len() {
                owned[owner.slot] = sat_add_u32(owned[owner.slot], 1);
            }
            let mut ti: usize = 0;
            while ti < owner.tables.len()
                invariant
                    owned@.len() == n,
                    0 <= ti <= owner.tables@.len(),
                decreases owner.tables@.len() - ti,
            {
                let table = &owner.tables[ti];
                let mut tj: usize = 0;
                while tj < table.len()
                    invariant
                        owned@.len() == n,
                        0 <= tj <= table@.len(),
                    decreases table@.len() - tj,
                {
                    if let Held::Private(bid) = table[tj].1 {
                        if bid < owned.len() {
                            owned[bid] = sat_add_u32(owned[bid], 1);
                        }
                    }
                    tj = tj + 1;
                }
                ti = ti + 1;
            }
            oi = oi + 1;
        }

        let mut gi: usize = 0;
        while gi < self.groups.len()
            invariant
                self.struct_inv(),
                owned@.len() == n,
                0 <= gi <= self.groups.keys_spec().len(),
            decreases self.groups.keys_spec().len() - gi,
        {
            let deferred = &self.groups.val_at(gi).deferred;
            let mut di: usize = 0;
            while di < deferred.len()
                invariant
                    owned@.len() == n,
                    0 <= di <= deferred@.len(),
                decreases deferred@.len() - di,
            {
                if let Deferred::Commit { block, .. } = &deferred[di].1 {
                    let bid = *block;
                    if bid < owned.len() {
                        owned[bid] = sat_add_u32(owned[bid], 1);
                    }
                }
                di = di + 1;
            }
            gi = gi + 1;
        }

        let mut cpi: usize = 0;
        while cpi < self.copies.len()
            invariant
                self.struct_inv(),
                owned@.len() == n,
                0 <= cpi <= self.copies.keys_spec().len(),
            decreases self.copies.keys_spec().len() - cpi,
        {
            let client = self.copies.key_at(cpi).0.0;
            let list = self.copies.val_at(cpi);
            let mut cpj: usize = 0;
            while cpj < list.len()
                invariant
                    self.struct_inv(),
                    owned@.len() == n,
                    0 <= cpj <= list@.len(),
                decreases list@.len() - cpj,
            {
                if self.live(client, &list[cpj]) {
                    let bid = list[cpj].write;
                    if bid < owned.len() {
                        owned[bid] = sat_add_u32(owned[bid], 1);
                    }
                }
                cpj = cpj + 1;
            }
            cpi = cpi + 1;
        }

        (cached, owned)
    }

    /// Accumulates all references from `self.cache` into `counts`.
    #[allow(unused_variables)]
    fn count_cache(
        &self,
        counts: &mut Vec<u32>,
        base: Ghost<spec_fn(BlockId) -> nat>,
    ) -> (res: Result<(), String>)
        requires
            self.struct_inv(),
            counts_match(old(counts)@, base@),
        ensures
            match res {
                Ok(()) => {
                    &&& final(counts)@.len() == old(counts)@.len()
                    &&& counts_match(
                        final(counts)@,
                        |bid: BlockId| {
                            base@(bid) + seq_sum(self.cache.vals_spec(), super::f_entry_refs(bid))
                        },
                    )
                },
                Err(_) => true,
            },
    {
        proof {
            self.cache.lemma_wf_lens();
            let f0 = |bid: BlockId| {
                base@(bid) + seq_sum(self.cache.vals_spec().subrange(0, 0), super::f_entry_refs(bid))
            };
            assert forall|bid: BlockId| #[trigger] base@(bid) == f0(bid) by {
                assert(self.cache.vals_spec().subrange(0, 0) =~= Seq::<super::Entry>::empty());
            };
            lemma_counts_match_ext(counts@, base@, f0);
        }
        let mut ci: usize = 0;
        while ci < self.cache.len()
            invariant
                self.struct_inv(),
                0 <= ci <= self.cache.keys_spec().len(),
                counts@.len() == old(counts)@.len(),
                counts_match(
                    counts@,
                    |bid: BlockId| {
                        base@(bid)
                            + seq_sum(
                                self.cache.vals_spec().subrange(0, ci as int),
                                super::f_entry_refs(bid),
                            )
                    },
                ),
            decreases self.cache.keys_spec().len() - ci,
        {
            let entry = self.cache.val_at(ci);
            let ghost prefix_f = |bid: BlockId| {
                base@(bid)
                    + seq_sum(
                        self.cache.vals_spec().subrange(0, ci as int),
                        super::f_entry_refs(bid),
                    )
            };
            proof {
                let d0 = |bid: BlockId| {
                    prefix_f(bid)
                        + seq_sum(entry.device@.subrange(0, 0), super::f_device_refs(bid))
                };
                assert forall|bid: BlockId| #[trigger] prefix_f(bid) == d0(bid) by {
                    assert(entry.device@.subrange(0, 0) =~= Seq::<(BlockId, Option<u64>)>::empty());
                };
                lemma_counts_match_ext(counts@, prefix_f, d0);
            }
            let mut di: usize = 0;
            while di < entry.device.len()
                invariant
                    self.struct_inv(),
                    0 <= ci < self.cache.keys_spec().len(),
                    *entry == self.cache.vals_spec()[ci as int],
                    0 <= di <= entry.device@.len(),
                    counts@.len() == old(counts)@.len(),
                    counts_match(
                        counts@,
                        |bid: BlockId| {
                            prefix_f(bid)
                                + seq_sum(
                                    entry.device@.subrange(0, di as int),
                                    super::f_device_refs(bid),
                                )
                        },
                    ),
                decreases entry.device@.len() - di,
            {
                let bid = entry.device[di].0;
                let ghost pre_counts = counts@;
                let ghost pre_f = |b: BlockId| {
                    prefix_f(b)
                        + seq_sum(entry.device@.subrange(0, di as int), super::f_device_refs(b))
                };
                let ghost next_f = |b: BlockId| {
                    prefix_f(b)
                        + seq_sum(
                            entry.device@.subrange(0, (di + 1) as int),
                            super::f_device_refs(b),
                        )
                };
                count_inc(counts, bid)?;
                proof {
                    assert(entry.device@.subrange(0, di as int).push(entry.device@[di as int])
                        =~= entry.device@.subrange(0, (di + 1) as int));
                    assert forall|b: BlockId|
                        #[trigger] next_f(b) == pre_f(b) + (if b == bid { 1nat } else { 0nat })
                    by {
                        lemma_seq_sum_push(
                            entry.device@.subrange(0, di as int),
                            entry.device@[di as int],
                            super::f_device_refs(b),
                        );
                    };
                    lemma_counts_match_inc(pre_counts, counts@, bid, pre_f, next_f);
                }
                di = di + 1;
            }
            let ghost after_dev_f = |b: BlockId| {
                prefix_f(b) + seq_sum(entry.device@, super::f_device_refs(b))
            };
            proof {
                let d_end = |b: BlockId| {
                    prefix_f(b)
                        + seq_sum(
                            entry.device@.subrange(0, entry.device@.len() as int),
                            super::f_device_refs(b),
                        )
                };
                assert(entry.device@.subrange(0, entry.device@.len() as int) =~= entry.device@);
                lemma_counts_match_ext(counts@, d_end, after_dev_f);
            }
            let ghost next_ci_f = |b: BlockId| {
                base@(b)
                    + seq_sum(
                        self.cache.vals_spec().subrange(0, (ci + 1) as int),
                        super::f_entry_refs(b),
                    )
            };
            if let Some((hid, _, _)) = entry.host {
                let ghost pre_counts = counts@;
                count_inc(counts, hid)?;
                proof {
                    assert(self.cache.vals_spec().subrange(0, ci as int).push(*entry)
                        =~= self.cache.vals_spec().subrange(0, (ci + 1) as int));
                    assert forall|b: BlockId|
                        #[trigger] next_ci_f(b) == after_dev_f(b) + (if b == hid { 1nat } else { 0nat })
                    by {
                        lemma_seq_sum_push(
                            self.cache.vals_spec().subrange(0, ci as int),
                            *entry,
                            super::f_entry_refs(b),
                        );
                    };
                    lemma_counts_match_inc(pre_counts, counts@, hid, after_dev_f, next_ci_f);
                }
            } else {
                proof {
                    assert(self.cache.vals_spec().subrange(0, ci as int).push(*entry)
                        =~= self.cache.vals_spec().subrange(0, (ci + 1) as int));
                    assert forall|b: BlockId| #[trigger] after_dev_f(b) == next_ci_f(b) by {
                        lemma_seq_sum_push(
                            self.cache.vals_spec().subrange(0, ci as int),
                            *entry,
                            super::f_entry_refs(b),
                        );
                    };
                    lemma_counts_match_ext(counts@, after_dev_f, next_ci_f);
                }
            }
            ci = ci + 1;
        }
        proof {
            self.cache.lemma_wf_lens();
            let f_end = |b: BlockId| {
                base@(b)
                    + seq_sum(
                        self.cache.vals_spec().subrange(0, self.cache.vals_spec().len() as int),
                        super::f_entry_refs(b),
                    )
            };
            let f_full =
                |b: BlockId| base@(b) + seq_sum(self.cache.vals_spec(), super::f_entry_refs(b));
            assert(self.cache.vals_spec().subrange(0, self.cache.vals_spec().len() as int)
                =~= self.cache.vals_spec());
            lemma_counts_match_ext(counts@, f_end, f_full);
        }
        Ok(())
    }

    /// Accumulates all references from `self.owners` into `counts`.
    #[allow(unused_variables)]
    fn count_owners(
        &self,
        counts: &mut Vec<u32>,
        base: Ghost<spec_fn(BlockId) -> nat>,
    ) -> (res: Result<(), String>)
        requires
            self.struct_inv(),
            counts_match(old(counts)@, base@),
        ensures
            match res {
                Ok(()) => {
                    &&& final(counts)@.len() == old(counts)@.len()
                    &&& counts_match(
                        final(counts)@,
                        |bid: BlockId| {
                            base@(bid) + seq_sum(self.owners.vals_spec(), super::f_owner_refs(bid))
                        },
                    )
                },
                Err(_) => true,
            },
    {
        proof {
            let f0 = |bid: BlockId| {
                base@(bid)
                    + seq_sum(self.owners.vals_spec().subrange(0, 0), super::f_owner_refs(bid))
            };
            assert forall|bid: BlockId| #[trigger] base@(bid) == f0(bid) by {
                assert(self.owners.vals_spec().subrange(0, 0) =~= Seq::<super::Owner>::empty());
            };
            lemma_counts_match_ext(counts@, base@, f0);
        }
        let mut oi: usize = 0;
        while oi < self.owners.len()
            invariant
                self.struct_inv(),
                0 <= oi <= self.owners.keys_spec().len(),
                counts@.len() == old(counts)@.len(),
                counts_match(
                    counts@,
                    |bid: BlockId| {
                        base@(bid)
                            + seq_sum(
                                self.owners.vals_spec().subrange(0, oi as int),
                                super::f_owner_refs(bid),
                            )
                    },
                ),
            decreases self.owners.keys_spec().len() - oi,
        {
            let owner = self.owners.val_at(oi);
            let ghost prefix_f = |b: BlockId| {
                base@(b)
                    + seq_sum(
                        self.owners.vals_spec().subrange(0, oi as int),
                        super::f_owner_refs(b),
                    )
            };
            let ghost after_slot_f =
                |b: BlockId| prefix_f(b) + (if owner.slot == b { 1nat } else { 0nat });
            let ghost pre_slot_counts = counts@;
            count_inc(counts, owner.slot)?;
            proof {
                lemma_counts_match_inc(pre_slot_counts, counts@, owner.slot, prefix_f, after_slot_f);
                let t0 = |b: BlockId| {
                    after_slot_f(b)
                        + seq_sum(owner.tables@.subrange(0, 0), super::f_owner_table_refs(b))
                };
                assert forall|b: BlockId| #[trigger] after_slot_f(b) == t0(b) by {
                    assert(owner.tables@.subrange(0, 0) =~= Seq::<Vec<(u32, Held)>>::empty());
                };
                lemma_counts_match_ext(counts@, after_slot_f, t0);
            }
            let mut ti: usize = 0;
            while ti < owner.tables.len()
                invariant
                    self.struct_inv(),
                    0 <= oi < self.owners.keys_spec().len(),
                    *owner == self.owners.vals_spec()[oi as int],
                    0 <= ti <= owner.tables@.len(),
                    counts@.len() == old(counts)@.len(),
                    counts_match(
                        counts@,
                        |b: BlockId| {
                            after_slot_f(b)
                                + seq_sum(
                                    owner.tables@.subrange(0, ti as int),
                                    super::f_owner_table_refs(b),
                                )
                        },
                    ),
                decreases owner.tables@.len() - ti,
            {
                let table = &owner.tables[ti];
                let ghost table_base = |b: BlockId| {
                    after_slot_f(b)
                        + seq_sum(
                            owner.tables@.subrange(0, ti as int),
                            super::f_owner_table_refs(b),
                        )
                };
                proof {
                    let j0 = |b: BlockId| {
                        table_base(b) + seq_sum(table@.subrange(0, 0), super::f_held_refs(b))
                    };
                    assert forall|b: BlockId| #[trigger] table_base(b) == j0(b) by {
                        assert(table@.subrange(0, 0) =~= Seq::<(u32, Held)>::empty());
                    };
                    lemma_counts_match_ext(counts@, table_base, j0);
                }
                let mut tj: usize = 0;
                while tj < table.len()
                    invariant
                        0 <= tj <= table@.len(),
                        counts@.len() == old(counts)@.len(),
                        counts_match(
                            counts@,
                            |b: BlockId| {
                                table_base(b)
                                    + seq_sum(table@.subrange(0, tj as int), super::f_held_refs(b))
                            },
                        ),
                    decreases table@.len() - tj,
                {
                    let bid = match table[tj].1 {
                        Held::Private(b) | Held::Shared(b) => b,
                    };
                    let ghost pre_counts = counts@;
                    let ghost pre_f = |b: BlockId| {
                        table_base(b)
                            + seq_sum(table@.subrange(0, tj as int), super::f_held_refs(b))
                    };
                    let ghost next_f = |b: BlockId| {
                        table_base(b)
                            + seq_sum(table@.subrange(0, (tj + 1) as int), super::f_held_refs(b))
                    };
                    count_inc(counts, bid)?;
                    proof {
                        assert(table@.subrange(0, tj as int).push(table@[tj as int])
                            =~= table@.subrange(0, (tj + 1) as int));
                        assert forall|b: BlockId|
                            #[trigger] next_f(b) == pre_f(b) + (if b == bid { 1nat } else { 0nat })
                        by {
                            lemma_seq_sum_push(
                                table@.subrange(0, tj as int),
                                table@[tj as int],
                                super::f_held_refs(b),
                            );
                        };
                        lemma_counts_match_inc(pre_counts, counts@, bid, pre_f, next_f);
                    }
                    tj = tj + 1;
                }
                proof {
                    let j_end = |b: BlockId| {
                        table_base(b)
                            + seq_sum(
                                table@.subrange(0, table@.len() as int),
                                super::f_held_refs(b),
                            )
                    };
                    let next_ti = |b: BlockId| {
                        after_slot_f(b)
                            + seq_sum(
                                owner.tables@.subrange(0, (ti + 1) as int),
                                super::f_owner_table_refs(b),
                            )
                    };
                    assert(table@.subrange(0, table@.len() as int) =~= table@);
                    assert(owner.tables@.subrange(0, ti as int).push(*table)
                        =~= owner.tables@.subrange(0, (ti + 1) as int));
                    assert forall|b: BlockId| #[trigger] j_end(b) == next_ti(b) by {
                        lemma_seq_sum_push(
                            owner.tables@.subrange(0, ti as int),
                            *table,
                            super::f_owner_table_refs(b),
                        );
                    };
                    lemma_counts_match_ext(counts@, j_end, next_ti);
                }
                ti = ti + 1;
            }
            proof {
                let t_end = |b: BlockId| {
                    after_slot_f(b)
                        + seq_sum(
                            owner.tables@.subrange(0, owner.tables@.len() as int),
                            super::f_owner_table_refs(b),
                        )
                };
                let next_oi = |b: BlockId| {
                    base@(b)
                        + seq_sum(
                            self.owners.vals_spec().subrange(0, (oi + 1) as int),
                            super::f_owner_refs(b),
                        )
                };
                assert(owner.tables@.subrange(0, owner.tables@.len() as int) =~= owner.tables@);
                assert(self.owners.vals_spec().subrange(0, oi as int).push(*owner)
                    =~= self.owners.vals_spec().subrange(0, (oi + 1) as int));
                assert forall|b: BlockId| #[trigger] t_end(b) == next_oi(b) by {
                    lemma_seq_sum_push(
                        self.owners.vals_spec().subrange(0, oi as int),
                        *owner,
                        super::f_owner_refs(b),
                    );
                };
                lemma_counts_match_ext(counts@, t_end, next_oi);
            }
            oi = oi + 1;
        }
        proof {
            self.owners.lemma_wf_lens();
            let f_end = |b: BlockId| {
                base@(b)
                    + seq_sum(
                        self.owners.vals_spec().subrange(0, self.owners.vals_spec().len() as int),
                        super::f_owner_refs(b),
                    )
            };
            let f_full =
                |b: BlockId| base@(b) + seq_sum(self.owners.vals_spec(), super::f_owner_refs(b));
            assert(self.owners.vals_spec().subrange(0, self.owners.vals_spec().len() as int)
                =~= self.owners.vals_spec());
            lemma_counts_match_ext(counts@, f_end, f_full);
        }
        Ok(())
    }

    /// Accumulates all references from `self.groups` deferred queues into `counts`.
    #[allow(unused_variables)]
    fn count_groups(
        &self,
        counts: &mut Vec<u32>,
        base: Ghost<spec_fn(BlockId) -> nat>,
    ) -> (res: Result<(), String>)
        requires
            self.struct_inv(),
            counts_match(old(counts)@, base@),
        ensures
            match res {
                Ok(()) => {
                    &&& final(counts)@.len() == old(counts)@.len()
                    &&& counts_match(
                        final(counts)@,
                        |bid: BlockId| {
                            base@(bid) + seq_sum(self.groups.vals_spec(), super::f_group_refs(bid))
                        },
                    )
                },
                Err(_) => true,
            },
    {
        proof {
            let f0 = |bid: BlockId| {
                base@(bid)
                    + seq_sum(self.groups.vals_spec().subrange(0, 0), super::f_group_refs(bid))
            };
            assert forall|bid: BlockId| #[trigger] base@(bid) == f0(bid) by {
                assert(self.groups.vals_spec().subrange(0, 0) =~= Seq::<super::Group>::empty());
            };
            lemma_counts_match_ext(counts@, base@, f0);
        }
        let mut gi: usize = 0;
        while gi < self.groups.len()
            invariant
                self.struct_inv(),
                0 <= gi <= self.groups.keys_spec().len(),
                counts@.len() == old(counts)@.len(),
                counts_match(
                    counts@,
                    |bid: BlockId| {
                        base@(bid)
                            + seq_sum(
                                self.groups.vals_spec().subrange(0, gi as int),
                                super::f_group_refs(bid),
                            )
                    },
                ),
            decreases self.groups.keys_spec().len() - gi,
        {
            let grp = self.groups.val_at(gi);
            let deferred = &grp.deferred;
            let ghost prefix_f = |b: BlockId| {
                base@(b)
                    + seq_sum(
                        self.groups.vals_spec().subrange(0, gi as int),
                        super::f_group_refs(b),
                    )
            };
            proof {
                let d0 = |b: BlockId| {
                    prefix_f(b) + seq_sum(deferred@.subrange(0, 0), super::f_deferred_pair_refs(b))
                };
                assert forall|b: BlockId| #[trigger] prefix_f(b) == d0(b) by {
                    assert(deferred@.subrange(0, 0) =~= Seq::<(u64, Deferred)>::empty());
                };
                lemma_counts_match_ext(counts@, prefix_f, d0);
            }
            let mut di: usize = 0;
            while di < deferred.len()
                invariant
                    self.struct_inv(),
                    0 <= gi < self.groups.keys_spec().len(),
                    *grp == self.groups.vals_spec()[gi as int],
                    0 <= di <= deferred@.len(),
                    counts@.len() == old(counts)@.len(),
                    counts_match(
                        counts@,
                        |b: BlockId| {
                            prefix_f(b)
                                + seq_sum(
                                    deferred@.subrange(0, di as int),
                                    super::f_deferred_pair_refs(b),
                                )
                        },
                    ),
                decreases deferred@.len() - di,
            {
                let ghost pre_f = |b: BlockId| {
                    prefix_f(b)
                        + seq_sum(
                            deferred@.subrange(0, di as int),
                            super::f_deferred_pair_refs(b),
                        )
                };
                let ghost next_f = |b: BlockId| {
                    prefix_f(b)
                        + seq_sum(
                            deferred@.subrange(0, (di + 1) as int),
                            super::f_deferred_pair_refs(b),
                        )
                };
                match &deferred[di].1 {
                    Deferred::Release { blocks } => {
                        count_bids(counts, blocks, Ghost(pre_f))?;
                        proof {
                            let post_f =
                                |b: BlockId| pre_f(b) + super::bid_seq_count(blocks@, b);
                            assert(deferred@.subrange(0, di as int).push(deferred@[di as int])
                                =~= deferred@.subrange(0, (di + 1) as int));
                            assert forall|b: BlockId| #[trigger] post_f(b) == next_f(b) by {
                                lemma_seq_sum_push(
                                    deferred@.subrange(0, di as int),
                                    deferred@[di as int],
                                    super::f_deferred_pair_refs(b),
                                );
                            };
                            lemma_counts_match_ext(counts@, post_f, next_f);
                        }
                    }
                    Deferred::Commit { block, .. } => {
                        let bid = *block;
                        let ghost pre_counts = counts@;
                        count_inc(counts, bid)?;
                        proof {
                            assert(deferred@.subrange(0, di as int).push(deferred@[di as int])
                                =~= deferred@.subrange(0, (di + 1) as int));
                            assert forall|b: BlockId|
                                #[trigger] next_f(b) == pre_f(b) + (if b == bid { 1nat } else { 0nat })
                            by {
                                lemma_seq_sum_push(
                                    deferred@.subrange(0, di as int),
                                    deferred@[di as int],
                                    super::f_deferred_pair_refs(b),
                                );
                            };
                            lemma_counts_match_inc(pre_counts, counts@, bid, pre_f, next_f);
                        }
                    }
                    Deferred::Replicate { block, .. } => {
                        let bid = *block;
                        let ghost pre_counts = counts@;
                        count_inc(counts, bid)?;
                        proof {
                            assert(deferred@.subrange(0, di as int).push(deferred@[di as int])
                                =~= deferred@.subrange(0, (di + 1) as int));
                            assert forall|b: BlockId|
                                #[trigger] next_f(b) == pre_f(b) + (if b == bid { 1nat } else { 0nat })
                            by {
                                lemma_seq_sum_push(
                                    deferred@.subrange(0, di as int),
                                    deferred@[di as int],
                                    super::f_deferred_pair_refs(b),
                                );
                            };
                            lemma_counts_match_inc(pre_counts, counts@, bid, pre_f, next_f);
                        }
                    }
                    Deferred::Lend { .. } | Deferred::Finish { .. } => {
                        proof {
                            assert(deferred@.subrange(0, di as int).push(deferred@[di as int])
                                =~= deferred@.subrange(0, (di + 1) as int));
                            assert forall|b: BlockId| #[trigger] pre_f(b) == next_f(b) by {
                                lemma_seq_sum_push(
                                    deferred@.subrange(0, di as int),
                                    deferred@[di as int],
                                    super::f_deferred_pair_refs(b),
                                );
                            };
                            lemma_counts_match_ext(counts@, pre_f, next_f);
                        }
                    }
                }
                di = di + 1;
            }
            proof {
                let d_end = |b: BlockId| {
                    prefix_f(b)
                        + seq_sum(
                            deferred@.subrange(0, deferred@.len() as int),
                            super::f_deferred_pair_refs(b),
                        )
                };
                let next_gi = |b: BlockId| {
                    base@(b)
                        + seq_sum(
                            self.groups.vals_spec().subrange(0, (gi + 1) as int),
                            super::f_group_refs(b),
                        )
                };
                assert(deferred@.subrange(0, deferred@.len() as int) =~= deferred@);
                assert(self.groups.vals_spec().subrange(0, gi as int).push(*grp)
                    =~= self.groups.vals_spec().subrange(0, (gi + 1) as int));
                assert forall|b: BlockId| #[trigger] d_end(b) == next_gi(b) by {
                    lemma_seq_sum_push(
                        self.groups.vals_spec().subrange(0, gi as int),
                        *grp,
                        super::f_group_refs(b),
                    );
                };
                lemma_counts_match_ext(counts@, d_end, next_gi);
            }
            gi = gi + 1;
        }
        proof {
            self.groups.lemma_wf_lens();
            let f_end = |b: BlockId| {
                base@(b)
                    + seq_sum(
                        self.groups.vals_spec().subrange(0, self.groups.vals_spec().len() as int),
                        super::f_group_refs(b),
                    )
            };
            let f_full =
                |b: BlockId| base@(b) + seq_sum(self.groups.vals_spec(), super::f_group_refs(b));
            assert(self.groups.vals_spec().subrange(0, self.groups.vals_spec().len() as int)
                =~= self.groups.vals_spec());
            lemma_counts_match_ext(counts@, f_end, f_full);
        }
        Ok(())
    }

    /// Accumulates all references from `self.holds` into `counts`.
    #[allow(unused_variables)]
    fn count_holds(
        &self,
        counts: &mut Vec<u32>,
        base: Ghost<spec_fn(BlockId) -> nat>,
    ) -> (res: Result<(), String>)
        requires
            self.struct_inv(),
            counts_match(old(counts)@, base@),
        ensures
            match res {
                Ok(()) => {
                    &&& final(counts)@.len() == old(counts)@.len()
                    &&& counts_match(
                        final(counts)@,
                        |bid: BlockId| {
                            base@(bid)
                                + seq_sum(self.holds.vals_spec(), super::f_vec_bid_refs(bid))
                        },
                    )
                },
                Err(_) => true,
            },
    {
        proof {
            let f0 = |bid: BlockId| {
                base@(bid)
                    + seq_sum(self.holds.vals_spec().subrange(0, 0), super::f_vec_bid_refs(bid))
            };
            assert forall|bid: BlockId| #[trigger] base@(bid) == f0(bid) by {
                assert(self.holds.vals_spec().subrange(0, 0) =~= Seq::<Vec<BlockId>>::empty());
            };
            lemma_counts_match_ext(counts@, base@, f0);
        }
        let mut hi: usize = 0;
        while hi < self.holds.len()
            invariant
                self.struct_inv(),
                0 <= hi <= self.holds.keys_spec().len(),
                counts@.len() == old(counts)@.len(),
                counts_match(
                    counts@,
                    |bid: BlockId| {
                        base@(bid)
                            + seq_sum(
                                self.holds.vals_spec().subrange(0, hi as int),
                                super::f_vec_bid_refs(bid),
                            )
                    },
                ),
            decreases self.holds.keys_spec().len() - hi,
        {
            let blks = self.holds.val_at(hi);
            let ghost pre_f = |b: BlockId| {
                base@(b)
                    + seq_sum(
                        self.holds.vals_spec().subrange(0, hi as int),
                        super::f_vec_bid_refs(b),
                    )
            };
            count_bids(counts, blks, Ghost(pre_f))?;
            proof {
                let post_f = |b: BlockId| pre_f(b) + super::bid_seq_count(blks@, b);
                let next_f = |b: BlockId| {
                    base@(b)
                        + seq_sum(
                            self.holds.vals_spec().subrange(0, (hi + 1) as int),
                            super::f_vec_bid_refs(b),
                        )
                };
                assert(self.holds.vals_spec().subrange(0, hi as int).push(*blks)
                    =~= self.holds.vals_spec().subrange(0, (hi + 1) as int));
                assert forall|b: BlockId| #[trigger] post_f(b) == next_f(b) by {
                    lemma_seq_sum_push(
                        self.holds.vals_spec().subrange(0, hi as int),
                        *blks,
                        super::f_vec_bid_refs(b),
                    );
                };
                lemma_counts_match_ext(counts@, post_f, next_f);
            }
            hi = hi + 1;
        }
        proof {
            self.holds.lemma_wf_lens();
            let f_end = |b: BlockId| {
                base@(b)
                    + seq_sum(
                        self.holds.vals_spec().subrange(0, self.holds.vals_spec().len() as int),
                        super::f_vec_bid_refs(b),
                    )
            };
            let f_full =
                |b: BlockId| base@(b) + seq_sum(self.holds.vals_spec(), super::f_vec_bid_refs(b));
            assert(self.holds.vals_spec().subrange(0, self.holds.vals_spec().len() as int)
                =~= self.holds.vals_spec());
            lemma_counts_match_ext(counts@, f_end, f_full);
        }
        Ok(())
    }

    /// Accumulates all references from `self.borrows` into `counts`.
    #[allow(unused_variables)]
    fn count_borrows(
        &self,
        counts: &mut Vec<u32>,
        base: Ghost<spec_fn(BlockId) -> nat>,
    ) -> (res: Result<(), String>)
        requires
            self.struct_inv(),
            counts_match(old(counts)@, base@),
        ensures
            match res {
                Ok(()) => {
                    &&& final(counts)@.len() == old(counts)@.len()
                    &&& counts_match(
                        final(counts)@,
                        |bid: BlockId| {
                            base@(bid)
                                + seq_sum(self.borrows.vals_spec(), super::f_vec_bid_refs(bid))
                        },
                    )
                },
                Err(_) => true,
            },
    {
        proof {
            let f0 = |bid: BlockId| {
                base@(bid)
                    + seq_sum(self.borrows.vals_spec().subrange(0, 0), super::f_vec_bid_refs(bid))
            };
            assert forall|bid: BlockId| #[trigger] base@(bid) == f0(bid) by {
                assert(self.borrows.vals_spec().subrange(0, 0) =~= Seq::<Vec<BlockId>>::empty());
            };
            lemma_counts_match_ext(counts@, base@, f0);
        }
        let mut bi: usize = 0;
        while bi < self.borrows.len()
            invariant
                self.struct_inv(),
                0 <= bi <= self.borrows.keys_spec().len(),
                counts@.len() == old(counts)@.len(),
                counts_match(
                    counts@,
                    |bid: BlockId| {
                        base@(bid)
                            + seq_sum(
                                self.borrows.vals_spec().subrange(0, bi as int),
                                super::f_vec_bid_refs(bid),
                            )
                    },
                ),
            decreases self.borrows.keys_spec().len() - bi,
        {
            let blks = self.borrows.val_at(bi);
            let ghost pre_f = |b: BlockId| {
                base@(b)
                    + seq_sum(
                        self.borrows.vals_spec().subrange(0, bi as int),
                        super::f_vec_bid_refs(b),
                    )
            };
            count_bids(counts, blks, Ghost(pre_f))?;
            proof {
                let post_f = |b: BlockId| pre_f(b) + super::bid_seq_count(blks@, b);
                let next_f = |b: BlockId| {
                    base@(b)
                        + seq_sum(
                            self.borrows.vals_spec().subrange(0, (bi + 1) as int),
                            super::f_vec_bid_refs(b),
                        )
                };
                assert(self.borrows.vals_spec().subrange(0, bi as int).push(*blks)
                    =~= self.borrows.vals_spec().subrange(0, (bi + 1) as int));
                assert forall|b: BlockId| #[trigger] post_f(b) == next_f(b) by {
                    lemma_seq_sum_push(
                        self.borrows.vals_spec().subrange(0, bi as int),
                        *blks,
                        super::f_vec_bid_refs(b),
                    );
                };
                lemma_counts_match_ext(counts@, post_f, next_f);
            }
            bi = bi + 1;
        }
        proof {
            self.borrows.lemma_wf_lens();
            let f_end = |b: BlockId| {
                base@(b)
                    + seq_sum(
                        self.borrows.vals_spec().subrange(0, self.borrows.vals_spec().len() as int),
                        super::f_vec_bid_refs(b),
                    )
            };
            let f_full =
                |b: BlockId| base@(b) + seq_sum(self.borrows.vals_spec(), super::f_vec_bid_refs(b));
            assert(self.borrows.vals_spec().subrange(0, self.borrows.vals_spec().len() as int)
                =~= self.borrows.vals_spec());
            lemma_counts_match_ext(counts@, f_end, f_full);
        }
        Ok(())
    }

    /// Accumulates all references from `self.placing` into `counts`.
    #[allow(unused_variables)]
    fn count_placing(
        &self,
        counts: &mut Vec<u32>,
        base: Ghost<spec_fn(BlockId) -> nat>,
    ) -> (res: Result<(), String>)
        requires
            self.struct_inv(),
            counts_match(old(counts)@, base@),
        ensures
            match res {
                Ok(()) => {
                    &&& final(counts)@.len() == old(counts)@.len()
                    &&& counts_match(
                        final(counts)@,
                        |bid: BlockId| {
                            base@(bid)
                                + seq_sum(self.placing.vals_spec(), super::f_placing_refs(bid))
                        },
                    )
                },
                Err(_) => true,
            },
    {
        proof {
            let f0 = |bid: BlockId| {
                base@(bid)
                    + seq_sum(self.placing.vals_spec().subrange(0, 0), super::f_placing_refs(bid))
            };
            assert forall|bid: BlockId| #[trigger] base@(bid) == f0(bid) by {
                assert(self.placing.vals_spec().subrange(0, 0) =~= Seq::<super::pages::Placing>::empty());
            };
            lemma_counts_match_ext(counts@, base@, f0);
        }
        let mut pi: usize = 0;
        while pi < self.placing.len()
            invariant
                self.struct_inv(),
                0 <= pi <= self.placing.keys_spec().len(),
                counts@.len() == old(counts)@.len(),
                counts_match(
                    counts@,
                    |bid: BlockId| {
                        base@(bid)
                            + seq_sum(
                                self.placing.vals_spec().subrange(0, pi as int),
                                super::f_placing_refs(bid),
                            )
                    },
                ),
            decreases self.placing.keys_spec().len() - pi,
        {
            let p = self.placing.val_at(pi);
            let listed = &p.blocks;
            let ghost prefix_f = |b: BlockId| {
                base@(b)
                    + seq_sum(
                        self.placing.vals_spec().subrange(0, pi as int),
                        super::f_placing_refs(b),
                    )
            };
            proof {
                let j0 = |b: BlockId| {
                    prefix_f(b) + seq_sum(listed@.subrange(0, 0), super::f_placing_block_refs(b))
                };
                assert forall|b: BlockId| #[trigger] prefix_f(b) == j0(b) by {
                    assert(listed@.subrange(0, 0) =~= Seq::<(BlockId, u8, u32, u32)>::empty());
                };
                lemma_counts_match_ext(counts@, prefix_f, j0);
            }
            let mut pj: usize = 0;
            while pj < listed.len()
                invariant
                    0 <= pj <= listed@.len(),
                    counts@.len() == old(counts)@.len(),
                    counts_match(
                        counts@,
                        |b: BlockId| {
                            prefix_f(b)
                                + seq_sum(
                                    listed@.subrange(0, pj as int),
                                    super::f_placing_block_refs(b),
                                )
                        },
                    ),
                decreases listed@.len() - pj,
            {
                let bid = listed[pj].0;
                let ghost pre_counts = counts@;
                let ghost pre_f = |b: BlockId| {
                    prefix_f(b)
                        + seq_sum(listed@.subrange(0, pj as int), super::f_placing_block_refs(b))
                };
                let ghost next_f = |b: BlockId| {
                    prefix_f(b)
                        + seq_sum(
                            listed@.subrange(0, (pj + 1) as int),
                            super::f_placing_block_refs(b),
                        )
                };
                count_inc(counts, bid)?;
                proof {
                    assert(listed@.subrange(0, pj as int).push(listed@[pj as int])
                        =~= listed@.subrange(0, (pj + 1) as int));
                    assert forall|b: BlockId|
                        #[trigger] next_f(b) == pre_f(b) + (if b == bid { 1nat } else { 0nat })
                    by {
                        lemma_seq_sum_push(
                            listed@.subrange(0, pj as int),
                            listed@[pj as int],
                            super::f_placing_block_refs(b),
                        );
                    };
                    lemma_counts_match_inc(pre_counts, counts@, bid, pre_f, next_f);
                }
                pj = pj + 1;
            }
            proof {
                let j_end = |b: BlockId| {
                    prefix_f(b)
                        + seq_sum(
                            listed@.subrange(0, listed@.len() as int),
                            super::f_placing_block_refs(b),
                        )
                };
                let next_pi = |b: BlockId| {
                    base@(b)
                        + seq_sum(
                            self.placing.vals_spec().subrange(0, (pi + 1) as int),
                            super::f_placing_refs(b),
                        )
                };
                assert(listed@.subrange(0, listed@.len() as int) =~= listed@);
                assert(self.placing.vals_spec().subrange(0, pi as int).push(*p)
                    =~= self.placing.vals_spec().subrange(0, (pi + 1) as int));
                assert forall|b: BlockId| #[trigger] j_end(b) == next_pi(b) by {
                    lemma_seq_sum_push(
                        self.placing.vals_spec().subrange(0, pi as int),
                        *p,
                        super::f_placing_refs(b),
                    );
                };
                lemma_counts_match_ext(counts@, j_end, next_pi);
            }
            pi = pi + 1;
        }
        proof {
            self.placing.lemma_wf_lens();
            let f_end = |b: BlockId| {
                base@(b)
                    + seq_sum(
                        self.placing.vals_spec().subrange(0, self.placing.vals_spec().len() as int),
                        super::f_placing_refs(b),
                    )
            };
            let f_full =
                |b: BlockId| base@(b) + seq_sum(self.placing.vals_spec(), super::f_placing_refs(b));
            assert(self.placing.vals_spec().subrange(0, self.placing.vals_spec().len() as int)
                =~= self.placing.vals_spec());
            lemma_counts_match_ext(counts@, f_end, f_full);
        }
        Ok(())
    }

    /// Accumulates all references from `self.copies` into `counts`.
    #[allow(unused_variables)]
    fn count_copies(
        &self,
        counts: &mut Vec<u32>,
        base: Ghost<spec_fn(BlockId) -> nat>,
    ) -> (res: Result<(), String>)
        requires
            self.struct_inv(),
            counts_match(old(counts)@, base@),
        ensures
            match res {
                Ok(()) => {
                    &&& final(counts)@.len() == old(counts)@.len()
                    &&& counts_match(
                        final(counts)@,
                        |bid: BlockId| {
                            base@(bid)
                                + seq_sum(self.copies.vals_spec(), super::f_copy_list_refs(bid))
                        },
                    )
                },
                Err(_) => true,
            },
    {
        proof {
            let f0 = |bid: BlockId| {
                base@(bid)
                    + seq_sum(self.copies.vals_spec().subrange(0, 0), super::f_copy_list_refs(bid))
            };
            assert forall|bid: BlockId| #[trigger] base@(bid) == f0(bid) by {
                assert(self.copies.vals_spec().subrange(0, 0) =~= Seq::<Vec<Copy>>::empty());
            };
            lemma_counts_match_ext(counts@, base@, f0);
        }
        let mut cpi: usize = 0;
        while cpi < self.copies.len()
            invariant
                self.struct_inv(),
                0 <= cpi <= self.copies.keys_spec().len(),
                counts@.len() == old(counts)@.len(),
                counts_match(
                    counts@,
                    |bid: BlockId| {
                        base@(bid)
                            + seq_sum(
                                self.copies.vals_spec().subrange(0, cpi as int),
                                super::f_copy_list_refs(bid),
                            )
                    },
                ),
            decreases self.copies.keys_spec().len() - cpi,
        {
            let list = self.copies.val_at(cpi);
            let ghost prefix_f = |b: BlockId| {
                base@(b)
                    + seq_sum(
                        self.copies.vals_spec().subrange(0, cpi as int),
                        super::f_copy_list_refs(b),
                    )
            };
            proof {
                let j0 = |b: BlockId| {
                    prefix_f(b) + seq_sum(list@.subrange(0, 0), super::f_copy_refs(b))
                };
                assert forall|b: BlockId| #[trigger] prefix_f(b) == j0(b) by {
                    assert(list@.subrange(0, 0) =~= Seq::<Copy>::empty());
                };
                lemma_counts_match_ext(counts@, prefix_f, j0);
            }
            let mut cpj: usize = 0;
            while cpj < list.len()
                invariant
                    0 <= cpj <= list@.len(),
                    counts@.len() == old(counts)@.len(),
                    counts_match(
                        counts@,
                        |b: BlockId| {
                            prefix_f(b)
                                + seq_sum(list@.subrange(0, cpj as int), super::f_copy_refs(b))
                        },
                    ),
                decreases list@.len() - cpj,
            {
                let cp = &list[cpj];
                let ghost pre_f = |b: BlockId| {
                    prefix_f(b) + seq_sum(list@.subrange(0, cpj as int), super::f_copy_refs(b))
                };
                count_bids(counts, &cp.reads, Ghost(pre_f))?;
                let ghost after_reads_f =
                    |b: BlockId| pre_f(b) + super::bid_seq_count(cp.reads@, b);
                let ghost pre_write_counts = counts@;
                let ghost next_f = |b: BlockId| {
                    prefix_f(b)
                        + seq_sum(list@.subrange(0, (cpj + 1) as int), super::f_copy_refs(b))
                };
                count_inc(counts, cp.write)?;
                proof {
                    assert(list@.subrange(0, cpj as int).push(*cp)
                        =~= list@.subrange(0, (cpj + 1) as int));
                    assert forall|b: BlockId|
                        #[trigger] next_f(b)
                            == after_reads_f(b) + (if b == cp.write { 1nat } else { 0nat })
                    by {
                        lemma_seq_sum_push(
                            list@.subrange(0, cpj as int),
                            *cp,
                            super::f_copy_refs(b),
                        );
                    };
                    lemma_counts_match_inc(pre_write_counts, counts@, cp.write, after_reads_f, next_f);
                }
                cpj = cpj + 1;
            }
            proof {
                let j_end = |b: BlockId| {
                    prefix_f(b)
                        + seq_sum(list@.subrange(0, list@.len() as int), super::f_copy_refs(b))
                };
                let next_cpi = |b: BlockId| {
                    base@(b)
                        + seq_sum(
                            self.copies.vals_spec().subrange(0, (cpi + 1) as int),
                            super::f_copy_list_refs(b),
                        )
                };
                assert(list@.subrange(0, list@.len() as int) =~= list@);
                assert(self.copies.vals_spec().subrange(0, cpi as int).push(*list)
                    =~= self.copies.vals_spec().subrange(0, (cpi + 1) as int));
                assert forall|b: BlockId| #[trigger] j_end(b) == next_cpi(b) by {
                    lemma_seq_sum_push(
                        self.copies.vals_spec().subrange(0, cpi as int),
                        *list,
                        super::f_copy_list_refs(b),
                    );
                };
                lemma_counts_match_ext(counts@, j_end, next_cpi);
            }
            cpi = cpi + 1;
        }
        proof {
            self.copies.lemma_wf_lens();
            let f_end = |b: BlockId| {
                base@(b)
                    + seq_sum(
                        self.copies.vals_spec().subrange(0, self.copies.vals_spec().len() as int),
                        super::f_copy_list_refs(b),
                    )
            };
            let f_full = |b: BlockId| {
                base@(b) + seq_sum(self.copies.vals_spec(), super::f_copy_list_refs(b))
            };
            assert(self.copies.vals_spec().subrange(0, self.copies.vals_spec().len() as int)
                =~= self.copies.vals_spec());
            lemma_counts_match_ext(counts@, f_end, f_full);
        }
        Ok(())
    }

    /// Counts every block's holders afresh across all 7 tables and every region's free units
    /// (used when restoring an image). Fails if any live block has zero holders, any freed slot
    /// is held, or any holder references an out-of-bounds block id.
    pub(crate) fn recount(&mut self) -> (res: Result<(), String>)
        requires
            old(self).struct_inv(),
            super::ghost_held_empty_map(old(self).ghost_held@),
        ensures
            match res {
                Ok(()) => {
                    &&& final(self).safe_inv()
                    &&& super::image::same_state(*old(self), *final(self))
                    &&& super::keeps_outputs(*old(self), *final(self))
                    &&& final(self).now == old(self).now
                    &&& final(self).regions@.len() == old(self).regions@.len()
                },
                Err(_) => true,
            },
    {
        self.recount_all_regions();
        let (cached, owned) = self.holders();
        let n = self.blocks.len();
        let mut counts: Vec<u32> = Vec::with_capacity(n);
        let mut z: usize = 0;
        while z < n
            invariant
                0 <= z <= n,
                counts@.len() == z,
                forall|j: int| 0 <= j < z ==> counts@[j] == 0u32,
            decreases n - z,
        {
            counts.push(0);
            z = z + 1;
        }
        let ghost f0 = |_b: BlockId| 0nat;
        proof {
            assert forall|bid: BlockId| #[trigger] count_matches_at(counts@, f0, bid) by {};
        }
        self.count_cache(&mut counts, Ghost(f0))?;
        let ghost f1 = |b: BlockId| f0(b) + seq_sum(self.cache.vals_spec(), super::f_entry_refs(b));
        self.count_owners(&mut counts, Ghost(f1))?;
        let ghost f2 = |b: BlockId| f1(b) + seq_sum(self.owners.vals_spec(), super::f_owner_refs(b));
        self.count_groups(&mut counts, Ghost(f2))?;
        let ghost f3 = |b: BlockId| f2(b) + seq_sum(self.groups.vals_spec(), super::f_group_refs(b));
        self.count_holds(&mut counts, Ghost(f3))?;
        let ghost f4 =
            |b: BlockId| f3(b) + seq_sum(self.holds.vals_spec(), super::f_vec_bid_refs(b));
        self.count_borrows(&mut counts, Ghost(f4))?;
        let ghost f5 =
            |b: BlockId| f4(b) + seq_sum(self.borrows.vals_spec(), super::f_vec_bid_refs(b));
        self.count_placing(&mut counts, Ghost(f5))?;
        let ghost f6 =
            |b: BlockId| f5(b) + seq_sum(self.placing.vals_spec(), super::f_placing_refs(b));
        self.count_copies(&mut counts, Ghost(f6))?;
        let ghost f7 =
            |b: BlockId| f6(b) + seq_sum(self.copies.vals_spec(), super::f_copy_list_refs(b));
        let ghost total_f = |b: BlockId| {
            super::holder_refs_fields(
                self.cache.vals_spec(),
                self.owners.vals_spec(),
                self.groups.vals_spec(),
                self.holds.vals_spec(),
                self.borrows.vals_spec(),
                self.placing.vals_spec(),
                self.copies.vals_spec(),
                b,
            )
        };
        proof {
            lemma_counts_match_ext(counts@, f7, total_f);
        }

        let mut bid: usize = 0;
        while bid < n
            invariant
                self.struct_inv(),
                self.ghost_held@ == old(self).ghost_held@,
                super::ghost_held_empty_map(self.ghost_held@),
                self.cache == old(self).cache,
                self.owners == old(self).owners,
                self.groups == old(self).groups,
                self.holds == old(self).holds,
                self.borrows == old(self).borrows,
                self.placing == old(self).placing,
                self.copies == old(self).copies,
                self.blocks@.len() == n,
                counts@.len() == n,
                counts_match(counts@, total_f),
                forall|b: BlockId| #[trigger] total_f(b) == super::holder_refs_fields(
                    self.cache.vals_spec(),
                    self.owners.vals_spec(),
                    self.groups.vals_spec(),
                    self.holds.vals_spec(),
                    self.borrows.vals_spec(),
                    self.placing.vals_spec(),
                    self.copies.vals_spec(),
                    b,
                ),
                super::image::same_state(*old(self), *self),
                super::keeps_outputs(*old(self), *self),
                self.now == old(self).now,
                self.regions@.len() == old(self).regions@.len(),
                0 <= bid <= n,
                forall|b: BlockId|
                    (b as int) < bid ==> #[trigger] super::block_refs_ok_fields(
                        self.blocks@,
                        self.ghost_held@,
                        self.cache.vals_spec(),
                        self.owners.vals_spec(),
                        self.groups.vals_spec(),
                        self.holds.vals_spec(),
                        self.borrows.vals_spec(),
                        self.placing.vals_spec(),
                        self.copies.vals_spec(),
                        b,
                    ),
            decreases n - bid,
        {
            let cnt = counts[bid];
            if self.blocks[bid].is_some() {
                if cnt == 0 {
                    return Err("the image holds a block with no holder".to_owned());
                }
                let c = if bid < cached.len() { cached[bid] } else { None };
                let o = if bid < owned.len() { owned[bid] } else { 0 };
                let ghost pre_blocks = self.blocks@;
                self.set_block_cached(bid, c);
                self.set_block_owned(bid, o);
                self.set_block_refs(bid, cnt);
                proof {
                    assert(count_matches_at(counts@, total_f, bid));
                    assert(super::held_at(self.ghost_held@, bid) == 0);
                    assert(super::block_refs_ok_fields(
                        self.blocks@,
                        self.ghost_held@,
                        self.cache.vals_spec(),
                        self.owners.vals_spec(),
                        self.groups.vals_spec(),
                        self.holds.vals_spec(),
                        self.borrows.vals_spec(),
                        self.placing.vals_spec(),
                        self.copies.vals_spec(),
                        bid,
                    ));
                    assert forall|b: BlockId| (b as int) < bid implies #[trigger] super::block_refs_ok_fields(
                        self.blocks@,
                        self.ghost_held@,
                        self.cache.vals_spec(),
                        self.owners.vals_spec(),
                        self.groups.vals_spec(),
                        self.holds.vals_spec(),
                        self.borrows.vals_spec(),
                        self.placing.vals_spec(),
                        self.copies.vals_spec(),
                        b,
                    ) by {
                        assert(super::block_refs_ok_fields(
                            pre_blocks,
                            self.ghost_held@,
                            self.cache.vals_spec(),
                            self.owners.vals_spec(),
                            self.groups.vals_spec(),
                            self.holds.vals_spec(),
                            self.borrows.vals_spec(),
                            self.placing.vals_spec(),
                            self.copies.vals_spec(),
                            b,
                        ));
                    };
                }
            } else {
                if cnt != 0 {
                    return Err("a holder references a freed block".to_owned());
                }
                proof {
                    assert(count_matches_at(counts@, total_f, bid));
                    assert(super::held_at(self.ghost_held@, bid) == 0);
                }
            }
            bid = bid + 1;
        }

        proof {
            assert forall|b: BlockId| #[trigger] super::block_refs_ok_fields(
                self.blocks@,
                self.ghost_held@,
                self.cache.vals_spec(),
                self.owners.vals_spec(),
                self.groups.vals_spec(),
                self.holds.vals_spec(),
                self.borrows.vals_spec(),
                self.placing.vals_spec(),
                self.copies.vals_spec(),
                b,
            ) by {
                if (b as int) < n {
                    assert(0 <= (b as int) && (b as int) < n);
                } else {
                    assert(count_matches_at(counts@, total_f, b));
                    assert(super::held_at(self.ghost_held@, b) == 0);
                }
            };
        }
        Ok(())
    }

    /// Scans every holder table and returns `(block_id, observed_state, ref_count)` for every held block.
    pub(crate) fn blocks_scan(&self) -> Vec<(BlockId, BlockState, u32)>
        requires
            self.struct_inv(),
    {
        let n = self.blocks.len();
        let mut states: Vec<Option<(BlockState, u32)>> = Vec::with_capacity(n);
        let mut z: usize = 0;
        while z < n
            invariant
                0 <= z <= n,
                states@.len() == z,
            decreases n - z,
        {
            states.push(None);
            z = z + 1;
        }

        let mut ci: usize = 0;
        while ci < self.cache.len()
            invariant
                self.struct_inv(),
                states@.len() == n,
                0 <= ci <= self.cache.keys_spec().len(),
            decreases self.cache.keys_spec().len() - ci,
        {
            let entry = self.cache.val_at(ci);
            let mut di: usize = 0;
            while di < entry.device.len()
                invariant
                    states@.len() == n,
                    0 <= di <= entry.device@.len(),
                decreases entry.device@.len() - di,
            {
                scan_record(&mut states, entry.device[di].0, BlockState::Shared);
                di = di + 1;
            }
            if let Some((hid, _, _)) = entry.host {
                scan_record(&mut states, hid, BlockState::Shared);
            }
            ci = ci + 1;
        }

        let mut oi: usize = 0;
        while oi < self.owners.len()
            invariant
                self.struct_inv(),
                states@.len() == n,
                0 <= oi <= self.owners.keys_spec().len(),
            decreases self.owners.keys_spec().len() - oi,
        {
            let owner = self.owners.val_at(oi);
            scan_record(&mut states, owner.slot, BlockState::Private);
            let mut ti: usize = 0;
            while ti < owner.tables.len()
                invariant
                    states@.len() == n,
                    0 <= ti <= owner.tables@.len(),
                decreases owner.tables@.len() - ti,
            {
                let table = &owner.tables[ti];
                let mut tj: usize = 0;
                while tj < table.len()
                    invariant
                        states@.len() == n,
                        0 <= tj <= table@.len(),
                    decreases table@.len() - tj,
                {
                    match table[tj].1 {
                        Held::Private(bid) => scan_record(&mut states, bid, BlockState::Private),
                        Held::Shared(bid) => scan_record(&mut states, bid, BlockState::Retired),
                    }
                    tj = tj + 1;
                }
                ti = ti + 1;
            }
            oi = oi + 1;
        }

        let mut gi: usize = 0;
        while gi < self.groups.len()
            invariant
                self.struct_inv(),
                states@.len() == n,
                0 <= gi <= self.groups.keys_spec().len(),
            decreases self.groups.keys_spec().len() - gi,
        {
            let deferred = &self.groups.val_at(gi).deferred;
            let mut di: usize = 0;
            while di < deferred.len()
                invariant
                    states@.len() == n,
                    0 <= di <= deferred@.len(),
                decreases deferred@.len() - di,
            {
                match &deferred[di].1 {
                    Deferred::Release { blocks } => {
                        let mut bi: usize = 0;
                        while bi < blocks.len()
                            invariant
                                states@.len() == n,
                                0 <= bi <= blocks@.len(),
                            decreases blocks@.len() - bi,
                        {
                            scan_record(&mut states, blocks[bi], BlockState::Retired);
                            bi = bi + 1;
                        }
                    }
                    Deferred::Commit { block, .. } => {
                        scan_record(&mut states, *block, BlockState::Private);
                    }
                    Deferred::Replicate { block, .. } => {
                        scan_record(&mut states, *block, BlockState::Retired);
                    }
                    Deferred::Lend { .. } | Deferred::Finish { .. } => {}
                }
                di = di + 1;
            }
            gi = gi + 1;
        }

        let mut hi: usize = 0;
        while hi < self.holds.len()
            invariant
                self.struct_inv(),
                states@.len() == n,
                0 <= hi <= self.holds.keys_spec().len(),
            decreases self.holds.keys_spec().len() - hi,
        {
            let blks = self.holds.val_at(hi);
            let mut hj: usize = 0;
            while hj < blks.len()
                invariant
                    states@.len() == n,
                    0 <= hj <= blks@.len(),
                decreases blks@.len() - hj,
            {
                scan_record(&mut states, blks[hj], BlockState::Retired);
                hj = hj + 1;
            }
            hi = hi + 1;
        }

        let mut bi: usize = 0;
        while bi < self.borrows.len()
            invariant
                self.struct_inv(),
                states@.len() == n,
                0 <= bi <= self.borrows.keys_spec().len(),
            decreases self.borrows.keys_spec().len() - bi,
        {
            let blks = self.borrows.val_at(bi);
            let mut bj: usize = 0;
            while bj < blks.len()
                invariant
                    states@.len() == n,
                    0 <= bj <= blks@.len(),
                decreases blks@.len() - bj,
            {
                scan_record(&mut states, blks[bj], BlockState::Retired);
                bj = bj + 1;
            }
            bi = bi + 1;
        }

        // A page set asked of a ledger and not yet placed or short holds one reference to each
        // of its blocks.
        let mut pi: usize = 0;
        while pi < self.placing.len()
            invariant
                self.struct_inv(),
                states@.len() == n,
                0 <= pi <= self.placing.keys_spec().len(),
            decreases self.placing.keys_spec().len() - pi,
        {
            let listed = &self.placing.val_at(pi).blocks;
            let mut pj: usize = 0;
            while pj < listed.len()
                invariant
                    states@.len() == n,
                    0 <= pj <= listed@.len(),
                decreases listed@.len() - pj,
            {
                scan_record(&mut states, listed[pj].0, BlockState::Retired);
                pj = pj + 1;
            }
            pi = pi + 1;
        }

        let mut cpi: usize = 0;
        while cpi < self.copies.len()
            invariant
                self.struct_inv(),
                states@.len() == n,
                0 <= cpi <= self.copies.keys_spec().len(),
            decreases self.copies.keys_spec().len() - cpi,
        {
            let client = self.copies.key_at(cpi).0.0;
            let list = self.copies.val_at(cpi);
            let mut cpj: usize = 0;
            while cpj < list.len()
                invariant
                    self.struct_inv(),
                    states@.len() == n,
                    0 <= cpj <= list@.len(),
                decreases list@.len() - cpj,
            {
                let cp = &list[cpj];
                let mut r: usize = 0;
                while r < cp.reads.len()
                    invariant
                        states@.len() == n,
                        0 <= r <= cp.reads@.len(),
                    decreases cp.reads@.len() - r,
                {
                    scan_record(&mut states, cp.reads[r], BlockState::Retired);
                    r = r + 1;
                }
                let obs = if self.target_exists(client, &cp.to) && !written_in_place(cp) {
                    BlockState::Private
                } else {
                    BlockState::Retired
                };
                scan_record(&mut states, cp.write, obs);
                cpj = cpj + 1;
            }
            cpi = cpi + 1;
        }

        let mut out: Vec<(BlockId, BlockState, u32)> = Vec::new();
        let mut id: usize = 0;
        while id < states.len()
            invariant
                0 <= id <= states@.len(),
            decreases states@.len() - id,
        {
            if let Some((st, cnt)) = states[id] {
                out.push((id, st, cnt));
            }
            id = id + 1;
        }
        out
    }

    /// Verified sorted vector of block counts per `(region, class, observed_state)`.
    pub fn counts_vec(&self) -> Vec<((u8, Option<u8>, BlockState), u32)>
        requires
            self.inv(),
    {
        let blocks = self.blocks_scan();
        let mut out: Vec<((u8, Option<u8>, BlockState), u32)> = Vec::new();
        let mut i: usize = 0;
        while i < blocks.len()
            invariant
                self.inv(),
                0 <= i <= blocks@.len(),
            decreases blocks@.len() - i,
        {
            let (bid, obs, _) = blocks[i];
            let key = (self.block_region(bid), self.block_class(bid), obs);
            let mut pos: usize = 0;
            let mut found = false;
            while pos < out.len()
                invariant
                    0 <= pos <= out@.len(),
                decreases out@.len() - pos,
            {
                let cur = out[pos].0;
                let cmp = compare_count_key(cur, key);
                if cmp == 0 {
                    let prev = out[pos].1;
                    out[pos] = (cur, sat_add_u32(prev, 1));
                    found = true;
                    break;
                }
                if cmp > 0 {
                    break;
                }
                pos = pos + 1;
            }
            if !found {
                out.insert(pos, (key, 1));
            }
            i = i + 1;
        }
        out
    }

    /// What the pool of `deployment` exports to an operator.
    pub fn listing(&self, deployment: &str) -> BufferPoolListing
        requires
            self.inv(),
    {
        let counts = self.counts_vec();
        let mut blocks: Vec<BlockCount> = Vec::with_capacity(counts.len());
        let mut bi: usize = 0;
        while bi < counts.len()
            invariant
                self.inv(),
                0 <= bi <= counts@.len(),
            decreases counts@.len() - bi,
        {
            let ((region, class, state), cnt) = counts[bi];
            blocks.push(BlockCount {
                region: self.region_name(region).to_owned(),
                class,
                state,
                blocks: cnt,
            });
            bi = bi + 1;
        }

        let mut groups: Vec<GroupListing> = Vec::with_capacity(self.groups.len());
        let mut gi: usize = 0;
        while gi < self.groups.len()
            invariant
                self.inv(),
                0 <= gi <= self.groups.keys_spec().len(),
            decreases self.groups.keys_spec().len() - gi,
        {
            let (client, group_id) = *self.groups.key_at(gi);
            let found = self.groups.val_at(gi);
            let epoch = match self.epoch(client) {
                Some(e) => e,
                None => 0,
            };
            let mut waiting: Vec<(u64, Waiting)> = Vec::with_capacity(found.deferred.len());
            let mut di: usize = 0;
            while di < found.deferred.len()
                invariant
                    0 <= di <= found.deferred@.len(),
                decreases found.deferred@.len() - di,
            {
                let (stamp, ref work) = found.deferred[di];
                let w = match work {
                    Deferred::Release { .. } => Waiting::Release,
                    Deferred::Commit { .. } => Waiting::Commit,
                    Deferred::Lend { .. } => Waiting::Lend,
                    Deferred::Finish { .. } => Waiting::Finish,
                    Deferred::Replicate { .. } => Waiting::Replicate,
                };
                waiting.push((stamp, w));
                di = di + 1;
            }
            let item = GroupListing {
                epoch,
                group: group_id.0,
                completed: found.completed,
                waiting,
            };
            // Insert sorted by `(epoch, group)`.
            let mut pos: usize = 0;
            while pos < groups.len()
                && (groups[pos].epoch < item.epoch
                    || (groups[pos].epoch == item.epoch && groups[pos].group <= item.group))
                invariant
                    0 <= pos <= groups@.len(),
                decreases groups@.len() - pos,
            {
                pos = pos + 1;
            }
            groups.insert(pos, item);
            gi = gi + 1;
        }

        let mut copies: Vec<CopyListing> = Vec::with_capacity(self.copies.len());
        let mut ci: usize = 0;
        while ci < self.copies.len()
            invariant
                self.inv(),
                0 <= ci <= self.copies.keys_spec().len(),
            decreases self.copies.keys_spec().len() - ci,
        {
            let (queue, request) = *self.copies.key_at(ci);
            let list = self.copies.val_at(ci);
            let deadline = if list.len() > 0 {
                match list[0].deadline {
                    Some(dl) => dl.at(),
                    None => None,
                }
            } else {
                None
            };
            let item = CopyListing {
                epoch: self.epoch(queue.0),
                scheduler: queue.1,
                request: request.0,
                copies: if list.len() > u32::MAX as usize {
                    u32::MAX
                } else {
                    list.len() as u32
                },
                deadline,
            };
            let mut pos: usize = 0;
            while pos < copies.len() && copy_listing_le(&copies[pos], &item)
                invariant
                    0 <= pos <= copies@.len(),
                decreases copies@.len() - pos,
            {
                pos = pos + 1;
            }
            copies.insert(pos, item);
            ci = ci + 1;
        }

        BufferPoolListing {
            deployment: deployment.to_owned(),
            blocks,
            groups,
            copies,
        }
    }


    #[cfg(test)]
    pub(crate) fn free_units(&self, region: u8) -> u32
        requires
            self.inv(),
    {
        if (region as usize) >= self.regions.len() {
            return 0;
        }
        self.regions[region as usize].free_units()
    }

    /// Checks all pool tables and counts against a full linear scan.
    pub fn check(&self) -> Result<(), String>
        requires
            self.inv(),
    {
        let blocks = self.blocks_scan();
        let n_regions = self.regions.len();
        let n_blocks = self.blocks.len();

        let mut held: Vec<Vec<(u32, u32)>> = Vec::with_capacity(n_regions);
        let mut z: usize = 0;
        while z < n_regions
            invariant
                0 <= z <= n_regions,
                held@.len() == z,
            decreases n_regions - z,
        {
            held.push(Vec::new());
            z = z + 1;
        }

        let mut shared_flag: Vec<bool> = Vec::with_capacity(n_blocks);
        let mut private_count: Vec<u32> = Vec::with_capacity(n_blocks);
        let mut zb: usize = 0;
        while zb < n_blocks
            invariant
                0 <= zb <= n_blocks,
                shared_flag@.len() == zb,
                private_count@.len() == zb,
            decreases n_blocks - zb,
        {
            shared_flag.push(false);
            private_count.push(0);
            zb = zb + 1;
        }

        let mut words: Vec<(u32, u32, u32)> = Vec::with_capacity(n_regions);
        let mut wr: usize = 0;
        while wr < n_regions
            invariant
                self.inv(),
                n_regions == self.regions@.len(),
                0 <= wr <= n_regions,
                words@.len() == wr,
            decreases n_regions - wr,
        {
            words.push((self.regions[wr].free_scanned(), 0, 0));
            wr = wr + 1;
        }

        let mut bi: usize = 0;
        while bi < blocks.len()
            invariant
                self.inv(),
                n_regions == self.regions@.len(),
                n_blocks == self.blocks@.len(),
                held@.len() == n_regions,
                words@.len() == n_regions,
                shared_flag@.len() == n_blocks,
                0 <= bi <= blocks@.len(),
            decreases blocks@.len() - bi,
        {
            let (bid, obs, refs) = blocks[bi];
            if bid >= self.blocks.len() || self.blocks[bid].is_none() {
                return Err("a holder references a freed block".to_owned());
            }
            let brefs = self.block_refs(bid);
            if brefs != refs {
                let mut msg = "block ".to_owned();
                push_u64(&mut msg, bid as u64);
                msg.push_str(" has ");
                push_u64(&mut msg, brefs as u64);
                msg.push_str(" references, its holders ");
                push_u64(&mut msg, refs as u64);
                return Err(msg);
            }
            if block_state_eq(obs, BlockState::Shared) {
                shared_flag[bid] = true;
            }
            // A block's runs hold units of their regions; a paged block's pages are live pages
            // of its page set in its ledger.
            if let Some(b) = &self.blocks[bid] {
                let mut si: usize = 0;
                while si < b.runs.len()
                    invariant
                        n_regions == self.regions@.len(),
                        held@.len() == n_regions,
                        words@.len() == n_regions,
                        0 <= si <= b.runs@.len(),
                    decreases b.runs@.len() - si,
                {
                    let run = b.runs[si];
                    if (run.region as usize) < held.len() {
                        held[run.region as usize].push((run.first, run.count));
                    }
                    si = si + 1;
                }
                if let Some(paged) = &b.paged {
                    if let Err(msg) = self.check_paged(bid, paged) {
                        return Err(msg);
                    }
                }
            }
            bi = bi + 1;
        }

        // P3 & P1: every unit of every region is in exactly one place.
        let mut rid: usize = 0;
        while rid < n_regions
            invariant
                self.inv(),
                n_regions == self.regions@.len(),
                held@.len() == n_regions,
                0 <= rid <= n_regions,
            decreases n_regions - rid,
        {
            let region = &self.regions[rid];
            let mut runs: Vec<(u32, u32)> = Vec::new();
            let free_s = region.free_slice();
            let mut free_sum: u32 = 0;
            let mut fi: usize = 0;
            while fi < free_s.len()
                invariant
                    0 <= fi <= free_s@.len(),
                decreases free_s@.len() - fi,
            {
                runs.push((free_s[fi].first, free_s[fi].count));
                free_sum = sat_add_u32(free_sum, free_s[fi].count);
                fi = fi + 1;
            }
            let out_s = region.outside_slice();
            let mut out_sum: u32 = 0;
            let mut oi: usize = 0;
            while oi < out_s.len()
                invariant
                    0 <= oi <= out_s@.len(),
                decreases out_s@.len() - oi,
            {
                runs.push((out_s[oi].first, out_s[oi].count));
                out_sum = sat_add_u32(out_sum, out_s[oi].count);
                oi = oi + 1;
            }
            let mut hi: usize = 0;
            while hi < held[rid].len()
                invariant
                    rid < held@.len(),
                    0 <= hi <= held@[rid as int]@.len(),
                decreases held@[rid as int]@.len() - hi,
            {
                runs.push(held[rid][hi]);
                hi = hi + 1;
            }
            sort_u32_pairs(&mut runs);

            let (mut next, limit) = region.span();
            let mut rj: usize = 0;
            while rj < runs.len()
                invariant
                    0 <= rj <= runs@.len(),
                decreases runs@.len() - rj,
            {
                let (first, count) = runs[rj];
                if first != next {
                    let mut msg = "region ".to_owned();
                    push_u64(&mut msg, rid as u64);
                    msg.push_str(": unit ");
                    push_u64(&mut msg, next as u64);
                    msg.push_str(" is in no run and unit ");
                    push_u64(&mut msg, first as u64);
                    msg.push_str(" follows");
                    return Err(msg);
                }
                next = sat_add_u32(first, count);
                rj = rj + 1;
            }
            if next != limit {
                let mut msg = "region ".to_owned();
                push_u64(&mut msg, rid as u64);
                msg.push_str(": units end at ");
                push_u64(&mut msg, next as u64);
                msg.push_str(", not at ");
                push_u64(&mut msg, limit as u64);
                return Err(msg);
            }
            if sat_add_u32(region.units(), out_sum) != limit - region.span().0
                || free_sum > region.units()
            {
                let mut msg = "region ".to_owned();
                push_u64(&mut msg, rid as u64);
                msg.push_str(": unit count mismatch");
                return Err(msg);
            }
            rid = rid + 1;
        }

        // P1: a private block is in one place and not cached.
        let mut oi2: usize = 0;
        while oi2 < self.owners.len()
            invariant
                self.inv(),
                private_count@.len() == n_blocks,
                0 <= oi2 <= self.owners.keys_spec().len(),
            decreases self.owners.keys_spec().len() - oi2,
        {
            let owner = self.owners.val_at(oi2);
            if owner.slot < private_count.len() {
                private_count[owner.slot] = sat_add_u32(private_count[owner.slot], 1);
            }
            let mut ti: usize = 0;
            while ti < owner.tables.len()
                invariant
                    private_count@.len() == n_blocks,
                    0 <= ti <= owner.tables@.len(),
                decreases owner.tables@.len() - ti,
            {
                let table = &owner.tables[ti];
                let mut tj: usize = 0;
                while tj < table.len()
                    invariant
                        private_count@.len() == n_blocks,
                        0 <= tj <= table@.len(),
                    decreases table@.len() - tj,
                {
                    if let Held::Private(bid) = table[tj].1 {
                        if bid < private_count.len() {
                            private_count[bid] = sat_add_u32(private_count[bid], 1);
                        }
                    }
                    tj = tj + 1;
                }
                ti = ti + 1;
            }
            oi2 = oi2 + 1;
        }
        let mut cpi: usize = 0;
        while cpi < self.copies.len()
            invariant
                self.inv(),
                private_count@.len() == n_blocks,
                0 <= cpi <= self.copies.keys_spec().len(),
            decreases self.copies.keys_spec().len() - cpi,
        {
            let list = self.copies.val_at(cpi);
            let mut cpj: usize = 0;
            while cpj < list.len()
                invariant
                    private_count@.len() == n_blocks,
                    0 <= cpj <= list@.len(),
                decreases list@.len() - cpj,
            {
                let cp = &list[cpj];
                let is_slot = match cp.to {
                    Target::Slot { .. } => true,
                    _ => false,
                };
                if !written_in_place(cp) && !is_slot && cp.write < private_count.len() {
                    private_count[cp.write] = sat_add_u32(private_count[cp.write], 1);
                }
                cpj = cpj + 1;
            }
            cpi = cpi + 1;
        }
        let mut bi2: usize = 0;
        while bi2 < blocks.len()
            invariant
                self.inv(),
                private_count@.len() == n_blocks,
                shared_flag@.len() == n_blocks,
                0 <= bi2 <= blocks@.len(),
            decreases blocks@.len() - bi2,
        {
            let bid = blocks[bi2].0;
            if bid < private_count.len() {
                let places = private_count[bid];
                if places > 1 || (places == 1 && shared_flag[bid]) {
                    return Err("a private block is in more than one place or cached".to_owned());
                }
            }
            bi2 = bi2 + 1;
        }

        // Holds only hold cached blocks.
        let mut hi2: usize = 0;
        while hi2 < self.holds.len()
            invariant
                self.inv(),
                shared_flag@.len() == n_blocks,
                0 <= hi2 <= self.holds.keys_spec().len(),
            decreases self.holds.keys_spec().len() - hi2,
        {
            let blks = self.holds.val_at(hi2);
            let mut hj: usize = 0;
            while hj < blks.len()
                invariant
                    shared_flag@.len() == n_blocks,
                    0 <= hj <= blks@.len(),
                decreases blks@.len() - hj,
            {
                let bid = blks[hj];
                if bid >= shared_flag.len() || !shared_flag[bid] {
                    return Err("a holder holds a block that is not cached".to_owned());
                }
                hj = hj + 1;
            }
            hi2 = hi2 + 1;
        }

        // P2: pins are cached; entries are valid in their group's memory when spread == 1.
        let mut oi3: usize = 0;
        while oi3 < self.owners.len()
            invariant
                self.inv(),
                shared_flag@.len() == n_blocks,
                0 <= oi3 <= self.owners.keys_spec().len(),
            decreases self.owners.keys_spec().len() - oi3,
        {
            let (client, _owner) = *self.owners.key_at(oi3);
            let found = self.owners.val_at(oi3);
            let memory = self.memory(client, found.group);
            let gidx = self.groups_find(client, found.group);
            let mut cls: usize = 0;
            while cls < found.tables.len()
                invariant
                    self.inv(),
                    shared_flag@.len() == n_blocks,
                    0 <= cls <= found.tables@.len(),
                decreases found.tables@.len() - cls,
            {
                let spread = match gidx {
                    Some(gi)
                        if gi < self.groups.len() && cls < self.groups.val_at(gi).regions.len() =>
                    {
                        self.spread(self.groups.val_at(gi).regions[cls].as_slice(), memory)
                    }
                    _ => super::Memories::NONE,
                };
                let table = &found.tables[cls];
                let mut tj: usize = 0;
                while tj < table.len()
                    invariant
                        self.inv(),
                        shared_flag@.len() == n_blocks,
                        0 <= tj <= table@.len(),
                    decreases table@.len() - tj,
                {
                    let held_item = &table[tj].1;
                    let bid = held_item.block_id();
                    if !held_item.is_private() && (bid >= shared_flag.len() || !shared_flag[bid]) {
                        return Err("owner pins a block that is not cached".to_owned());
                    }
                    if spread.count() == 1 && !self.block_valid(bid).meets(spread) {
                        return Err("owner holds a block not valid in its group".to_owned());
                    }
                    tj = tj + 1;
                }
                cls = cls + 1;
            }
            oi3 = oi3 + 1;
        }

        // P1: a fill copy writes only memories in which its block is not yet valid.
        let mut cpi2: usize = 0;
        while cpi2 < self.copies.len()
            invariant
                self.inv(),
                0 <= cpi2 <= self.copies.keys_spec().len(),
            decreases self.copies.keys_spec().len() - cpi2,
        {
            let list = self.copies.val_at(cpi2);
            let mut cpj: usize = 0;
            while cpj < list.len()
                invariant
                    self.inv(),
                    0 <= cpj <= list@.len(),
                decreases list@.len() - cpj,
            {
                let cp = &list[cpj];
                if cp.fill
                    && self.block_class(cp.write).is_some()
                    && self.block_valid(cp.write).meets(cp.memory)
                {
                    return Err("a copy fills valid memory of a block".to_owned());
                }
                cpj = cpj + 1;
            }
            cpi2 = cpi2 + 1;
        }

        // R10: within a memory space, bytes of regions' units and quota are disjoint.
        let mut sp: usize = 0;
        while sp < self.quota.len()
            invariant
                self.inv(),
                n_regions == self.regions@.len(),
                held@.len() == n_regions,
                0 <= sp <= self.quota@.len(),
            decreases self.quota@.len() - sp,
        {
            let mut ranges: Vec<(u64, u64)> = Vec::new();
            let q = &self.quota[sp];
            let mut qi: usize = 0;
            while qi < q.len()
                invariant
                    0 <= qi <= q@.len(),
                decreases q@.len() - qi,
            {
                ranges.push(q[qi]);
                qi = qi + 1;
            }
            let mut r: usize = 0;
            while r < n_regions
                invariant
                    self.inv(),
                    n_regions == self.regions@.len(),
                    held@.len() == n_regions,
                    0 <= r <= n_regions,
                decreases n_regions - r,
            {
                if (self.regions[r].space as usize) == sp {
                    let ub = self.regions[r].unit_bytes;
                    let fs = self.regions[r].free_slice();
                    let mut fi: usize = 0;
                    while fi < fs.len()
                        invariant
                            0 <= fi <= fs@.len(),
                        decreases fs@.len() - fi,
                    {
                        if let (Some(off), Some(len)) = (
                            super::util::checked_mul_u64(fs[fi].first as u64, ub),
                            super::util::checked_mul_u64(fs[fi].count as u64, ub),
                        ) {
                            ranges.push((off, len));
                        }
                        fi = fi + 1;
                    }
                    let mut hi: usize = 0;
                    while hi < held[r].len()
                        invariant
                            r < held@.len(),
                            0 <= hi <= held@[r as int]@.len(),
                        decreases held@[r as int]@.len() - hi,
                    {
                        let (first, count) = held[r][hi];
                        if let (Some(off), Some(len)) = (
                            super::util::checked_mul_u64(first as u64, ub),
                            super::util::checked_mul_u64(count as u64, ub),
                        ) {
                            ranges.push((off, len));
                        }
                        hi = hi + 1;
                    }
                }
                r = r + 1;
            }
            sort_u64_pairs(&mut ranges);
            let mut ri2: usize = 0;
            while ranges.len() > 1 && ri2 < ranges.len() - 1
                invariant
                    0 <= ri2 <= ranges@.len(),
                decreases if ranges@.len() > ri2 { ranges@.len() - ri2 } else { 0 },
            {
                if sat_add_u64(ranges[ri2].0, ranges[ri2].1) > ranges[ri2 + 1].0 {
                    let mut msg = "memory space ".to_owned();
                    push_u64(&mut msg, sp as u64);
                    msg.push_str(": bytes are in two places");
                    return Err(msg);
                }
                ri2 = ri2 + 1;
            }
            sp = sp + 1;
        }

        self.check_counts(blocks.as_slice(), words.as_slice())
    }

    /// Checks that the pages a paged block records are live pages of its page set in its ledger.
    fn check_paged(&self, bid: BlockId, paged: &super::pages::Paged) -> Result<(), String>
        requires
            self.inv(),
    {
        let lidx = match self.ledger_find(paged.ledger) {
            Some(i) => i,
            None => return Ok(()),
        };
        let ledger = self.ledgers.val_at(lidx);
        proof {
            self.ledgers.lemma_map_view_at(lidx as int);
        }
        let mut i: usize = 0;
        while i < paged.pages.len()
            invariant
                0 <= i <= paged.pages@.len(),
                ledger.wf(),
            decreases paged.pages@.len() - i,
        {
            if let crate::storage::Location::Page(page) = paged.pages[i] {
                if !ledger.live_at(page, paged.set) {
                    let mut msg = "block ".to_owned();
                    push_u64(&mut msg, bid as u64);
                    msg.push_str(" records a page its ledger does not hold live for it");
                    return Err(msg);
                }
            }
            i = i + 1;
        }
        Ok(())
    }

    /// Checks the blocks' holders and the regions' free words against the linear scan.
    fn check_counts(
        &self,
        blocks: &[(BlockId, BlockState, u32)],
        words: &[(u32, u32, u32)],
    ) -> Result<(), String>
        requires
            self.inv(),
            words@.len() == self.regions@.len(),
    {
        let (cached, owned) = self.holders();
        let mut bi: usize = 0;
        while bi < blocks.len()
            invariant
                self.inv(),
                0 <= bi <= blocks@.len(),
            decreases blocks@.len() - bi,
        {
            let (bid, _, _) = blocks[bi];
            let rec_cached = self.block_cached(bid);
            let rec_owned = self.block_owned(bid);
            let exp_cached = if bid < cached.len() { cached[bid] } else { None };
            let exp_owned = if bid < owned.len() { owned[bid] } else { 0 };
            let cached_eq = match (rec_cached, exp_cached) {
                (None, None) => true,
                (Some(a), Some(b)) => super::util::key_eq(&a, &b),
                _ => false,
            };
            if !cached_eq || rec_owned != exp_owned {
                return Err("block cached/owned record disagrees with its holders".to_owned());
            }
            bi = bi + 1;
        }

        let mut rid: usize = 0;
        while rid < self.regions.len()
            invariant
                self.inv(),
                words@.len() == self.regions@.len(),
                0 <= rid <= self.regions@.len(),
            decreases self.regions@.len() - rid,
        {
            let region = &self.regions[rid];
            let (free, _, _) = words[rid];
            if region.free_units() != free {
                let mut msg = "region ".to_owned();
                push_u64(&mut msg, rid as u64);
                msg.push_str(" counts disagree with scan");
                return Err(msg);
            }
            rid = rid + 1;
        }
        Ok(())
    }
}

fn compare_count_key(a: (u8, Option<u8>, BlockState), b: (u8, Option<u8>, BlockState)) -> i8 {
    if a.0 < b.0 {
        return -1;
    }
    if a.0 > b.0 {
        return 1;
    }
    match (a.1, b.1) {
        (None, Some(_)) => return -1,
        (Some(_), None) => return 1,
        (Some(x), Some(y)) => {
            if x < y {
                return -1;
            }
            if x > y {
                return 1;
            }
        }
        (None, None) => {}
    }
    let ra = block_state_rank(a.2);
    let rb = block_state_rank(b.2);
    if ra < rb {
        -1
    } else if ra > rb {
        1
    } else {
        0
    }
}

fn copy_listing_le(a: &CopyListing, b: &CopyListing) -> bool {
    match (a.epoch, b.epoch) {
        (None, Some(_)) => true,
        (Some(_), None) => false,
        (Some(x), Some(y)) if x != y => x < y,
        _ => {
            if a.scheduler != b.scheduler {
                a.scheduler < b.scheduler
            } else {
                a.request <= b.request
            }
        }
    }
}

} // verus!

impl BufferPool {
    /// The number of blocks in each observed state, per region and class.
    pub fn counts(&self) -> BTreeMap<(u8, Option<u8>, BlockState), u32> {
        self.counts_vec().into_iter().collect()
    }
}
