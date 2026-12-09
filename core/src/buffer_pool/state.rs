//! What the buffer pool states about itself: what each block is observed
//! as ([`BlockState`], the first row that applies), what waits, and whether
//! its tables are consistent.

#[cfg(any(test, feature = "verification"))]
use std::collections::BTreeMap;
use vstd::prelude::*;

use crate::collections::DenseMap;
#[cfg(verus_keep_ghost)]
use crate::collections::{lemma_seq_sum_push, seq_sum};
use crate::key::Key;
use crate::storage::{
    BlockCount, BlockState, BufferPoolListing, CopyListing, GroupId, GroupListing, Medium, OwnerId,
    Waiting,
};

#[cfg(any(verus_keep_ghost, test, feature = "verification"))]
use super::util::{block_state_eq, push_u64, sort_u64_pairs};
use super::util::{
    block_state_min, block_state_rank, contains_u8, medium_eq, sat_add_u32, sat_add_u64,
    sort_u32_pairs,
};
use super::{BlockId, BufferPool, ClientId, Copy, Deferred, Held, Target};

verus! {

/// Triple of per-block role reference counts returned by snapshot/role verification scans.
type RoleCounts = (Vec<u32>, Vec<u32>, Vec<u32>);

/// One aggregated row of [`BufferPool::counts_vec`]: `((region, class, observed_state), count)`.
type BlockCountRow = ((u8, Option<u8>, BlockState), u32);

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

/// Spec predicate: unit `u` of region `rid` is covered by a free run, outside run, or live block.
spec fn unit_covered(
    regions: Seq<super::region::Region>,
    blocks: Seq<Option<super::Block>>,
    rid: int,
    u: int,
) -> bool {
    regions[rid].free_set().contains(u)
        || regions[rid].outside_set().contains(u)
        || exists|bid: int|
            0 <= bid < blocks.len()
                && (#[trigger] blocks[bid]).is_some()
                && super::runs_hold_unit(blocks[bid].unwrap().runs@, rid as u8, u)
}

/// Spec predicate: every unit in interval `[p.0, p.0 + p.1)` of region `rid` is covered by a
/// free run, an outside run, or a live block run.
spec fn run_pair_covered(
    regions: Seq<super::region::Region>,
    blocks: Seq<Option<super::Block>>,
    rid: int,
    p: (u32, u32),
) -> bool {
    forall|u: int| p.0 as int <= u && u < p.0 as int + p.1 as int ==>
        #[trigger] unit_covered(regions, blocks, rid, u)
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
/// Spec predicate: device copy `copy` (its block and the epoch on trial that made it) is recorded
/// in `makers`, the index [`BufferPool::trial_makers`] builds. A copy no epoch on trial made needs
/// no record; a copy an epoch on trial made has its block in the index, mapped to that epoch when
/// every such copy of the block has it, or to `None` when the copies' epochs differ.
spec fn maker_indexed(makers: Map<BlockId, Option<u64>>, copy: (BlockId, Option<u64>)) -> bool {
    match copy.1 {
        None => true,
        Some(m) => makers.dom().contains(copy.0) && (makers[copy.0] == Some(m) || makers[copy.0] is None),
    }
}

/// Spec predicate: `makers` records every device copy of `cache` ([`maker_indexed`]).
spec fn trial_makers_wf(cache: Seq<super::Entry>, makers: Map<BlockId, Option<u64>>) -> bool {
    forall|a: int, d: int|
        0 <= a < cache.len() && 0 <= d < cache[a].device@.len()
            ==> maker_indexed(makers, #[trigger] cache[a].device@[d])
}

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
fn count_bids(
    counts: &mut Vec<u32>,
    ids: &Vec<BlockId>,
    _base: Ghost<spec_fn(BlockId) -> nat>,
) -> (res: Result<(), String>)
    requires
        counts_match(old(counts)@, _base@),
    ensures
        match res {
            Ok(()) => {
                &&& final(counts)@.len() == old(counts)@.len()
                &&& counts_match(
                    final(counts)@,
                    |bid: BlockId| _base@(bid) + super::bid_seq_count(ids@, bid),
                )
            },
            Err(_) => true,
        },
{
    proof {
        let f0 = |bid: BlockId| _base@(bid) + super::bid_seq_count(ids@.subrange(0, 0), bid);
        assert forall|bid: BlockId| #[trigger] _base@(bid) == f0(bid) by {
            assert(ids@.subrange(0, 0) =~= Seq::<BlockId>::empty());
        };
        lemma_counts_match_ext(counts@, _base@, f0);
    }
    let mut i: usize = 0;
    while i < ids.len()
        invariant
            0 <= i <= ids@.len(),
            counts@.len() == old(counts)@.len(),
            counts_match(
                counts@,
                |bid: BlockId| _base@(bid) + super::bid_seq_count(ids@.subrange(0, i as int), bid),
            ),
        decreases ids@.len() - i,
    {
        let bid = ids[i];
        let ghost pre_counts = counts@;
        let ghost pre_f =
            |b: BlockId| _base@(b) + super::bid_seq_count(ids@.subrange(0, i as int), b);
        let ghost next_f =
            |b: BlockId| _base@(b) + super::bid_seq_count(ids@.subrange(0, (i + 1) as int), b);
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
            |b: BlockId| _base@(b) + super::bid_seq_count(ids@.subrange(0, ids@.len() as int), b);
        let f_full = |b: BlockId| _base@(b) + super::bid_seq_count(ids@, b);
        assert(ids@.subrange(0, ids@.len() as int) =~= ids@);
        lemma_counts_match_ext(counts@, f_end, f_full);
    }
    Ok(())
}

/// Allocates a zero-initialized per-block counter vector of length `n`.
fn zero_counts(n: usize) -> (res: Vec<u32>)
    ensures
        res@.len() == n,
        counts_match(res@, |_b: BlockId| 0nat),
{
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
    proof {
        let f0 = |_b: BlockId| 0nat;
        assert forall|bid: BlockId| #[trigger] count_matches_at(counts@, f0, bid) by {};
        lemma_counts_match_ext(counts@, f0, |_b: BlockId| 0nat);
    }
    counts
}

/// Exec check matching `Validity::nonempty_spec`.
fn validity_nonempty(v: super::Validity) -> (res: bool)
    ensures
        res == v.nonempty_spec(),
{
    match v {
        super::Validity::Everywhere => true,
        super::Validity::In(m) => m.0 != 0,
    }
}

impl BufferPool {
    /// The epoch of a session, while it is open.
    pub fn epoch(&self, client: ClientId) -> Option<u64>
        requires
            self.inv(),
    {
        match self.topology.sessions_find(client) {
            Some(idx) => Some(*self.topology.sessions.val_at(idx)),
            None => None,
        }
    }

    /// The name of a region, by a number the pool gave it.
    pub fn region_name(&self, region: u8) -> &str
        requires
            self.inv(),
    {
        if (region as usize) < self.topology.regions.len() {
            self.topology.regions[region as usize].name.as_str()
        } else {
            ""
        }
    }

    /// The bytes of one rank's part of a unit of region `region`, by the number the pool gave it:
    /// a block of a unit region lies at a multiple of them. 0 for a number the pool gives no
    /// region.
    #[cfg(any(verus_keep_ghost, test, feature = "verification"))]
    pub(crate) fn part_bytes(&self, region: u8) -> u64
        requires
            self.inv(),
    {
        if (region as usize) < self.topology.regions.len() {
            self.topology.regions[region as usize].part_bytes
        } else {
            0
        }
    }

    /// The host and the part index of the host part numbered `memory`; `None` for a memory.
    pub(crate) fn host_part(&self, memory: u8) -> Option<(&str, u32)>
        requires
            self.inv(),
    {
        if (memory as usize) >= self.topology.memories.len() {
            return None;
        }
        match &self.topology.memories[memory as usize] {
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
            super::held_eq(final(self)._ghost_held@, old(self)._ghost_held@),
            final(self)._ghost_priv@ == old(self)._ghost_priv@,
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            super::keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@.len() == old(self).topology.regions@.len(),
    {
        let _ = self.sweep_slice(0, usize::MAX);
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
        while gi < self.workload.groups.len()
            invariant
                self.inv(),
                0 <= gi <= self.workload.groups.keys_spec().len(),
            decreases self.workload.groups.keys_spec().len() - gi,
        {
            if self.workload.groups.key_at(gi).0 == client {
                let deferred = &self.workload.groups.val_at(gi).deferred;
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
        while ci < self.workload.copies.len()
            invariant
                self.inv(),
                0 <= ci <= self.workload.copies.keys_spec().len(),
            decreases self.workload.copies.keys_spec().len() - ci,
        {
            if self.workload.copies.key_at(ci).0.0 == client {
                let list = self.workload.copies.val_at(ci);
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
        while gi < self.workload.groups.len()
            invariant
                self.inv(),
                0 <= gi <= self.workload.groups.keys_spec().len(),
            decreases self.workload.groups.keys_spec().len() - gi,
        {
            let grp = self.workload.groups.val_at(gi);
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
            while ri < self.topology.regions.len()
                invariant
                    self.inv(),
                    0 <= ri <= self.topology.regions@.len(),
                decreases self.topology.regions@.len() - ri,
            {
                let holds = medium_eq(tier, Medium::Host)
                    || contains_u8(block_regions.as_slice(), ri as u8);
                if medium_eq(self.topology.regions[ri].tier, tier)
                    && !self.topology.regions[ri].is_closed()
                    && holds
                {
                    capacity = sat_add_u64(capacity, self.topology.regions[ri].units() as u64);
                }
                ri = ri + 1;
            }

            // The keys are listed in their cache order.
            let mut keys: Vec<Key> = Vec::new();
            let mut ki: usize = 0;
            while ki < self.store.cache.len()
                invariant
                    self.inv(),
                    0 <= ki <= self.store.cache.keys_spec().len(),
                decreases self.store.cache.keys_spec().len() - ki,
            {
                let key = *self.store.cache.key_at(ki);
                let entry = self.store.cache.val_at(ki);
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
            | Target::Memory { owner, .. } => self.workload.owners_find(client, owner).is_some(),
            Target::Entry { .. } => true,
        }
    }

    /// By a scan of every holder: per `BlockId`, the cached key and owning ref count.
    fn holders(&self) -> (Vec<Option<Key>>, Vec<u32>)
        requires
            self.struct_inv(),
    {
        let n = self.store.blocks.len();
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
        while ci < self.store.cache.len()
            invariant
                self.struct_inv(),
                cached@.len() == n,
                0 <= ci <= self.store.cache.keys_spec().len(),
            decreases self.store.cache.keys_spec().len() - ci,
        {
            let key = *self.store.cache.key_at(ci);
            let entry = self.store.cache.val_at(ci);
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
        while oi < self.workload.owners.len()
            invariant
                self.struct_inv(),
                owned@.len() == n,
                0 <= oi <= self.workload.owners.keys_spec().len(),
            decreases self.workload.owners.keys_spec().len() - oi,
        {
            let owner = self.workload.owners.val_at(oi);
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
        while gi < self.workload.groups.len()
            invariant
                self.struct_inv(),
                owned@.len() == n,
                0 <= gi <= self.workload.groups.keys_spec().len(),
            decreases self.workload.groups.keys_spec().len() - gi,
        {
            let deferred = &self.workload.groups.val_at(gi).deferred;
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
        while cpi < self.workload.copies.len()
            invariant
                self.struct_inv(),
                owned@.len() == n,
                0 <= cpi <= self.workload.copies.keys_spec().len(),
            decreases self.workload.copies.keys_spec().len() - cpi,
        {
            let client = self.workload.copies.key_at(cpi).0.0;
            let list = self.workload.copies.val_at(cpi);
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

    /// Accumulates all references from `self.store.cache` into `counts`.
    fn count_cache(
        &self,
        counts: &mut Vec<u32>,
        _base: Ghost<spec_fn(BlockId) -> nat>,
    ) -> (res: Result<(), String>)
        requires
            self.struct_inv(),
            counts_match(old(counts)@, _base@),
        ensures
            match res {
                Ok(()) => {
                    &&& final(counts)@.len() == old(counts)@.len()
                    &&& counts_match(
                        final(counts)@,
                        |bid: BlockId| {
                            _base@(bid) + seq_sum(self.store.cache.vals_spec(), super::f_entry_refs(bid))
                        },
                    )
                },
                Err(_) => true,
            },
    {
        proof {
            self.store.cache.lemma_wf_lens();
            let f0 = |bid: BlockId| {
                _base@(bid) + seq_sum(self.store.cache.vals_spec().subrange(0, 0), super::f_entry_refs(bid))
            };
            assert forall|bid: BlockId| #[trigger] _base@(bid) == f0(bid) by {
                assert(self.store.cache.vals_spec().subrange(0, 0) =~= Seq::<super::Entry>::empty());
            };
            lemma_counts_match_ext(counts@, _base@, f0);
        }
        let mut ci: usize = 0;
        while ci < self.store.cache.len()
            invariant
                self.struct_inv(),
                0 <= ci <= self.store.cache.keys_spec().len(),
                counts@.len() == old(counts)@.len(),
                counts_match(
                    counts@,
                    |bid: BlockId| {
                        _base@(bid)
                            + seq_sum(
                                self.store.cache.vals_spec().subrange(0, ci as int),
                                super::f_entry_refs(bid),
                            )
                    },
                ),
            decreases self.store.cache.keys_spec().len() - ci,
        {
            let entry = self.store.cache.val_at(ci);
            let ghost prefix_f = |bid: BlockId| {
                _base@(bid)
                    + seq_sum(
                        self.store.cache.vals_spec().subrange(0, ci as int),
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
                    0 <= ci < self.store.cache.keys_spec().len(),
                    *entry == self.store.cache.vals_spec()[ci as int],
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
                _base@(b)
                    + seq_sum(
                        self.store.cache.vals_spec().subrange(0, (ci + 1) as int),
                        super::f_entry_refs(b),
                    )
            };
            if let Some((hid, _, _)) = entry.host {
                let ghost pre_counts = counts@;
                count_inc(counts, hid)?;
                proof {
                    assert(self.store.cache.vals_spec().subrange(0, ci as int).push(*entry)
                        =~= self.store.cache.vals_spec().subrange(0, (ci + 1) as int));
                    assert forall|b: BlockId|
                        #[trigger] next_ci_f(b) == after_dev_f(b) + (if b == hid { 1nat } else { 0nat })
                    by {
                        lemma_seq_sum_push(
                            self.store.cache.vals_spec().subrange(0, ci as int),
                            *entry,
                            super::f_entry_refs(b),
                        );
                    };
                    lemma_counts_match_inc(pre_counts, counts@, hid, after_dev_f, next_ci_f);
                }
            } else {
                proof {
                    assert(self.store.cache.vals_spec().subrange(0, ci as int).push(*entry)
                        =~= self.store.cache.vals_spec().subrange(0, (ci + 1) as int));
                    assert forall|b: BlockId| #[trigger] after_dev_f(b) == next_ci_f(b) by {
                        lemma_seq_sum_push(
                            self.store.cache.vals_spec().subrange(0, ci as int),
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
            self.store.cache.lemma_wf_lens();
            let f_end = |b: BlockId| {
                _base@(b)
                    + seq_sum(
                        self.store.cache.vals_spec().subrange(0, self.store.cache.vals_spec().len() as int),
                        super::f_entry_refs(b),
                    )
            };
            let f_full =
                |b: BlockId| _base@(b) + seq_sum(self.store.cache.vals_spec(), super::f_entry_refs(b));
            assert(self.store.cache.vals_spec().subrange(0, self.store.cache.vals_spec().len() as int)
                =~= self.store.cache.vals_spec());
            lemma_counts_match_ext(counts@, f_end, f_full);
        }
        Ok(())
    }

    /// Accumulates all references from `self.workload.owners` into `counts`.
    fn count_owners(
        &self,
        counts: &mut Vec<u32>,
        _base: Ghost<spec_fn(BlockId) -> nat>,
    ) -> (res: Result<(), String>)
        requires
            self.struct_inv(),
            counts_match(old(counts)@, _base@),
        ensures
            match res {
                Ok(()) => {
                    &&& final(counts)@.len() == old(counts)@.len()
                    &&& counts_match(
                        final(counts)@,
                        |bid: BlockId| {
                            _base@(bid) + seq_sum(self.workload.owners.vals_spec(), super::f_owner_refs(bid))
                        },
                    )
                },
                Err(_) => true,
            },
    {
        proof {
            let f0 = |bid: BlockId| {
                _base@(bid)
                    + seq_sum(self.workload.owners.vals_spec().subrange(0, 0), super::f_owner_refs(bid))
            };
            assert forall|bid: BlockId| #[trigger] _base@(bid) == f0(bid) by {
                assert(self.workload.owners.vals_spec().subrange(0, 0) =~= Seq::<super::Owner>::empty());
            };
            lemma_counts_match_ext(counts@, _base@, f0);
        }
        let mut oi: usize = 0;
        while oi < self.workload.owners.len()
            invariant
                self.struct_inv(),
                0 <= oi <= self.workload.owners.keys_spec().len(),
                counts@.len() == old(counts)@.len(),
                counts_match(
                    counts@,
                    |bid: BlockId| {
                        _base@(bid)
                            + seq_sum(
                                self.workload.owners.vals_spec().subrange(0, oi as int),
                                super::f_owner_refs(bid),
                            )
                    },
                ),
            decreases self.workload.owners.keys_spec().len() - oi,
        {
            let owner = self.workload.owners.val_at(oi);
            let ghost prefix_f = |b: BlockId| {
                _base@(b)
                    + seq_sum(
                        self.workload.owners.vals_spec().subrange(0, oi as int),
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
                    0 <= oi < self.workload.owners.keys_spec().len(),
                    *owner == self.workload.owners.vals_spec()[oi as int],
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
                    _base@(b)
                        + seq_sum(
                            self.workload.owners.vals_spec().subrange(0, (oi + 1) as int),
                            super::f_owner_refs(b),
                        )
                };
                assert(owner.tables@.subrange(0, owner.tables@.len() as int) =~= owner.tables@);
                assert(self.workload.owners.vals_spec().subrange(0, oi as int).push(*owner)
                    =~= self.workload.owners.vals_spec().subrange(0, (oi + 1) as int));
                assert forall|b: BlockId| #[trigger] t_end(b) == next_oi(b) by {
                    lemma_seq_sum_push(
                        self.workload.owners.vals_spec().subrange(0, oi as int),
                        *owner,
                        super::f_owner_refs(b),
                    );
                };
                lemma_counts_match_ext(counts@, t_end, next_oi);
            }
            oi = oi + 1;
        }
        proof {
            self.workload.owners.lemma_wf_lens();
            let f_end = |b: BlockId| {
                _base@(b)
                    + seq_sum(
                        self.workload.owners.vals_spec().subrange(0, self.workload.owners.vals_spec().len() as int),
                        super::f_owner_refs(b),
                    )
            };
            let f_full =
                |b: BlockId| _base@(b) + seq_sum(self.workload.owners.vals_spec(), super::f_owner_refs(b));
            assert(self.workload.owners.vals_spec().subrange(0, self.workload.owners.vals_spec().len() as int)
                =~= self.workload.owners.vals_spec());
            lemma_counts_match_ext(counts@, f_end, f_full);
        }
        Ok(())
    }

    /// Accumulates all references from `self.workload.groups` deferred queues into `counts`.
    fn count_groups(
        &self,
        counts: &mut Vec<u32>,
        _base: Ghost<spec_fn(BlockId) -> nat>,
    ) -> (res: Result<(), String>)
        requires
            self.struct_inv(),
            counts_match(old(counts)@, _base@),
        ensures
            match res {
                Ok(()) => {
                    &&& final(counts)@.len() == old(counts)@.len()
                    &&& counts_match(
                        final(counts)@,
                        |bid: BlockId| {
                            _base@(bid) + seq_sum(self.workload.groups.vals_spec(), super::f_group_refs(bid))
                        },
                    )
                },
                Err(_) => true,
            },
    {
        proof {
            let f0 = |bid: BlockId| {
                _base@(bid)
                    + seq_sum(self.workload.groups.vals_spec().subrange(0, 0), super::f_group_refs(bid))
            };
            assert forall|bid: BlockId| #[trigger] _base@(bid) == f0(bid) by {
                assert(self.workload.groups.vals_spec().subrange(0, 0) =~= Seq::<super::Group>::empty());
            };
            lemma_counts_match_ext(counts@, _base@, f0);
        }
        let mut gi: usize = 0;
        while gi < self.workload.groups.len()
            invariant
                self.struct_inv(),
                0 <= gi <= self.workload.groups.keys_spec().len(),
                counts@.len() == old(counts)@.len(),
                counts_match(
                    counts@,
                    |bid: BlockId| {
                        _base@(bid)
                            + seq_sum(
                                self.workload.groups.vals_spec().subrange(0, gi as int),
                                super::f_group_refs(bid),
                            )
                    },
                ),
            decreases self.workload.groups.keys_spec().len() - gi,
        {
            let grp = self.workload.groups.val_at(gi);
            let deferred = &grp.deferred;
            let ghost prefix_f = |b: BlockId| {
                _base@(b)
                    + seq_sum(
                        self.workload.groups.vals_spec().subrange(0, gi as int),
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
                    0 <= gi < self.workload.groups.keys_spec().len(),
                    *grp == self.workload.groups.vals_spec()[gi as int],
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
                    _base@(b)
                        + seq_sum(
                            self.workload.groups.vals_spec().subrange(0, (gi + 1) as int),
                            super::f_group_refs(b),
                        )
                };
                assert(deferred@.subrange(0, deferred@.len() as int) =~= deferred@);
                assert(self.workload.groups.vals_spec().subrange(0, gi as int).push(*grp)
                    =~= self.workload.groups.vals_spec().subrange(0, (gi + 1) as int));
                assert forall|b: BlockId| #[trigger] d_end(b) == next_gi(b) by {
                    lemma_seq_sum_push(
                        self.workload.groups.vals_spec().subrange(0, gi as int),
                        *grp,
                        super::f_group_refs(b),
                    );
                };
                lemma_counts_match_ext(counts@, d_end, next_gi);
            }
            gi = gi + 1;
        }
        proof {
            self.workload.groups.lemma_wf_lens();
            let f_end = |b: BlockId| {
                _base@(b)
                    + seq_sum(
                        self.workload.groups.vals_spec().subrange(0, self.workload.groups.vals_spec().len() as int),
                        super::f_group_refs(b),
                    )
            };
            let f_full =
                |b: BlockId| _base@(b) + seq_sum(self.workload.groups.vals_spec(), super::f_group_refs(b));
            assert(self.workload.groups.vals_spec().subrange(0, self.workload.groups.vals_spec().len() as int)
                =~= self.workload.groups.vals_spec());
            lemma_counts_match_ext(counts@, f_end, f_full);
        }
        Ok(())
    }

    /// Accumulates all references from `self.store.holds` into `counts`.
    fn count_holds(
        &self,
        counts: &mut Vec<u32>,
        _base: Ghost<spec_fn(BlockId) -> nat>,
    ) -> (res: Result<(), String>)
        requires
            self.struct_inv(),
            counts_match(old(counts)@, _base@),
        ensures
            match res {
                Ok(()) => {
                    &&& final(counts)@.len() == old(counts)@.len()
                    &&& counts_match(
                        final(counts)@,
                        |bid: BlockId| {
                            _base@(bid)
                                + seq_sum(self.store.holds.vals_spec(), super::f_vec_bid_refs(bid))
                        },
                    )
                },
                Err(_) => true,
            },
    {
        proof {
            let f0 = |bid: BlockId| {
                _base@(bid)
                    + seq_sum(self.store.holds.vals_spec().subrange(0, 0), super::f_vec_bid_refs(bid))
            };
            assert forall|bid: BlockId| #[trigger] _base@(bid) == f0(bid) by {
                assert(self.store.holds.vals_spec().subrange(0, 0) =~= Seq::<Vec<BlockId>>::empty());
            };
            lemma_counts_match_ext(counts@, _base@, f0);
        }
        let mut hi: usize = 0;
        while hi < self.store.holds.len()
            invariant
                self.struct_inv(),
                0 <= hi <= self.store.holds.keys_spec().len(),
                counts@.len() == old(counts)@.len(),
                counts_match(
                    counts@,
                    |bid: BlockId| {
                        _base@(bid)
                            + seq_sum(
                                self.store.holds.vals_spec().subrange(0, hi as int),
                                super::f_vec_bid_refs(bid),
                            )
                    },
                ),
            decreases self.store.holds.keys_spec().len() - hi,
        {
            let blks = self.store.holds.val_at(hi);
            let ghost pre_f = |b: BlockId| {
                _base@(b)
                    + seq_sum(
                        self.store.holds.vals_spec().subrange(0, hi as int),
                        super::f_vec_bid_refs(b),
                    )
            };
            count_bids(counts, blks, Ghost(pre_f))?;
            proof {
                let post_f = |b: BlockId| pre_f(b) + super::bid_seq_count(blks@, b);
                let next_f = |b: BlockId| {
                    _base@(b)
                        + seq_sum(
                            self.store.holds.vals_spec().subrange(0, (hi + 1) as int),
                            super::f_vec_bid_refs(b),
                        )
                };
                assert(self.store.holds.vals_spec().subrange(0, hi as int).push(*blks)
                    =~= self.store.holds.vals_spec().subrange(0, (hi + 1) as int));
                assert forall|b: BlockId| #[trigger] post_f(b) == next_f(b) by {
                    lemma_seq_sum_push(
                        self.store.holds.vals_spec().subrange(0, hi as int),
                        *blks,
                        super::f_vec_bid_refs(b),
                    );
                };
                lemma_counts_match_ext(counts@, post_f, next_f);
            }
            hi = hi + 1;
        }
        proof {
            self.store.holds.lemma_wf_lens();
            let f_end = |b: BlockId| {
                _base@(b)
                    + seq_sum(
                        self.store.holds.vals_spec().subrange(0, self.store.holds.vals_spec().len() as int),
                        super::f_vec_bid_refs(b),
                    )
            };
            let f_full =
                |b: BlockId| _base@(b) + seq_sum(self.store.holds.vals_spec(), super::f_vec_bid_refs(b));
            assert(self.store.holds.vals_spec().subrange(0, self.store.holds.vals_spec().len() as int)
                =~= self.store.holds.vals_spec());
            lemma_counts_match_ext(counts@, f_end, f_full);
        }
        Ok(())
    }

    /// Accumulates all references from `self.handoffs.borrows` into `counts`.
    fn count_borrows(
        &self,
        counts: &mut Vec<u32>,
        _base: Ghost<spec_fn(BlockId) -> nat>,
    ) -> (res: Result<(), String>)
        requires
            self.struct_inv(),
            counts_match(old(counts)@, _base@),
        ensures
            match res {
                Ok(()) => {
                    &&& final(counts)@.len() == old(counts)@.len()
                    &&& counts_match(
                        final(counts)@,
                        |bid: BlockId| {
                            _base@(bid)
                                + seq_sum(self.handoffs.borrows.vals_spec(), super::f_vec_bid_refs(bid))
                        },
                    )
                },
                Err(_) => true,
            },
    {
        proof {
            let f0 = |bid: BlockId| {
                _base@(bid)
                    + seq_sum(self.handoffs.borrows.vals_spec().subrange(0, 0), super::f_vec_bid_refs(bid))
            };
            assert forall|bid: BlockId| #[trigger] _base@(bid) == f0(bid) by {
                assert(self.handoffs.borrows.vals_spec().subrange(0, 0) =~= Seq::<Vec<BlockId>>::empty());
            };
            lemma_counts_match_ext(counts@, _base@, f0);
        }
        let mut bi: usize = 0;
        while bi < self.handoffs.borrows.len()
            invariant
                self.struct_inv(),
                0 <= bi <= self.handoffs.borrows.keys_spec().len(),
                counts@.len() == old(counts)@.len(),
                counts_match(
                    counts@,
                    |bid: BlockId| {
                        _base@(bid)
                            + seq_sum(
                                self.handoffs.borrows.vals_spec().subrange(0, bi as int),
                                super::f_vec_bid_refs(bid),
                            )
                    },
                ),
            decreases self.handoffs.borrows.keys_spec().len() - bi,
        {
            let blks = self.handoffs.borrows.val_at(bi);
            let ghost pre_f = |b: BlockId| {
                _base@(b)
                    + seq_sum(
                        self.handoffs.borrows.vals_spec().subrange(0, bi as int),
                        super::f_vec_bid_refs(b),
                    )
            };
            count_bids(counts, blks, Ghost(pre_f))?;
            proof {
                let post_f = |b: BlockId| pre_f(b) + super::bid_seq_count(blks@, b);
                let next_f = |b: BlockId| {
                    _base@(b)
                        + seq_sum(
                            self.handoffs.borrows.vals_spec().subrange(0, (bi + 1) as int),
                            super::f_vec_bid_refs(b),
                        )
                };
                assert(self.handoffs.borrows.vals_spec().subrange(0, bi as int).push(*blks)
                    =~= self.handoffs.borrows.vals_spec().subrange(0, (bi + 1) as int));
                assert forall|b: BlockId| #[trigger] post_f(b) == next_f(b) by {
                    lemma_seq_sum_push(
                        self.handoffs.borrows.vals_spec().subrange(0, bi as int),
                        *blks,
                        super::f_vec_bid_refs(b),
                    );
                };
                lemma_counts_match_ext(counts@, post_f, next_f);
            }
            bi = bi + 1;
        }
        proof {
            self.handoffs.borrows.lemma_wf_lens();
            let f_end = |b: BlockId| {
                _base@(b)
                    + seq_sum(
                        self.handoffs.borrows.vals_spec().subrange(0, self.handoffs.borrows.vals_spec().len() as int),
                        super::f_vec_bid_refs(b),
                    )
            };
            let f_full =
                |b: BlockId| _base@(b) + seq_sum(self.handoffs.borrows.vals_spec(), super::f_vec_bid_refs(b));
            assert(self.handoffs.borrows.vals_spec().subrange(0, self.handoffs.borrows.vals_spec().len() as int)
                =~= self.handoffs.borrows.vals_spec());
            lemma_counts_match_ext(counts@, f_end, f_full);
        }
        Ok(())
    }

    /// Accumulates all references from `self.paging.placing` into `counts`.
    fn count_placing(
        &self,
        counts: &mut Vec<u32>,
        _base: Ghost<spec_fn(BlockId) -> nat>,
    ) -> (res: Result<(), String>)
        requires
            self.struct_inv(),
            counts_match(old(counts)@, _base@),
        ensures
            match res {
                Ok(()) => {
                    &&& final(counts)@.len() == old(counts)@.len()
                    &&& counts_match(
                        final(counts)@,
                        |bid: BlockId| {
                            _base@(bid)
                                + seq_sum(self.paging.placing.vals_spec(), super::f_placing_refs(bid))
                        },
                    )
                },
                Err(_) => true,
            },
    {
        proof {
            let f0 = |bid: BlockId| {
                _base@(bid)
                    + seq_sum(self.paging.placing.vals_spec().subrange(0, 0), super::f_placing_refs(bid))
            };
            assert forall|bid: BlockId| #[trigger] _base@(bid) == f0(bid) by {
                assert(self.paging.placing.vals_spec().subrange(0, 0) =~= Seq::<super::pages::Placing>::empty());
            };
            lemma_counts_match_ext(counts@, _base@, f0);
        }
        let mut pi: usize = 0;
        while pi < self.paging.placing.len()
            invariant
                self.struct_inv(),
                0 <= pi <= self.paging.placing.keys_spec().len(),
                counts@.len() == old(counts)@.len(),
                counts_match(
                    counts@,
                    |bid: BlockId| {
                        _base@(bid)
                            + seq_sum(
                                self.paging.placing.vals_spec().subrange(0, pi as int),
                                super::f_placing_refs(bid),
                            )
                    },
                ),
            decreases self.paging.placing.keys_spec().len() - pi,
        {
            let p = self.paging.placing.val_at(pi);
            let listed = &p.blocks;
            let ghost prefix_f = |b: BlockId| {
                _base@(b)
                    + seq_sum(
                        self.paging.placing.vals_spec().subrange(0, pi as int),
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
                    _base@(b)
                        + seq_sum(
                            self.paging.placing.vals_spec().subrange(0, (pi + 1) as int),
                            super::f_placing_refs(b),
                        )
                };
                assert(listed@.subrange(0, listed@.len() as int) =~= listed@);
                assert(self.paging.placing.vals_spec().subrange(0, pi as int).push(*p)
                    =~= self.paging.placing.vals_spec().subrange(0, (pi + 1) as int));
                assert forall|b: BlockId| #[trigger] j_end(b) == next_pi(b) by {
                    lemma_seq_sum_push(
                        self.paging.placing.vals_spec().subrange(0, pi as int),
                        *p,
                        super::f_placing_refs(b),
                    );
                };
                lemma_counts_match_ext(counts@, j_end, next_pi);
            }
            pi = pi + 1;
        }
        proof {
            self.paging.placing.lemma_wf_lens();
            let f_end = |b: BlockId| {
                _base@(b)
                    + seq_sum(
                        self.paging.placing.vals_spec().subrange(0, self.paging.placing.vals_spec().len() as int),
                        super::f_placing_refs(b),
                    )
            };
            let f_full =
                |b: BlockId| _base@(b) + seq_sum(self.paging.placing.vals_spec(), super::f_placing_refs(b));
            assert(self.paging.placing.vals_spec().subrange(0, self.paging.placing.vals_spec().len() as int)
                =~= self.paging.placing.vals_spec());
            lemma_counts_match_ext(counts@, f_end, f_full);
        }
        Ok(())
    }

    /// Accumulates all references from `self.handoffs.imported_sources` into `counts`.
    fn count_imported_sources(
        &self,
        counts: &mut Vec<u32>,
        _base: Ghost<spec_fn(BlockId) -> nat>,
    ) -> (res: Result<(), String>)
        requires
            self.struct_inv(),
            counts_match(old(counts)@, _base@),
        ensures
            match res {
                Ok(()) => {
                    &&& final(counts)@.len() == old(counts)@.len()
                    &&& counts_match(
                        final(counts)@,
                        |bid: BlockId| {
                            _base@(bid)
                                + seq_sum(
                                    self.handoffs.imported_sources.vals_spec(),
                                    super::f_bid_count(bid),
                                )
                        },
                    )
                },
                Err(_) => true,
            },
    {
        proof {
            let f0 = |bid: BlockId| {
                _base@(bid)
                    + seq_sum(
                        self.handoffs.imported_sources.vals_spec().subrange(0, 0),
                        super::f_bid_count(bid),
                    )
            };
            assert forall|bid: BlockId| #[trigger] _base@(bid) == f0(bid) by {
                assert(
                    self.handoffs.imported_sources.vals_spec().subrange(0, 0)
                        =~= Seq::<BlockId>::empty()
                );
            };
            lemma_counts_match_ext(counts@, _base@, f0);
        }
        let mut ii: usize = 0;
        while ii < self.handoffs.imported_sources.len()
            invariant
                self.struct_inv(),
                counts@.len() == old(counts)@.len(),
                0 <= ii <= self.handoffs.imported_sources.keys_spec().len(),
                counts_match(
                    counts@,
                    |bid: BlockId| {
                        _base@(bid)
                            + seq_sum(
                                self.handoffs.imported_sources.vals_spec().subrange(0, ii as int),
                                super::f_bid_count(bid),
                            )
                    },
                ),
            decreases self.handoffs.imported_sources.keys_spec().len() - ii,
        {
            let b_val = *self.handoffs.imported_sources.val_at(ii);
            let ghost pre_counts = counts@;
            let ghost pre_f = |bid: BlockId| {
                _base@(bid)
                    + seq_sum(
                        self.handoffs.imported_sources.vals_spec().subrange(0, ii as int),
                        super::f_bid_count(bid),
                    )
            };
            count_inc(counts, b_val)?;
            proof {
                self.handoffs.imported_sources.lemma_wf_lens();
                let next_f = |bid: BlockId| {
                    _base@(bid)
                        + seq_sum(
                            self.handoffs.imported_sources.vals_spec().subrange(0, (ii + 1) as int),
                            super::f_bid_count(bid),
                        )
                };
                assert(self.handoffs.imported_sources.vals_spec().subrange(0, ii as int).push(b_val)
                    =~= self.handoffs.imported_sources.vals_spec().subrange(0, (ii + 1) as int));
                assert forall|bid: BlockId|
                    #[trigger] next_f(bid) == pre_f(bid) + (if bid == b_val { 1nat } else { 0nat })
                by {
                    lemma_seq_sum_push(
                        self.handoffs.imported_sources.vals_spec().subrange(0, ii as int),
                        b_val,
                        super::f_bid_count(bid),
                    );
                };
                lemma_counts_match_inc(pre_counts, counts@, b_val, pre_f, next_f);
            }
            ii = ii + 1;
        }
        proof {
            self.handoffs.imported_sources.lemma_wf_lens();
            let f_end = |bid: BlockId| {
                _base@(bid)
                    + seq_sum(
                        self.handoffs.imported_sources
                            .vals_spec()
                            .subrange(0, self.handoffs.imported_sources.vals_spec().len() as int),
                        super::f_bid_count(bid),
                    )
            };
            let f_full = |bid: BlockId| {
                _base@(bid) + seq_sum(self.handoffs.imported_sources.vals_spec(), super::f_bid_count(bid))
            };
            assert(
                self.handoffs.imported_sources
                    .vals_spec()
                    .subrange(0, self.handoffs.imported_sources.vals_spec().len() as int)
                    =~= self.handoffs.imported_sources.vals_spec()
            );
            lemma_counts_match_ext(counts@, f_end, f_full);
        }
        Ok(())
    }

    /// Accumulates all references from `self.workload.copies` into `counts`.
    fn count_copies(
        &self,
        counts: &mut Vec<u32>,
        _base: Ghost<spec_fn(BlockId) -> nat>,
    ) -> (res: Result<(), String>)
        requires
            self.struct_inv(),
            counts_match(old(counts)@, _base@),
        ensures
            match res {
                Ok(()) => {
                    &&& final(counts)@.len() == old(counts)@.len()
                    &&& counts_match(
                        final(counts)@,
                        |bid: BlockId| {
                            _base@(bid)
                                + seq_sum(self.workload.copies.vals_spec(), super::f_copy_list_refs(bid))
                        },
                    )
                },
                Err(_) => true,
            },
    {
        proof {
            let f0 = |bid: BlockId| {
                _base@(bid)
                    + seq_sum(self.workload.copies.vals_spec().subrange(0, 0), super::f_copy_list_refs(bid))
            };
            assert forall|bid: BlockId| #[trigger] _base@(bid) == f0(bid) by {
                assert(self.workload.copies.vals_spec().subrange(0, 0) =~= Seq::<Vec<Copy>>::empty());
            };
            lemma_counts_match_ext(counts@, _base@, f0);
        }
        let mut cpi: usize = 0;
        while cpi < self.workload.copies.len()
            invariant
                self.struct_inv(),
                0 <= cpi <= self.workload.copies.keys_spec().len(),
                counts@.len() == old(counts)@.len(),
                counts_match(
                    counts@,
                    |bid: BlockId| {
                        _base@(bid)
                            + seq_sum(
                                self.workload.copies.vals_spec().subrange(0, cpi as int),
                                super::f_copy_list_refs(bid),
                            )
                    },
                ),
            decreases self.workload.copies.keys_spec().len() - cpi,
        {
            let list = self.workload.copies.val_at(cpi);
            let ghost prefix_f = |b: BlockId| {
                _base@(b)
                    + seq_sum(
                        self.workload.copies.vals_spec().subrange(0, cpi as int),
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
                    _base@(b)
                        + seq_sum(
                            self.workload.copies.vals_spec().subrange(0, (cpi + 1) as int),
                            super::f_copy_list_refs(b),
                        )
                };
                assert(list@.subrange(0, list@.len() as int) =~= list@);
                assert(self.workload.copies.vals_spec().subrange(0, cpi as int).push(*list)
                    =~= self.workload.copies.vals_spec().subrange(0, (cpi + 1) as int));
                assert forall|b: BlockId| #[trigger] j_end(b) == next_cpi(b) by {
                    lemma_seq_sum_push(
                        self.workload.copies.vals_spec().subrange(0, cpi as int),
                        *list,
                        super::f_copy_list_refs(b),
                    );
                };
                lemma_counts_match_ext(counts@, j_end, next_cpi);
            }
            cpi = cpi + 1;
        }
        proof {
            self.workload.copies.lemma_wf_lens();
            let f_end = |b: BlockId| {
                _base@(b)
                    + seq_sum(
                        self.workload.copies.vals_spec().subrange(0, self.workload.copies.vals_spec().len() as int),
                        super::f_copy_list_refs(b),
                    )
            };
            let f_full = |b: BlockId| {
                _base@(b) + seq_sum(self.workload.copies.vals_spec(), super::f_copy_list_refs(b))
            };
            assert(self.workload.copies.vals_spec().subrange(0, self.workload.copies.vals_spec().len() as int)
                =~= self.workload.copies.vals_spec());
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
            super::ghost_held_empty_map(old(self)._ghost_held@),
        ensures
            match res {
                Ok(()) => {
                    &&& final(self).struct_inv()
                    &&& final(self).refs_balanced()
                    &&& super::ghost_held_empty_map(final(self)._ghost_held@)
                    &&& final(self)._ghost_priv@ == old(self)._ghost_priv@
                    &&& final(self)._ghost_commit@ == old(self)._ghost_commit@
                    &&& super::image::same_state(*old(self), *final(self))
                    &&& super::keeps_outputs(*old(self), *final(self))
                    &&& final(self).workload.now == old(self).workload.now
                    &&& final(self).topology.regions@.len() == old(self).topology.regions@.len()
                },
                Err(_) => true,
            },
    {
        self.recount_all_regions();
        let (cached, owned) = self.holders();
        let n = self.store.blocks.len();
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
        let ghost f1 = |b: BlockId| f0(b) + seq_sum(self.store.cache.vals_spec(), super::f_entry_refs(b));
        self.count_owners(&mut counts, Ghost(f1))?;
        let ghost f2 = |b: BlockId| f1(b) + seq_sum(self.workload.owners.vals_spec(), super::f_owner_refs(b));
        self.count_groups(&mut counts, Ghost(f2))?;
        let ghost f3 = |b: BlockId| f2(b) + seq_sum(self.workload.groups.vals_spec(), super::f_group_refs(b));
        self.count_holds(&mut counts, Ghost(f3))?;
        let ghost f4 =
            |b: BlockId| f3(b) + seq_sum(self.store.holds.vals_spec(), super::f_vec_bid_refs(b));
        self.count_borrows(&mut counts, Ghost(f4))?;
        let ghost f5 =
            |b: BlockId| f4(b) + seq_sum(self.handoffs.borrows.vals_spec(), super::f_vec_bid_refs(b));
        self.count_placing(&mut counts, Ghost(f5))?;
        let ghost f6 =
            |b: BlockId| f5(b) + seq_sum(self.paging.placing.vals_spec(), super::f_placing_refs(b));
        self.count_copies(&mut counts, Ghost(f6))?;
        let ghost f7 =
            |b: BlockId| f6(b) + seq_sum(self.workload.copies.vals_spec(), super::f_copy_list_refs(b));
        self.count_imported_sources(&mut counts, Ghost(f7))?;
        let ghost f8 = |b: BlockId| {
            f7(b) + seq_sum(self.handoffs.imported_sources.vals_spec(), super::f_bid_count(b))
        };
        let ghost total_f = |b: BlockId| {
            super::principal_refs_fields(
                self.store.cache.vals_spec(),
                self.workload.owners.vals_spec(),
                self.workload.groups.vals_spec(),
                self.store.holds.vals_spec(),
                self.handoffs.borrows.vals_spec(),
                self.paging.placing.vals_spec(),
                self.workload.copies.vals_spec(),
                self.handoffs.imported_sources.vals_spec(),
                b,
            )
        };
        proof {
            lemma_counts_match_ext(counts@, f8, total_f);
        }

        let mut bid: usize = 0;
        while bid < n
            invariant
                self.struct_inv(),
                self._ghost_held@ == old(self)._ghost_held@,
                self._ghost_priv@ == old(self)._ghost_priv@,
                self._ghost_commit@ == old(self)._ghost_commit@,
                super::ghost_held_empty_map(self._ghost_held@),
                self.store.cache == old(self).store.cache,
                self.workload.owners == old(self).workload.owners,
                self.workload.groups == old(self).workload.groups,
                self.store.holds == old(self).store.holds,
                self.handoffs.borrows == old(self).handoffs.borrows,
                self.paging.placing == old(self).paging.placing,
                self.workload.copies == old(self).workload.copies,
                self.handoffs.imported_sources == old(self).handoffs.imported_sources,
                self.store.blocks@.len() == n,
                counts@.len() == n,
                counts_match(counts@, total_f),
                forall|b: BlockId| #[trigger] total_f(b) == super::principal_refs_fields(
                    self.store.cache.vals_spec(),
                    self.workload.owners.vals_spec(),
                    self.workload.groups.vals_spec(),
                    self.store.holds.vals_spec(),
                    self.handoffs.borrows.vals_spec(),
                    self.paging.placing.vals_spec(),
                    self.workload.copies.vals_spec(),
                    self.handoffs.imported_sources.vals_spec(),
                    b,
                ),
                super::image::same_state(*old(self), *self),
                super::keeps_outputs(*old(self), *self),
                self.workload.now == old(self).workload.now,
                self.topology.regions@.len() == old(self).topology.regions@.len(),
                0 <= bid <= n,
                forall|b: BlockId|
                    (b as int) < bid ==> #[trigger] super::block_refs_ok_fields(
                        self.store.blocks@,
                        self._ghost_held@,
                        self.store.cache.vals_spec(),
                        self.workload.owners.vals_spec(),
                        self.workload.groups.vals_spec(),
                        self.store.holds.vals_spec(),
                        self.handoffs.borrows.vals_spec(),
                        self.paging.placing.vals_spec(),
                        self.workload.copies.vals_spec(),
                        self.handoffs.imported_sources.vals_spec(),
                        b,
                    ),
            decreases n - bid,
        {
            let cnt = counts[bid];
            if self.store.blocks[bid].is_some() {
                if cnt == 0 {
                    return Err("the image holds a block with no holder".to_owned());
                }
                let c = if bid < cached.len() { cached[bid] } else { None };
                let o = if bid < owned.len() { owned[bid] } else { 0 };
                let ghost pre_blocks = self.store.blocks@;
                self.set_block_cached(bid, c);
                self.set_block_owned(bid, o);
                self.set_block_refs(bid, cnt);
                proof {
                    assert(count_matches_at(counts@, total_f, bid));
                    assert(super::held_at(self._ghost_held@, bid) == 0);
                    assert(super::block_refs_ok_fields(
                        self.store.blocks@,
                        self._ghost_held@,
                        self.store.cache.vals_spec(),
                        self.workload.owners.vals_spec(),
                        self.workload.groups.vals_spec(),
                        self.store.holds.vals_spec(),
                        self.handoffs.borrows.vals_spec(),
                        self.paging.placing.vals_spec(),
                        self.workload.copies.vals_spec(),
                        self.handoffs.imported_sources.vals_spec(),
                        bid,
                    ));
                    assert forall|b: BlockId| (b as int) < bid implies #[trigger] super::block_refs_ok_fields(
                        self.store.blocks@,
                        self._ghost_held@,
                        self.store.cache.vals_spec(),
                        self.workload.owners.vals_spec(),
                        self.workload.groups.vals_spec(),
                        self.store.holds.vals_spec(),
                        self.handoffs.borrows.vals_spec(),
                        self.paging.placing.vals_spec(),
                        self.workload.copies.vals_spec(),
                        self.handoffs.imported_sources.vals_spec(),
                        b,
                    ) by {
                        assert(super::block_refs_ok_fields(
                            pre_blocks,
                            self._ghost_held@,
                            self.store.cache.vals_spec(),
                            self.workload.owners.vals_spec(),
                            self.workload.groups.vals_spec(),
                            self.store.holds.vals_spec(),
                            self.handoffs.borrows.vals_spec(),
                            self.paging.placing.vals_spec(),
                            self.workload.copies.vals_spec(),
                            self.handoffs.imported_sources.vals_spec(),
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
                    assert(super::held_at(self._ghost_held@, bid) == 0);
                }
            }
            bid = bid + 1;
        }

        proof {
            assert forall|b: BlockId| #[trigger] super::block_refs_ok_fields(
                self.store.blocks@,
                self._ghost_held@,
                self.store.cache.vals_spec(),
                self.workload.owners.vals_spec(),
                self.workload.groups.vals_spec(),
                self.store.holds.vals_spec(),
                self.handoffs.borrows.vals_spec(),
                self.paging.placing.vals_spec(),
                self.workload.copies.vals_spec(),
                self.handoffs.imported_sources.vals_spec(),
                b,
            ) by {
                if (b as int) < n {
                    assert(0 <= (b as int) && (b as int) < n);
                } else {
                    assert(count_matches_at(counts@, total_f, b));
                    assert(super::held_at(self._ghost_held@, b) == 0);
                }
            };
        }
        Ok(())
    }

    /// Verifies full P3 unit conservation (`free ∪ held == member`) for every region in `self`,
    /// rejecting images with unaccounted non-free units.
    pub(crate) fn verify_regions_covered(&self) -> (res: Result<(), String>)
        requires
            self.struct_inv(),
        ensures
            res.is_ok() ==> super::regions_covered(self.topology.regions@, self.store.blocks@),
    {
        let n_regions = self.topology.regions.len();
        let mut rid: usize = 0;
        while rid < n_regions
            invariant
                self.struct_inv(),
                n_regions == self.topology.regions@.len(),
                0 <= rid <= n_regions,
                forall|r: int, u: int|
                    0 <= r < rid
                        && (#[trigger] self.topology.regions@[r].member_set().contains(u))
                        && !self.topology.regions@[r].free_set().contains(u)
                    ==> exists|bid: int|
                        0 <= bid < self.store.blocks@.len()
                            && (#[trigger] self.store.blocks@[bid]).is_some()
                            && super::runs_hold_unit(self.store.blocks@[bid].unwrap().runs@, r as u8, u),
            decreases n_regions - rid,
        {
            let region = &self.topology.regions[rid];
            let mut runs: Vec<(u32, u32)> = Vec::new();
            let free_s = region.free_slice();
            let mut fi: usize = 0;
            while fi < free_s.len()
                invariant
                    self.struct_inv(),
                    rid < self.topology.regions@.len(),
                    *region == self.topology.regions@[rid as int],
                    free_s@ == region.free_seq(),
                    0 <= fi <= free_s@.len(),
                    forall|k: int| 0 <= k < runs@.len() ==>
                        run_pair_covered(self.topology.regions@, self.store.blocks@, rid as int, #[trigger] runs@[k]),
                decreases free_s@.len() - fi,
            {
                let r_fi = free_s[fi];
                runs.push((r_fi.first, r_fi.count));
                proof {
                    assert(run_pair_covered(self.topology.regions@, self.store.blocks@, rid as int, (r_fi.first, r_fi.count))) by {
                        assert forall|u: int| r_fi.first as int <= u && u < r_fi.first as int + r_fi.count as int implies
                            self.topology.regions@[rid as int].free_set().contains(u)
                        by {
                            assert(free_s@[fi as int] == r_fi);
                            assert(super::region::runs_contains_unit(region.free_seq(), u));
                        };
                    };
                }
                fi = fi + 1;
            }
            let out_s = region.outside_slice();
            let mut oi: usize = 0;
            while oi < out_s.len()
                invariant
                    self.struct_inv(),
                    rid < self.topology.regions@.len(),
                    *region == self.topology.regions@[rid as int],
                    out_s@ == region.outside_seq(),
                    0 <= oi <= out_s@.len(),
                    forall|k: int| 0 <= k < runs@.len() ==>
                        run_pair_covered(self.topology.regions@, self.store.blocks@, rid as int, #[trigger] runs@[k]),
                decreases out_s@.len() - oi,
            {
                let r_oi = out_s[oi];
                runs.push((r_oi.first, r_oi.count));
                proof {
                    assert(run_pair_covered(self.topology.regions@, self.store.blocks@, rid as int, (r_oi.first, r_oi.count))) by {
                        assert forall|u: int| r_oi.first as int <= u && u < r_oi.first as int + r_oi.count as int implies
                            self.topology.regions@[rid as int].outside_set().contains(u)
                        by {
                            assert(out_s@[oi as int] == r_oi);
                            assert(super::region::runs_contains_unit(region.outside_seq(), u));
                        };
                    };
                }
                oi = oi + 1;
            }
            let mut bi: usize = 0;
            while bi < self.store.blocks.len()
                invariant
                    self.struct_inv(),
                    rid < self.topology.regions@.len(),
                    0 <= bi <= self.store.blocks@.len(),
                    forall|k: int| 0 <= k < runs@.len() ==>
                        run_pair_covered(self.topology.regions@, self.store.blocks@, rid as int, #[trigger] runs@[k]),
                decreases self.store.blocks@.len() - bi,
            {
                if let Some(b) = &self.store.blocks[bi] {
                    let mut si: usize = 0;
                    while si < b.runs.len()
                        invariant
                            self.struct_inv(),
                            rid < self.topology.regions@.len(),
                            bi < self.store.blocks@.len(),
                            self.store.blocks@[bi as int] == Some(*b),
                            0 <= si <= b.runs@.len(),
                            forall|k: int| 0 <= k < runs@.len() ==>
                                run_pair_covered(self.topology.regions@, self.store.blocks@, rid as int, #[trigger] runs@[k]),
                        decreases b.runs@.len() - si,
                    {
                        let run = b.runs[si];
                        if (run.region as usize) == rid {
                            runs.push((run.first, run.count));
                            proof {
                                assert(run_pair_covered(self.topology.regions@, self.store.blocks@, rid as int, (run.first, run.count))) by {
                                    assert forall|u: int|
                                        run.first as int <= u && u < run.first as int + run.count as int
                                    implies #[trigger] unit_covered(self.topology.regions@, self.store.blocks@, rid as int, u)
                                    by {
                                        assert(self.store.blocks@[bi as int].unwrap().runs@[si as int] == run);
                                        assert(run.unit_set().contains(u));
                                        assert(super::runs_hold_unit(self.store.blocks@[bi as int].unwrap().runs@, rid as u8, u));
                                    };
                                };
                            }
                        }
                        si = si + 1;
                    }
                }
                bi = bi + 1;
            }
            let ghost pre_sort = runs@;
            sort_u32_pairs(&mut runs);
            proof {
                assert forall|k: int| 0 <= k < runs@.len() implies
                    run_pair_covered(self.topology.regions@, self.store.blocks@, rid as int, #[trigger] runs@[k])
                by {
                    assert(super::util::pair_in_seq(pre_sort, runs@[k]));
                    let j = choose|j: int| 0 <= j < pre_sort.len() && pre_sort[j] == runs@[k];
                    assert(run_pair_covered(self.topology.regions@, self.store.blocks@, rid as int, pre_sort[j]));
                };
            }
            let (lo, limit) = region.span();
            let mut next: u64 = lo as u64;
            let mut rj: usize = 0;
            while rj < runs.len()
                invariant
                    self.struct_inv(),
                    rid < self.topology.regions@.len(),
                    (lo, limit) == self.topology.regions@[rid as int].span_spec(),
                    lo as u64 <= next <= limit as u64,
                    0 <= rj <= runs@.len(),
                    forall|k: int| 0 <= k < runs@.len() ==>
                        run_pair_covered(self.topology.regions@, self.store.blocks@, rid as int, #[trigger] runs@[k]),
                    forall|u: int|
                        lo as int <= u && u < next as int ==>
                            #[trigger] unit_covered(self.topology.regions@, self.store.blocks@, rid as int, u),
                decreases runs@.len() - rj,
            {
                let (first, count) = runs[rj];
                let first64 = first as u64;
                let end64 = first64 + count as u64;
                if first64 != next || end64 > limit as u64 {
                    return Err("the image has a region unit held by no free, outside, or live block run".to_owned());
                }
                proof {
                    assert(run_pair_covered(self.topology.regions@, self.store.blocks@, rid as int, runs@[rj as int]));
                }
                next = end64;
                rj = rj + 1;
            }
            if next != limit as u64 {
                return Err("the image has region units not covered up to its span limit".to_owned());
            }
            proof {
                assert forall|u: int|
                    (#[trigger] self.topology.regions@[rid as int].member_set().contains(u))
                        && !self.topology.regions@[rid as int].free_set().contains(u)
                    implies exists|bid: int|
                        0 <= bid < self.store.blocks@.len()
                            && (#[trigger] self.store.blocks@[bid]).is_some()
                            && super::runs_hold_unit(self.store.blocks@[bid].unwrap().runs@, rid as u8, u)
                by {
                    assert(lo as int <= u && u < limit as int);
                    assert(unit_covered(self.topology.regions@, self.store.blocks@, rid as int, u));
                    assert(!self.topology.regions@[rid as int].outside_set().contains(u));
                };
            }
            rid = rid + 1;
        }
        Ok(())
    }

    /// Counts device-cached (`cd`) and host-cached (`ch`) references per block across `self.store.cache`.
    fn count_cache_roles(&self) -> (res: Result<(Vec<u32>, Vec<u32>), String>)
        requires
            self.struct_inv(),
        ensures
            match res {
                Ok((cd, ch)) => {
                    &&& cd@.len() == self.store.blocks@.len()
                    &&& ch@.len() == self.store.blocks@.len()
                    &&& counts_match(cd@, |bid: BlockId| seq_sum(self.store.cache.vals_spec(), super::f_entry_device_refs(bid)))
                    &&& counts_match(ch@, |bid: BlockId| seq_sum(self.store.cache.vals_spec(), super::f_entry_host_refs(bid)))
                }
                Err(_) => true,
            },
    {
        let n = self.store.blocks.len();
        let mut cd = zero_counts(n);
        let mut ch = zero_counts(n);
        proof {
            self.store.cache.lemma_wf_lens();
            let cd0 = |b: BlockId| seq_sum(self.store.cache.vals_spec().subrange(0, 0), super::f_entry_device_refs(b));
            let ch0 = |b: BlockId| seq_sum(self.store.cache.vals_spec().subrange(0, 0), super::f_entry_host_refs(b));
            assert(self.store.cache.vals_spec().subrange(0, 0) =~= Seq::<super::Entry>::empty());
            lemma_counts_match_ext(cd@, |_b: BlockId| 0nat, cd0);
            lemma_counts_match_ext(ch@, |_b: BlockId| 0nat, ch0);
        }
        let mut ci: usize = 0;
        while ci < self.store.cache.len()
            invariant
                self.struct_inv(),
                0 <= ci <= self.store.cache.keys_spec().len(),
                cd@.len() == n,
                ch@.len() == n,
                counts_match(cd@, |b: BlockId| seq_sum(self.store.cache.vals_spec().subrange(0, ci as int), super::f_entry_device_refs(b))),
                counts_match(ch@, |b: BlockId| seq_sum(self.store.cache.vals_spec().subrange(0, ci as int), super::f_entry_host_refs(b))),
            decreases self.store.cache.keys_spec().len() - ci,
        {
            let entry = self.store.cache.val_at(ci);
            let ghost cd_pref = |b: BlockId| seq_sum(self.store.cache.vals_spec().subrange(0, ci as int), super::f_entry_device_refs(b));
            let ghost ch_pref = |b: BlockId| seq_sum(self.store.cache.vals_spec().subrange(0, ci as int), super::f_entry_host_refs(b));
            proof {
                let d0 = |b: BlockId| cd_pref(b) + seq_sum(entry.device@.subrange(0, 0), super::f_device_refs(b));
                assert(entry.device@.subrange(0, 0) =~= Seq::<(BlockId, Option<u64>)>::empty());
                lemma_counts_match_ext(cd@, cd_pref, d0);
            }
            let mut di: usize = 0;
            while di < entry.device.len()
                invariant
                    self.struct_inv(),
                    0 <= ci < self.store.cache.keys_spec().len(),
                    *entry == self.store.cache.vals_spec()[ci as int],
                    0 <= di <= entry.device@.len(),
                    cd@.len() == n,
                    counts_match(cd@, |b: BlockId| cd_pref(b) + seq_sum(entry.device@.subrange(0, di as int), super::f_device_refs(b))),
                decreases entry.device@.len() - di,
            {
                let bid = entry.device[di].0;
                let ghost pre_cd = cd@;
                let ghost pre_f = |b: BlockId| cd_pref(b) + seq_sum(entry.device@.subrange(0, di as int), super::f_device_refs(b));
                let ghost next_f = |b: BlockId| cd_pref(b) + seq_sum(entry.device@.subrange(0, (di + 1) as int), super::f_device_refs(b));
                count_inc(&mut cd, bid)?;
                proof {
                    assert(entry.device@.subrange(0, di as int).push(entry.device@[di as int]) =~= entry.device@.subrange(0, (di + 1) as int));
                    assert forall|b: BlockId| #[trigger] next_f(b) == pre_f(b) + (if b == bid { 1nat } else { 0nat }) by {
                        lemma_seq_sum_push(entry.device@.subrange(0, di as int), entry.device@[di as int], super::f_device_refs(b));
                    };
                    lemma_counts_match_inc(pre_cd, cd@, bid, pre_f, next_f);
                }
                di = di + 1;
            }
            let ghost pre_ch = ch@;
            if let Some((hid, _, _)) = entry.host {
                count_inc(&mut ch, hid)?;
                proof {
                    let next_ch = |b: BlockId| seq_sum(self.store.cache.vals_spec().subrange(0, (ci + 1) as int), super::f_entry_host_refs(b));
                    assert(self.store.cache.vals_spec().subrange(0, ci as int).push(*entry) =~= self.store.cache.vals_spec().subrange(0, (ci + 1) as int));
                    assert forall|b: BlockId| #[trigger] next_ch(b) == ch_pref(b) + (if b == hid { 1nat } else { 0nat }) by {
                        lemma_seq_sum_push(self.store.cache.vals_spec().subrange(0, ci as int), *entry, super::f_entry_host_refs(b));
                    };
                    lemma_counts_match_inc(pre_ch, ch@, hid, ch_pref, next_ch);
                }
            } else {
                proof {
                    let next_ch = |b: BlockId| seq_sum(self.store.cache.vals_spec().subrange(0, (ci + 1) as int), super::f_entry_host_refs(b));
                    assert(self.store.cache.vals_spec().subrange(0, ci as int).push(*entry) =~= self.store.cache.vals_spec().subrange(0, (ci + 1) as int));
                    assert forall|b: BlockId| #[trigger] ch_pref(b) == next_ch(b) by {
                        lemma_seq_sum_push(self.store.cache.vals_spec().subrange(0, ci as int), *entry, super::f_entry_host_refs(b));
                    };
                    lemma_counts_match_ext(ch@, ch_pref, next_ch);
                }
            }
            proof {
                let d_end = |b: BlockId| cd_pref(b) + seq_sum(entry.device@.subrange(0, entry.device@.len() as int), super::f_device_refs(b));
                let next_cd = |b: BlockId| seq_sum(self.store.cache.vals_spec().subrange(0, (ci + 1) as int), super::f_entry_device_refs(b));
                assert(entry.device@.subrange(0, entry.device@.len() as int) =~= entry.device@);
                assert(self.store.cache.vals_spec().subrange(0, ci as int).push(*entry) =~= self.store.cache.vals_spec().subrange(0, (ci + 1) as int));
                assert forall|b: BlockId| #[trigger] d_end(b) == next_cd(b) by {
                    lemma_seq_sum_push(self.store.cache.vals_spec().subrange(0, ci as int), *entry, super::f_entry_device_refs(b));
                };
                lemma_counts_match_ext(cd@, d_end, next_cd);
            }
            ci = ci + 1;
        }
        proof {
            let cd_end = |b: BlockId| seq_sum(self.store.cache.vals_spec().subrange(0, self.store.cache.vals_spec().len() as int), super::f_entry_device_refs(b));
            let cd_full = |b: BlockId| seq_sum(self.store.cache.vals_spec(), super::f_entry_device_refs(b));
            let ch_end = |b: BlockId| seq_sum(self.store.cache.vals_spec().subrange(0, self.store.cache.vals_spec().len() as int), super::f_entry_host_refs(b));
            let ch_full = |b: BlockId| seq_sum(self.store.cache.vals_spec(), super::f_entry_host_refs(b));
            assert(self.store.cache.vals_spec().subrange(0, self.store.cache.vals_spec().len() as int) =~= self.store.cache.vals_spec());
            lemma_counts_match_ext(cd@, cd_end, cd_full);
            lemma_counts_match_ext(ch@, ch_end, ch_full);
        }
        Ok((cd, ch))
    }

    /// Counts owner slot (`sl`), private table (`pr`), and shared pin (`sh`) references across `self.workload.owners`.
    fn count_owners_roles(&self) -> (res: Result<RoleCounts, String>)
        requires
            self.struct_inv(),
        ensures
            match res {
                Ok((sl, pr, sh)) => {
                    &&& sl@.len() == self.store.blocks@.len()
                    &&& pr@.len() == self.store.blocks@.len()
                    &&& sh@.len() == self.store.blocks@.len()
                    &&& counts_match(sl@, |bid: BlockId| seq_sum(self.workload.owners.vals_spec(), super::f_owner_slot_refs(bid)))
                    &&& counts_match(pr@, |bid: BlockId| seq_sum(self.workload.owners.vals_spec(), super::f_owner_priv_refs(bid)))
                    &&& counts_match(sh@, |bid: BlockId| seq_sum(self.workload.owners.vals_spec(), super::f_owner_shared_refs(bid)))
                }
                Err(_) => true,
            },
    {
        let n = self.store.blocks.len();
        let mut sl = zero_counts(n);
        let mut pr = zero_counts(n);
        let mut sh = zero_counts(n);
        proof {
            self.workload.owners.lemma_wf_lens();
            let sl0 = |b: BlockId| seq_sum(self.workload.owners.vals_spec().subrange(0, 0), super::f_owner_slot_refs(b));
            let pr0 = |b: BlockId| seq_sum(self.workload.owners.vals_spec().subrange(0, 0), super::f_owner_priv_refs(b));
            let sh0 = |b: BlockId| seq_sum(self.workload.owners.vals_spec().subrange(0, 0), super::f_owner_shared_refs(b));
            assert(self.workload.owners.vals_spec().subrange(0, 0) =~= Seq::<super::Owner>::empty());
            lemma_counts_match_ext(sl@, |_b: BlockId| 0nat, sl0);
            lemma_counts_match_ext(pr@, |_b: BlockId| 0nat, pr0);
            lemma_counts_match_ext(sh@, |_b: BlockId| 0nat, sh0);
        }
        let mut oi: usize = 0;
        while oi < self.workload.owners.len()
            invariant
                self.struct_inv(),
                0 <= oi <= self.workload.owners.keys_spec().len(),
                sl@.len() == n,
                pr@.len() == n,
                sh@.len() == n,
                counts_match(sl@, |b: BlockId| seq_sum(self.workload.owners.vals_spec().subrange(0, oi as int), super::f_owner_slot_refs(b))),
                counts_match(pr@, |b: BlockId| seq_sum(self.workload.owners.vals_spec().subrange(0, oi as int), super::f_owner_priv_refs(b))),
                counts_match(sh@, |b: BlockId| seq_sum(self.workload.owners.vals_spec().subrange(0, oi as int), super::f_owner_shared_refs(b))),
            decreases self.workload.owners.keys_spec().len() - oi,
        {
            let owner = self.workload.owners.val_at(oi);
            let ghost sl_pref = |b: BlockId| seq_sum(self.workload.owners.vals_spec().subrange(0, oi as int), super::f_owner_slot_refs(b));
            let ghost pr_pref = |b: BlockId| seq_sum(self.workload.owners.vals_spec().subrange(0, oi as int), super::f_owner_priv_refs(b));
            let ghost sh_pref = |b: BlockId| seq_sum(self.workload.owners.vals_spec().subrange(0, oi as int), super::f_owner_shared_refs(b));
            let ghost pre_sl = sl@;
            count_inc(&mut sl, owner.slot)?;
            proof {
                let next_sl = |b: BlockId| seq_sum(self.workload.owners.vals_spec().subrange(0, (oi + 1) as int), super::f_owner_slot_refs(b));
                assert(self.workload.owners.vals_spec().subrange(0, oi as int).push(*owner) =~= self.workload.owners.vals_spec().subrange(0, (oi + 1) as int));
                assert forall|b: BlockId| #[trigger] next_sl(b) == sl_pref(b) + (if b == owner.slot { 1nat } else { 0nat }) by {
                    lemma_seq_sum_push(self.workload.owners.vals_spec().subrange(0, oi as int), *owner, super::f_owner_slot_refs(b));
                };
                lemma_counts_match_inc(pre_sl, sl@, owner.slot, sl_pref, next_sl);

                let tp0 = |b: BlockId| pr_pref(b) + seq_sum(owner.tables@.subrange(0, 0), super::f_owner_table_priv_refs(b));
                let ts0 = |b: BlockId| sh_pref(b) + seq_sum(owner.tables@.subrange(0, 0), super::f_owner_table_shared_refs(b));
                assert(owner.tables@.subrange(0, 0) =~= Seq::<Vec<(u32, Held)>>::empty());
                lemma_counts_match_ext(pr@, pr_pref, tp0);
                lemma_counts_match_ext(sh@, sh_pref, ts0);
            }
            let mut ti: usize = 0;
            while ti < owner.tables.len()
                invariant
                    self.struct_inv(),
                    0 <= oi < self.workload.owners.keys_spec().len(),
                    *owner == self.workload.owners.vals_spec()[oi as int],
                    0 <= ti <= owner.tables@.len(),
                    pr@.len() == n,
                    sh@.len() == n,
                    counts_match(pr@, |b: BlockId| pr_pref(b) + seq_sum(owner.tables@.subrange(0, ti as int), super::f_owner_table_priv_refs(b))),
                    counts_match(sh@, |b: BlockId| sh_pref(b) + seq_sum(owner.tables@.subrange(0, ti as int), super::f_owner_table_shared_refs(b))),
                decreases owner.tables@.len() - ti,
            {
                let table = &owner.tables[ti];
                let ghost tpr = |b: BlockId| pr_pref(b) + seq_sum(owner.tables@.subrange(0, ti as int), super::f_owner_table_priv_refs(b));
                let ghost tsh = |b: BlockId| sh_pref(b) + seq_sum(owner.tables@.subrange(0, ti as int), super::f_owner_table_shared_refs(b));
                proof {
                    let jp0 = |b: BlockId| tpr(b) + seq_sum(table@.subrange(0, 0), super::f_held_priv_refs(b));
                    let js0 = |b: BlockId| tsh(b) + seq_sum(table@.subrange(0, 0), super::f_held_shared_refs(b));
                    assert(table@.subrange(0, 0) =~= Seq::<(u32, Held)>::empty());
                    lemma_counts_match_ext(pr@, tpr, jp0);
                    lemma_counts_match_ext(sh@, tsh, js0);
                }
                let mut tj: usize = 0;
                while tj < table.len()
                    invariant
                        0 <= tj <= table@.len(),
                        pr@.len() == n,
                        sh@.len() == n,
                        counts_match(pr@, |b: BlockId| tpr(b) + seq_sum(table@.subrange(0, tj as int), super::f_held_priv_refs(b))),
                        counts_match(sh@, |b: BlockId| tsh(b) + seq_sum(table@.subrange(0, tj as int), super::f_held_shared_refs(b))),
                    decreases table@.len() - tj,
                {
                    let ghost pre_pr = pr@;
                    let ghost pre_sh = sh@;
                    let ghost pre_pf = |b: BlockId| tpr(b) + seq_sum(table@.subrange(0, tj as int), super::f_held_priv_refs(b));
                    let ghost pre_sf = |b: BlockId| tsh(b) + seq_sum(table@.subrange(0, tj as int), super::f_held_shared_refs(b));
                    let ghost next_pf = |b: BlockId| tpr(b) + seq_sum(table@.subrange(0, (tj + 1) as int), super::f_held_priv_refs(b));
                    let ghost next_sf = |b: BlockId| tsh(b) + seq_sum(table@.subrange(0, (tj + 1) as int), super::f_held_shared_refs(b));
                    match table[tj].1 {
                        Held::Private(bid) => {
                            count_inc(&mut pr, bid)?;
                            proof {
                                assert(table@.subrange(0, tj as int).push(table@[tj as int]) =~= table@.subrange(0, (tj + 1) as int));
                                assert forall|b: BlockId| #[trigger] next_pf(b) == pre_pf(b) + (if b == bid { 1nat } else { 0nat }) by {
                                    lemma_seq_sum_push(table@.subrange(0, tj as int), table@[tj as int], super::f_held_priv_refs(b));
                                };
                                assert forall|b: BlockId| #[trigger] pre_sf(b) == next_sf(b) by {
                                    lemma_seq_sum_push(table@.subrange(0, tj as int), table@[tj as int], super::f_held_shared_refs(b));
                                };
                                lemma_counts_match_inc(pre_pr, pr@, bid, pre_pf, next_pf);
                                lemma_counts_match_ext(sh@, pre_sf, next_sf);
                            }
                        }
                        Held::Shared(bid) => {
                            count_inc(&mut sh, bid)?;
                            proof {
                                assert(table@.subrange(0, tj as int).push(table@[tj as int]) =~= table@.subrange(0, (tj + 1) as int));
                                assert forall|b: BlockId| #[trigger] next_sf(b) == pre_sf(b) + (if b == bid { 1nat } else { 0nat }) by {
                                    lemma_seq_sum_push(table@.subrange(0, tj as int), table@[tj as int], super::f_held_shared_refs(b));
                                };
                                assert forall|b: BlockId| #[trigger] pre_pf(b) == next_pf(b) by {
                                    lemma_seq_sum_push(table@.subrange(0, tj as int), table@[tj as int], super::f_held_priv_refs(b));
                                };
                                lemma_counts_match_inc(pre_sh, sh@, bid, pre_sf, next_sf);
                                lemma_counts_match_ext(pr@, pre_pf, next_pf);
                            }
                        }
                    }
                    tj = tj + 1;
                }
                proof {
                    let jp_end = |b: BlockId| tpr(b) + seq_sum(table@.subrange(0, table@.len() as int), super::f_held_priv_refs(b));
                    let js_end = |b: BlockId| tsh(b) + seq_sum(table@.subrange(0, table@.len() as int), super::f_held_shared_refs(b));
                    let next_tpr = |b: BlockId| pr_pref(b) + seq_sum(owner.tables@.subrange(0, (ti + 1) as int), super::f_owner_table_priv_refs(b));
                    let next_tsh = |b: BlockId| sh_pref(b) + seq_sum(owner.tables@.subrange(0, (ti + 1) as int), super::f_owner_table_shared_refs(b));
                    assert(table@.subrange(0, table@.len() as int) =~= table@);
                    assert(owner.tables@.subrange(0, ti as int).push(*table) =~= owner.tables@.subrange(0, (ti + 1) as int));
                    assert forall|b: BlockId| #[trigger] jp_end(b) == next_tpr(b) by {
                        lemma_seq_sum_push(owner.tables@.subrange(0, ti as int), *table, super::f_owner_table_priv_refs(b));
                    };
                    assert forall|b: BlockId| #[trigger] js_end(b) == next_tsh(b) by {
                        lemma_seq_sum_push(owner.tables@.subrange(0, ti as int), *table, super::f_owner_table_shared_refs(b));
                    };
                    lemma_counts_match_ext(pr@, jp_end, next_tpr);
                    lemma_counts_match_ext(sh@, js_end, next_tsh);
                }
                ti = ti + 1;
            }
            proof {
                let tp_end = |b: BlockId| pr_pref(b) + seq_sum(owner.tables@.subrange(0, owner.tables@.len() as int), super::f_owner_table_priv_refs(b));
                let ts_end = |b: BlockId| sh_pref(b) + seq_sum(owner.tables@.subrange(0, owner.tables@.len() as int), super::f_owner_table_shared_refs(b));
                let next_pr = |b: BlockId| seq_sum(self.workload.owners.vals_spec().subrange(0, (oi + 1) as int), super::f_owner_priv_refs(b));
                let next_sh = |b: BlockId| seq_sum(self.workload.owners.vals_spec().subrange(0, (oi + 1) as int), super::f_owner_shared_refs(b));
                assert(owner.tables@.subrange(0, owner.tables@.len() as int) =~= owner.tables@);
                assert(self.workload.owners.vals_spec().subrange(0, oi as int).push(*owner) =~= self.workload.owners.vals_spec().subrange(0, (oi + 1) as int));
                assert forall|b: BlockId| #[trigger] tp_end(b) == next_pr(b) by {
                    lemma_seq_sum_push(self.workload.owners.vals_spec().subrange(0, oi as int), *owner, super::f_owner_priv_refs(b));
                };
                assert forall|b: BlockId| #[trigger] ts_end(b) == next_sh(b) by {
                    lemma_seq_sum_push(self.workload.owners.vals_spec().subrange(0, oi as int), *owner, super::f_owner_shared_refs(b));
                };
                lemma_counts_match_ext(pr@, tp_end, next_pr);
                lemma_counts_match_ext(sh@, ts_end, next_sh);
            }
            oi = oi + 1;
        }
        proof {
            assert(self.workload.owners.vals_spec().subrange(0, self.workload.owners.vals_spec().len() as int) =~= self.workload.owners.vals_spec());
            lemma_counts_match_ext(
                sl@,
                |b: BlockId| seq_sum(self.workload.owners.vals_spec().subrange(0, self.workload.owners.vals_spec().len() as int), super::f_owner_slot_refs(b)),
                |b: BlockId| seq_sum(self.workload.owners.vals_spec(), super::f_owner_slot_refs(b)),
            );
            lemma_counts_match_ext(
                pr@,
                |b: BlockId| seq_sum(self.workload.owners.vals_spec().subrange(0, self.workload.owners.vals_spec().len() as int), super::f_owner_priv_refs(b)),
                |b: BlockId| seq_sum(self.workload.owners.vals_spec(), super::f_owner_priv_refs(b)),
            );
            lemma_counts_match_ext(
                sh@,
                |b: BlockId| seq_sum(self.workload.owners.vals_spec().subrange(0, self.workload.owners.vals_spec().len() as int), super::f_owner_shared_refs(b)),
                |b: BlockId| seq_sum(self.workload.owners.vals_spec(), super::f_owner_shared_refs(b)),
            );
        }
        Ok((sl, pr, sh))
    }

    /// Counts deferred `Commit` references per block across `self.workload.groups`.
    fn count_groups_commits(&self) -> (res: Result<Vec<u32>, String>)
        requires
            self.struct_inv(),
        ensures
            match res {
                Ok(dc) => {
                    &&& dc@.len() == self.store.blocks@.len()
                    &&& counts_match(dc@, |bid: BlockId| seq_sum(self.workload.groups.vals_spec(), super::f_group_commit_refs(bid)))
                }
                Err(_) => true,
            },
    {
        let n = self.store.blocks.len();
        let mut dc = zero_counts(n);
        proof {
            self.workload.groups.lemma_wf_lens();
            assert(self.workload.groups.vals_spec().subrange(0, 0) =~= Seq::<super::Group>::empty());
            lemma_counts_match_ext(
                dc@,
                |_b: BlockId| 0nat,
                |b: BlockId| seq_sum(self.workload.groups.vals_spec().subrange(0, 0), super::f_group_commit_refs(b)),
            );
        }
        let mut gi: usize = 0;
        while gi < self.workload.groups.len()
            invariant
                self.struct_inv(),
                0 <= gi <= self.workload.groups.keys_spec().len(),
                dc@.len() == n,
                counts_match(dc@, |b: BlockId| seq_sum(self.workload.groups.vals_spec().subrange(0, gi as int), super::f_group_commit_refs(b))),
            decreases self.workload.groups.keys_spec().len() - gi,
        {
            let grp = self.workload.groups.val_at(gi);
            let deferred = &grp.deferred;
            let ghost g_pref = |b: BlockId| seq_sum(self.workload.groups.vals_spec().subrange(0, gi as int), super::f_group_commit_refs(b));
            proof {
                assert(deferred@.subrange(0, 0) =~= Seq::<(u64, Deferred)>::empty());
                lemma_counts_match_ext(
                    dc@,
                    g_pref,
                    |b: BlockId| g_pref(b) + seq_sum(deferred@.subrange(0, 0), super::f_deferred_pair_commit_refs(b)),
                );
            }
            let mut di: usize = 0;
            while di < deferred.len()
                invariant
                    0 <= di <= deferred@.len(),
                    dc@.len() == n,
                    counts_match(dc@, |b: BlockId| g_pref(b) + seq_sum(deferred@.subrange(0, di as int), super::f_deferred_pair_commit_refs(b))),
                decreases deferred@.len() - di,
            {
                let ghost pre_dc = dc@;
                let ghost pre_f = |b: BlockId| g_pref(b) + seq_sum(deferred@.subrange(0, di as int), super::f_deferred_pair_commit_refs(b));
                let ghost next_f = |b: BlockId| g_pref(b) + seq_sum(deferred@.subrange(0, (di + 1) as int), super::f_deferred_pair_commit_refs(b));
                match &deferred[di].1 {
                    Deferred::Commit { block, .. } => {
                        let bid = *block;
                        count_inc(&mut dc, bid)?;
                        proof {
                            assert(deferred@.subrange(0, di as int).push(deferred@[di as int]) =~= deferred@.subrange(0, (di + 1) as int));
                            assert forall|b: BlockId| #[trigger] next_f(b) == pre_f(b) + (if b == bid { 1nat } else { 0nat }) by {
                                lemma_seq_sum_push(deferred@.subrange(0, di as int), deferred@[di as int], super::f_deferred_pair_commit_refs(b));
                            };
                            lemma_counts_match_inc(pre_dc, dc@, bid, pre_f, next_f);
                        }
                    }
                    _ => {
                        proof {
                            assert(deferred@.subrange(0, di as int).push(deferred@[di as int]) =~= deferred@.subrange(0, (di + 1) as int));
                            assert forall|b: BlockId| #[trigger] pre_f(b) == next_f(b) by {
                                lemma_seq_sum_push(deferred@.subrange(0, di as int), deferred@[di as int], super::f_deferred_pair_commit_refs(b));
                            };
                            lemma_counts_match_ext(dc@, pre_f, next_f);
                        }
                    }
                }
                di = di + 1;
            }
            proof {
                let d_end = |b: BlockId| g_pref(b) + seq_sum(deferred@.subrange(0, deferred@.len() as int), super::f_deferred_pair_commit_refs(b));
                let next_g = |b: BlockId| seq_sum(self.workload.groups.vals_spec().subrange(0, (gi + 1) as int), super::f_group_commit_refs(b));
                assert(deferred@.subrange(0, deferred@.len() as int) =~= deferred@);
                assert(self.workload.groups.vals_spec().subrange(0, gi as int).push(*grp) =~= self.workload.groups.vals_spec().subrange(0, (gi + 1) as int));
                assert forall|b: BlockId| #[trigger] d_end(b) == next_g(b) by {
                    lemma_seq_sum_push(self.workload.groups.vals_spec().subrange(0, gi as int), *grp, super::f_group_commit_refs(b));
                };
                lemma_counts_match_ext(dc@, d_end, next_g);
            }
            gi = gi + 1;
        }
        proof {
            assert(self.workload.groups.vals_spec().subrange(0, self.workload.groups.vals_spec().len() as int) =~= self.workload.groups.vals_spec());
            lemma_counts_match_ext(
                dc@,
                |b: BlockId| seq_sum(self.workload.groups.vals_spec().subrange(0, self.workload.groups.vals_spec().len() as int), super::f_group_commit_refs(b)),
                |b: BlockId| seq_sum(self.workload.groups.vals_spec(), super::f_group_commit_refs(b)),
            );
        }
        Ok(dc)
    }

    /// Counts exclusive private-write (`cw`) and slot-write (`sw`) copy destinations across `self.workload.copies`.
    fn count_copies_roles(&self) -> (res: Result<(Vec<u32>, Vec<u32>), String>)
        requires
            self.struct_inv(),
        ensures
            match res {
                Ok((cw, sw)) => {
                    &&& cw@.len() == self.store.blocks@.len()
                    &&& sw@.len() == self.store.blocks@.len()
                    &&& counts_match(cw@, |bid: BlockId| seq_sum(self.workload.copies.vals_spec(), super::f_copy_list_priv_write_refs(bid)))
                    &&& counts_match(sw@, |bid: BlockId| seq_sum(self.workload.copies.vals_spec(), super::f_copy_list_slot_write_refs(bid)))
                }
                Err(_) => true,
            },
    {
        let n = self.store.blocks.len();
        let mut cw = zero_counts(n);
        let mut sw = zero_counts(n);
        proof {
            self.workload.copies.lemma_wf_lens();
            assert(self.workload.copies.vals_spec().subrange(0, 0) =~= Seq::<Vec<Copy>>::empty());
            lemma_counts_match_ext(
                cw@,
                |_b: BlockId| 0nat,
                |b: BlockId| seq_sum(self.workload.copies.vals_spec().subrange(0, 0), super::f_copy_list_priv_write_refs(b)),
            );
            lemma_counts_match_ext(
                sw@,
                |_b: BlockId| 0nat,
                |b: BlockId| seq_sum(self.workload.copies.vals_spec().subrange(0, 0), super::f_copy_list_slot_write_refs(b)),
            );
        }
        let mut cpi: usize = 0;
        while cpi < self.workload.copies.len()
            invariant
                self.struct_inv(),
                0 <= cpi <= self.workload.copies.keys_spec().len(),
                cw@.len() == n,
                sw@.len() == n,
                counts_match(cw@, |b: BlockId| seq_sum(self.workload.copies.vals_spec().subrange(0, cpi as int), super::f_copy_list_priv_write_refs(b))),
                counts_match(sw@, |b: BlockId| seq_sum(self.workload.copies.vals_spec().subrange(0, cpi as int), super::f_copy_list_slot_write_refs(b))),
            decreases self.workload.copies.keys_spec().len() - cpi,
        {
            let list = self.workload.copies.val_at(cpi);
            let ghost cw_pref = |b: BlockId| seq_sum(self.workload.copies.vals_spec().subrange(0, cpi as int), super::f_copy_list_priv_write_refs(b));
            let ghost sw_pref = |b: BlockId| seq_sum(self.workload.copies.vals_spec().subrange(0, cpi as int), super::f_copy_list_slot_write_refs(b));
            proof {
                assert(list@.subrange(0, 0) =~= Seq::<Copy>::empty());
                lemma_counts_match_ext(
                    cw@,
                    cw_pref,
                    |b: BlockId| cw_pref(b) + seq_sum(list@.subrange(0, 0), super::f_copy_priv_write_refs(b)),
                );
                lemma_counts_match_ext(
                    sw@,
                    sw_pref,
                    |b: BlockId| sw_pref(b) + seq_sum(list@.subrange(0, 0), super::f_copy_slot_write_refs(b)),
                );
            }
            let mut cpj: usize = 0;
            while cpj < list.len()
                invariant
                    0 <= cpj <= list@.len(),
                    cw@.len() == n,
                    sw@.len() == n,
                    counts_match(cw@, |b: BlockId| cw_pref(b) + seq_sum(list@.subrange(0, cpj as int), super::f_copy_priv_write_refs(b))),
                    counts_match(sw@, |b: BlockId| sw_pref(b) + seq_sum(list@.subrange(0, cpj as int), super::f_copy_slot_write_refs(b))),
                decreases list@.len() - cpj,
            {
                let cp = &list[cpj];
                let ghost pre_cw = cw@;
                let ghost pre_sw = sw@;
                let ghost pre_cf = |b: BlockId| cw_pref(b) + seq_sum(list@.subrange(0, cpj as int), super::f_copy_priv_write_refs(b));
                let ghost pre_sf = |b: BlockId| sw_pref(b) + seq_sum(list@.subrange(0, cpj as int), super::f_copy_slot_write_refs(b));
                let ghost next_cf = |b: BlockId| cw_pref(b) + seq_sum(list@.subrange(0, (cpj + 1) as int), super::f_copy_priv_write_refs(b));
                let ghost next_sf = |b: BlockId| sw_pref(b) + seq_sum(list@.subrange(0, (cpj + 1) as int), super::f_copy_slot_write_refs(b));
                let is_priv = !cp.fill && match cp.to {
                    Target::Owner { .. } => true,
                    Target::Entry { remote, .. } => !remote,
                    Target::Import { .. } => true,
                    Target::Slot { .. } => false,
                    Target::Memory { .. } => true,
                };
                let is_slot = !cp.fill && match cp.to {
                    Target::Slot { .. } => true,
                    Target::Owner { .. }
                    | Target::Entry { .. }
                    | Target::Import { .. }
                    | Target::Memory { .. } => false,
                };
                if is_priv {
                    count_inc(&mut cw, cp.write)?;
                    proof {
                        assert(list@.subrange(0, cpj as int).push(*cp) =~= list@.subrange(0, (cpj + 1) as int));
                        assert(super::copy_is_priv_write(*cp) && !super::copy_is_slot_write(*cp));
                        assert forall|b: BlockId| #[trigger] next_cf(b) == pre_cf(b) + (if b == cp.write { 1nat } else { 0nat }) by {
                            lemma_seq_sum_push(list@.subrange(0, cpj as int), *cp, super::f_copy_priv_write_refs(b));
                        };
                        assert forall|b: BlockId| #[trigger] pre_sf(b) == next_sf(b) by {
                            lemma_seq_sum_push(list@.subrange(0, cpj as int), *cp, super::f_copy_slot_write_refs(b));
                        };
                        lemma_counts_match_inc(pre_cw, cw@, cp.write, pre_cf, next_cf);
                        lemma_counts_match_ext(sw@, pre_sf, next_sf);
                    }
                } else if is_slot {
                    count_inc(&mut sw, cp.write)?;
                    proof {
                        assert(list@.subrange(0, cpj as int).push(*cp) =~= list@.subrange(0, (cpj + 1) as int));
                        assert(!super::copy_is_priv_write(*cp) && super::copy_is_slot_write(*cp));
                        assert forall|b: BlockId| #[trigger] next_sf(b) == pre_sf(b) + (if b == cp.write { 1nat } else { 0nat }) by {
                            lemma_seq_sum_push(list@.subrange(0, cpj as int), *cp, super::f_copy_slot_write_refs(b));
                        };
                        assert forall|b: BlockId| #[trigger] pre_cf(b) == next_cf(b) by {
                            lemma_seq_sum_push(list@.subrange(0, cpj as int), *cp, super::f_copy_priv_write_refs(b));
                        };
                        lemma_counts_match_inc(pre_sw, sw@, cp.write, pre_sf, next_sf);
                        lemma_counts_match_ext(cw@, pre_cf, next_cf);
                    }
                } else {
                    proof {
                        assert(list@.subrange(0, cpj as int).push(*cp) =~= list@.subrange(0, (cpj + 1) as int));
                        assert(!super::copy_is_priv_write(*cp) && !super::copy_is_slot_write(*cp));
                        assert forall|b: BlockId| #[trigger] pre_cf(b) == next_cf(b) by {
                            lemma_seq_sum_push(list@.subrange(0, cpj as int), *cp, super::f_copy_priv_write_refs(b));
                        };
                        assert forall|b: BlockId| #[trigger] pre_sf(b) == next_sf(b) by {
                            lemma_seq_sum_push(list@.subrange(0, cpj as int), *cp, super::f_copy_slot_write_refs(b));
                        };
                        lemma_counts_match_ext(cw@, pre_cf, next_cf);
                        lemma_counts_match_ext(sw@, pre_sf, next_sf);
                    }
                }
                cpj = cpj + 1;
            }
            proof {
                let c_end = |b: BlockId| cw_pref(b) + seq_sum(list@.subrange(0, list@.len() as int), super::f_copy_priv_write_refs(b));
                let s_end = |b: BlockId| sw_pref(b) + seq_sum(list@.subrange(0, list@.len() as int), super::f_copy_slot_write_refs(b));
                let next_c = |b: BlockId| seq_sum(self.workload.copies.vals_spec().subrange(0, (cpi + 1) as int), super::f_copy_list_priv_write_refs(b));
                let next_s = |b: BlockId| seq_sum(self.workload.copies.vals_spec().subrange(0, (cpi + 1) as int), super::f_copy_list_slot_write_refs(b));
                assert(list@.subrange(0, list@.len() as int) =~= list@);
                assert(self.workload.copies.vals_spec().subrange(0, cpi as int).push(*list) =~= self.workload.copies.vals_spec().subrange(0, (cpi + 1) as int));
                assert forall|b: BlockId| #[trigger] c_end(b) == next_c(b) by {
                    lemma_seq_sum_push(self.workload.copies.vals_spec().subrange(0, cpi as int), *list, super::f_copy_list_priv_write_refs(b));
                };
                assert forall|b: BlockId| #[trigger] s_end(b) == next_s(b) by {
                    lemma_seq_sum_push(self.workload.copies.vals_spec().subrange(0, cpi as int), *list, super::f_copy_list_slot_write_refs(b));
                };
                lemma_counts_match_ext(cw@, c_end, next_c);
                lemma_counts_match_ext(sw@, s_end, next_s);
            }
            cpi = cpi + 1;
        }
        proof {
            assert(self.workload.copies.vals_spec().subrange(0, self.workload.copies.vals_spec().len() as int) =~= self.workload.copies.vals_spec());
            lemma_counts_match_ext(
                cw@,
                |b: BlockId| seq_sum(self.workload.copies.vals_spec().subrange(0, self.workload.copies.vals_spec().len() as int), super::f_copy_list_priv_write_refs(b)),
                |b: BlockId| seq_sum(self.workload.copies.vals_spec(), super::f_copy_list_priv_write_refs(b)),
            );
            lemma_counts_match_ext(
                sw@,
                |b: BlockId| seq_sum(self.workload.copies.vals_spec().subrange(0, self.workload.copies.vals_spec().len() as int), super::f_copy_list_slot_write_refs(b)),
                |b: BlockId| seq_sum(self.workload.copies.vals_spec(), super::f_copy_list_slot_write_refs(b)),
            );
        }
        Ok((cw, sw))
    }

    /// Counts per-block worker-copy read refs (`wrd`), remote-put write refs (`put`), and fill-copy
    /// write refs (`cfl`) across `self.workload.copies`.
    fn count_copies_extra_roles(&self) -> (res: Result<RoleCounts, String>)
        requires
            self.struct_inv(),
        ensures
            match res {
                Ok((wrd, put, cfl)) => {
                    &&& wrd@.len() == self.store.blocks@.len()
                    &&& put@.len() == self.store.blocks@.len()
                    &&& cfl@.len() == self.store.blocks@.len()
                    &&& counts_match(wrd@, |bid: BlockId| seq_sum(self.workload.copies.vals_spec(), super::f_copy_list_worker_read_refs(bid)))
                    &&& counts_match(put@, |bid: BlockId| seq_sum(self.workload.copies.vals_spec(), super::f_copy_list_put_write_refs(bid)))
                    &&& counts_match(cfl@, |bid: BlockId| seq_sum(self.workload.copies.vals_spec(), super::f_copy_list_fill_write_refs(bid)))
                }
                Err(_) => true,
            },
    {
        let n = self.store.blocks.len();
        let mut wrd = zero_counts(n);
        let mut put = zero_counts(n);
        let mut cfl = zero_counts(n);
        proof {
            self.workload.copies.lemma_wf_lens();
            assert(self.workload.copies.vals_spec().subrange(0, 0) =~= Seq::<Vec<Copy>>::empty());
            lemma_counts_match_ext(wrd@, |_b: BlockId| 0nat, |b: BlockId| seq_sum(self.workload.copies.vals_spec().subrange(0, 0), super::f_copy_list_worker_read_refs(b)));
            lemma_counts_match_ext(put@, |_b: BlockId| 0nat, |b: BlockId| seq_sum(self.workload.copies.vals_spec().subrange(0, 0), super::f_copy_list_put_write_refs(b)));
            lemma_counts_match_ext(cfl@, |_b: BlockId| 0nat, |b: BlockId| seq_sum(self.workload.copies.vals_spec().subrange(0, 0), super::f_copy_list_fill_write_refs(b)));
        }
        let mut cpi: usize = 0;
        while cpi < self.workload.copies.len()
            invariant
                self.struct_inv(),
                0 <= cpi <= self.workload.copies.keys_spec().len(),
                wrd@.len() == n,
                put@.len() == n,
                cfl@.len() == n,
                counts_match(wrd@, |b: BlockId| seq_sum(self.workload.copies.vals_spec().subrange(0, cpi as int), super::f_copy_list_worker_read_refs(b))),
                counts_match(put@, |b: BlockId| seq_sum(self.workload.copies.vals_spec().subrange(0, cpi as int), super::f_copy_list_put_write_refs(b))),
                counts_match(cfl@, |b: BlockId| seq_sum(self.workload.copies.vals_spec().subrange(0, cpi as int), super::f_copy_list_fill_write_refs(b))),
            decreases self.workload.copies.keys_spec().len() - cpi,
        {
            let list = self.workload.copies.val_at(cpi);
            let ghost wrd_pref = |b: BlockId| seq_sum(self.workload.copies.vals_spec().subrange(0, cpi as int), super::f_copy_list_worker_read_refs(b));
            let ghost put_pref = |b: BlockId| seq_sum(self.workload.copies.vals_spec().subrange(0, cpi as int), super::f_copy_list_put_write_refs(b));
            let ghost cfl_pref = |b: BlockId| seq_sum(self.workload.copies.vals_spec().subrange(0, cpi as int), super::f_copy_list_fill_write_refs(b));
            proof {
                assert(list@.subrange(0, 0) =~= Seq::<Copy>::empty());
                lemma_counts_match_ext(wrd@, wrd_pref, |b: BlockId| wrd_pref(b) + seq_sum(list@.subrange(0, 0), super::f_copy_worker_read_refs(b)));
                lemma_counts_match_ext(put@, put_pref, |b: BlockId| put_pref(b) + seq_sum(list@.subrange(0, 0), super::f_copy_put_write_refs(b)));
                lemma_counts_match_ext(cfl@, cfl_pref, |b: BlockId| cfl_pref(b) + seq_sum(list@.subrange(0, 0), super::f_copy_fill_write_refs(b)));
            }
            let mut cpj: usize = 0;
            while cpj < list.len()
                invariant
                    0 <= cpj <= list@.len(),
                    wrd@.len() == n,
                    put@.len() == n,
                    cfl@.len() == n,
                    counts_match(wrd@, |b: BlockId| wrd_pref(b) + seq_sum(list@.subrange(0, cpj as int), super::f_copy_worker_read_refs(b))),
                    counts_match(put@, |b: BlockId| put_pref(b) + seq_sum(list@.subrange(0, cpj as int), super::f_copy_put_write_refs(b))),
                    counts_match(cfl@, |b: BlockId| cfl_pref(b) + seq_sum(list@.subrange(0, cpj as int), super::f_copy_fill_write_refs(b))),
                decreases list@.len() - cpj,
            {
                let cp = &list[cpj];
                let ghost pre_wf = |b: BlockId| wrd_pref(b) + seq_sum(list@.subrange(0, cpj as int), super::f_copy_worker_read_refs(b));
                let ghost pre_pf = |b: BlockId| put_pref(b) + seq_sum(list@.subrange(0, cpj as int), super::f_copy_put_write_refs(b));
                let ghost pre_ff = |b: BlockId| cfl_pref(b) + seq_sum(list@.subrange(0, cpj as int), super::f_copy_fill_write_refs(b));
                let ghost next_wf = |b: BlockId| wrd_pref(b) + seq_sum(list@.subrange(0, (cpj + 1) as int), super::f_copy_worker_read_refs(b));
                let ghost next_pf = |b: BlockId| put_pref(b) + seq_sum(list@.subrange(0, (cpj + 1) as int), super::f_copy_put_write_refs(b));
                let ghost next_ff = |b: BlockId| cfl_pref(b) + seq_sum(list@.subrange(0, (cpj + 1) as int), super::f_copy_fill_write_refs(b));
                let is_worker = cp.deadline.is_none() && match cp.to {
                    Target::Owner { .. }
                    | Target::Entry { remote: false, .. }
                    | Target::Slot { .. } => true,
                    Target::Entry { remote: true, .. }
                    | Target::Import { .. }
                    | Target::Memory { .. } => false,
                };
                if is_worker {
                    let mut ri: usize = 0;
                    proof {
                        assert(cp.reads@.subrange(0, 0) =~= Seq::<BlockId>::empty());
                        lemma_counts_match_ext(wrd@, pre_wf, |b: BlockId| pre_wf(b) + super::bid_seq_count(cp.reads@.subrange(0, 0), b));
                    }
                    while ri < cp.reads.len()
                        invariant
                            0 <= ri <= cp.reads@.len(),
                            wrd@.len() == n,
                            counts_match(wrd@, |b: BlockId| pre_wf(b) + super::bid_seq_count(cp.reads@.subrange(0, ri as int), b)),
                        decreases cp.reads@.len() - ri,
                    {
                        let rbid = cp.reads[ri];
                        let ghost pre_wrd = wrd@;
                        let ghost rf0 = |b: BlockId| pre_wf(b) + super::bid_seq_count(cp.reads@.subrange(0, ri as int), b);
                        let ghost rf1 = |b: BlockId| pre_wf(b) + super::bid_seq_count(cp.reads@.subrange(0, (ri + 1) as int), b);
                        count_inc(&mut wrd, rbid)?;
                        proof {
                            assert(cp.reads@.subrange(0, ri as int).push(rbid) =~= cp.reads@.subrange(0, (ri + 1) as int));
                            assert forall|b: BlockId| #[trigger] rf1(b) == rf0(b) + (if b == rbid { 1nat } else { 0nat }) by {
                                lemma_seq_sum_push(cp.reads@.subrange(0, ri as int), rbid, super::f_bid_count(b));
                            };
                            lemma_counts_match_inc(pre_wrd, wrd@, rbid, rf0, rf1);
                        }
                        ri = ri + 1;
                    }
                    proof {
                        assert(cp.reads@.subrange(0, cp.reads@.len() as int) =~= cp.reads@);
                        assert(list@.subrange(0, cpj as int).push(*cp) =~= list@.subrange(0, (cpj + 1) as int));
                        assert forall|b: BlockId| #[trigger] next_wf(b) == pre_wf(b) + super::bid_seq_count(cp.reads@.subrange(0, cp.reads@.len() as int), b) by {
                            lemma_seq_sum_push(list@.subrange(0, cpj as int), *cp, super::f_copy_worker_read_refs(b));
                        };
                        lemma_counts_match_ext(wrd@, |b: BlockId| pre_wf(b) + super::bid_seq_count(cp.reads@.subrange(0, cp.reads@.len() as int), b), next_wf);
                    }
                } else {
                    proof {
                        assert(list@.subrange(0, cpj as int).push(*cp) =~= list@.subrange(0, (cpj + 1) as int));
                        assert(!super::is_worker_copy(*cp));
                        assert forall|b: BlockId| #[trigger] pre_wf(b) == next_wf(b) by {
                            lemma_seq_sum_push(list@.subrange(0, cpj as int), *cp, super::f_copy_worker_read_refs(b));
                        };
                        lemma_counts_match_ext(wrd@, pre_wf, next_wf);
                    }
                }
                // A remote-store write counts whatever its fill flag: the image's fill-copy check
                // rejects a filling `Put` separately.
                let is_put = match cp.to {
                    Target::Entry { remote: true, .. } => true,
                    _ => false,
                };
                if is_put {
                    let ghost pre_put = put@;
                    count_inc(&mut put, cp.write)?;
                    proof {
                        assert(list@.subrange(0, cpj as int).push(*cp) =~= list@.subrange(0, (cpj + 1) as int));
                        assert forall|b: BlockId| #[trigger] next_pf(b) == pre_pf(b) + (if b == cp.write { 1nat } else { 0nat }) by {
                            lemma_seq_sum_push(list@.subrange(0, cpj as int), *cp, super::f_copy_put_write_refs(b));
                        };
                        lemma_counts_match_inc(pre_put, put@, cp.write, pre_pf, next_pf);
                    }
                } else {
                    proof {
                        assert(list@.subrange(0, cpj as int).push(*cp) =~= list@.subrange(0, (cpj + 1) as int));
                        assert forall|b: BlockId| #[trigger] pre_pf(b) == next_pf(b) by {
                            lemma_seq_sum_push(list@.subrange(0, cpj as int), *cp, super::f_copy_put_write_refs(b));
                        };
                        lemma_counts_match_ext(put@, pre_pf, next_pf);
                    }
                }
                if cp.fill {
                    let ghost pre_cfl = cfl@;
                    count_inc(&mut cfl, cp.write)?;
                    proof {
                        assert(list@.subrange(0, cpj as int).push(*cp) =~= list@.subrange(0, (cpj + 1) as int));
                        assert forall|b: BlockId| #[trigger] next_ff(b) == pre_ff(b) + (if b == cp.write { 1nat } else { 0nat }) by {
                            lemma_seq_sum_push(list@.subrange(0, cpj as int), *cp, super::f_copy_fill_write_refs(b));
                        };
                        lemma_counts_match_inc(pre_cfl, cfl@, cp.write, pre_ff, next_ff);
                    }
                } else {
                    proof {
                        assert(list@.subrange(0, cpj as int).push(*cp) =~= list@.subrange(0, (cpj + 1) as int));
                        assert forall|b: BlockId| #[trigger] pre_ff(b) == next_ff(b) by {
                            lemma_seq_sum_push(list@.subrange(0, cpj as int), *cp, super::f_copy_fill_write_refs(b));
                        };
                        lemma_counts_match_ext(cfl@, pre_ff, next_ff);
                    }
                }
                cpj = cpj + 1;
            }
            proof {
                let w_end = |b: BlockId| wrd_pref(b) + seq_sum(list@.subrange(0, list@.len() as int), super::f_copy_worker_read_refs(b));
                let p_end = |b: BlockId| put_pref(b) + seq_sum(list@.subrange(0, list@.len() as int), super::f_copy_put_write_refs(b));
                let f_end = |b: BlockId| cfl_pref(b) + seq_sum(list@.subrange(0, list@.len() as int), super::f_copy_fill_write_refs(b));
                let next_w = |b: BlockId| seq_sum(self.workload.copies.vals_spec().subrange(0, (cpi + 1) as int), super::f_copy_list_worker_read_refs(b));
                let next_p = |b: BlockId| seq_sum(self.workload.copies.vals_spec().subrange(0, (cpi + 1) as int), super::f_copy_list_put_write_refs(b));
                let next_f = |b: BlockId| seq_sum(self.workload.copies.vals_spec().subrange(0, (cpi + 1) as int), super::f_copy_list_fill_write_refs(b));
                assert(list@.subrange(0, list@.len() as int) =~= list@);
                assert(self.workload.copies.vals_spec().subrange(0, cpi as int).push(*list) =~= self.workload.copies.vals_spec().subrange(0, (cpi + 1) as int));
                assert forall|b: BlockId| #[trigger] w_end(b) == next_w(b) by {
                    lemma_seq_sum_push(self.workload.copies.vals_spec().subrange(0, cpi as int), *list, super::f_copy_list_worker_read_refs(b));
                };
                assert forall|b: BlockId| #[trigger] p_end(b) == next_p(b) by {
                    lemma_seq_sum_push(self.workload.copies.vals_spec().subrange(0, cpi as int), *list, super::f_copy_list_put_write_refs(b));
                };
                assert forall|b: BlockId| #[trigger] f_end(b) == next_f(b) by {
                    lemma_seq_sum_push(self.workload.copies.vals_spec().subrange(0, cpi as int), *list, super::f_copy_list_fill_write_refs(b));
                };
                lemma_counts_match_ext(wrd@, w_end, next_w);
                lemma_counts_match_ext(put@, p_end, next_p);
                lemma_counts_match_ext(cfl@, f_end, next_f);
            }
            cpi = cpi + 1;
        }
        proof {
            assert(self.workload.copies.vals_spec().subrange(0, self.workload.copies.vals_spec().len() as int) =~= self.workload.copies.vals_spec());
            lemma_counts_match_ext(wrd@, |b: BlockId| seq_sum(self.workload.copies.vals_spec().subrange(0, self.workload.copies.vals_spec().len() as int), super::f_copy_list_worker_read_refs(b)), |b: BlockId| seq_sum(self.workload.copies.vals_spec(), super::f_copy_list_worker_read_refs(b)));
            lemma_counts_match_ext(put@, |b: BlockId| seq_sum(self.workload.copies.vals_spec().subrange(0, self.workload.copies.vals_spec().len() as int), super::f_copy_list_put_write_refs(b)), |b: BlockId| seq_sum(self.workload.copies.vals_spec(), super::f_copy_list_put_write_refs(b)));
            lemma_counts_match_ext(cfl@, |b: BlockId| seq_sum(self.workload.copies.vals_spec().subrange(0, self.workload.copies.vals_spec().len() as int), super::f_copy_list_fill_write_refs(b)), |b: BlockId| seq_sum(self.workload.copies.vals_spec(), super::f_copy_list_fill_write_refs(b)));
        }
        Ok((wrd, put, cfl))
    }

    /// Indexes the device copies of the cache that an epoch on trial made, by block, in one pass
    /// over the cache: a block maps to the epoch that made its copies when they share one, and to
    /// `None` when they do not. A block whose copies no epoch on trial made is absent, so outside a
    /// trial the index is empty. The visibility checks of a restored image look a block up here
    /// instead of scanning the whole cache for each shared hold.
    fn trial_makers(&self) -> (res: DenseMap<BlockId, Option<u64>>)
        requires
            self.struct_inv(),
        ensures
            res.wf(),
            trial_makers_wf(self.store.cache.vals_spec(), res.map_view()),
    {
        let mut makers: DenseMap<BlockId, Option<u64>> = DenseMap::new();
        let mut ci: usize = 0;
        while ci < self.store.cache.len()
            invariant
                self.struct_inv(),
                makers.wf(),
                0 <= ci <= self.store.cache.vals_spec().len(),
                forall|a: int, d: int|
                    0 <= a < ci && 0 <= d < self.store.cache.vals_spec()[a].device@.len()
                        ==> maker_indexed(makers.map_view(), #[trigger] self.store.cache.vals_spec()[a].device@[d]),
            decreases self.store.cache.vals_spec().len() - ci,
        {
            proof {
                self.store.cache.lemma_wf_lens();
            }
            let entry = self.store.cache.val_at(ci);
            let mut d: usize = 0;
            while d < entry.device.len()
                invariant
                    self.struct_inv(),
                    makers.wf(),
                    0 <= ci < self.store.cache.vals_spec().len(),
                    *entry == self.store.cache.vals_spec()[ci as int],
                    0 <= d <= entry.device@.len(),
                    forall|a: int, e: int|
                        0 <= a < ci && 0 <= e < self.store.cache.vals_spec()[a].device@.len()
                            ==> maker_indexed(makers.map_view(), #[trigger] self.store.cache.vals_spec()[a].device@[e]),
                    forall|e: int|
                        0 <= e < d ==> maker_indexed(makers.map_view(), #[trigger] entry.device@[e]),
                decreases entry.device@.len() - d,
            {
                let (b, maker) = entry.device[d];
                if let Some(m) = maker {
                    let seen: Option<Option<u64>> = match makers.get(&b) {
                        Some(v) => Some(*v),
                        None => None,
                    };

                    // A first copy of the block records its epoch; a copy of a different epoch
                    // marks the block as made by more than one, which no session sees.
                    let update: Option<Option<u64>> = match seen {
                        None => Some(Some(m)),
                        Some(Some(prev)) => if prev != m { Some(None) } else { None },
                        Some(None) => None,
                    };
                    if let Some(value) = update {
                        let ghost pre = makers.map_view();
                        let _ = makers.insert(b, value);
                        proof {
                            // Copies of other blocks keep their records. An earlier copy of `b`
                            // made by an epoch on trial put `b` in the index, so the insert is
                            // the mark of differing epochs, which covers it.
                            assert forall|a: int, e: int|
                                0 <= a < ci && 0 <= e < self.store.cache.vals_spec()[a].device@.len()
                                implies maker_indexed(makers.map_view(), #[trigger] self.store.cache.vals_spec()[a].device@[e])
                            by {
                                let copy = self.store.cache.vals_spec()[a].device@[e];
                                assert(maker_indexed(pre, copy));
                                if copy.0 == b && copy.1.is_some() {
                                    assert(pre.dom().contains(b));
                                }
                            };
                            assert forall|e: int| 0 <= e < d
                                implies maker_indexed(makers.map_view(), #[trigger] entry.device@[e])
                            by {
                                let copy = entry.device@[e];
                                assert(maker_indexed(pre, copy));
                                if copy.0 == b && copy.1.is_some() {
                                    assert(pre.dom().contains(b));
                                }
                            };
                        }
                    }
                }
                d = d + 1;
            }
            ci = ci + 1;
        }
        proof {
            self.store.cache.lemma_wf_lens();
        }
        makers
    }

    /// Whether `client`'s session sees every device copy of block `bid` (`true` only if so),
    /// looked up in `makers`, the index [`Self::trial_makers`] built over the cache.
    fn block_seen(&self, makers: &DenseMap<BlockId, Option<u64>>, bid: BlockId, client: ClientId) -> (res: bool)
        requires
            self.struct_inv(),
            makers.wf(),
            trial_makers_wf(self.store.cache.vals_spec(), makers.map_view()),
        ensures
            res ==> super::block_seen_spec(self.store.cache.vals_spec(), self.topology.sessions.map_view(), bid, client),
    {
        let res = match makers.get(&bid) {
            // No epoch on trial made a copy of the block: every session sees all of them.
            None => true,
            Some(Some(m)) => self.topology.visible(Some(*m), client),
            // Copies of the block were made by different epochs: no session sees them all.
            Some(None) => false,
        };
        proof {
            if res {
                assert forall|ci: int, d: int|
                    0 <= ci < self.store.cache.vals_spec().len() && 0 <= d < self.store.cache.vals_spec()[ci].device@.len()
                        && (#[trigger] self.store.cache.vals_spec()[ci].device@[d]).0 == bid
                    implies super::spec_visible_client(self.topology.sessions.map_view(), self.store.cache.vals_spec()[ci].device@[d].1, client)
                by {
                    assert(maker_indexed(makers.map_view(), self.store.cache.vals_spec()[ci].device@[d]));
                };
            }
        }
        res
    }

    /// Validates `pins_visible_wf` on a restored pool image: every block an owner holds shared
    /// has no device copy that an epoch on trial other than its session's epoch made.
    fn validate_pins_visible(&self, makers: &DenseMap<BlockId, Option<u64>>) -> (res: Result<(), String>)
        requires
            self.struct_inv(),
            makers.wf(),
            trial_makers_wf(self.store.cache.vals_spec(), makers.map_view()),
        ensures
            res.is_ok() ==> super::pins_visible_wf(
                self.workload.owners.map_view(),
                self.store.cache.map_view(),
                self.topology.sessions.map_view(),
            ),
    {
        let mut oi: usize = 0;
        while oi < self.workload.owners.len()
            invariant
                self.struct_inv(),
                makers.wf(),
                trial_makers_wf(self.store.cache.vals_spec(), makers.map_view()),
                0 <= oi <= self.workload.owners.vals_spec().len(),
                forall|a: int, cls: int, j: int|
                    0 <= a < oi && 0 <= cls < self.workload.owners.vals_spec()[a].tables@.len()
                        && 0 <= j < self.workload.owners.vals_spec()[a].tables@[cls]@.len()
                        ==> match (#[trigger] self.workload.owners.vals_spec()[a].tables@[cls]@[j]).1 {
                            Held::Shared(b) => super::block_seen_spec(
                                self.store.cache.vals_spec(),
                                self.topology.sessions.map_view(),
                                b,
                                self.workload.owners.keys_spec()[a].0,
                            ),
                            Held::Private(_) => true,
                        },
            decreases self.workload.owners.vals_spec().len() - oi,
        {
            proof {
                self.workload.owners.lemma_wf_lens();
            }
            let client = self.workload.owners.key_at(oi).0;
            let owner = self.workload.owners.val_at(oi);
            let mut cls: usize = 0;
            while cls < owner.tables.len()
                invariant
                    self.struct_inv(),
                    makers.wf(),
                    trial_makers_wf(self.store.cache.vals_spec(), makers.map_view()),
                    0 <= oi < self.workload.owners.vals_spec().len(),
                    *owner == self.workload.owners.vals_spec()[oi as int],
                    client == self.workload.owners.keys_spec()[oi as int].0,
                    0 <= cls <= owner.tables@.len(),
                    forall|a: int, c: int, j: int|
                        0 <= a < oi && 0 <= c < self.workload.owners.vals_spec()[a].tables@.len()
                            && 0 <= j < self.workload.owners.vals_spec()[a].tables@[c]@.len()
                            ==> match (#[trigger] self.workload.owners.vals_spec()[a].tables@[c]@[j]).1 {
                                Held::Shared(b) => super::block_seen_spec(
                                    self.store.cache.vals_spec(),
                                    self.topology.sessions.map_view(),
                                    b,
                                    self.workload.owners.keys_spec()[a].0,
                                ),
                                Held::Private(_) => true,
                            },
                    forall|c: int, j: int|
                        0 <= c < cls && 0 <= j < owner.tables@[c]@.len()
                            ==> match (#[trigger] owner.tables@[c]@[j]).1 {
                                Held::Shared(b) => super::block_seen_spec(
                                    self.store.cache.vals_spec(),
                                    self.topology.sessions.map_view(),
                                    b,
                                    client,
                                ),
                                Held::Private(_) => true,
                            },
                decreases owner.tables@.len() - cls,
            {
                let table = &owner.tables[cls];
                let mut j: usize = 0;
                while j < table.len()
                    invariant
                        self.struct_inv(),
                        makers.wf(),
                        trial_makers_wf(self.store.cache.vals_spec(), makers.map_view()),
                        0 <= cls < owner.tables@.len(),
                        *table == owner.tables@[cls as int],
                        0 <= j <= table@.len(),
                        forall|e: int|
                            0 <= e < j ==> match (#[trigger] table@[e]).1 {
                                Held::Shared(b) => super::block_seen_spec(
                                    self.store.cache.vals_spec(),
                                    self.topology.sessions.map_view(),
                                    b,
                                    client,
                                ),
                                Held::Private(_) => true,
                            },
                    decreases table@.len() - j,
                {
                    if let Held::Shared(b) = table[j].1 {
                        if !self.block_seen(makers, b, client) {
                            return Err("a pinned device copy is of another epoch on trial".to_owned());
                        }
                    }
                    j = j + 1;
                }
                cls = cls + 1;
            }
            oi = oi + 1;
        }
        proof {
            reveal(super::pins_visible_wf);
            self.workload.owners.lemma_wf_lens();
            self.store.cache.lemma_wf_lens();
            let owners = self.workload.owners.map_view();
            let sessions = self.topology.sessions.map_view();
            assert forall|k: Key, d: int|
                self.store.cache.map_view().dom().contains(k) && 0 <= d < self.store.cache.map_view()[k].device@.len()
                implies super::device_pins_visible(owners, sessions, #[trigger] self.store.cache.map_view()[k].device@[d])
            by {
                let copy = self.store.cache.map_view()[k].device@[d];
                let ci = choose|i: int| 0 <= i < self.store.cache.keys_spec().len() && self.store.cache.keys_spec()[i] == k;
                self.store.cache.lemma_map_view_at(ci);
                assert(self.store.cache.vals_spec()[ci].device@[d] == copy);
                assert forall|o: (ClientId, crate::storage::OwnerId)| #[trigger] super::owner_pins(owners, o, copy.0)
                    implies super::spec_visible_client(sessions, copy.1, o.0)
                by {
                    let a = choose|i: int| 0 <= i < self.workload.owners.keys_spec().len() && self.workload.owners.keys_spec()[i] == o;
                    self.workload.owners.lemma_map_view_at(a);
                    let ow = self.workload.owners.vals_spec()[a];
                    crate::collections::lemma_seq_sum_pos(ow.tables@, super::f_owner_table_shared_refs(copy.0));
                    let c = choose|c: int| 0 <= c < ow.tables@.len()
                        && super::f_owner_table_shared_refs(copy.0)(#[trigger] ow.tables@[c]) > 0;
                    crate::collections::lemma_seq_sum_pos(ow.tables@[c]@, super::f_held_shared_refs(copy.0));
                    let j = choose|j: int| 0 <= j < ow.tables@[c]@.len()
                        && super::f_held_shared_refs(copy.0)(#[trigger] ow.tables@[c]@[j]) > 0;
                    assert(ow.tables@[c]@[j].1 == Held::Shared(copy.0));
                    assert(super::block_seen_spec(self.store.cache.vals_spec(), sessions, copy.0, o.0));
                };
            };
        }
        Ok(())
    }

    /// Validates `fills_visible_wf` on a restored pool image: every load fill has no deadline
    /// and its task's session sees the device block it fills.
    fn validate_fills_visible(&self, makers: &DenseMap<BlockId, Option<u64>>) -> (res: Result<(), String>)
        requires
            self.struct_inv(),
            makers.wf(),
            trial_makers_wf(self.store.cache.vals_spec(), makers.map_view()),
        ensures
            res.is_ok() ==> super::fills_visible_wf(
                self.workload.copies.map_view(),
                self.store.cache.map_view(),
                self.topology.sessions.map_view(),
            ),
    {
        let mut ti: usize = 0;
        while ti < self.workload.copies.len()
            invariant
                self.struct_inv(),
                makers.wf(),
                trial_makers_wf(self.store.cache.vals_spec(), makers.map_view()),
                0 <= ti <= self.workload.copies.vals_spec().len(),
                forall|a: int, j: int|
                    0 <= a < ti && 0 <= j < self.workload.copies.vals_spec()[a]@.len()
                        && super::is_load_fill(#[trigger] self.workload.copies.vals_spec()[a]@[j])
                        ==> self.workload.copies.vals_spec()[a]@[j].deadline.is_none() && super::block_seen_spec(
                            self.store.cache.vals_spec(),
                            self.topology.sessions.map_view(),
                            self.workload.copies.vals_spec()[a]@[j].write,
                            self.workload.copies.keys_spec()[a].0.0,
                        ),
            decreases self.workload.copies.vals_spec().len() - ti,
        {
            proof {
                self.workload.copies.lemma_wf_lens();
            }
            let client = self.workload.copies.key_at(ti).0.0;
            let list = self.workload.copies.val_at(ti);
            let mut j: usize = 0;
            while j < list.len()
                invariant
                    self.struct_inv(),
                    makers.wf(),
                    trial_makers_wf(self.store.cache.vals_spec(), makers.map_view()),
                    0 <= ti < self.workload.copies.vals_spec().len(),
                    *list == self.workload.copies.vals_spec()[ti as int],
                    client == self.workload.copies.keys_spec()[ti as int].0.0,
                    0 <= j <= list@.len(),
                    forall|a: int, e: int|
                        0 <= a < ti && 0 <= e < self.workload.copies.vals_spec()[a]@.len()
                            && super::is_load_fill(#[trigger] self.workload.copies.vals_spec()[a]@[e])
                            ==> self.workload.copies.vals_spec()[a]@[e].deadline.is_none() && super::block_seen_spec(
                                self.store.cache.vals_spec(),
                                self.topology.sessions.map_view(),
                                self.workload.copies.vals_spec()[a]@[e].write,
                                self.workload.copies.keys_spec()[a].0.0,
                            ),
                    forall|e: int|
                        0 <= e < j && super::is_load_fill(#[trigger] list@[e])
                            ==> list@[e].deadline.is_none() && super::block_seen_spec(
                                self.store.cache.vals_spec(),
                                self.topology.sessions.map_view(),
                                list@[e].write,
                                client,
                            ),
                decreases list@.len() - j,
            {
                let cp = &list[j];
                let load_fill = cp.fill && match cp.to {
                    Target::Owner { key: Some(_), .. } => true,
                    _ => false,
                };
                if load_fill {
                    if cp.deadline.is_some() {
                        return Err("a load fill has a deadline".to_owned());
                    }
                    if !self.block_seen(makers, cp.write, client) {
                        return Err("a load fill writes a device copy of another epoch on trial".to_owned());
                    }
                }
                j = j + 1;
            }
            ti = ti + 1;
        }
        proof {
            reveal(super::fills_visible_wf);
            self.workload.copies.lemma_wf_lens();
            self.store.cache.lemma_wf_lens();
            let copies = self.workload.copies.map_view();
            let cache = self.store.cache.map_view();
            let sessions = self.topology.sessions.map_view();
            assert forall|t: (super::QueueId, crate::storage::RequestId), j: int|
                copies.dom().contains(t) && 0 <= j < copies[t]@.len()
                    && super::is_load_fill(#[trigger] copies[t]@[j])
                implies copies[t]@[j].deadline.is_none()
                    && super::block_seen_map(cache, sessions, copies[t]@[j].write, t.0.0)
            by {
                let a = choose|i: int| 0 <= i < self.workload.copies.keys_spec().len() && self.workload.copies.keys_spec()[i] == t;
                self.workload.copies.lemma_map_view_at(a);
                assert(self.workload.copies.vals_spec()[a]@[j] == copies[t]@[j]);
                let bid = copies[t]@[j].write;
                assert forall|k: Key, d: int|
                    cache.dom().contains(k) && 0 <= d < cache[k].device@.len()
                        && (#[trigger] cache[k].device@[d]).0 == bid
                    implies super::spec_visible_client(sessions, cache[k].device@[d].1, t.0.0)
                by {
                    let ci = choose|i: int| 0 <= i < self.store.cache.keys_spec().len() && self.store.cache.keys_spec()[i] == k;
                    self.store.cache.lemma_map_view_at(ci);
                    assert(self.store.cache.vals_spec()[ci].device@[d] == cache[k].device@[d]);
                };
            };
        }
        Ok(())
    }

    /// Validates `sessions_meta_wf` (with `ghost_closing == None`) on a restored pool image.
    fn validate_sessions_meta(&self) -> (res: Result<(), String>)
        requires
            self.struct_inv(),
            self._ghost_closing@ is None,
        ensures
            res.is_ok() ==> super::sessions_meta_wf(
                self.topology.sessions.map_view(),
                self.topology.trial.map_view(),
                self.workload.groups.map_view(),
                self.workload.owners.map_view(),
                self.workload.copies.map_view(),
                self.handoffs.imports.dom_spec(),
                self._ghost_closing@,
            ),
    {
        let mut si: usize = 0;
        while si < self.topology.sessions.len()
            invariant
                self.struct_inv(),
                0 <= si <= self.topology.sessions.keys_spec().len(),
                forall|a: int| 0 <= a < si ==> self.topology.trial.dom_spec().contains(#[trigger] self.topology.sessions.vals_spec()[a]),
            decreases self.topology.sessions.keys_spec().len() - si,
        {
            let epoch = *self.topology.sessions.val_at(si);
            if self.topology.trial.find(&epoch).is_none() {
                return Err("a session epoch is missing from the trial table".to_owned());
            }
            si = si + 1;
        }
        let mut gi: usize = 0;
        while gi < self.workload.groups.len()
            invariant
                self.struct_inv(),
                0 <= gi <= self.workload.groups.keys_spec().len(),
                forall|a: int| 0 <= a < gi ==> self.topology.sessions.dom_spec().contains((#[trigger] self.workload.groups.keys_spec()[a]).0),
            decreases self.workload.groups.keys_spec().len() - gi,
        {
            let client = self.workload.groups.key_at(gi).0;
            if self.topology.sessions.find(&client).is_none() {
                return Err("a group belongs to no open session".to_owned());
            }
            gi = gi + 1;
        }
        let mut oi: usize = 0;
        while oi < self.workload.owners.len()
            invariant
                self.struct_inv(),
                0 <= oi <= self.workload.owners.keys_spec().len(),
                forall|a: int| 0 <= a < oi ==> {
                    let k = #[trigger] self.workload.owners.keys_spec()[a];
                    &&& self.topology.sessions.dom_spec().contains(k.0)
                    &&& self.workload.groups.dom_spec().contains((k.0, self.workload.owners.vals_spec()[a].group))
                },
            decreases self.workload.owners.keys_spec().len() - oi,
        {
            let client = self.workload.owners.key_at(oi).0;
            let group = self.workload.owners.val_at(oi).group;
            if self.topology.sessions.find(&client).is_none() || self.workload.groups.find(&(client, group)).is_none() {
                return Err("an owner belongs to no open session or live group".to_owned());
            }
            oi = oi + 1;
        }
        let mut ti: usize = 0;
        while ti < self.workload.copies.len()
            invariant
                self.struct_inv(),
                0 <= ti <= self.workload.copies.keys_spec().len(),
                forall|a: int, ci: int|
                    0 <= a < ti
                        && 0 <= ci < (#[trigger] self.workload.copies.vals_spec()[a])@.len()
                        && super::is_worker_copy((#[trigger] self.workload.copies.vals_spec()[a]@[ci]))
                    ==> {
                        let task = self.workload.copies.keys_spec()[a];
                        &&& self.topology.sessions.dom_spec().contains(task.0.0)
                        &&& !self.handoffs.imports.dom_spec().contains(task)
                        &&& forall|k: int| 0 <= k < self.workload.copies.vals_spec()[a]@.len()
                            ==> (#[trigger] self.workload.copies.vals_spec()[a]@[k]).deadline.is_none()
                    },
            decreases self.workload.copies.keys_spec().len() - ti,
        {
            let task = *self.workload.copies.key_at(ti);
            let list = self.workload.copies.val_at(ti);
            let mut has_worker = false;
            let mut all_none = true;
            let mut ci: usize = 0;
            while ci < list.len()
                invariant
                    0 <= ci <= list@.len(),
                    !has_worker ==> forall|k: int| 0 <= k < ci ==> !super::is_worker_copy(#[trigger] list@[k]),
                    all_none ==> forall|k: int| 0 <= k < ci ==> (#[trigger] list@[k]).deadline.is_none(),
                decreases list@.len() - ci,
            {
                let cp = &list[ci];
                if cp.deadline.is_some() {
                    all_none = false;
                }
                let is_worker = cp.deadline.is_none() && match cp.to {
                    Target::Owner { .. }
                    | Target::Entry { remote: false, .. }
                    | Target::Slot { .. } => true,
                    Target::Entry { remote: true, .. }
                    | Target::Import { .. }
                    | Target::Memory { .. } => false,
                };
                if is_worker {
                    has_worker = true;
                }
                ci = ci + 1;
            }
            if has_worker {
                if self.topology.sessions.find(&task.0.0).is_none()
                    || self.handoffs.imports.find(&task).is_some()
                    || !all_none
                {
                    return Err("a worker copy violates session or deadline metadata".to_owned());
                }
            }
            ti = ti + 1;
        }
        proof {
            self.topology.sessions.lemma_wf_lens();
            self.workload.groups.lemma_wf_lens();
            self.workload.owners.lemma_wf_lens();
            self.workload.copies.lemma_wf_lens();
            assert forall|c: ClientId| #[trigger] self.topology.sessions.dom_spec().contains(c)
                implies self.topology.trial.dom_spec().contains(self.topology.sessions.map_view()[c])
            by {
                let a = choose|a: int| 0 <= a < self.topology.sessions.keys_spec().len() && self.topology.sessions.keys_spec()[a] == c;
                self.topology.sessions.lemma_map_view_at(a);
            };
            assert forall|k: (ClientId, GroupId)| #[trigger] self.workload.groups.dom_spec().contains(k)
                implies self.topology.sessions.dom_spec().contains(k.0)
            by {
                let a = choose|a: int| 0 <= a < self.workload.groups.keys_spec().len() && self.workload.groups.keys_spec()[a] == k;
                assert(self.workload.groups.keys_spec()[a] == k);
            };
            assert forall|k: (ClientId, OwnerId)| #[trigger] self.workload.owners.dom_spec().contains(k) implies {
                &&& self.topology.sessions.dom_spec().contains(k.0)
                &&& (self._ghost_closing@ != Some(k.0)
                    ==> self.workload.groups.dom_spec().contains((k.0, self.workload.owners.map_view()[k].group)))
            } by {
                let a = choose|a: int| 0 <= a < self.workload.owners.keys_spec().len() && self.workload.owners.keys_spec()[a] == k;
                self.workload.owners.lemma_map_view_at(a);
            };
            assert forall|task: (super::QueueId, crate::storage::RequestId), ci: int|
                self.workload.copies.dom_spec().contains(task)
                    && 0 <= ci < (#[trigger] self.workload.copies.map_view()[task])@.len()
                    && super::is_worker_copy((#[trigger] self.workload.copies.map_view()[task]@[ci]))
            implies {
                &&& self.topology.sessions.dom_spec().contains(task.0.0)
                &&& !self.handoffs.imports.dom_spec().contains(task)
                &&& forall|k: int| 0 <= k < self.workload.copies.map_view()[task]@.len()
                    ==> (#[trigger] self.workload.copies.map_view()[task]@[k]).deadline.is_none()
            } by {
                let a = choose|a: int| 0 <= a < self.workload.copies.keys_spec().len() && self.workload.copies.keys_spec()[a] == task;
                self.workload.copies.lemma_map_view_at(a);
            };
        }
        Ok(())
    }

    /// Validates `cache_entries_wf`, `deferred_commits_wf`, `owners_priv_valid_wf`, and `memories_indices_wf`.
    fn validate_roles_wf_cache_deferred(&self, pr: &Vec<u32>) -> (res: Result<(), String>)
        requires
            self.struct_inv(),
            pr@.len() == self.store.blocks@.len(),
            counts_match(pr@, |bid: BlockId| seq_sum(self.workload.owners.vals_spec(), super::f_owner_priv_refs(bid))),
        ensures
            res.is_ok() ==> {
                &&& super::cache_entries_wf(self.store.cache.vals_spec(), self.store.blocks@)
                &&& super::deferred_commits_wf(
                    self.workload.groups.vals_spec(),
                    self.workload.owners.vals_spec(),
                    self.workload.owners.map_view(),
                    self.store.blocks@,
                )
                &&& super::owners_priv_valid_wf(self.workload.owners.vals_spec(), self.store.blocks@)
                &&& super::memories_indices_wf(self.workload.groups.vals_spec(), self.topology.regions@)
            },
    {
        proof {
            self.store.cache.lemma_wf_lens();
            self.workload.groups.lemma_wf_lens();
            self.workload.owners.lemma_wf_lens();
        }
        // 1. cache_entries_wf
        let mut ci: usize = 0;
        while ci < self.store.cache.len()
            invariant
                self.struct_inv(),
                0 <= ci <= self.store.cache.keys_spec().len(),
                forall|c: int| 0 <= c < ci ==> {
                    let dev = (#[trigger] self.store.cache.vals_spec()[c]).device@;
                    &&& forall|d: int| 0 <= d < dev.len() ==> {
                        let bid = (#[trigger] dev[d]).0;
                        &&& (bid as int) < self.store.blocks@.len()
                        &&& self.store.blocks@[bid as int].is_some()
                        &&& self.store.blocks@[bid as int].unwrap().valid.nonempty_spec()
                        &&& self.store.blocks@[bid as int].unwrap().has_storage_spec()
                    }
                    &&& forall|d1: int, d2: int|
                        0 <= d1 < d2 < dev.len() ==>
                            self.store.blocks@[(#[trigger] dev[d1]).0 as int].unwrap().region_spec()
                                != self.store.blocks@[(#[trigger] dev[d2]).0 as int].unwrap().region_spec()
                    &&& match self.store.cache.vals_spec()[c].host {
                        Some((hid, _, _)) => (hid as int) < self.store.blocks@.len()
                            && self.store.blocks@[hid as int].is_some(),
                        None => true,
                    }
                },
            decreases self.store.cache.keys_spec().len() - ci,
        {
            let entry = self.store.cache.val_at(ci);
            let mut d: usize = 0;
            while d < entry.device.len()
                invariant
                    self.struct_inv(),
                    0 <= d <= entry.device@.len(),
                    forall|k: int| 0 <= k < d ==> {
                        let bid = (#[trigger] entry.device@[k]).0;
                        &&& (bid as int) < self.store.blocks@.len()
                        &&& self.store.blocks@[bid as int].is_some()
                        &&& self.store.blocks@[bid as int].unwrap().valid.nonempty_spec()
                        &&& self.store.blocks@[bid as int].unwrap().has_storage_spec()
                    },
                decreases entry.device@.len() - d,
            {
                let bid = entry.device[d].0;
                if bid >= self.store.blocks.len() {
                    return Err("cached device block out of range".to_owned());
                }
                match &self.store.blocks[bid] {
                    Some(b) => {
                        if !validity_nonempty(b.valid) || (b.paged.is_none() && b.runs.len() == 0) {
                            return Err("cached device block has empty validity or no storage".to_owned());
                        }
                    }
                    None => return Err("cached device block is freed".to_owned()),
                }
                d = d + 1;
            }
            let mut d1: usize = 0;
            while d1 < entry.device.len()
                invariant
                    self.struct_inv(),
                    0 <= d1 <= entry.device@.len(),
                    forall|k: int| 0 <= k < entry.device@.len() ==> {
                        let bid = (#[trigger] entry.device@[k]).0;
                        &&& (bid as int) < self.store.blocks@.len()
                        &&& self.store.blocks@[bid as int].is_some()
                        &&& self.store.blocks@[bid as int].unwrap().valid.nonempty_spec()
                        &&& self.store.blocks@[bid as int].unwrap().has_storage_spec()
                    },
                    forall|a: int, b: int|
                        0 <= a < d1 && a < b < entry.device@.len() ==>
                            self.store.blocks@[(#[trigger] entry.device@[a]).0 as int].unwrap().region_spec()
                                != self.store.blocks@[(#[trigger] entry.device@[b]).0 as int].unwrap().region_spec(),
                decreases entry.device@.len() - d1,
            {
                let r1 = match &self.store.blocks[entry.device[d1].0] {
                    Some(b) => b.region(),
                    None => return Err("cached device block is freed".to_owned()),
                };
                let mut d2: usize = d1 + 1;
                while d2 < entry.device.len()
                    invariant
                        self.struct_inv(),
                        0 <= d1 < entry.device@.len(),
                        d1 + 1 <= d2 <= entry.device@.len(),
                        r1 == self.store.blocks@[entry.device@[d1 as int].0 as int].unwrap().region_spec(),
                        forall|k: int| 0 <= k < entry.device@.len() ==> {
                            let bid = (#[trigger] entry.device@[k]).0;
                            &&& (bid as int) < self.store.blocks@.len()
                            &&& self.store.blocks@[bid as int].is_some()
                        },
                        forall|b: int|
                            d1 < b < d2 ==>
                                r1 != self.store.blocks@[(#[trigger] entry.device@[b]).0 as int].unwrap().region_spec(),
                    decreases entry.device@.len() - d2,
                {
                    let r2 = match &self.store.blocks[entry.device[d2].0] {
                        Some(b) => b.region(),
                        None => return Err("cached device block is freed".to_owned()),
                    };
                    if r1 == r2 {
                        return Err("duplicate device region in cache entry".to_owned());
                    }
                    d2 = d2 + 1;
                }
                d1 = d1 + 1;
            }
            if let Some((hid, _, _)) = entry.host {
                if hid >= self.store.blocks.len() || self.store.blocks[hid].is_none() {
                    return Err("cached host block is missing".to_owned());
                }
            }
            ci = ci + 1;
        }

        // 2. deferred_commits_wf & memories_indices_wf (groups)
        let mut gi: usize = 0;
        while gi < self.workload.groups.len()
            invariant
                self.struct_inv(),
                pr@.len() == self.store.blocks@.len(),
                counts_match(pr@, |bid: BlockId| seq_sum(self.workload.owners.vals_spec(), super::f_owner_priv_refs(bid))),
                0 <= gi <= self.workload.groups.keys_spec().len(),
                forall|g: int| 0 <= g < gi ==> (#[trigger] self.workload.groups.vals_spec()[g]).memory < 64,
                forall|g: int, di: int|
                    0 <= g < gi && 0 <= di < (#[trigger] self.workload.groups.vals_spec()[g]).deferred@.len() ==>
                        super::deferred_item_wf(
                            self.workload.owners.vals_spec(),
                            self.workload.owners.map_view(),
                            self.store.blocks@,
                            (#[trigger] self.workload.groups.vals_spec()[g].deferred@[di]).1,
                        ),
            decreases self.workload.groups.keys_spec().len() - gi,
        {
            let grp = self.workload.groups.val_at(gi);
            if grp.memory >= 64 {
                return Err("group memory index out of range".to_owned());
            }
            let deferred = &grp.deferred;
            let mut di: usize = 0;
            while di < deferred.len()
                invariant
                    self.struct_inv(),
                    pr@.len() == self.store.blocks@.len(),
                    counts_match(pr@, |bid: BlockId| seq_sum(self.workload.owners.vals_spec(), super::f_owner_priv_refs(bid))),
                    0 <= di <= deferred@.len(),
                    forall|k: int| 0 <= k < di ==>
                        super::deferred_item_wf(
                            self.workload.owners.vals_spec(),
                            self.workload.owners.map_view(),
                            self.store.blocks@,
                            (#[trigger] deferred@[k]).1,
                        ),
                decreases deferred@.len() - di,
            {
                if let Deferred::Commit { queue, owner, class, at, block, .. } = &deferred[di].1 {
                    let bid = *block;
                    if bid >= self.store.blocks.len() {
                        return Err("deferred commit block out of range".to_owned());
                    }
                    match &self.store.blocks[bid] {
                        Some(b) => {
                            if !validity_nonempty(b.valid) || (b.paged.is_none() && b.runs.len() == 0) {
                                return Err("deferred commit block has empty validity or no storage".to_owned());
                            }
                        }
                        None => return Err("deferred commit block is freed".to_owned()),
                    }
                    proof {
                        assert(count_matches_at(
                            pr@,
                            |x: BlockId| seq_sum(self.workload.owners.vals_spec(), super::f_owner_priv_refs(x)),
                            bid,
                        ));
                    }
                    if pr[bid] > 0 {
                        let oidx = match self.workload.owners_find(queue.0, *owner) {
                            Some(i) => i,
                            None => return Err("deferred commit block is private in another owner".to_owned()),
                        };
                        proof {
                            self.workload.owners.lemma_map_view_at(oidx as int);
                        }
                        let o = self.workload.owners.val_at(oidx);
                        if (*class as usize) >= o.tables.len() {
                            return Err("deferred commit class out of range".to_owned());
                        }
                        match super::table_get(o.tables[*class as usize].as_slice(), *at) {
                            Some(Held::Private(b2)) if b2 == bid => {}
                            _ => return Err("deferred commit position disagrees with owner table".to_owned()),
                        }
                    }
                }
                di = di + 1;
            }
            gi = gi + 1;
        }

        // 3. owners_priv_valid_wf
        let mut oi: usize = 0;
        while oi < self.workload.owners.len()
            invariant
                self.struct_inv(),
                0 <= oi <= self.workload.owners.keys_spec().len(),
                forall|o: int, cls: int, j: int|
                    0 <= o < oi
                        && 0 <= cls < (#[trigger] self.workload.owners.vals_spec()[o]).tables@.len()
                        && 0 <= j < (#[trigger] self.workload.owners.vals_spec()[o].tables@[cls])@.len()
                    ==> match (#[trigger] self.workload.owners.vals_spec()[o].tables@[cls]@[j]).1 {
                        Held::Private(bid) => (bid as int) < self.store.blocks@.len()
                            && self.store.blocks@[bid as int].is_some()
                            && self.store.blocks@[bid as int].unwrap().valid.nonempty_spec(),
                        Held::Shared(_) => true,
                    },
            decreases self.workload.owners.keys_spec().len() - oi,
        {
            let owner = self.workload.owners.val_at(oi);
            let mut cls: usize = 0;
            while cls < owner.tables.len()
                invariant
                    self.struct_inv(),
                    0 <= cls <= owner.tables@.len(),
                    forall|c: int, j: int|
                        0 <= c < cls && 0 <= j < (#[trigger] owner.tables@[c])@.len()
                        ==> match (#[trigger] owner.tables@[c]@[j]).1 {
                            Held::Private(bid) => (bid as int) < self.store.blocks@.len()
                                && self.store.blocks@[bid as int].is_some()
                                && self.store.blocks@[bid as int].unwrap().valid.nonempty_spec(),
                            Held::Shared(_) => true,
                        },
                decreases owner.tables@.len() - cls,
            {
                let tbl = &owner.tables[cls];
                let mut j: usize = 0;
                while j < tbl.len()
                    invariant
                        self.struct_inv(),
                        0 <= j <= tbl@.len(),
                        forall|k: int| 0 <= k < j ==> match (#[trigger] tbl@[k]).1 {
                            Held::Private(bid) => (bid as int) < self.store.blocks@.len()
                                && self.store.blocks@[bid as int].is_some()
                                && self.store.blocks@[bid as int].unwrap().valid.nonempty_spec(),
                            Held::Shared(_) => true,
                        },
                    decreases tbl@.len() - j,
                {
                    if let Held::Private(bid) = tbl[j].1 {
                        if bid >= self.store.blocks.len() {
                            return Err("private owner block out of range".to_owned());
                        }
                        match &self.store.blocks[bid] {
                            Some(b) if validity_nonempty(b.valid) => {}
                            _ => return Err("private owner block missing or empty validity".to_owned()),
                        }
                    }
                    j = j + 1;
                }
                cls = cls + 1;
            }
            oi = oi + 1;
        }

        // 4. memories_indices_wf (regions)
        let mut ri: usize = 0;
        while ri < self.topology.regions.len()
            invariant
                self.struct_inv(),
                0 <= ri <= self.topology.regions@.len(),
                forall|r: int| 0 <= r < ri ==> match (#[trigger] self.topology.regions@[r]).memory_spec() {
                    Some(m) => m < 64,
                    None => true,
                },
            decreases self.topology.regions@.len() - ri,
        {
            if let Some(m) = self.topology.regions[ri].memory() {
                if m >= 64 {
                    return Err("region memory index out of range".to_owned());
                }
            }
            ri = ri + 1;
        }
        Ok(())
    }

    /// Validates `slot_copies_wf`, `fill_copies_cache_wf`, and `copies_valid_mem_wf`.
    fn validate_roles_wf_copies(&self, cd: &Vec<u32>, ch: &Vec<u32>) -> (res: Result<(), String>)
        requires
            self.struct_inv(),
            cd@.len() == self.store.blocks@.len(),
            ch@.len() == self.store.blocks@.len(),
            counts_match(cd@, |bid: BlockId| seq_sum(self.store.cache.vals_spec(), super::f_entry_device_refs(bid))),
            counts_match(ch@, |bid: BlockId| seq_sum(self.store.cache.vals_spec(), super::f_entry_host_refs(bid))),
        ensures
            res.is_ok() ==> {
                &&& super::slot_copies_wf(self.workload.copies.map_view(), self.workload.owners.map_view())
                &&& super::fill_copies_cache_wf(self.workload.copies.vals_spec(), self.store.cache.vals_spec())
                &&& super::copies_valid_mem_wf(self.workload.copies.vals_spec(), self.store.blocks@)
            },
    {
        proof {
            self.workload.copies.lemma_wf_lens();
            self.workload.owners.lemma_wf_lens();
        }
        let mut ti: usize = 0;
        while ti < self.workload.copies.len()
            invariant
                self.struct_inv(),
                cd@.len() == self.store.blocks@.len(),
                ch@.len() == self.store.blocks@.len(),
                counts_match(cd@, |bid: BlockId| seq_sum(self.store.cache.vals_spec(), super::f_entry_device_refs(bid))),
                counts_match(ch@, |bid: BlockId| seq_sum(self.store.cache.vals_spec(), super::f_entry_host_refs(bid))),
                0 <= ti <= self.workload.copies.keys_spec().len(),
                forall|t: int, ci: int|
                    0 <= t < ti && 0 <= ci < (#[trigger] self.workload.copies.vals_spec()[t])@.len() ==> {
                        let task = self.workload.copies.keys_spec()[t];
                        let cp = (#[trigger] self.workload.copies.vals_spec()[t]@[ci]);
                        &&& match cp.to {
                            Target::Slot { owner } => !cp.fill && (
                                forall|c2: ClientId, o2: OwnerId|
                                    #![trigger self.workload.owners.map_view()[(c2, o2)]]
                                    self.workload.owners.dom_spec().contains((c2, o2))
                                        && self.workload.owners.map_view()[(c2, o2)].slot == cp.write
                                        ==> c2 == task.0.0 && o2 == owner
                            ),
                            _ => true,
                        }
                        &&& (cp.fill ==> match cp.to {
                            Target::Owner { key: Some(_), .. } =>
                                seq_sum(self.store.cache.vals_spec(), super::f_entry_device_refs(cp.write)) == 1,
                            Target::Entry { remote: false, .. } =>
                                seq_sum(self.store.cache.vals_spec(), super::f_entry_host_refs(cp.write)) == 1
                                    && forall|k: int| 0 <= k < self.workload.copies.vals_spec()[t]@.len()
                                        ==> (#[trigger] self.workload.copies.vals_spec()[t]@[k]).deadline.is_none(),
                            Target::Memory { .. } => true,
                            _ => false,
                        })
                        &&& match cp.to {
                            Target::Owner { key, .. } => cp.memory.0 != 0
                                && (key.is_some() && !cp.fill ==> (cp.write as int) < self.store.blocks@.len()
                                    && self.store.blocks@[cp.write as int].is_some()
                                    && self.store.blocks@[cp.write as int].unwrap().has_storage_spec()),
                            Target::Import { .. } => (cp.write as int) < self.store.blocks@.len()
                                && self.store.blocks@[cp.write as int].is_some()
                                && self.store.blocks@[cp.write as int].unwrap().valid.nonempty_spec()
                                && self.store.blocks@[cp.write as int].unwrap().has_storage_spec(),
                            _ => true,
                        }
                    },
            decreases self.workload.copies.keys_spec().len() - ti,
        {
            let task = *self.workload.copies.key_at(ti);
            let list = self.workload.copies.val_at(ti);
            let mut ci: usize = 0;
            while ci < list.len()
                invariant
                    self.struct_inv(),
                    cd@.len() == self.store.blocks@.len(),
                    ch@.len() == self.store.blocks@.len(),
                    counts_match(cd@, |bid: BlockId| seq_sum(self.store.cache.vals_spec(), super::f_entry_device_refs(bid))),
                    counts_match(ch@, |bid: BlockId| seq_sum(self.store.cache.vals_spec(), super::f_entry_host_refs(bid))),
                    0 <= ti < self.workload.copies.keys_spec().len(),
                    task == self.workload.copies.keys_spec()[ti as int],
                    *list == self.workload.copies.vals_spec()[ti as int],
                    0 <= ci <= list@.len(),
                    forall|j: int| 0 <= j < ci ==> {
                        let cp = (#[trigger] list@[j]);
                        &&& match cp.to {
                            Target::Slot { owner } => !cp.fill && (
                                forall|c2: ClientId, o2: OwnerId|
                                    #![trigger self.workload.owners.map_view()[(c2, o2)]]
                                    self.workload.owners.dom_spec().contains((c2, o2))
                                        && self.workload.owners.map_view()[(c2, o2)].slot == cp.write
                                        ==> c2 == task.0.0 && o2 == owner
                            ),
                            _ => true,
                        }
                        &&& (cp.fill ==> match cp.to {
                            Target::Owner { key: Some(_), .. } =>
                                seq_sum(self.store.cache.vals_spec(), super::f_entry_device_refs(cp.write)) == 1,
                            Target::Entry { remote: false, .. } =>
                                seq_sum(self.store.cache.vals_spec(), super::f_entry_host_refs(cp.write)) == 1
                                    && forall|k: int| 0 <= k < list@.len()
                                        ==> (#[trigger] list@[k]).deadline.is_none(),
                            Target::Memory { .. } => true,
                            _ => false,
                        })
                        &&& match cp.to {
                            Target::Owner { key, .. } => cp.memory.0 != 0
                                && (key.is_some() && !cp.fill ==> (cp.write as int) < self.store.blocks@.len()
                                    && self.store.blocks@[cp.write as int].is_some()
                                    && self.store.blocks@[cp.write as int].unwrap().has_storage_spec()),
                            Target::Import { .. } => (cp.write as int) < self.store.blocks@.len()
                                && self.store.blocks@[cp.write as int].is_some()
                                && self.store.blocks@[cp.write as int].unwrap().valid.nonempty_spec()
                                && self.store.blocks@[cp.write as int].unwrap().has_storage_spec(),
                            _ => true,
                        }
                    },
                decreases list@.len() - ci,
            {
                let cp = &list[ci];
                match cp.to {
                    Target::Slot { owner } => {
                        if cp.fill {
                            return Err("slot copy cannot be a fill copy".to_owned());
                        }
                        let mut oi: usize = 0;
                        while oi < self.workload.owners.len()
                            invariant
                                self.struct_inv(),
                                0 <= oi <= self.workload.owners.keys_spec().len(),
                                forall|o: int| 0 <= o < oi
                                    && (#[trigger] self.workload.owners.vals_spec()[o]).slot == cp.write
                                    ==> self.workload.owners.keys_spec()[o] == (task.0.0, owner),
                            decreases self.workload.owners.keys_spec().len() - oi,
                        {
                            if self.workload.owners.val_at(oi).slot == cp.write {
                                let (c2, o2) = *self.workload.owners.key_at(oi);
                                if c2 != task.0.0 || o2.0 != owner.0 {
                                    return Err("slot copy writes another owner's slot".to_owned());
                                }
                            }
                            oi = oi + 1;
                        }
                        proof {
                            assert forall|c2: ClientId, o2: OwnerId|
                                #![trigger self.workload.owners.map_view()[(c2, o2)]]
                                self.workload.owners.dom_spec().contains((c2, o2))
                                    && self.workload.owners.map_view()[(c2, o2)].slot == cp.write
                            implies c2 == task.0.0 && o2 == owner by {
                                let o = choose|o: int|
                                    0 <= o < self.workload.owners.keys_spec().len()
                                        && self.workload.owners.keys_spec()[o] == (c2, o2);
                                self.workload.owners.lemma_map_view_at(o);
                                assert(self.workload.owners.vals_spec()[o].slot == cp.write);
                            };
                        }
                    }
                    Target::Owner { key, .. } => {
                        if cp.memory.0 == 0 {
                            return Err("owner copy has empty memory mask".to_owned());
                        }
                        if cp.fill {
                            if key.is_none() || cp.write >= cd.len() || cd[cp.write] != 1 {
                                return Err("invalid owner fill copy".to_owned());
                            }
                            proof {
                                assert(count_matches_at(
                                    cd@,
                                    |bid: BlockId| seq_sum(self.store.cache.vals_spec(), super::f_entry_device_refs(bid)),
                                    cp.write,
                                ));
                            }
                        } else if key.is_some() {
                            if cp.write >= self.store.blocks.len() {
                                return Err("load copy write block out of range".to_owned());
                            }
                            match &self.store.blocks[cp.write] {
                                Some(b) if b.paged.is_some() || b.runs.len() > 0 => {}
                                _ => return Err("load copy write block has no storage".to_owned()),
                            }
                        }
                    }
                    Target::Entry { remote, .. } => {
                        if cp.fill {
                            if remote || cp.write >= ch.len() || ch[cp.write] != 1 {
                                return Err("invalid entry fill copy".to_owned());
                            }
                            proof {
                                assert(count_matches_at(
                                    ch@,
                                    |bid: BlockId| seq_sum(self.store.cache.vals_spec(), super::f_entry_host_refs(bid)),
                                    cp.write,
                                ));
                            }
                            let mut k: usize = 0;
                            while k < list.len()
                                invariant
                                    0 <= k <= list@.len(),
                                    forall|m: int| 0 <= m < k ==> (#[trigger] list@[m]).deadline.is_none(),
                                decreases list@.len() - k,
                            {
                                if list[k].deadline.is_some() {
                                    return Err("store fill task has deadline".to_owned());
                                }
                                k = k + 1;
                            }
                        }
                    }
                    Target::Import { .. } => {
                        if cp.fill || cp.write >= self.store.blocks.len() {
                            return Err("invalid import copy".to_owned());
                        }
                        match &self.store.blocks[cp.write] {
                            Some(b) if validity_nonempty(b.valid) && (b.paged.is_some() || b.runs.len() > 0) => {}
                            _ => return Err("import copy block missing, empty validity, or no storage".to_owned()),
                        }
                    }
                    Target::Memory { .. } => {}
                }
                ci = ci + 1;
            }
            ti = ti + 1;
        }
        proof {
            assert(super::slot_copies_wf(self.workload.copies.map_view(), self.workload.owners.map_view())) by {
                assert forall|task: (super::QueueId, crate::storage::RequestId), ci: int|
                    self.workload.copies.dom_spec().contains(task)
                        && 0 <= ci < (#[trigger] self.workload.copies.map_view()[task])@.len()
                implies {
                    let cp = (#[trigger] self.workload.copies.map_view()[task]@[ci]);
                    match cp.to {
                        Target::Slot { owner } => !cp.fill && (
                            forall|c2: ClientId, o2: OwnerId|
                                #![trigger self.workload.owners.map_view()[(c2, o2)]]
                                self.workload.owners.dom_spec().contains((c2, o2))
                                    && self.workload.owners.map_view()[(c2, o2)].slot == cp.write
                                    ==> c2 == task.0.0 && o2 == owner
                        ),
                        _ => true,
                    }
                } by {
                    let t = choose|t: int|
                        0 <= t < self.workload.copies.keys_spec().len() && self.workload.copies.keys_spec()[t] == task;
                    self.workload.copies.lemma_map_view_at(t);
                    assert(self.workload.copies.vals_spec()[t]@[ci] == self.workload.copies.map_view()[task]@[ci]);
                };
            };
        }
        Ok(())
    }

    /// Validates all concrete P1 (Isolation) and P2 (Integrity) role invariants (`roles_inv`)
    /// when restoring a pool from a [`Snapshot`].
    pub(crate) fn validate_roles(&self) -> (res: Result<(), String>)
        requires
            self.struct_inv(),
            self.refs_balanced(),
            self._ghost_closing@ is None,
            super::ghost_held_empty_map(self._ghost_held@),
            super::ghost_held_empty_map(self._ghost_priv@),
            super::ghost_held_empty_map(self._ghost_commit@),
        ensures
            res.is_ok() ==> self.roles_inv(),
    {
        let n = self.store.blocks.len();
        let (cd, ch) = self.count_cache_roles()?;
        let (sl, pr, sh) = self.count_owners_roles()?;
        let dc = self.count_groups_commits()?;
        let mut hld = zero_counts(n);
        let ghost f0 = |_b: BlockId| 0nat;
        self.count_holds(&mut hld, Ghost(f0))?;
        proof {
            lemma_counts_match_ext(
                hld@,
                |b: BlockId| f0(b) + seq_sum(self.store.holds.vals_spec(), super::f_vec_bid_refs(b)),
                |b: BlockId| seq_sum(self.store.holds.vals_spec(), super::f_vec_bid_refs(b)),
            );
        }
        let (cw, sw) = self.count_copies_roles()?;
        let (wrd, put, cfl) = self.count_copies_extra_roles()?;
        let mut imp = zero_counts(n);
        self.count_imported_sources(&mut imp, Ghost(f0))?;
        proof {
            lemma_counts_match_ext(
                imp@,
                |b: BlockId| f0(b) + seq_sum(self.handoffs.imported_sources.vals_spec(), super::f_bid_count(b)),
                |b: BlockId| seq_sum(self.handoffs.imported_sources.vals_spec(), super::f_bid_count(b)),
            );
        }

        let mut bid: usize = 0;
        while bid < n
            invariant
                self.struct_inv(),
                n == self.store.blocks@.len(),
                self._ghost_closing@ is None,
                super::ghost_held_empty_map(self._ghost_held@),
                super::ghost_held_empty_map(self._ghost_priv@),
                super::ghost_held_empty_map(self._ghost_commit@),
                cd@.len() == n,
                ch@.len() == n,
                sl@.len() == n,
                pr@.len() == n,
                sh@.len() == n,
                dc@.len() == n,
                hld@.len() == n,
                cw@.len() == n,
                sw@.len() == n,
                wrd@.len() == n,
                put@.len() == n,
                cfl@.len() == n,
                imp@.len() == n,
                counts_match(cd@, |b: BlockId| seq_sum(self.store.cache.vals_spec(), super::f_entry_device_refs(b))),
                counts_match(ch@, |b: BlockId| seq_sum(self.store.cache.vals_spec(), super::f_entry_host_refs(b))),
                counts_match(sl@, |b: BlockId| seq_sum(self.workload.owners.vals_spec(), super::f_owner_slot_refs(b))),
                counts_match(pr@, |b: BlockId| seq_sum(self.workload.owners.vals_spec(), super::f_owner_priv_refs(b))),
                counts_match(sh@, |b: BlockId| seq_sum(self.workload.owners.vals_spec(), super::f_owner_shared_refs(b))),
                counts_match(dc@, |b: BlockId| seq_sum(self.workload.groups.vals_spec(), super::f_group_commit_refs(b))),
                counts_match(hld@, |b: BlockId| seq_sum(self.store.holds.vals_spec(), super::f_vec_bid_refs(b))),
                counts_match(cw@, |b: BlockId| seq_sum(self.workload.copies.vals_spec(), super::f_copy_list_priv_write_refs(b))),
                counts_match(sw@, |b: BlockId| seq_sum(self.workload.copies.vals_spec(), super::f_copy_list_slot_write_refs(b))),
                counts_match(wrd@, |b: BlockId| seq_sum(self.workload.copies.vals_spec(), super::f_copy_list_worker_read_refs(b))),
                counts_match(put@, |b: BlockId| seq_sum(self.workload.copies.vals_spec(), super::f_copy_list_put_write_refs(b))),
                counts_match(cfl@, |b: BlockId| seq_sum(self.workload.copies.vals_spec(), super::f_copy_list_fill_write_refs(b))),
                counts_match(imp@, |b: BlockId| seq_sum(self.handoffs.imported_sources.vals_spec(), super::f_bid_count(b))),
                0 <= bid <= n,
                forall|b: BlockId| (b as int) < bid ==> #[trigger] super::block_roles_ok_fields(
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
                ),
            decreases n - bid,
        {
            let v_cd = cd[bid];
            let v_ch = ch[bid];
            let v_sl = sl[bid];
            let v_pr = pr[bid];
            let v_sh = sh[bid];
            let v_dc = dc[bid];
            let v_hld = hld[bid];
            let v_cw = cw[bid];
            let v_sw = sw[bid];
            let v_wrd = wrd[bid];
            let v_put = put[bid];
            let v_cfl = cfl[bid];
            let v_imp = imp[bid];
            if v_cd > 1 || v_ch > 1 || v_cd + v_ch > 1 || v_imp > 1
                || v_sl > 1 || v_pr > 1 || v_cw > 1 || v_sl + v_pr + v_cw > 1
                || v_sw > 1 || v_dc > 1
                || (v_cd + v_ch > 0 && (v_sl + v_pr + v_cw > 0 || v_sw > 0 || v_dc > 0 || v_imp > 0))
                || (v_imp > 0 && (v_sl + v_pr + v_cw > 0 || v_sw > 0 || v_dc > 0))
                || (v_sh > 0 && v_cd != 1 && v_imp != 1)
                || (v_hld > 0 && v_ch != 1)
                || (v_sw > 0 && (v_pr > 0 || v_cw > 0 || v_dc > 0))
                || (v_dc > 0 && (v_sl > 0 || v_cw > 0 || v_sw > 0))
                || ((v_pr > 0 || v_cw > 0 || v_dc > 0) && v_wrd > 0)
                || (v_cw > 0 && (v_put > 0 || v_cfl > 0))
            {
                return Err("the image violates block role isolation".to_owned());
            }
            proof {
                assert(count_matches_at(cd@, |b: BlockId| seq_sum(self.store.cache.vals_spec(), super::f_entry_device_refs(b)), bid));
                assert(count_matches_at(ch@, |b: BlockId| seq_sum(self.store.cache.vals_spec(), super::f_entry_host_refs(b)), bid));
                assert(count_matches_at(sl@, |b: BlockId| seq_sum(self.workload.owners.vals_spec(), super::f_owner_slot_refs(b)), bid));
                assert(count_matches_at(pr@, |b: BlockId| seq_sum(self.workload.owners.vals_spec(), super::f_owner_priv_refs(b)), bid));
                assert(count_matches_at(sh@, |b: BlockId| seq_sum(self.workload.owners.vals_spec(), super::f_owner_shared_refs(b)), bid));
                assert(count_matches_at(dc@, |b: BlockId| seq_sum(self.workload.groups.vals_spec(), super::f_group_commit_refs(b)), bid));
                assert(count_matches_at(hld@, |b: BlockId| seq_sum(self.store.holds.vals_spec(), super::f_vec_bid_refs(b)), bid));
                assert(count_matches_at(cw@, |b: BlockId| seq_sum(self.workload.copies.vals_spec(), super::f_copy_list_priv_write_refs(b)), bid));
                assert(count_matches_at(sw@, |b: BlockId| seq_sum(self.workload.copies.vals_spec(), super::f_copy_list_slot_write_refs(b)), bid));
                assert(count_matches_at(wrd@, |b: BlockId| seq_sum(self.workload.copies.vals_spec(), super::f_copy_list_worker_read_refs(b)), bid));
                assert(count_matches_at(put@, |b: BlockId| seq_sum(self.workload.copies.vals_spec(), super::f_copy_list_put_write_refs(b)), bid));
                assert(count_matches_at(cfl@, |b: BlockId| seq_sum(self.workload.copies.vals_spec(), super::f_copy_list_fill_write_refs(b)), bid));
                assert(count_matches_at(imp@, |b: BlockId| seq_sum(self.handoffs.imported_sources.vals_spec(), super::f_bid_count(b)), bid));
                assert(super::held_at(self._ghost_held@, bid) == 0);
                assert(super::held_at(self._ghost_priv@, bid) == 0);
                assert(super::held_at(self._ghost_commit@, bid) == 0);
                assert(super::block_roles_ok_fields(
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
            }
            bid = bid + 1;
        }
        proof {
            assert forall|b: BlockId| #[trigger] super::block_roles_ok_fields(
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
            ) by {
                if (b as int) < n {
                    assert(0 <= (b as int) && (b as int) < n);
                } else {
                    assert(count_matches_at(cd@, |x: BlockId| seq_sum(self.store.cache.vals_spec(), super::f_entry_device_refs(x)), b));
                    assert(count_matches_at(ch@, |x: BlockId| seq_sum(self.store.cache.vals_spec(), super::f_entry_host_refs(x)), b));
                    assert(count_matches_at(sl@, |x: BlockId| seq_sum(self.workload.owners.vals_spec(), super::f_owner_slot_refs(x)), b));
                    assert(count_matches_at(pr@, |x: BlockId| seq_sum(self.workload.owners.vals_spec(), super::f_owner_priv_refs(x)), b));
                    assert(count_matches_at(sh@, |x: BlockId| seq_sum(self.workload.owners.vals_spec(), super::f_owner_shared_refs(x)), b));
                    assert(count_matches_at(dc@, |x: BlockId| seq_sum(self.workload.groups.vals_spec(), super::f_group_commit_refs(x)), b));
                    assert(count_matches_at(hld@, |x: BlockId| seq_sum(self.store.holds.vals_spec(), super::f_vec_bid_refs(x)), b));
                    assert(count_matches_at(cw@, |x: BlockId| seq_sum(self.workload.copies.vals_spec(), super::f_copy_list_priv_write_refs(x)), b));
                    assert(count_matches_at(sw@, |x: BlockId| seq_sum(self.workload.copies.vals_spec(), super::f_copy_list_slot_write_refs(x)), b));
                    assert(count_matches_at(wrd@, |x: BlockId| seq_sum(self.workload.copies.vals_spec(), super::f_copy_list_worker_read_refs(x)), b));
                    assert(count_matches_at(put@, |x: BlockId| seq_sum(self.workload.copies.vals_spec(), super::f_copy_list_put_write_refs(x)), b));
                    assert(count_matches_at(cfl@, |x: BlockId| seq_sum(self.workload.copies.vals_spec(), super::f_copy_list_fill_write_refs(x)), b));
                    assert(count_matches_at(imp@, |x: BlockId| seq_sum(self.handoffs.imported_sources.vals_spec(), super::f_bid_count(x)), b));
                    assert(super::held_at(self._ghost_held@, b) == 0);
                    assert(super::held_at(self._ghost_priv@, b) == 0);
                    assert(super::held_at(self._ghost_commit@, b) == 0);
                }
            };
        }
        self.validate_roles_wf_cache_deferred(&pr)?;
        self.validate_roles_wf_copies(&cd, &ch)?;
        self.validate_sessions_meta()?;
        let makers = self.trial_makers();
        self.validate_pins_visible(&makers)?;
        self.validate_fills_visible(&makers)?;
        self.validate_imported_sources()?;
        Ok(())
    }

    /// Validates `imported_sources_wf` on a restored pool image: every indexed block is live with
    /// non-empty validity and backing storage, belongs to an open destination session, and is
    /// shared-mounted only by owners of that destination session (`SessionScopedImportDedup`).
    fn validate_imported_sources(&self) -> (res: Result<(), String>)
        requires
            self.struct_inv(),
        ensures
            res.is_ok() ==> super::imported_sources_wf(
                self.handoffs.imported_sources.keys_spec(),
                self.handoffs.imported_sources.vals_spec(),
                self.store.blocks@,
                self.workload.owners.map_view(),
                self.topology.sessions.map_view(),
            ),
    {
        proof {
            self.handoffs.imported_sources.lemma_wf_lens();
            self.workload.owners.lemma_wf_lens();
        }
        let mut i: usize = 0;
        while i < self.handoffs.imported_sources.len()
            invariant
                self.struct_inv(),
                self.handoffs.imported_sources.keys_spec().len() == self.handoffs.imported_sources.vals_spec().len(),
                self.workload.owners.keys_spec().len() == self.workload.owners.vals_spec().len(),
                0 <= i <= self.handoffs.imported_sources.keys_spec().len(),
                forall|k: int| 0 <= k < i ==>
                    super::imported_entry_wf(
                        #[trigger] self.handoffs.imported_sources.keys_spec()[k],
                        self.handoffs.imported_sources.vals_spec()[k],
                        self.store.blocks@,
                        self.workload.owners.map_view(),
                        self.topology.sessions.map_view(),
                    ),
            decreases self.handoffs.imported_sources.keys_spec().len() - i,
        {
            let key = *self.handoffs.imported_sources.key_at(i);
            let bid = *self.handoffs.imported_sources.val_at(i);
            if bid >= self.store.blocks.len() {
                return Err("imported source block out of range".to_owned());
            }
            match &self.store.blocks[bid] {
                Some(b) if validity_nonempty(b.valid) && (b.paged.is_some() || b.runs.len() > 0) => {}
                _ => return Err("imported source block missing, empty validity, or no storage".to_owned()),
            }
            let _sidx = match self.topology.sessions_find(key.client) {
                Some(idx) => idx,
                None => return Err("imported source entry belongs to a closed session".to_owned()),
            };
            proof {
                self.topology.sessions.lemma_map_view_at(_sidx as int);
                self.workload.owners.lemma_wf_lens();
                self.handoffs.imported_sources.lemma_wf_lens();
            }
            let mut oi: usize = 0;
            while oi < self.workload.owners.len()
                invariant
                    self.struct_inv(),
                    self.handoffs.imported_sources.keys_spec().len() == self.handoffs.imported_sources.vals_spec().len(),
                    self.workload.owners.keys_spec().len() == self.workload.owners.vals_spec().len(),
                    i < self.handoffs.imported_sources.keys_spec().len(),
                    key == self.handoffs.imported_sources.keys_spec()[i as int],
                    bid == self.handoffs.imported_sources.vals_spec()[i as int],
                    0 <= oi <= self.workload.owners.keys_spec().len(),
                    forall|a: int| 0 <= a < oi ==> {
                        let ok = #[trigger] self.workload.owners.keys_spec()[a];
                        super::owner_shared_refs(self.workload.owners.vals_spec()[a], bid) > 0
                            ==> ok.0 == key.client
                    },
                decreases self.workload.owners.keys_spec().len() - oi,
            {
                let okey = *self.workload.owners.key_at(oi);
                if okey.0 != key.client {
                    let owner = self.workload.owners.val_at(oi);
                    let mut cls: usize = 0;
                    while cls < owner.tables.len()
                        invariant
                            self.struct_inv(),
                            oi < self.workload.owners.keys_spec().len(),
                            *owner == self.workload.owners.vals_spec()[oi as int],
                            0 <= cls <= owner.tables@.len(),
                            forall|c: int| 0 <= c < cls ==>
                                super::owner_table_shared_refs((#[trigger] owner.tables@[c])@, bid) == 0,
                        decreases owner.tables@.len() - cls,
                    {
                        let table = &owner.tables[cls];
                        let mut j: usize = 0;
                        while j < table.len()
                            invariant
                                self.struct_inv(),
                                cls < owner.tables@.len(),
                                *table == owner.tables@[cls as int],
                                0 <= j <= table@.len(),
                                forall|e: int| 0 <= e < j ==> (#[trigger] table@[e]).1 != Held::Shared(bid),
                            decreases table@.len() - j,
                        {
                            if let Held::Shared(b) = table[j].1 {
                                if b == bid {
                                    return Err("cross-session pin of imported source block".to_owned());
                                }
                            }
                            j = j + 1;
                        }
                        proof {
                            assert forall|e: int| 0 <= e < table@.len()
                                implies super::f_held_shared_refs(bid)(#[trigger] table@[e]) == 0
                            by {};
                            crate::collections::lemma_seq_sum_zero(
                                table@,
                                super::f_held_shared_refs(bid),
                            );
                        }
                        cls = cls + 1;
                    }
                    proof {
                        assert forall|c: int| 0 <= c < owner.tables@.len()
                            implies super::f_owner_table_shared_refs(bid)(#[trigger] owner.tables@[c]) == 0
                        by {};
                        crate::collections::lemma_seq_sum_zero(
                            owner.tables@,
                            super::f_owner_table_shared_refs(bid),
                        );
                    }
                }
                oi = oi + 1;
            }
            proof {
                self.workload.owners.lemma_wf_lens();
                assert forall|o: (ClientId, crate::storage::OwnerId)|
                    #[trigger] super::owner_pins(self.workload.owners.map_view(), o, bid)
                    implies o.0 == key.client
                by {
                    let a = choose|a: int|
                        0 <= a < self.workload.owners.keys_spec().len() && self.workload.owners.keys_spec()[a] == o;
                    self.workload.owners.lemma_map_view_at(a);
                    assert(super::owner_shared_refs(self.workload.owners.vals_spec()[a], bid) > 0);
                };
                assert(super::imported_entry_wf(
                    key,
                    bid,
                    self.store.blocks@,
                    self.workload.owners.map_view(),
                    self.topology.sessions.map_view(),
                ));
            }
            i = i + 1;
        }
        proof {
            self.handoffs.imported_sources.lemma_wf_lens();
            reveal(super::imported_sources_wf);
        }
        Ok(())
    }

    /// Scans every holder table and returns `(block_id, observed_state, ref_count)` for every held block.
    pub(crate) fn blocks_scan(&self) -> Vec<(BlockId, BlockState, u32)>
        requires
            self.struct_inv(),
    {
        let n = self.store.blocks.len();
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
        while ci < self.store.cache.len()
            invariant
                self.struct_inv(),
                states@.len() == n,
                0 <= ci <= self.store.cache.keys_spec().len(),
            decreases self.store.cache.keys_spec().len() - ci,
        {
            let entry = self.store.cache.val_at(ci);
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
        while oi < self.workload.owners.len()
            invariant
                self.struct_inv(),
                states@.len() == n,
                0 <= oi <= self.workload.owners.keys_spec().len(),
            decreases self.workload.owners.keys_spec().len() - oi,
        {
            let owner = self.workload.owners.val_at(oi);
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
        while gi < self.workload.groups.len()
            invariant
                self.struct_inv(),
                states@.len() == n,
                0 <= gi <= self.workload.groups.keys_spec().len(),
            decreases self.workload.groups.keys_spec().len() - gi,
        {
            let deferred = &self.workload.groups.val_at(gi).deferred;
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
        while hi < self.store.holds.len()
            invariant
                self.struct_inv(),
                states@.len() == n,
                0 <= hi <= self.store.holds.keys_spec().len(),
            decreases self.store.holds.keys_spec().len() - hi,
        {
            let blks = self.store.holds.val_at(hi);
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
        while bi < self.handoffs.borrows.len()
            invariant
                self.struct_inv(),
                states@.len() == n,
                0 <= bi <= self.handoffs.borrows.keys_spec().len(),
            decreases self.handoffs.borrows.keys_spec().len() - bi,
        {
            let blks = self.handoffs.borrows.val_at(bi);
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
        while pi < self.paging.placing.len()
            invariant
                self.struct_inv(),
                states@.len() == n,
                0 <= pi <= self.paging.placing.keys_spec().len(),
            decreases self.paging.placing.keys_spec().len() - pi,
        {
            let listed = &self.paging.placing.val_at(pi).blocks;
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
        while cpi < self.workload.copies.len()
            invariant
                self.struct_inv(),
                states@.len() == n,
                0 <= cpi <= self.workload.copies.keys_spec().len(),
            decreases self.workload.copies.keys_spec().len() - cpi,
        {
            let client = self.workload.copies.key_at(cpi).0.0;
            let list = self.workload.copies.val_at(cpi);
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

        let mut ii: usize = 0;
        while ii < self.handoffs.imported_sources.len()
            invariant
                self.struct_inv(),
                states@.len() == n,
                0 <= ii <= self.handoffs.imported_sources.keys_spec().len(),
            decreases self.handoffs.imported_sources.keys_spec().len() - ii,
        {
            scan_record(&mut states, *self.handoffs.imported_sources.val_at(ii), BlockState::Shared);
            ii = ii + 1;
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
    pub(crate) fn counts_vec(&self) -> Vec<BlockCountRow>
        requires
            self.inv(),
    {
        let blocks = self.blocks_scan();
        let mut out: Vec<BlockCountRow> = Vec::new();
        let mut i: usize = 0;
        while i < blocks.len()
            invariant
                self.inv(),
                0 <= i <= blocks@.len(),
            decreases blocks@.len() - i,
        {
            let (bid, obs, _) = blocks[i];
            let key = (self.store.region(bid), self.store.class(bid), obs);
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

        let mut groups: Vec<GroupListing> = Vec::with_capacity(self.workload.groups.len());
        let mut gi: usize = 0;
        while gi < self.workload.groups.len()
            invariant
                self.inv(),
                0 <= gi <= self.workload.groups.keys_spec().len(),
            decreases self.workload.groups.keys_spec().len() - gi,
        {
            let (client, group_id) = *self.workload.groups.key_at(gi);
            let found = self.workload.groups.val_at(gi);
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

        let mut copies: Vec<CopyListing> = Vec::with_capacity(self.workload.copies.len());
        let mut ci: usize = 0;
        while ci < self.workload.copies.len()
            invariant
                self.inv(),
                0 <= ci <= self.workload.copies.keys_spec().len(),
            decreases self.workload.copies.keys_spec().len() - ci,
        {
            let (queue, request) = *self.workload.copies.key_at(ci);
            let list = self.workload.copies.val_at(ci);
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
        if (region as usize) >= self.topology.regions.len() {
            return 0;
        }
        self.topology.regions[region as usize].free_units()
    }

    /// Checks all pool tables and counts against a full linear scan.
    #[cfg(any(verus_keep_ghost, test, feature = "verification"))]
    pub fn check(&self) -> Result<(), String>
        requires
            self.inv(),
    {
        let blocks = self.blocks_scan();
        let n_regions = self.topology.regions.len();
        let n_blocks = self.store.blocks.len();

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

        let mut words: Vec<u32> = Vec::with_capacity(n_regions);
        let mut wr: usize = 0;
        while wr < n_regions
            invariant
                self.inv(),
                n_regions == self.topology.regions@.len(),
                0 <= wr <= n_regions,
                words@.len() == wr,
            decreases n_regions - wr,
        {
            words.push(self.topology.regions[wr].free_scanned());
            wr = wr + 1;
        }

        let mut bi: usize = 0;
        while bi < blocks.len()
            invariant
                self.inv(),
                n_regions == self.topology.regions@.len(),
                n_blocks == self.store.blocks@.len(),
                held@.len() == n_regions,
                words@.len() == n_regions,
                shared_flag@.len() == n_blocks,
                0 <= bi <= blocks@.len(),
            decreases blocks@.len() - bi,
        {
            let (bid, obs, refs) = blocks[bi];
            if bid >= self.store.blocks.len() || self.store.blocks[bid].is_none() {
                return Err("a holder references a freed block".to_owned());
            }
            let brefs = self.store.refs(bid);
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
            if let Some(b) = &self.store.blocks[bid] {
                let mut si: usize = 0;
                while si < b.runs.len()
                    invariant
                        n_regions == self.topology.regions@.len(),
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
                n_regions == self.topology.regions@.len(),
                held@.len() == n_regions,
                0 <= rid <= n_regions,
            decreases n_regions - rid,
        {
            let region = &self.topology.regions[rid];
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
        while oi2 < self.workload.owners.len()
            invariant
                self.inv(),
                private_count@.len() == n_blocks,
                0 <= oi2 <= self.workload.owners.keys_spec().len(),
            decreases self.workload.owners.keys_spec().len() - oi2,
        {
            let owner = self.workload.owners.val_at(oi2);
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
        while cpi < self.workload.copies.len()
            invariant
                self.inv(),
                private_count@.len() == n_blocks,
                0 <= cpi <= self.workload.copies.keys_spec().len(),
            decreases self.workload.copies.keys_spec().len() - cpi,
        {
            let list = self.workload.copies.val_at(cpi);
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
        while hi2 < self.store.holds.len()
            invariant
                self.inv(),
                shared_flag@.len() == n_blocks,
                0 <= hi2 <= self.store.holds.keys_spec().len(),
            decreases self.store.holds.keys_spec().len() - hi2,
        {
            let blks = self.store.holds.val_at(hi2);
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
        while oi3 < self.workload.owners.len()
            invariant
                self.inv(),
                shared_flag@.len() == n_blocks,
                0 <= oi3 <= self.workload.owners.keys_spec().len(),
            decreases self.workload.owners.keys_spec().len() - oi3,
        {
            let (client, _owner) = *self.workload.owners.key_at(oi3);
            let found = self.workload.owners.val_at(oi3);
            let memory = self.memory(client, found.group);
            let gidx = self.workload.groups_find(client, found.group);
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
                        if gi < self.workload.groups.len() && cls < self.workload.groups.val_at(gi).regions.len() =>
                    {
                        self.spread(self.workload.groups.val_at(gi).regions[cls].as_slice(), memory)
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
                    if spread.count() == 1 && !self.store.valid(bid).meets(spread) {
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
        while cpi2 < self.workload.copies.len()
            invariant
                self.inv(),
                0 <= cpi2 <= self.workload.copies.keys_spec().len(),
            decreases self.workload.copies.keys_spec().len() - cpi2,
        {
            let list = self.workload.copies.val_at(cpi2);
            let mut cpj: usize = 0;
            while cpj < list.len()
                invariant
                    self.inv(),
                    0 <= cpj <= list@.len(),
                decreases list@.len() - cpj,
            {
                let cp = &list[cpj];
                if cp.fill
                    && self.store.class(cp.write).is_some()
                    && self.store.valid(cp.write).meets(cp.memory)
                {
                    return Err("a copy fills valid memory of a block".to_owned());
                }
                cpj = cpj + 1;
            }
            cpi2 = cpi2 + 1;
        }

        // R10: within a memory space, bytes of regions' units and quota are disjoint.
        let mut sp: usize = 0;
        while sp < self.topology.quota.len()
            invariant
                self.inv(),
                n_regions == self.topology.regions@.len(),
                held@.len() == n_regions,
                0 <= sp <= self.topology.quota@.len(),
            decreases self.topology.quota@.len() - sp,
        {
            let mut ranges: Vec<(u64, u64)> = Vec::new();
            let q = &self.topology.quota[sp];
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
                    n_regions == self.topology.regions@.len(),
                    held@.len() == n_regions,
                    0 <= r <= n_regions,
                decreases n_regions - r,
            {
                if (self.topology.regions[r].space as usize) == sp {
                    let ub = self.topology.regions[r].unit_bytes;
                    let fs = self.topology.regions[r].free_slice();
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

    /// Checks that the pages a paged block records are live pages of its page set in their
    /// owning ledgers.
    #[cfg(any(verus_keep_ghost, test, feature = "verification"))]
    fn check_paged(&self, bid: BlockId, paged: &super::pages::PageTable) -> Result<(), String>
        requires
            self.inv(),
    {
        let mut i: usize = 0;
        while i < paged.pages.len()
            invariant
                self.inv(),
                0 <= i <= paged.pages@.len(),
            decreases paged.pages@.len() - i,
        {
            if let crate::storage::Location::Page(page) = paged.pages[i] {
                let lidx = if page.arena <= 255 {
                    match self.arena_ledger(page.arena as u8) {
                        Some(idx) => Some(idx),
                        None => self.paging.ledger_find((paged.ledger, paged.tag)),
                    }
                } else {
                    self.paging.ledger_find((paged.ledger, paged.tag))
                };
                if let Some(lidx) = lidx {
                    let ledger = self.paging.ledgers.val_at(lidx);
                    proof {
                        self.paging.ledgers.lemma_map_view_at(lidx as int);
                    }
                    if !ledger.live_at(page, paged.set) {
                        let mut msg = "block ".to_owned();
                        push_u64(&mut msg, bid as u64);
                        msg.push_str(" records a page its ledger does not hold live for it");
                        return Err(msg);
                    }
                }
            }
            i = i + 1;
        }
        Ok(())
    }

    /// Checks the blocks' holders and the regions' free words against the linear scan.
    #[cfg(any(verus_keep_ghost, test, feature = "verification"))]
    fn check_counts(
        &self,
        blocks: &[(BlockId, BlockState, u32)],
        words: &[u32],
    ) -> Result<(), String>
        requires
            self.inv(),
            words@.len() == self.topology.regions@.len(),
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
            let rec_cached = self.store.cached(bid);
            let rec_owned = self.store.owned(bid);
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
        while rid < self.topology.regions.len()
            invariant
                self.inv(),
                words@.len() == self.topology.regions@.len(),
                0 <= rid <= self.topology.regions@.len(),
            decreases self.topology.regions@.len() - rid,
        {
            let region = &self.topology.regions[rid];
            let free = words[rid];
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

    // -----------------------------------------------------------------------------------------
    // Authoritative dual-arena tail reclaim queries (`TailReclaimSafe`)
    // -----------------------------------------------------------------------------------------

    /// Spec predicate: block `bid` is currently indexed as a device copy in `self.store.cache`.
    pub open(crate) spec fn block_cached_device_spec(&self, bid: BlockId) -> bool {
        exists|ci: int, di: int|
            0 <= ci < self.store.cache.vals_spec().len()
                && 0 <= di < self.store.cache.vals_spec()[ci].device@.len()
                && (#[trigger] self.store.cache.vals_spec()[ci].device@[di]).0 == bid
    }

    /// Spec predicate: key `key` is currently present in `self.store.cache`.
    pub open(crate) spec fn cache_contains_spec(&self, key: Key) -> bool {
        self.store.cache.dom_spec().contains(key)
    }

    /// Spec predicate: block `bid` is live, device-cached, and held by nothing beyond its cache
    /// entry (`refs <= 1`, hence zero owners, copies, borrows, lends, or placements by
    /// `refs_balanced`).
    pub open(crate) spec fn block_unheld_cached_spec(&self, bid: BlockId) -> bool {
        (bid as int) < self.store.blocks@.len()
            && self.store.blocks@[bid as int].is_some()
            && self.store.blocks@[bid as int].unwrap().refs <= 1
            && self.block_cached_device_spec(bid)
    }

    /// Spec predicate: held arena range `h` in `region` is pinned (actively held live block,
    /// retired range awaiting readers, or destination of an in-flight move) and must not be
    /// reclaimed below.
    pub open(crate) spec fn held_range_pinned_spec(&self, region: u8, h: super::arena::Held) -> bool {
        match h.hold {
            super::arena::Hold::Live(_) => {
                let place = (region as u32, h.offset);
                !(self.paging.places.dom_spec().contains(place)
                    && self.block_unheld_cached_spec(self.paging.places.map_view()[place] as BlockId))
            },
            super::arena::Hold::Retired { .. } | super::arena::Hold::Moving { .. } => true,
        }
    }

    /// Held ranges of arena `region` in its owning ledger (empty when no ledger holds `region`).
    pub open(crate) spec fn arena_held_seq_spec(&self, region: u8) -> Seq<super::arena::Held> {
        match self.first_arena_ledger_spec(region, 0) {
            Some(idx) => self.paging.ledgers.vals_spec()[idx].arena_held_spec(region as u32),
            None => Seq::empty(),
        }
    }

    /// Authoritative reach (`offset + bytes` end of the highest held range) of `region`'s arena.
    pub fn region_reach(&self, region: u8) -> (reach: u64)
        requires
            self.inv(),
    {
        match self.arena_ledger(region) {
            Some(lidx) => {
                proof {
                    self.paging.ledgers.lemma_map_view_at(lidx as int);
                }
                match self.paging.ledgers.val_at(lidx).arena_reach(region as u32) {
                    Some(end) => end,
                    None => 0,
                }
            },
            None => 0,
        }
    }

    /// Whether `region` is the immutable (`ro`) half of any `[rw, ro]` dual-arena pair declared by
    /// an open group.
    #[cfg(any(verus_keep_ghost, test, feature = "verification"))]
    pub(crate) fn region_is_immutable(&self, region: u8) -> (yes: bool)
        requires
            self.inv(),
    {
        let mut g: usize = 0;
        while g < self.workload.groups.len()
            invariant
                self.inv(),
                0 <= g <= self.workload.groups.keys_spec().len(),
            decreases self.workload.groups.keys_spec().len() - g,
        {
            let group = self.workload.groups.val_at(g);
            let mut c: usize = 0;
            while c < group.regions.len()
                invariant
                    0 <= c <= group.regions@.len(),
                decreases group.regions@.len() - c,
            {
                let regs = &group.regions[c];
                if regs.len() == 2 && regs[0] != regs[1] && regs[1] == region {
                    return true;
                }
                c = c + 1;
            }
            g = g + 1;
        }
        false
    }

    /// Authoritative pinned running reach (in bytes) of arena `region`: the highest byte end
    /// (`offset + bytes`) over every `Hold::Retired`, `Hold::Moving`, and actively-held
    /// `Hold::Live` range (`!block_unheld_cached_spec`). No tail reclaim may target below this
    /// bound (`TailReclaimSafe` / `NoReclaimBelowReach`).
    pub fn running_reach(&self, region: u8) -> (reach: u64)
        requires
            self.inv(),
        ensures
            forall|i: int| 0 <= i < self.arena_held_seq_spec(region).len()
                && self.held_range_pinned_spec(region, #[trigger] self.arena_held_seq_spec(region)[i])
                ==> super::arena::held_end(self.arena_held_seq_spec(region)[i]) <= reach as int,
    {
        let lidx = match self.arena_ledger(region) {
            Some(idx) => idx,
            None => return 0,
        };
        let n = self.store.blocks.len();
        let mut cached_device: Vec<bool> = Vec::with_capacity(n);
        let mut z: usize = 0;
        while z < n
            invariant
                0 <= z <= n,
                cached_device@.len() == z,
                forall|b: int| 0 <= b < z ==> !cached_device@[b],
            decreases n - z,
        {
            cached_device.push(false);
            z = z + 1;
        }
        proof {
            self.store.cache.lemma_wf_lens();
        }
        let mut ci: usize = 0;
        while ci < self.store.cache.len()
            invariant
                self.inv(),
                0 <= ci <= self.store.cache.vals_spec().len(),
                cached_device@.len() == self.store.blocks@.len(),
                forall|b: int| 0 <= b < cached_device@.len() ==> (
                    cached_device@[b] <==> exists|c: int, d: int|
                        0 <= c < ci
                            && 0 <= d < self.store.cache.vals_spec()[c].device@.len()
                            && (#[trigger] self.store.cache.vals_spec()[c].device@[d]).0 == b
                ),
            decreases self.store.cache.vals_spec().len() - ci,
        {
            let entry = self.store.cache.val_at(ci);
            let mut di: usize = 0;
            while di < entry.device.len()
                invariant
                    self.inv(),
                    0 <= ci < self.store.cache.vals_spec().len(),
                    entry == self.store.cache.vals_spec()[ci as int],
                    0 <= di <= entry.device@.len(),
                    cached_device@.len() == self.store.blocks@.len(),
                    forall|b: int| 0 <= b < cached_device@.len() ==> (
                        cached_device@[b] <==> (
                            (exists|c: int, d: int|
                                0 <= c < ci
                                    && 0 <= d < self.store.cache.vals_spec()[c].device@.len()
                                    && (#[trigger] self.store.cache.vals_spec()[c].device@[d]).0 == b)
                            || (exists|d: int|
                                0 <= d < di && (#[trigger] entry.device@[d]).0 == b)
                        )
                    ),
                decreases entry.device@.len() - di,
            {
                let bid = entry.device[di].0;
                if bid < cached_device.len() {
                    cached_device.set(bid, true);
                }
                proof {
                    assert forall|b: int| 0 <= b < cached_device@.len() implies (
                        cached_device@[b] <==> (
                            (exists|c: int, d: int|
                                0 <= c < ci
                                    && 0 <= d < self.store.cache.vals_spec()[c].device@.len()
                                    && (#[trigger] self.store.cache.vals_spec()[c].device@[d]).0 == b)
                            || (exists|d: int|
                                0 <= d < di + 1 && (#[trigger] entry.device@[d]).0 == b)
                        )
                    ) by {
                        if b == bid as int {
                            assert(entry.device@[di as int].0 == b);
                        }
                    };
                }
                di = di + 1;
            }
            proof {
                assert forall|b: int| 0 <= b < cached_device@.len() implies (
                    cached_device@[b] <==> exists|c: int, d: int|
                        0 <= c < ci + 1
                            && 0 <= d < self.store.cache.vals_spec()[c].device@.len()
                            && (#[trigger] self.store.cache.vals_spec()[c].device@[d]).0 == b
                ) by {
                    if exists|d: int| 0 <= d < entry.device@.len() && (#[trigger] entry.device@[d]).0 == b {
                        let d = choose|d: int| 0 <= d < entry.device@.len() && (#[trigger] entry.device@[d]).0 == b;
                        assert(self.store.cache.vals_spec()[ci as int].device@[d].0 == b);
                    }
                    if exists|c: int, d: int|
                        0 <= c < ci + 1
                            && 0 <= d < self.store.cache.vals_spec()[c].device@.len()
                            && (#[trigger] self.store.cache.vals_spec()[c].device@[d]).0 == b
                    {
                        let (c, d) = choose|c: int, d: int|
                            0 <= c < ci + 1
                                && 0 <= d < self.store.cache.vals_spec()[c].device@.len()
                                && (#[trigger] self.store.cache.vals_spec()[c].device@[d]).0 == b;
                        if c == ci as int {
                            assert(entry.device@[d].0 == b);
                        }
                    }
                };
            }
            ci = ci + 1;
        }
        proof {
            self.paging.ledgers.lemma_map_view_at(lidx as int);
            self.store.cache.lemma_wf_lens();
            assert(ci == self.store.cache.vals_spec().len());
            assert forall|b: int| 0 <= b < cached_device@.len() implies (cached_device@[b] <==> self.block_cached_device_spec(b as BlockId)) by {
                assert((b as BlockId) as int == b);
            };
        }
        let held = self.paging.ledgers.val_at(lidx).arena_held(region as u32);
        let mut reach: u64 = 0;
        let mut i: usize = 0;
        while i < held.len()
            invariant
                self.inv(),
                0 <= i <= held@.len(),
                held@ == self.arena_held_seq_spec(region),
                cached_device@.len() == self.store.blocks@.len(),
                forall|b: int| 0 <= b < cached_device@.len() ==> (cached_device@[b] <==> self.block_cached_device_spec(b as BlockId)),
                forall|j: int| 0 <= j < held@.len() ==> super::arena::held_end(#[trigger] held@[j]) <= u64::MAX as int,
                forall|j: int| 0 <= j < i && self.held_range_pinned_spec(region, #[trigger] held@[j])
                    ==> super::arena::held_end(held@[j]) <= reach as int,
            decreases held@.len() - i,
        {
            let h = held[i];
            let unheld_cached = match h.hold {
                super::arena::Hold::Live(_) => {
                    let place = (region as u32, h.offset);
                    match self.paging.places.get(&place) {
                        Some(bid_ref) => {
                            let bid = *bid_ref as BlockId;
                            if bid < self.store.blocks.len() {
                                match &self.store.blocks[bid] {
                                    Some(block) => block.refs <= 1 && cached_device[bid],
                                    None => false,
                                }
                            } else {
                                false
                            }
                        },
                        None => false,
                    }
                },
                super::arena::Hold::Retired { .. } | super::arena::Hold::Moving { .. } => false,
            };
            if !unheld_cached {
                let end = h.offset + h.bytes;
                if end > reach {
                    reach = end;
                }
            }
            proof {
                assert(unheld_cached <==> !self.held_range_pinned_spec(region, held@[i as int]));
            }
            i = i + 1;
        }
        reach
    }

    /// Authoritative unheld device-cached blocks reaching strictly past `bound_bytes` in `region`,
    /// returning `(block_id, key, block_region)`.
    pub fn tail_unheld_blocks(&self, region: u8, bound_bytes: u64) -> (blocks: Vec<(BlockId, Key, u8)>)
        requires
            self.inv(),
        ensures
            forall|j: int| 0 <= j < blocks@.len() ==> {
                let (bid, key, _) = #[trigger] blocks@[j];
                &&& self.block_unheld_cached_spec(bid)
                &&& self.cache_contains_spec(key)
                &&& self.block_reaches_past_spec(bid, region as u32, bound_bytes)
            },
    {
        let mut out: Vec<(BlockId, Key, u8)> = Vec::new();
        let mut ci: usize = 0;
        while ci < self.store.cache.len()
            invariant
                self.inv(),
                0 <= ci <= self.store.cache.keys_spec().len(),
                forall|j: int| 0 <= j < out@.len() ==> {
                    let (bid, key, _) = #[trigger] out@[j];
                    &&& self.block_unheld_cached_spec(bid)
                    &&& self.store.cache.dom_spec().contains(key)
                    &&& self.block_reaches_past_spec(bid, region as u32, bound_bytes)
                },
            decreases self.store.cache.keys_spec().len() - ci,
        {
            let key = *self.store.cache.key_at(ci);
            let entry = self.store.cache.val_at(ci);
            let mut di: usize = 0;
            while di < entry.device.len()
                invariant
                    self.inv(),
                    0 <= ci < self.store.cache.keys_spec().len(),
                    self.store.cache.vals_spec().len() == self.store.cache.keys_spec().len(),
                    key == self.store.cache.keys_spec()[ci as int],
                    entry == self.store.cache.vals_spec()[ci as int],
                    0 <= di <= entry.device@.len(),
                    forall|j: int| 0 <= j < out@.len() ==> {
                        let (bid, k, _) = #[trigger] out@[j];
                        &&& self.block_unheld_cached_spec(bid)
                        &&& self.cache_contains_spec(k)
                        &&& self.block_reaches_past_spec(bid, region as u32, bound_bytes)
                    },
                decreases entry.device@.len() - di,
            {
                let bid = entry.device[di].0;
                if bid < self.store.blocks.len() {
                    if let Some(block) = &self.store.blocks[bid] {
                        if block.refs <= 1 && self.reaches_past(bid, region as u32, bound_bytes) {
                            let ghost before = out@;
                            out.push((bid, key, block.region()));
                            proof {
                                assert(self.store.cache.vals_spec()[ci as int].device@[di as int].0 == bid);
                                assert(self.block_cached_device_spec(bid));
                                assert(self.block_unheld_cached_spec(bid));
                                assert(self.store.cache.dom_spec().contains(key));
                                assert(self.block_reaches_past_spec(bid, region as u32, bound_bytes));
                                assert forall|j: int| 0 <= j < out@.len() implies {
                                    let (b, k, _) = #[trigger] out@[j];
                                    &&& self.block_unheld_cached_spec(b)
                                    &&& self.cache_contains_spec(k)
                                    &&& self.block_reaches_past_spec(b, region as u32, bound_bytes)
                                } by {
                                    if j < before.len() {
                                        assert(out@[j] == before[j]);
                                    }
                                };
                            }
                        }
                    }
                }
                di = di + 1;
            }
            ci = ci + 1;
        }
        out
    }

    /// Computes the authoritative safe tail-reclaim plan for `region`: `safe_bound_bytes` is never
    /// below [`Self::running_reach`] (`TailReclaimSafe` / `NoReclaimBelowReach`).
    #[cfg(any(verus_keep_ghost, test, feature = "verification"))]
    pub fn plan_tail_reclaim(&self, region: u8, retained: bool, target_bytes: u64) -> (plan: TailReclaimPlan)
        requires
            self.inv(),
        ensures
            plan.region == region,
            plan.safe_bound_bytes >= plan.running_reach_bytes,
            plan.safe_bound_bytes >= target_bytes,
            forall|i: int| 0 <= i < self.arena_held_seq_spec(region).len()
                && self.held_range_pinned_spec(region, #[trigger] self.arena_held_seq_spec(region)[i])
                ==> super::arena::held_end(self.arena_held_seq_spec(region)[i]) <= plan.safe_bound_bytes as int,
    {
        let reach_bytes = self.region_reach(region);
        let running_reach_bytes = self.running_reach(region);
        let safe_bound_bytes = safe_reclaim_bound(running_reach_bytes, target_bytes);
        let is_immutable = retained || self.region_is_immutable(region);
        TailReclaimPlan {
            region,
            reach_bytes,
            running_reach_bytes,
            safe_bound_bytes,
            is_immutable,
        }
    }

}

/// Candidate region descriptor for [`reclaimable_tail_order`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TailReclaimEntry {
    pub region: u8,
    /// True for StorageServer-retained read-only shared cache regions (`ro`); false for writable
    /// workspaces (`rw`).
    pub retained: bool,
    pub target_bytes: u64,
    pub reach_bytes: u64,
    pub running_reach_bytes: u64,
    pub immediately_free_bytes: u64,
    pub unpinned_tail_bytes: u64,
    pub releasable_bytes: u64,
}

/// Authoritative tail-reclaim plan computed directly from [`BufferPool`].
#[cfg(any(verus_keep_ghost, test, feature = "verification"))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TailReclaimPlan {
    pub region: u8,
    pub reach_bytes: u64,
    pub running_reach_bytes: u64,
    pub safe_bound_bytes: u64,
    pub is_immutable: bool,
}

/// Safe tail-reclaim bound that never cuts below `running_reach_bytes` (`NoReclaimBelowReach`).
pub fn safe_reclaim_bound(running_reach_bytes: u64, target_bytes: u64) -> (bound: u64)
    ensures
        bound >= running_reach_bytes,
        bound >= target_bytes,
        bound == running_reach_bytes || bound == target_bytes,
{
    if target_bytes >= running_reach_bytes {
        target_bytes
    } else {
        running_reach_bytes
    }
}

/// Whether switch-time non-preempting reclaim (`yields = false`) may place a bound at
/// `target_bytes` on a candidate region.
///
/// Enforces two formal safety/liveness guards (`SharedCapTail.tla`):
/// 1. `NoReclaimRwBeforeRoReleasable`: never shrink or bound a non-retained writable workspace
///    (`!retained`, `kv_rw`) while a sibling retained read-only cache (`kv_ro`) still holds
///    releasable segments (`has_retained_releasable`).
/// 2. `NoStarveWriteArena`: never issue a non-preempting bound at or below `running_reach_bytes`
///    on a non-retained writable workspace (`!retained`) while running requests hold pages
///    (`running_reach_bytes > 0`), because active decode allocates in `kv_rw` and cannot progress
///    without free headroom above `running_reach_bytes` while cross-epoch frontier migration is
///    deferred.
pub fn allows_switch_reclaim_bound(
    retained: bool,
    has_retained_releasable: bool,
    running_reach_bytes: u64,
    target_bytes: u64,
) -> (allowed: bool)
    ensures
        allowed <==> (
            retained
            || (!has_retained_releasable
                && (running_reach_bytes == 0 || target_bytes > running_reach_bytes))
        ),
{
    retained
        || (!has_retained_releasable
            && (running_reach_bytes == 0 || target_bytes > running_reach_bytes))
}

/// Whether `e` is a retained read-only shared cache region that still has releasable bytes.
pub open spec fn tail_entry_retained_releasable(e: TailReclaimEntry) -> bool {
    e.retained && e.releasable_bytes > 0
}

/// Whether `e` has pinned running allocations reaching past `target_bytes` with zero unpinned tail
/// bytes available above `running_reach_bytes`.
pub open spec fn tail_entry_pinned_blocked(e: TailReclaimEntry) -> bool {
    e.running_reach_bytes > e.target_bytes && e.unpinned_tail_bytes == 0
}

/// Total lexicographic priority key for dual-arena tail reclaim ordering:
/// 1. Retained read-only shared cache with releasable bytes (`retained && releasable_bytes > 0`)
///    strictly before writable workspace (`retained == false`) (`NoReclaimRwBeforeRoReleasable`),
///    even when live requests currently hold blocks near `ro`'s tail (which `evacuate_tail`
///    compacts below the bound while active decode proceeds uninterrupted in `rw`).
/// 2. Unpinned or partially unpinned regions (`!tail_entry_pinned_blocked`) before completely pinned
///    regions within the same tier.
/// 3. Retained before non-retained when neither has releasable bytes.
/// 4. Empty tail (`reach_bytes <= target_bytes`) before non-empty.
/// 5. Non-zero immediately free tail before zero.
/// 6. Descending `immediately_free_bytes`, descending `unpinned_tail_bytes`, descending
///    `releasable_bytes`, ascending `region`.
pub open spec fn tail_entry_le(a: TailReclaimEntry, b: TailReclaimEntry) -> bool {
    let a_ro = tail_entry_retained_releasable(a);
    let b_ro = tail_entry_retained_releasable(b);
    if a_ro != b_ro {
        a_ro
    } else {
        let a0 = tail_entry_pinned_blocked(a);
        let b0 = tail_entry_pinned_blocked(b);
        if a0 != b0 {
            !a0
        } else if a.retained != b.retained {
            a.retained
        } else {
            let a2 = a.reach_bytes > a.target_bytes;
            let b2 = b.reach_bytes > b.target_bytes;
            if a2 != b2 {
                !a2
            } else {
                let a3 = a.immediately_free_bytes == 0;
                let b3 = b.immediately_free_bytes == 0;
                if a3 != b3 {
                    !a3
                } else if a.immediately_free_bytes != b.immediately_free_bytes {
                    a.immediately_free_bytes > b.immediately_free_bytes
                } else if a.unpinned_tail_bytes != b.unpinned_tail_bytes {
                    a.unpinned_tail_bytes > b.unpinned_tail_bytes
                } else if a.releasable_bytes != b.releasable_bytes {
                    a.releasable_bytes > b.releasable_bytes
                } else {
                    a.region <= b.region
                }
            }
        }
    }
}

fn tail_entry_le_exec(a: TailReclaimEntry, b: TailReclaimEntry) -> (res: bool)
    ensures
        res == tail_entry_le(a, b),
{
    let a_ro = a.retained && a.releasable_bytes > 0;
    let b_ro = b.retained && b.releasable_bytes > 0;
    if a_ro != b_ro {
        a_ro
    } else {
        let a0 = a.running_reach_bytes > a.target_bytes && a.unpinned_tail_bytes == 0;
        let b0 = b.running_reach_bytes > b.target_bytes && b.unpinned_tail_bytes == 0;
        if a0 != b0 {
            !a0
        } else if a.retained != b.retained {
            a.retained
        } else {
            let a2 = a.reach_bytes > a.target_bytes;
            let b2 = b.reach_bytes > b.target_bytes;
            if a2 != b2 {
                !a2
            } else {
                let a3 = a.immediately_free_bytes == 0;
                let b3 = b.immediately_free_bytes == 0;
                if a3 != b3 {
                    !a3
                } else if a.immediately_free_bytes != b.immediately_free_bytes {
                    a.immediately_free_bytes > b.immediately_free_bytes
                } else if a.unpinned_tail_bytes != b.unpinned_tail_bytes {
                    a.unpinned_tail_bytes > b.unpinned_tail_bytes
                } else if a.releasable_bytes != b.releasable_bytes {
                    a.releasable_bytes > b.releasable_bytes
                } else {
                    a.region <= b.region
                }
            }
        }
    }
}

proof fn lemma_tail_entry_le_transitive(a: TailReclaimEntry, b: TailReclaimEntry, c: TailReclaimEntry)
    requires
        tail_entry_le(a, b),
        tail_entry_le(b, c),
    ensures
        tail_entry_le(a, c),
{
}

proof fn lemma_tail_entry_le_total(a: TailReclaimEntry, b: TailReclaimEntry)
    ensures
        tail_entry_le(a, b) || tail_entry_le(b, a),
{
}

proof fn lemma_tail_order_insert_multiset(
    pre_sorted: Seq<TailReclaimEntry>,
    entries_prefix: Seq<TailReclaimEntry>,
    entries_next: Seq<TailReclaimEntry>,
    pos: int,
    e: TailReclaimEntry,
)
    requires
        0 <= pos <= pre_sorted.len(),
        pre_sorted.to_multiset() == entries_prefix.to_multiset(),
        entries_next =~= entries_prefix.push(e),
    ensures
        pre_sorted.insert(pos, e).to_multiset() == entries_next.to_multiset(),
{
    let sorted = pre_sorted.insert(pos, e);
    pre_sorted.insert_ensures(pos, e);
    vstd::seq_lib::lemma_multiset_commutative(pre_sorted.subrange(0, pos), seq![e]);
    assert(pre_sorted =~= pre_sorted.subrange(0, pos) + pre_sorted.subrange(pos, pre_sorted.len() as int));
    assert(sorted =~= (pre_sorted.subrange(0, pos) + seq![e]) + pre_sorted.subrange(pos, pre_sorted.len() as int));
    vstd::seq_lib::lemma_multiset_commutative(
        pre_sorted.subrange(0, pos) + seq![e],
        pre_sorted.subrange(pos, pre_sorted.len() as int),
    );
    vstd::seq_lib::lemma_multiset_commutative(
        pre_sorted.subrange(0, pos),
        pre_sorted.subrange(pos, pre_sorted.len() as int),
    );
    assert(pre_sorted.push(e) =~= pre_sorted + seq![e]);
    vstd::seq_lib::lemma_multiset_commutative(pre_sorted, seq![e]);
    assert(entries_next =~= entries_prefix + seq![e]);
    vstd::seq_lib::lemma_multiset_commutative(entries_prefix, seq![e]);
    assert(sorted.to_multiset() =~= entries_next.to_multiset());
}

proof fn lemma_tail_order_insert_sorted(
    pre_sorted: Seq<TailReclaimEntry>,
    pos: int,
    e: TailReclaimEntry,
)
    requires
        0 <= pos <= pre_sorted.len(),
        forall|i: int, j: int|
            0 <= i < j < pre_sorted.len() ==> tail_entry_le(#[trigger] pre_sorted[i], #[trigger] pre_sorted[j]),
        forall|j: int| pos <= j < pre_sorted.len() ==> tail_entry_le(e, #[trigger] pre_sorted[j]),
        pos > 0 ==> tail_entry_le(pre_sorted[pos - 1], e),
    ensures
        forall|i: int, j: int|
            0 <= i < j < pre_sorted.insert(pos, e).len()
                ==> tail_entry_le(#[trigger] pre_sorted.insert(pos, e)[i], #[trigger] pre_sorted.insert(pos, e)[j]),
{
    let sorted = pre_sorted.insert(pos, e);
    pre_sorted.insert_ensures(pos, e);
    assert forall|i: int, j: int|
        0 <= i < j < sorted.len() implies tail_entry_le(#[trigger] sorted[i], #[trigger] sorted[j])
    by {
        if i < pos && j < pos {
            assert(sorted[i] == pre_sorted[i] && sorted[j] == pre_sorted[j]);
        } else if i < pos && j == pos {
            assert(sorted[i] == pre_sorted[i]);
            assert(sorted[j] == e);
            assert(tail_entry_le(pre_sorted[pos - 1], e));
            if i < pos - 1 {
                assert(tail_entry_le(pre_sorted[i], pre_sorted[pos - 1]));
                lemma_tail_entry_le_transitive(pre_sorted[i], pre_sorted[pos - 1], e);
            }
        } else if i == pos && j > pos {
            assert(sorted[i] == e);
            assert(sorted[j] == pre_sorted[j - 1]);
        } else if i < pos && j > pos {
            assert(sorted[i] == pre_sorted[i] && sorted[j] == pre_sorted[j - 1]);
        } else {
            assert(sorted[i] == pre_sorted[i - 1] && sorted[j] == pre_sorted[j - 1]);
        }
    };
}

/// Authoritative dual-arena tail reclaim ordering: returns `entries` sorted by [`tail_entry_le`]
/// so any retained read-only cache region with releasable bytes strictly precedes every writable
/// workspace region (`NoReclaimRwBeforeRoReleasable`), and unpinned regions precede pinned ones
/// within each tier.
pub fn reclaimable_tail_order(entries: &Vec<TailReclaimEntry>) -> (sorted: Vec<TailReclaimEntry>)
    ensures
        sorted@.len() == entries@.len(),
        sorted@.to_multiset() == entries@.to_multiset(),
        forall|i: int, j: int|
            0 <= i < j < sorted@.len() ==> tail_entry_le(#[trigger] sorted@[i], #[trigger] sorted@[j]),
        // Explicit `NoReclaimRwBeforeRoReleasable`: no writable workspace precedes a retained
        // read-only region with releasable bytes.
        forall|i: int, j: int|
            0 <= i < j < sorted@.len()
                && tail_entry_retained_releasable(#[trigger] sorted@[j])
                ==> tail_entry_retained_releasable(#[trigger] sorted@[i]),
        // Explicit `NoReclaimRwBeforeRoUnpinned`: within retained regions (and overall), an
        // unpinned retained region is never preceded by a non-retained writable region.
        forall|i: int, j: int|
            0 <= i < j < sorted@.len()
                && (#[trigger] sorted@[j]).retained
                && !tail_entry_pinned_blocked(sorted@[j])
                ==> (#[trigger] sorted@[i]).retained,
{
    let mut sorted: Vec<TailReclaimEntry> = Vec::new();
    let mut k: usize = 0;
    proof {
        assert(entries@.subrange(0, 0) =~= Seq::<TailReclaimEntry>::empty());
    }
    while k < entries.len()
        invariant
            0 <= k <= entries@.len(),
            sorted@.len() == k,
            sorted@.to_multiset() == entries@.subrange(0, k as int).to_multiset(),
            forall|i: int, j: int|
                0 <= i < j < sorted@.len() ==> tail_entry_le(#[trigger] sorted@[i], #[trigger] sorted@[j]),
        decreases entries@.len() - k,
    {
        let e = entries[k];
        let mut pos: usize = sorted.len();
        while pos > 0 && !tail_entry_le_exec(sorted[pos - 1], e)
            invariant
                0 <= pos <= sorted@.len(),
                forall|i: int, j: int|
                    0 <= i < j < sorted@.len() ==> tail_entry_le(#[trigger] sorted@[i], #[trigger] sorted@[j]),
                forall|j: int| pos <= j < sorted@.len() ==> tail_entry_le(e, #[trigger] sorted@[j]),
            decreases pos,
        {
            proof {
                lemma_tail_entry_le_total(sorted@[pos as int - 1], e);
            }
            pos = pos - 1;
        }
        let ghost pre_sorted = sorted@;
        sorted.insert(pos, e);
        proof {
            assert(sorted@ == pre_sorted.insert(pos as int, e));
            assert(entries@.subrange(0, k as int + 1) =~= entries@.subrange(0, k as int).push(e));
            lemma_tail_order_insert_multiset(
                pre_sorted,
                entries@.subrange(0, k as int),
                entries@.subrange(0, k as int + 1),
                pos as int,
                e,
            );
            lemma_tail_order_insert_sorted(pre_sorted, pos as int, e);
        }
        k = k + 1;
    }
    proof {
        assert(entries@.subrange(0, entries@.len() as int) =~= entries@);
        assert forall|i: int, j: int|
            0 <= i < j < sorted@.len()
                && tail_entry_retained_releasable(#[trigger] sorted@[j])
            implies tail_entry_retained_releasable(#[trigger] sorted@[i])
        by {
            assert(tail_entry_le(sorted@[i], sorted@[j]));
        };
        assert forall|i: int, j: int|
            0 <= i < j < sorted@.len()
                && (#[trigger] sorted@[j]).retained
                && !tail_entry_pinned_blocked(sorted@[j])
            implies (#[trigger] sorted@[i]).retained
        by {
            assert(tail_entry_le(sorted@[i], sorted@[j]));
        };
    }
    sorted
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

#[cfg(any(test, feature = "verification"))]
impl BufferPool {
    /// The number of blocks in each observed state, per region and class.
    pub fn counts(&self) -> BTreeMap<(u8, Option<u8>, BlockState), u32> {
        self.counts_vec().into_iter().collect()
    }
}
