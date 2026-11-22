//! What the buffer pool states about itself: the capacity words of a
//! region, what each block is observed as ([`BlockState`], the first row
//! that applies), what waits, and whether its tables are consistent.

use std::collections::BTreeMap;
use vstd::prelude::*;

use crate::key::Key;
use crate::storage::{
    BlockCount, BlockState, BufferPoolListing, CopyListing, GroupId, GroupListing, Medium,
    OwnerId, Waiting,
};

use super::util::{
    block_state_eq, block_state_min, block_state_rank, contains_u8, lookup_place_sorted,
    medium_eq, push_u64, sat_add_u32, sat_add_u64, sort_and_dedup_place, sort_place_keys,
    sort_u32_pairs,
    sort_u64_pairs,
};
use super::{
    BlockId, BufferPool, Capacity, ClientId, Copy, Deferred, Held, QueueId, Target,
};

verus! {

/// What a block's units count as, with `references` references held.
fn counted(cached: Option<Key>, owned: u32, references: u32) -> Capacity {
    match cached {
        Some(key) if references == 1 => Capacity::Evictable(key),
        Some(_) => Capacity::Nothing,
        None if references > 0 && owned == 0 => Capacity::Retired,
        None => Capacity::Nothing,
    }
}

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
            super::keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
    {
        let mut copies: Vec<(Key, u8)> = Vec::new();
        let mut i: usize = 0;
        while i < self.cache.len()
            invariant
                self.inv(),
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
            let mut raw_place: Vec<(Key, usize)> = Vec::new();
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
                    self.regions[ri].append_eviction_order(&mut raw_place);
                }
                ri = ri + 1;
            }
            let place = sort_and_dedup_place(raw_place);

            let mut ranked: Vec<(usize, Key)> = Vec::new();
            let mut ki: usize = 0;
            while ki < self.cache.len()
                invariant
                    self.inv(),
                    super::util::key_pairs_strictly_sorted(place@),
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
                    let p = lookup_place_sorted(place.as_slice(), &key);
                    ranked.push((p, key));
                }
                ki = ki + 1;
            }
            let ranked = sort_place_keys(ranked);
            let mut keys: Vec<Key> = Vec::with_capacity(ranked.len());
            let mut ri2: usize = 0;
            while ri2 < ranked.len()
                invariant
                    0 <= ri2 <= ranked@.len(),
                decreases ranked@.len() - ri2,
            {
                keys.push(ranked[ri2].1);
                ri2 = ri2 + 1;
            }
            out.push((tier, keys, capacity));
            ti = ti + 1;
        }
        out
    }

    /// Notes that the holders of a block changed.
    pub(crate) fn touch(&mut self, block_id: BlockId)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            super::keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).blocks@ == old(self).blocks@,
            final(self).cache == old(self).cache,
            final(self).quota@ == old(self).quota@,
            final(self).memories@ == old(self).memories@,
            final(self).groups == old(self).groups,
    {
        self.touched.push(block_id);
    }

    /// Counts again every block whose holders changed since the last time.
    pub(crate) fn settle_counts(&mut self)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            super::keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
    {
        let mut touched: Vec<BlockId> = Vec::with_capacity(self.touched.len());
        while self.touched.len() > 0
            invariant
                self.inv(),
                super::keeps_outputs(*old(self), *self),
                self.now == old(self).now,
                self.regions@.len() == old(self).regions@.len(),
            decreases self.touched@.len(),
        {
            if let Some(bid) = self.touched.pop() {
                touched.push(bid);
            }
        }
        let mut i: usize = 0;
        while i < touched.len()
            invariant
                self.inv(),
                super::keeps_outputs(*old(self), *self),
                self.now == old(self).now,
                self.regions@.len() == old(self).regions@.len(),
                0 <= i <= touched@.len(),
            decreases touched@.len() - i,
        {
            let bid = touched[i];
            if bid < self.blocks.len() && self.blocks[bid].is_some() {
                let now = counted(
                    self.block_cached(bid),
                    self.block_owned(bid),
                    self.block_refs(bid),
                );
                self.set_block_counted(bid, now);
            }
            i = i + 1;
        }
    }

    /// The last reference to a block goes: its units count as nothing.
    pub(crate) fn uncount(&mut self, block_id: BlockId)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            super::keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
            final(self).blocks@.len() == old(self).blocks@.len(),
            final(self).groups == old(self).groups,
    {
        self.set_block_counted(block_id, Capacity::Nothing);
    }

    /// Whether a copy of the session `client` makes the block it writes private.
    pub(crate) fn live(&self, client: ClientId, copy: &Copy) -> bool
        requires
            self.inv(),
    {
        self.target_exists(client, &copy.to) && !written_in_place(copy)
    }

    /// Whether what a copy writes for still exists.
    fn target_exists(&self, client: ClientId, target: &Target) -> bool
        requires
            self.inv(),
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
            self.inv(),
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
                self.inv(),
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
                self.inv(),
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
                self.inv(),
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
                self.inv(),
                owned@.len() == n,
                0 <= cpi <= self.copies.keys_spec().len(),
            decreases self.copies.keys_spec().len() - cpi,
        {
            let client = self.copies.key_at(cpi).0.0;
            let list = self.copies.val_at(cpi);
            let mut cpj: usize = 0;
            while cpj < list.len()
                invariant
                    self.inv(),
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

    /// Counts every block from its holders, and every region afresh (used when restoring an image).
    pub(crate) fn recount(&mut self)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            super::image::same_state(*old(self), *final(self)),
            super::keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
    {
        self.recount_all_regions();
        let (cached, owned) = self.holders();
        let scanned = self.blocks_scan();
        let mut i: usize = 0;
        while i < scanned.len()
            invariant
                self.inv(),
                super::image::same_state(*old(self), *self),
                super::keeps_outputs(*old(self), *self),
                self.now == old(self).now,
                self.regions@.len() == old(self).regions@.len(),
                0 <= i <= scanned@.len(),
            decreases scanned@.len() - i,
        {
            let (bid, _, refs) = scanned[i];
            if bid < self.blocks.len() && self.blocks[bid].is_some() {
                let c = if bid < cached.len() { cached[bid] } else { None };
                let o = if bid < owned.len() { owned[bid] } else { 0 };
                self.set_block_cached(bid, c);
                self.set_block_owned(bid, o);
                self.set_block_refs(bid, if refs > 0 { refs } else { 1 });
                self.set_block_counted_raw(bid, Capacity::Nothing);
                let now = counted(c, o, refs);
                self.set_block_counted(bid, now);
            }
            i = i + 1;
        }
        self.touched.clear();
    }

    /// Scans every holder table and returns `(block_id, observed_state, ref_count)` for every held block.
    pub(crate) fn blocks_scan(&self) -> Vec<(BlockId, BlockState, u32)>
        requires
            self.inv(),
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
                self.inv(),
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
                self.inv(),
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
                self.inv(),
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
                self.inv(),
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
                self.inv(),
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

        let mut cpi: usize = 0;
        while cpi < self.copies.len()
            invariant
                self.inv(),
                states@.len() == n,
                0 <= cpi <= self.copies.keys_spec().len(),
            decreases self.copies.keys_spec().len() - cpi,
        {
            let client = self.copies.key_at(cpi).0.0;
            let list = self.copies.val_at(cpi);
            let mut cpj: usize = 0;
            while cpj < list.len()
                invariant
                    self.inv(),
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

    /// The capacity words of a region for a queue pair: `(available, retiring, evictable)`.
    pub fn capacity(&self, queue: QueueId, region: u8) -> (u32, u32, u32)
        requires
            self.inv(),
    {
        if (region as usize) >= self.regions.len() {
            return (0, 0, 0);
        }
        let found = &self.regions[region as usize];
        (found.available(queue), found.retiring, found.evictable)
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
        let mut evictable_flag: Vec<bool> = Vec::with_capacity(n_blocks);
        let mut private_count: Vec<u32> = Vec::with_capacity(n_blocks);
        let mut zb: usize = 0;
        while zb < n_blocks
            invariant
                0 <= zb <= n_blocks,
                shared_flag@.len() == zb,
                evictable_flag@.len() == zb,
                private_count@.len() == zb,
            decreases n_blocks - zb,
        {
            shared_flag.push(false);
            evictable_flag.push(false);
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
                evictable_flag@.len() == n_blocks,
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
            let only_entry = block_state_eq(obs, BlockState::Shared) && brefs == 1;
            if only_entry {
                evictable_flag[bid] = true;
            }
            let stated = self.block_stated(bid);
            let mut si: usize = 0;
            while si < stated.len()
                invariant
                    n_regions == self.regions@.len(),
                    held@.len() == n_regions,
                    words@.len() == n_regions,
                    0 <= si <= stated@.len(),
                decreases stated@.len() - si,
            {
                let (reg, first, count) = stated[si];
                if (reg as usize) < held.len() {
                    held[reg as usize].push((first, count));
                    let (wf, we, wret) = words[reg as usize];
                    if only_entry {
                        words[reg as usize] = (wf, sat_add_u32(we, count), wret);
                    } else if block_state_eq(obs, BlockState::Retired) {
                        words[reg as usize] = (wf, we, sat_add_u32(wret, count));
                    }
                }
                si = si + 1;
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

        self.check_counts(blocks.as_slice(), words.as_slice(), evictable_flag.as_slice())
    }

    /// Checks capacity words and block counts against the linear scan.
    fn check_counts(
        &self,
        blocks: &[(BlockId, BlockState, u32)],
        words: &[(u32, u32, u32)],
        evictable_flag: &[bool],
    ) -> Result<(), String>
        requires
            self.inv(),
            words@.len() == self.regions@.len(),
            evictable_flag@.len() == self.blocks@.len(),
    {
        if self.touched.len() > 0 {
            return Err("a handler left blocks it touched uncounted".to_owned());
        }
        let (cached, owned) = self.holders();
        let mut bi: usize = 0;
        while bi < blocks.len()
            invariant
                self.inv(),
                0 <= bi <= blocks@.len(),
            decreases blocks@.len() - bi,
        {
            let (bid, _, refs) = blocks[bi];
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
            let expected_cap = counted(rec_cached, rec_owned, refs);
            if !super::capacity_eq(self.block_counted(bid), expected_cap) {
                return Err("block capacity count disagrees with its holders".to_owned());
            }
            bi = bi + 1;
        }

        let mut rid: usize = 0;
        while rid < self.regions.len()
            invariant
                self.inv(),
                words@.len() == self.regions@.len(),
                evictable_flag@.len() == self.blocks@.len(),
                0 <= rid <= self.regions@.len(),
            decreases self.regions@.len() - rid,
        {
            let region = &self.regions[rid];
            let (free, evictable, retiring) = words[rid];
            if region.free_units() != free || region.evictable != evictable || region.retiring != retiring {
                let mut msg = "region ".to_owned();
                push_u64(&mut msg, rid as u64);
                msg.push_str(" counts disagree with scan");
                return Err(msg);
            }
            // Check each queue pair's installed evictable units against scan.
            let installed = region.installed_slice();
            let mut ii: usize = 0;
            while ii < installed.len()
                invariant
                    self.inv(),
                    evictable_flag@.len() == self.blocks@.len(),
                    0 <= ii <= installed@.len(),
                decreases installed@.len() - ii,
            {
                let keys = &installed[ii].1;
                let kept_units = installed[ii].2;
                let mut scanned_units: u32 = 0;
                let mut ki: usize = 0;
                while ki < keys.len()
                    invariant
                        self.inv(),
                        evictable_flag@.len() == self.blocks@.len(),
                        0 <= ki <= keys@.len(),
                    decreases keys@.len() - ki,
                {
                    if let Some(cidx) = self.cache_find(&keys[ki]) {
                        if let Some(bid) = self.entry_copy_in_at(cidx, rid as u8) {
                            if bid < evictable_flag.len() && evictable_flag[bid] {
                                scanned_units = sat_add_u32(scanned_units, self.block_units(bid));
                            }
                        }
                    }
                    ki = ki + 1;
                }
                if kept_units != scanned_units {
                    let mut msg = "region ".to_owned();
                    push_u64(&mut msg, rid as u64);
                    msg.push_str(" installed order units disagree with scan");
                    return Err(msg);
                }
                ii = ii + 1;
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
