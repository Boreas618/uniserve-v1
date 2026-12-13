//! Arena block storage readers, mutators, allocation, and reference-counted reclamation.

use vstd::prelude::*;

use crate::collections::DenseMap;
#[cfg(verus_keep_ghost)]
use crate::collections::{
    lemma_seq_sum_at, lemma_seq_sum_ext, lemma_seq_sum_remove, lemma_seq_sum_update, seq_sum,
};
use crate::key::Key;
use crate::storage::{Medium, Page};

use super::BufferPool;
use super::arena;
#[cfg(verus_keep_ghost)]
use super::image::{blocks_state, same_state};
#[cfg(verus_keep_ghost)]
use super::invariants::*;
use super::pages::PageTable;
#[cfg(verus_keep_ghost)]
use super::proofs::*;
#[cfg(verus_keep_ghost)]
use super::region::Region;
use super::region::Run;
use super::types::*;
use super::util::{medium_eq, sat_add_u32};

verus! {

/// Live block arena, free-list, monotonic block identity counter, shared key cache, and host-copy
/// holds owned by [`BufferPool`].
pub(crate) struct BlockStore {
    /// Arena of live blocks (`None` for freed slots).
    pub(crate) blocks: Vec<Option<Block>>,
    /// Free list: the number of every empty slot of `blocks`, each once, in the order the slots
    /// were emptied; a new block takes the slot at the end (`free_blocks_wf`).
    pub(crate) free_blocks: Vec<BlockId>,
    /// Monotonic counter assigning each newly created [`Block`] a unique `uid` (`>= 1`).
    pub(crate) next_block_uid: u64,
    /// Cached keys, O(1) indexed by [`Key`].
    pub(crate) cache: DenseMap<Key, Entry>,
    /// Superset index of cache keys holding at least one trial-made copy (`maker: Some(_)`),
    /// enabling O(1) steady-state `sweep` and O(|trial_keys|) `commit_update` / `roll_back`.
    pub(crate) trial_keys: DenseMap<Key, ()>,
    /// Per-region index of cache keys holding a host copy or non-paged device copy in region `r`,
    /// enabling O(|entries_in_region|) `close_region` / `retire_region` without scanning paged
    /// caches.
    pub(crate) non_paged_keys: DenseMap<u8, DenseMap<Key, ()>>,
    /// The host copies each move of the KV program holds while it reads them.
    pub(crate) holds: DenseMap<u64, Vec<BlockId>>,
}

impl BlockStore {
    /// Structural invariant of the block arena, cache, auxiliary indices, and host holds relative
    /// to `regions`.
    pub(crate) open spec fn wf(&self, regions: Seq<Region>) -> bool {
        &&& forall|bid: int| 0 <= bid < self.blocks@.len() ==>
            match #[trigger] self.blocks@[bid] {
                None => true,
                Some(b) => b.wf(regions),
            }
        &&& blocks_disjoint(self.blocks@)
        &&& free_blocks_wf(self.free_blocks@, self.blocks@)
        &&& self.cache.wf()
        &&& trial_keys_wf(self.cache.map_view(), self.trial_keys)
        &&& non_paged_keys_wf(self.non_paged_keys)
        &&& self.holds.wf()
    }

    pub(crate) fn new() -> (res: Self)
        ensures
            res.blocks@ == Seq::<Option<Block>>::empty(),
            res.free_blocks@ == Seq::<BlockId>::empty(),
            res.next_block_uid == 1,
            res.cache.wf(),
            res.cache.dom_spec() =~= Set::empty(),
            res.cache.keys_spec() =~= Seq::empty(),
            res.cache.vals_spec() =~= Seq::empty(),
            trial_keys_wf(res.cache.map_view(), res.trial_keys),
            non_paged_keys_wf(res.non_paged_keys),
            res.holds.wf(),
            res.holds.dom_spec() =~= Set::empty(),
            res.holds.keys_spec() =~= Seq::empty(),
            res.holds.vals_spec() =~= Seq::empty(),
    {
        let res = Self {
            blocks: Vec::new(),
            free_blocks: Vec::new(),
            next_block_uid: 1,
            cache: DenseMap::new(),
            trial_keys: DenseMap::new(),
            non_paged_keys: DenseMap::new(),
            holds: DenseMap::new(),
        };
        proof {
            reveal(trial_keys_wf);
            reveal(non_paged_keys_wf);
        }
        res
    }

    /// Whether `entry` currently carries any trial-made device or host copy (`maker: Some(_)`).
    pub(crate) fn entry_has_trial_exec(entry: &Entry) -> (res: bool)
        ensures
            res <==> entry_has_trial(*entry),
    {
        if let Some((_, Some(_), _)) = entry.host {
            return true;
        }
        let mut d: usize = 0;
        while d < entry.device.len()
            invariant
                0 <= d <= entry.device@.len(),
                forall|j: int| 0 <= j < d ==> (#[trigger] entry.device@[j]).1 is None,
            decreases entry.device@.len() - d,
        {
            if entry.device[d].1.is_some() {
                return true;
            }
            d = d + 1;
        }
        false
    }

    /// Whether `entry` still holds a host copy or non-paged device copy residing in region `reg`.
    pub(crate) fn entry_has_non_paged_in_region(&self, entry: &Entry, reg: u8) -> bool {
        if let Some((hid, _, _)) = entry.host {
            if self.region(hid) == reg {
                return true;
            }
        }
        let mut di: usize = 0;
        while di < entry.device.len()
            invariant
                0 <= di <= entry.device@.len(),
            decreases entry.device@.len() - di,
        {
            let dbid = entry.device[di].0;
            if !self.paged(dbid) && self.region(dbid) == reg {
                return true;
            }
            di = di + 1;
        }
        false
    }

    /// Records `key` under non-paged region `region` in [`Self::non_paged_keys`] in O(1).
    pub(crate) fn non_paged_add(&mut self, region: u8, key: Key)
        requires
            non_paged_keys_wf(old(self).non_paged_keys),
        ensures
            non_paged_keys_wf(final(self).non_paged_keys),
            final(self).blocks == old(self).blocks,
            final(self).free_blocks == old(self).free_blocks,
            final(self).next_block_uid == old(self).next_block_uid,
            final(self).cache == old(self).cache,
            final(self).trial_keys == old(self).trial_keys,
            final(self).holds == old(self).holds,
    {
        proof {
            reveal(non_paged_keys_wf);
        }
        let ghost pre = self.non_paged_keys;
        match self.non_paged_keys.find(&region) {
            Some(idx) => {
                let mut inner: DenseMap<Key, ()> = DenseMap::new();
                self.non_paged_keys.swap_val(idx, &mut inner);
                proof {
                    assert(pre.dom_spec().contains(region));
                    assert(inner == pre.map_view()[region]);
                    assert(inner.wf());
                }
                let _ = inner.insert(key, ());
                let ghost inner1 = inner;
                self.non_paged_keys.swap_val(idx, &mut inner);
                proof {
                    assert(self.non_paged_keys.map_view() =~= pre.map_view().insert(region, inner1));
                    assert forall|r: u8| #[trigger] self.non_paged_keys.dom_spec().contains(r)
                        implies self.non_paged_keys.map_view()[r].wf() by {
                        if r != region {
                            assert(pre.dom_spec().contains(r));
                        }
                    };
                }
            }
            None => {
                let mut inner: DenseMap<Key, ()> = DenseMap::new();
                let _ = inner.insert(key, ());
                let ghost inner1 = inner;
                let _ = self.non_paged_keys.insert(region, inner);
                proof {
                    assert(self.non_paged_keys.map_view() =~= pre.map_view().insert(region, inner1));
                    assert forall|r: u8| #[trigger] self.non_paged_keys.dom_spec().contains(r)
                        implies self.non_paged_keys.map_view()[r].wf() by {
                        if r != region {
                            assert(pre.dom_spec().contains(r));
                        }
                    };
                }
            }
        }
    }

    /// Removes `key` from non-paged region `region` in [`Self::non_paged_keys`] in O(1), dropping
    /// the inner map when empty.
    pub(crate) fn non_paged_remove(&mut self, region: u8, key: &Key)
        requires
            non_paged_keys_wf(old(self).non_paged_keys),
        ensures
            non_paged_keys_wf(final(self).non_paged_keys),
            final(self).blocks == old(self).blocks,
            final(self).free_blocks == old(self).free_blocks,
            final(self).next_block_uid == old(self).next_block_uid,
            final(self).cache == old(self).cache,
            final(self).trial_keys == old(self).trial_keys,
            final(self).holds == old(self).holds,
    {
        proof {
            reveal(non_paged_keys_wf);
        }
        let ghost pre = self.non_paged_keys;
        if let Some(idx) = self.non_paged_keys.find(&region) {
            let mut inner: DenseMap<Key, ()> = DenseMap::new();
            self.non_paged_keys.swap_val(idx, &mut inner);
            proof {
                assert(pre.dom_spec().contains(region));
                assert(inner == pre.map_view()[region]);
                assert(inner.wf());
            }
            let _ = inner.remove(key);
            let ghost inner1 = inner;
            if !inner.is_empty() {
                self.non_paged_keys.swap_val(idx, &mut inner);
                proof {
                    assert(self.non_paged_keys.map_view() =~= pre.map_view().insert(region, inner1));
                    assert forall|r: u8| #[trigger] self.non_paged_keys.dom_spec().contains(r)
                        implies self.non_paged_keys.map_view()[r].wf() by {
                        if r != region {
                            assert(pre.dom_spec().contains(r));
                        }
                    };
                }
            } else {
                let _ = self.non_paged_keys.remove_at(idx);
                proof {
                    assert(self.non_paged_keys.map_view() =~= pre.map_view().remove(region));
                    assert forall|r: u8| #[trigger] self.non_paged_keys.dom_spec().contains(r)
                        implies self.non_paged_keys.map_view()[r].wf() by {
                        assert(pre.dom_spec().contains(r));
                    };
                }
            }
        }
    }

    /// Updates the auxiliary `trial_keys` and `non_paged_keys` indices in O(1) after a device copy
    /// `(bid, maker)` is added under `key`, encapsulating both branches so callers keep a single
    /// SMT verification path.
    pub(crate) fn index_pushed_device(&mut self, key: Key, bid: BlockId, maker: Option<u64>)
        requires
            old(self).trial_keys.wf(),
            non_paged_keys_wf(old(self).non_paged_keys),
        ensures
            final(self).blocks == old(self).blocks,
            final(self).free_blocks == old(self).free_blocks,
            final(self).next_block_uid == old(self).next_block_uid,
            final(self).cache == old(self).cache,
            final(self).holds == old(self).holds,
            final(self).trial_keys.wf(),
            non_paged_keys_wf(final(self).non_paged_keys),
            maker.is_some() ==> final(self).trial_keys.dom_spec().contains(key),
            forall|k2: Key| #[trigger] old(self).trial_keys.dom_spec().contains(k2)
                ==> final(self).trial_keys.dom_spec().contains(k2),
    {
        if maker.is_some() {
            let _ = self.trial_keys.insert(key, ());
        }
        if !self.paged(bid) {
            let reg = self.region(bid);
            self.non_paged_add(reg, key);
        }
    }

    /// Number of keys currently indexed under non-paged region `region` in O(1).
    pub(crate) fn non_paged_region_len(&self, region: u8) -> usize
        requires
            non_paged_keys_wf(self.non_paged_keys),
    {
        proof {
            reveal(non_paged_keys_wf);
        }
        match self.non_paged_keys.find(&region) {
            Some(idx) => {
                proof {
                    self.non_paged_keys.lemma_map_view_at(idx as int);
                }
                self.non_paged_keys.val_at(idx).len()
            }
            None => 0,
        }
    }

    /// Returns the `index`-th key currently indexed under non-paged region `region` in O(1),
    /// or `None` when `index` reaches past the end.
    pub(crate) fn non_paged_key_at(&self, region: u8, index: usize) -> Option<Key>
        requires
            non_paged_keys_wf(self.non_paged_keys),
    {
        proof {
            reveal(non_paged_keys_wf);
        }
        let idx = match self.non_paged_keys.find(&region) {
            Some(i) => i,
            None => return None,
        };
        proof {
            self.non_paged_keys.lemma_map_view_at(idx as int);
        }
        let inner = self.non_paged_keys.val_at(idx);
        if index < inner.len() {
            Some(*inner.key_at(index))
        } else {
            None
        }
    }

    pub(crate) fn refs(&self, id: BlockId) -> (res: u32)
        ensures
            res == if (id as int) < self.blocks@.len() {
                match self.blocks@[id as int] {
                    Some(b) => b.refs,
                    None => 0u32,
                }
            } else {
                0u32
            },
    {
        if id < self.blocks.len() {
            match &self.blocks[id] {
                Some(b) => b.refs,
                None => 0,
            }
        } else {
            0
        }
    }

    /// Spec form of [`Self::block_region`].
    pub(crate) open spec fn region_spec(&self, id: BlockId) -> u8 {
        if (id as int) < self.blocks@.len() {
            match self.blocks@[id as int] {
                Some(b) => b.region_spec(),
                None => 0,
            }
        } else {
            0
        }
    }

    pub(crate) fn region(&self, id: BlockId) -> (res: u8)
        ensures
            res == self.region_spec(id),
    {
        if id < self.blocks.len() {
            match &self.blocks[id] {
                Some(b) => b.region(),
                None => 0,
            }
        } else {
            0
        }
    }

    /// The representation a block's bytes hold ([`Block::encoding`]); zero for no live block.
    pub(crate) fn encoding(&self, id: BlockId) -> Encoding {
        if id < self.blocks.len() {
            match &self.blocks[id] {
                Some(b) => b.encoding,
                None => ([0u8; 32], [0u8; 32]),
            }
        } else {
            ([0u8; 32], [0u8; 32])
        }
    }

    /// The key a block is cached under ([`Block::cached`]); `None` for no live block, or one no
    /// cache entry holds.
    pub(crate) fn key(&self, id: BlockId) -> Option<Key> {
        if id < self.blocks.len() {
            match &self.blocks[id] {
                Some(b) => b.cached,
                None => None,
            }
        } else {
            None
        }
    }

    /// Whether a block holds pages of an arena: a block of a context class.
    pub(crate) fn paged(&self, id: BlockId) -> bool {
        if id < self.blocks.len() {
            match &self.blocks[id] {
                Some(b) => b.paged.is_some(),
                None => false,
            }
        } else {
            false
        }
    }

    /// The ledger whose arenas hold a paged block's pages, by its name in the pool, and the
    /// page set the ledger knows the block by.
    pub(crate) fn page_set(&self, id: BlockId) -> Option<(LedgerId, usize)> {
        if id < self.blocks.len() {
            match &self.blocks[id] {
                Some(b) => match &b.paged {
                    Some(paged) => Some(((paged.ledger, paged.tag), paged.set)),
                    None => None,
                },
                None => None,
            }
        } else {
            None
        }
    }

    pub(crate) fn units(&self, id: BlockId) -> u32 {
        if id < self.blocks.len() {
            match &self.blocks[id] {
                Some(b) => b.units(),
                None => 0,
            }
        } else {
            0
        }
    }

    /// Spec form of [`Self::block_valid`].
    pub(crate) open spec fn valid_spec(&self, id: BlockId) -> Validity {
        if (id as int) < self.blocks@.len() {
            match self.blocks@[id as int] {
                Some(b) => b.valid,
                None => Validity::NOWHERE,
            }
        } else {
            Validity::NOWHERE
        }
    }

    pub(crate) fn valid(&self, id: BlockId) -> (res: Validity)
        ensures
            res == self.valid_spec(id),
    {
        if id < self.blocks.len() {
            match &self.blocks[id] {
                Some(b) => b.valid,
                None => Validity::NOWHERE,
            }
        } else {
            Validity::NOWHERE
        }
    }

    /// Whether block `id` is live and committed ([`Block::committed`]).
    pub(crate) fn committed(&self, id: BlockId) -> (res: bool)
        ensures
            res == ((id as int) < self.blocks@.len() && self.blocks@[id as int].is_some()
                && self.blocks@[id as int].unwrap().committed),
    {
        if id < self.blocks.len() {
            match &self.blocks[id] {
                Some(b) => b.committed,
                None => false,
            }
        } else {
            false
        }
    }

    pub(crate) fn cached(&self, id: BlockId) -> Option<Key> {
        if id < self.blocks.len() {
            match &self.blocks[id] {
                Some(b) => b.cached,
                None => None,
            }
        } else {
            None
        }
    }

    #[cfg(any(verus_keep_ghost, test, feature = "verification"))]
    pub(crate) fn owned(&self, id: BlockId) -> u32 {
        if id < self.blocks.len() {
            match &self.blocks[id] {
                Some(b) => b.owned,
                None => 0,
            }
        } else {
            0
        }
    }

    pub(crate) fn class(&self, id: BlockId) -> Option<u8> {
        if id < self.blocks.len() {
            match &self.blocks[id] {
                Some(b) => b.class,
                None => None,
            }
        } else {
            None
        }
    }

    pub(crate) fn regions(&self, id: BlockId) -> Vec<u8> {
        if id < self.blocks.len() {
            match &self.blocks[id] {
                Some(b) => b.regions(),
                None => Vec::new(),
            }
        } else {
            Vec::new()
        }
    }

    /// Whether a block can be committed under a key: a block of a region holds one run, a paged
    /// block its placed pages and no run a crossing added.
    pub(crate) fn committable(&self, id: BlockId) -> (res: bool)
        ensures
            res ==> (id as int) < self.blocks@.len()
                && self.blocks@[id as int].is_some()
                && self.blocks@[id as int].unwrap().has_storage_spec(),
    {
        if id < self.blocks.len() {
            match &self.blocks[id] {
                Some(b) => match &b.paged {
                    Some(paged) => b.runs.len() == 0 && paged.pages.len() > 0,
                    None => b.runs.len() == 1,
                },
                None => false,
            }
        } else {
            false
        }
    }

    /// Monotonic unique identity of live block `id` (`0` if absent or saturated).
    pub(crate) fn uid(&self, id: BlockId) -> u64 {
        if id < self.blocks.len() {
            match &self.blocks[id] {
                Some(b) => b.uid,
                None => 0,
            }
        } else {
            0
        }
    }

    /// O(1) hash lookup in `self.cache`.
    pub(crate) fn cache_find(&self, key: &Key) -> (res: Option<usize>)
        requires
            self.cache.wf(),
        ensures
            match res {
                Some(idx) => idx < self.cache.keys_spec().len()
                    && self.cache.keys_spec()[idx as int] == *key,
                None => !self.cache.dom_spec().contains(*key),
            },
    {
        self.cache.find(key)
    }

    pub(crate) fn cache_get(&self, key: &Key) -> (res: Option<&Entry>)
        requires
            self.cache.wf(),
        ensures
            match res {
                Some(v) => self.cache.dom_spec().contains(*key) && *v == self.cache.map_view()[*key],
                None => !self.cache.dom_spec().contains(*key),
            },
    {
        self.cache.get(key)
    }

    /// Returns the copy of `self.cache` at `cidx` lying in `region` (device or host), if any.
    pub(crate) fn entry_copy_in_at(&self, cidx: usize, region: u8) -> (res: Option<BlockId>)
        requires
            self.cache.wf(),
            cidx < self.cache.keys_spec().len(),
        ensures
            res.is_none() ==> forall|d: int|
                0 <= d < self.cache.vals_spec()[cidx as int].device@.len()
                    ==> self.region_spec((#[trigger] self.cache.vals_spec()[cidx as int].device@[d]).0) != region,
    {
        let entry = self.cache.val_at(cidx);
        let mut i: usize = 0;
        while i < entry.device.len()
            invariant
                self.cache.wf(),
                cidx < self.cache.keys_spec().len(),
                *entry == self.cache.vals_spec()[cidx as int],
                0 <= i <= entry.device@.len(),
                forall|d: int| 0 <= d < i ==>
                    self.region_spec((#[trigger] entry.device@[d]).0) != region,
            decreases entry.device@.len() - i,
        {
            let bid = entry.device[i].0;
            if self.region(bid) == region {
                return Some(bid);
            }
            i = i + 1;
        }
        if let Some((hid, _, _)) = entry.host {
            if self.region(hid) == region {
                return Some(hid);
            }
        }
        None
    }

}

impl BufferPool {
    // -------------------------------------------------------------------------
    // Arena readers & mutators
    // -------------------------------------------------------------------------

    /// Whether a page of block `id` is in a move another queue pair's workers carry out than
    /// `queue`'s: only the carrier's tables are repointed at its end, so `queue` may neither pin
    /// nor copy the block until the move ended.
    pub(crate) fn moved_elsewhere(&self, queue: QueueId, id: BlockId) -> bool
        requires
            self.inv(),
    {
        match self.store.page_set(id) {
            Some((ledger, set)) => match self.paging.ledger_find(ledger) {
                Some(lidx) => {
                    proof {
                        self.paging.ledgers.lemma_map_view_at(lidx as int);
                    }
                    self.paging.ledgers.val_at(lidx).isolated(set, queue)
                }
                None => false,
            },
            None => false,
        }
    }

    /// The tables, or a copy, of queue pair `queue` name the pages of block `id` (a pin of its
    /// key, or a clone that reads it): when the block is paged and `queue` does not hold its
    /// ledger's lease, `queue` names its page set, which fixes it until `queue`'s session closes
    /// ([`arena::Input::Pin`]).
    pub(crate) fn pin_pages(&mut self, queue: QueueId, id: BlockId)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            held_eq(final(self)._ghost_held@, old(self)._ghost_held@),
            held_eq(final(self)._ghost_priv@, old(self)._ghost_priv@),
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@.len() == old(self).topology.regions@.len(),
            final(self).topology.sessions == old(self).topology.sessions,
            final(self).handoffs.imports.dom_spec().subset_of(old(self).handoffs.imports.dom_spec()),
            final(self).workload.copies.dom_spec().subset_of(old(self).workload.copies.dom_spec()),
    {
        if let Some((ledger, set)) = self.store.page_set(id) {
            let effects = self.ledger_take(ledger, arena::Input::Pin { queue, block: set });
            self.apply(effects);
        }
    }

    /// A block's places, as the queue pairs state them: a paged block's pages that lie in its
    /// arena, then its runs, which a crossing into a group of another memory takes in a region
    /// that group receives the class in; a block of a region its runs.
    pub(crate) fn block_stated(&self, id: BlockId) -> Vec<Page> {
        let mut out: Vec<Page> = Vec::new();
        if id >= self.store.blocks.len() {
            return out;
        }
        if let Some(b) = &self.store.blocks[id] {
            if let Some(paged) = &b.paged {
                let mut i: usize = 0;
                while i < paged.pages.len()
                    invariant
                        0 <= i <= paged.pages@.len(),
                    decreases paged.pages@.len() - i,
                {
                    if let crate::storage::Location::Page(p) = paged.pages[i] {
                        out.push(p);
                    }
                    i = i + 1;
                }
            }
            let mut i: usize = 0;
            while i < b.runs.len()
                invariant
                    0 <= i <= b.runs@.len(),
                decreases b.runs@.len() - i,
            {
                out.push(self.topology.run_page(b.runs[i]));
                i = i + 1;
            }
        }
        out
    }

    pub(crate) fn block_single_run(&self, id: BlockId) -> Option<Page> {
        if id < self.store.blocks.len() {
            match &self.store.blocks[id] {
                Some(b) if b.runs.len() == 1 => Some(self.topology.run_page(b.runs[0])),
                _ => None,
            }
        } else {
            None
        }
    }

    /// Increments the reference count of a live arena block (saturating at `u32::MAX`).
    pub(crate) fn retain_block(&mut self, id: BlockId)
        requires
            old(self).inv(),
        ensures
            forall|b: BlockId| #[trigger] final(self).on_host_spec(b) == old(self).on_host_spec(b),
            final(self).inv(),
            final(self).handoffs.lends == old(self).handoffs.lends,
            keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@ == old(self).topology.regions@,
            final(self).workload.groups == old(self).workload.groups,
            final(self).store.cache == old(self).store.cache,
            final(self).workload.owners == old(self).workload.owners,
            final(self).workload.copies == old(self).workload.copies,
            final(self).topology.sessions == old(self).topology.sessions,
            final(self).handoffs.imports == old(self).handoffs.imports,
            final(self).handoffs.imported_sources == old(self).handoffs.imported_sources,
            final(self).handoffs.borrows == old(self).handoffs.borrows,
            final(self).paging.placing == old(self).paging.placing,
            final(self)._ghost_priv@ == old(self)._ghost_priv@,
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            final(self).store.blocks@.len() == old(self).store.blocks@.len(),
            forall|b: int| 0 <= b < final(self).store.blocks@.len() ==> {
                &&& final(self).store.blocks@[b].is_some() == old(self).store.blocks@[b].is_some()
                &&& (old(self).store.blocks@[b].is_some() ==> {
                    &&& final(self).store.blocks@[b].unwrap().valid == old(self).store.blocks@[b].unwrap().valid
                    &&& final(self).store.blocks@[b].unwrap().runs@ == old(self).store.blocks@[b].unwrap().runs@
                    &&& final(self).store.blocks@[b].unwrap().paged == old(self).store.blocks@[b].unwrap().paged
                })
            },
            ((id as int) < old(self).store.blocks@.len() && old(self).store.blocks@[id as int].is_some())
                ==> held_eq(final(self)._ghost_held@, held_inc(old(self)._ghost_held@, id, 1)),
            !((id as int) < old(self).store.blocks@.len() && old(self).store.blocks@[id as int].is_some())
                ==> final(self)._ghost_held@ == old(self)._ghost_held@,
    {
        if id < self.store.blocks.len() {
            self.clear_block_unheld(id);
            let ghost pre_blocks_vec = self.store.blocks;
            let ghost pre_blocks = self.store.blocks@;
            let ghost pre_gh = self._ghost_held@;
            let ghost pre_read_sets = self.read_sets;
            let ghost pre_ui = self.read_sets.unheld_imported;
            let mut slot = self.store.blocks[id].take();
            let ghost mut retained = false;
            let mut was_one = false;
            let mut reg: u8 = 0;
            if let Some(mut b) = slot {
                was_one = b.refs == 1;
                reg = b.region();
                b.refs = sat_add_u32(b.refs, 1);
                slot = Some(b);
                proof {
                    retained = true;
                }
            }
            self.store.blocks.set(id, slot);
            let ghost mut removed_imp_key: Option<ImportSourceKey> = None;
            if was_one {
                proof {
                    reveal(imported_by_block_wf);
                    reveal(read_sets_inv_fields);
                    reveal(unheld_imported_sound);
                }
                if let Some(key_ref) = self.handoffs.imported_by_block.get(&id) {
                    let key = *key_ref;
                    self.read_sets.unheld_imported_remove((key.client, reg), &key);
                    proof {
                        removed_imp_key = Some(key);
                    }
                }
            }
            proof {
                lemma_free_blocks_same_slots(self.store.free_blocks@, pre_blocks, self.store.blocks@);
                reveal(read_sets_inv_fields);
                reveal(unheld_imported_sound);
                reveal(imported_by_block_wf);
                assert(unheld_imported_sound(
                    self.store.blocks@,
                    self.handoffs.imported_sources,
                    self.read_sets.unheld_imported,
                )) by {
                    assert forall|k2: ImportSourceKey|
                        #[trigger] self.handoffs.imported_sources.dom_spec().contains(k2)
                    implies {
                        let b2 = self.handoffs.imported_sources.map_view()[k2];
                        ((b2 as int) < self.store.blocks@.len()
                            && self.store.blocks@[b2 as int].is_some()
                            && self.store.blocks@[b2 as int].unwrap().refs == 1)
                            ==> unheld_imported_has(
                                self.read_sets.unheld_imported,
                                (k2.client, self.store.blocks@[b2 as int].unwrap().region_spec()),
                                k2,
                            )
                    } by {
                        let b2 = self.handoffs.imported_sources.map_view()[k2];
                        if (b2 as int) < self.store.blocks@.len()
                            && self.store.blocks@[b2 as int].is_some()
                            && self.store.blocks@[b2 as int].unwrap().refs == 1
                        {
                            if b2 == id {
                                assert(pre_blocks[id as int].unwrap().wf(self.topology.regions@));
                                assert(pre_blocks[id as int].unwrap().refs > 0);
                                assert(self.store.blocks@[id as int].unwrap().refs >= 2);
                                assert(false);
                            }
                            assert(self.store.blocks@[b2 as int] == pre_blocks[b2 as int]);
                            let bk2 = (k2.client, pre_blocks[b2 as int].unwrap().region_spec());
                            assert(unheld_imported_has(pre_ui, bk2, k2));
                            if let Some(key) = removed_imp_key {
                                assert(self.handoffs.imported_by_block.dom_spec().contains(id));
                                assert(self.handoffs.imported_by_block.map_view()[id] == key);
                                assert(self.handoffs.imported_sources.map_view()[key] == id);
                                assert(k2 != key);
                            }
                        }
                    };
                };
                lemma_read_sets_inv_blocks_same_set_imp(
                    pre_blocks_vec,
                    self.store.blocks,
                    self.workload.copies,
                    self.handoffs.borrows,
                    self.paging.held_ends,
                    self.paging.ledgers,
                    self.handoffs.imported_sources,
                    pre_read_sets,
                    self.read_sets,
                );
                if retained {
                    reveal(extents_unheld_sound);
                    lemma_regions_covered_same_runs(self.topology.regions@, pre_blocks, self.store.blocks@);
                    self._ghost_held = Ghost(held_inc(pre_gh, id, 1));
                    assert forall|bid: BlockId| #[trigger] block_refs_ok_fields(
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
                    ) by {
                        assert(block_refs_ok_fields(
                            pre_blocks,
                            pre_gh,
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
                    };
                    assert forall|b: BlockId| #[trigger] held_at(self._ghost_priv@, b) <= held_at(self._ghost_held@, b)
                        && held_at(self._ghost_commit@, b) <= held_at(self._ghost_held@, b)
                    by {
                        assert(block_roles_ok_fields(
                            self.store.cache.vals_spec(),
                            self.workload.owners.vals_spec(),
                            self.workload.groups.vals_spec(),
                            self.store.holds.vals_spec(),
                            self.workload.copies.vals_spec(),
                            self.handoffs.imported_sources.vals_spec(),
                            pre_gh,
                            self._ghost_priv@,
                            self._ghost_commit@,
                            b,
                        ));
                    };
                    lemma_roles_ok_ghost_held_monotone(
                        self.store.cache.vals_spec(),
                        self.workload.owners.vals_spec(),
                        self.workload.groups.vals_spec(),
                        self.store.holds.vals_spec(),
                        self.workload.copies.vals_spec(),
                        self.handoffs.imported_sources.vals_spec(),
                        pre_gh,
                        self._ghost_held@,
                        self._ghost_priv@,
                        self._ghost_commit@,
                    );
                    lemma_blocks_meta_preserves_roles_inv(
                        pre_blocks,
                        self.store.blocks@,
                        self.store.cache.vals_spec(),
                        self.workload.owners.vals_spec(),
                        self.workload.owners.map_view(),
                        self.workload.groups.vals_spec(),
                        self.workload.copies.vals_spec(),
                    );
                    lemma_blocks_meta_preserves_imported_sources(
                        pre_blocks,
                        self.store.blocks@,
                        self.handoffs.imported_sources.keys_spec(),
                        self.handoffs.imported_sources.vals_spec(),
                        self.workload.owners.map_view(),
                        self.topology.sessions.map_view(),
                    );
                } else {
                    assert(self.store.blocks@ =~= pre_blocks);
                }
            }
        }
        proof {
            if old(self).roles_inv() {
                super::swap::lemma_host_lent_meta(*old(self), *self);
            }
        }
    }

    /// Increments `owned` of a live arena block.
    pub(crate) fn own_block(&mut self, id: BlockId)
        requires
            old(self).inv(),
        ensures
            final(self).handoffs.lends == old(self).handoffs.lends,
            forall|b: BlockId| #[trigger] final(self).on_host_spec(b) == old(self).on_host_spec(b),
            final(self).inv(),
            final(self)._ghost_held@ == old(self)._ghost_held@,
            final(self)._ghost_priv@ == old(self)._ghost_priv@,
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@ == old(self).topology.regions@,
            final(self).topology.sessions == old(self).topology.sessions,
            final(self).workload.groups == old(self).workload.groups,
            final(self).workload.owners == old(self).workload.owners,
            final(self).store.cache == old(self).store.cache,
            final(self).store.holds == old(self).store.holds,
            final(self).handoffs.borrows == old(self).handoffs.borrows,
            final(self).paging.placing == old(self).paging.placing,
            final(self).workload.copies == old(self).workload.copies,
            final(self).topology.sessions == old(self).topology.sessions,
            final(self).handoffs.imports == old(self).handoffs.imports,
            final(self).handoffs.imported_sources == old(self).handoffs.imported_sources,
            final(self).handoffs.imported_by_block == old(self).handoffs.imported_by_block,
            final(self).paging.ledgers == old(self).paging.ledgers,
            final(self).paging.places == old(self).paging.places,
            final(self).store.blocks@.len() == old(self).store.blocks@.len(),
            forall|b: int| 0 <= b < final(self).store.blocks@.len() ==> {
                &&& final(self).store.blocks@[b].is_some() == old(self).store.blocks@[b].is_some()
                &&& (old(self).store.blocks@[b].is_some() ==> {
                    &&& final(self).store.blocks@[b].unwrap().valid == old(self).store.blocks@[b].unwrap().valid
                    &&& final(self).store.blocks@[b].unwrap().runs@ == old(self).store.blocks@[b].unwrap().runs@
                    &&& final(self).store.blocks@[b].unwrap().paged == old(self).store.blocks@[b].unwrap().paged
                })
            },
    {
        if id < self.store.blocks.len() {
            let ghost pre_blocks_vec = self.store.blocks;
        let ghost pre_blocks = self.store.blocks@;
            let mut slot = self.store.blocks[id].take();
            if let Some(mut b) = slot {
                b.owned = sat_add_u32(b.owned, 1);
                slot = Some(b);
            }
            self.store.blocks.set(id, slot);
            proof {
                lemma_regions_covered_same_runs(self.topology.regions@, pre_blocks, self.store.blocks@);
                lemma_free_blocks_same_slots(self.store.free_blocks@, pre_blocks, self.store.blocks@);
                lemma_extents_unheld_sound_blocks_monotone(
                    self.paging.ledgers.map_view(),
                    self.paging.places.map_view(),
                    pre_blocks,
                    self.store.blocks@,
                    self.store.cache.vals_spec(),
                    self.handoffs.imported_by_block.dom_spec(),
                );
                lemma_read_sets_inv_blocks_same_set(
                    pre_blocks_vec,
                    self.store.blocks,
                    self.workload.copies,
                    self.handoffs.borrows,
                    self.paging.held_ends,
                    self.paging.ledgers,
                    self.handoffs.imported_sources,
                    self.read_sets,
                );
                assert forall|bid: BlockId| #[trigger] block_refs_ok_fields(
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
                ) by {
                    assert(block_refs_ok_fields(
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
                        bid,
                    ));
                };
                lemma_blocks_meta_preserves_roles_inv(
                    pre_blocks,
                    self.store.blocks@,
                    self.store.cache.vals_spec(),
                    self.workload.owners.vals_spec(),
                    self.workload.owners.map_view(),
                    self.workload.groups.vals_spec(),
                    self.workload.copies.vals_spec(),
                );
                lemma_blocks_meta_preserves_imported_sources(
                    pre_blocks,
                    self.store.blocks@,
                    self.handoffs.imported_sources.keys_spec(),
                    self.handoffs.imported_sources.vals_spec(),
                    self.workload.owners.map_view(),
                    self.topology.sessions.map_view(),
                );
            }
        }
        proof {
            if old(self).roles_inv() {
                super::swap::lemma_host_lent_meta(*old(self), *self);
            }
        }
    }

    /// Decrements `owned` of a live arena block (saturating at 0).
    pub(crate) fn disown_block(&mut self, id: BlockId)
        requires
            old(self).inv(),
        ensures
            final(self).handoffs.lends == old(self).handoffs.lends,
            forall|b: BlockId| #[trigger] final(self).on_host_spec(b) == old(self).on_host_spec(b),
            final(self).inv(),
            final(self)._ghost_held@ == old(self)._ghost_held@,
            final(self)._ghost_priv@ == old(self)._ghost_priv@,
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@ == old(self).topology.regions@,
            final(self).topology.sessions == old(self).topology.sessions,
            final(self).workload.groups == old(self).workload.groups,
            final(self).workload.owners == old(self).workload.owners,
            final(self).store.cache == old(self).store.cache,
            final(self).store.holds == old(self).store.holds,
            final(self).handoffs.borrows == old(self).handoffs.borrows,
            final(self).paging.placing == old(self).paging.placing,
            final(self).workload.copies == old(self).workload.copies,
            final(self).topology.classes == old(self).topology.classes,
            final(self).topology.sessions == old(self).topology.sessions,
            final(self).handoffs.imports == old(self).handoffs.imports,
            final(self).handoffs.imported_sources == old(self).handoffs.imported_sources,
            final(self).handoffs.imported_by_block == old(self).handoffs.imported_by_block,
            final(self).paging.ledgers == old(self).paging.ledgers,
            final(self).paging.places == old(self).paging.places,
            final(self).store.blocks@.len() == old(self).store.blocks@.len(),
            forall|b: int| 0 <= b < final(self).store.blocks@.len() ==> {
                &&& final(self).store.blocks@[b].is_some() == old(self).store.blocks@[b].is_some()
                &&& (old(self).store.blocks@[b].is_some() ==> {
                    &&& final(self).store.blocks@[b].unwrap().valid == old(self).store.blocks@[b].unwrap().valid
                    &&& final(self).store.blocks@[b].unwrap().runs@ == old(self).store.blocks@[b].unwrap().runs@
                    &&& final(self).store.blocks@[b].unwrap().paged == old(self).store.blocks@[b].unwrap().paged
                })
            },
    {
        if id < self.store.blocks.len() {
            let ghost pre_blocks_vec = self.store.blocks;
        let ghost pre_blocks = self.store.blocks@;
            let mut slot: Option<Block> = None;
            self.store.blocks.set_and_swap(id, &mut slot);
            if let Some(mut b) = slot {
                if b.owned > 0 {
                    b.owned = b.owned - 1;
                }
                slot = Some(b);
            }
            self.store.blocks.set(id, slot);
            proof {
                lemma_regions_covered_same_runs(self.topology.regions@, pre_blocks, self.store.blocks@);
                lemma_free_blocks_same_slots(self.store.free_blocks@, pre_blocks, self.store.blocks@);
                lemma_extents_unheld_sound_blocks_monotone(
                    self.paging.ledgers.map_view(),
                    self.paging.places.map_view(),
                    pre_blocks,
                    self.store.blocks@,
                    self.store.cache.vals_spec(),
                    self.handoffs.imported_by_block.dom_spec(),
                );
                lemma_read_sets_inv_blocks_same_set(
                    pre_blocks_vec,
                    self.store.blocks,
                    self.workload.copies,
                    self.handoffs.borrows,
                    self.paging.held_ends,
                    self.paging.ledgers,
                    self.handoffs.imported_sources,
                    self.read_sets,
                );
                assert forall|bid: BlockId| #[trigger] block_refs_ok_fields(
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
                ) by {
                    assert(block_refs_ok_fields(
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
                        bid,
                    ));
                };
                lemma_blocks_meta_preserves_roles_inv(
                    pre_blocks,
                    self.store.blocks@,
                    self.store.cache.vals_spec(),
                    self.workload.owners.vals_spec(),
                    self.workload.owners.map_view(),
                    self.workload.groups.vals_spec(),
                    self.workload.copies.vals_spec(),
                );
                lemma_blocks_meta_preserves_imported_sources(
                    pre_blocks,
                    self.store.blocks@,
                    self.handoffs.imported_sources.keys_spec(),
                    self.handoffs.imported_sources.vals_spec(),
                    self.workload.owners.map_view(),
                    self.topology.sessions.map_view(),
                );
            }
        }
        proof {
            if old(self).roles_inv() {
                super::swap::lemma_host_lent_meta(*old(self), *self);
            }
        }
    }

    /// Updates `valid` of a live arena block (clearing validity is allowed only when the block
    /// is an uncached private in-flight write or a host-cached block).
    pub(crate) fn set_block_valid(&mut self, id: BlockId, valid: Validity)
        requires
            old(self).inv(),
            ((id as int) < old(self).store.blocks@.len()
                && old(self).store.blocks@[id as int].is_some()
                && old(self).store.blocks@[id as int].unwrap().valid.nonempty_spec()
                && !valid.nonempty_spec())
                ==> (held_at(old(self)._ghost_priv@, id) >= 1
                    || seq_sum(old(self).store.cache.vals_spec(), f_entry_host_refs(id)) == 1),
        ensures
            final(self).handoffs.lends == old(self).handoffs.lends,
            forall|b: BlockId| #[trigger] final(self).on_host_spec(b) == old(self).on_host_spec(b),
            final(self).topology.sessions == old(self).topology.sessions,
            final(self).inv(),
            final(self)._ghost_held@ == old(self)._ghost_held@,
            final(self)._ghost_priv@ == old(self)._ghost_priv@,
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            keeps_pending_commits(*old(self), *final(self)),
            keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@ == old(self).topology.regions@,
            final(self).topology.sessions == old(self).topology.sessions,
            final(self).workload.groups == old(self).workload.groups,
            final(self).workload.owners == old(self).workload.owners,
            final(self).store.cache == old(self).store.cache,
            final(self).store.holds == old(self).store.holds,
            final(self).handoffs.borrows == old(self).handoffs.borrows,
            final(self).paging.placing == old(self).paging.placing,
            final(self).workload.copies == old(self).workload.copies,
            final(self).handoffs.imported_sources == old(self).handoffs.imported_sources,
            final(self).handoffs.imported_by_block == old(self).handoffs.imported_by_block,
            final(self).paging.ledgers == old(self).paging.ledgers,
            final(self).paging.places == old(self).paging.places,
            final(self).store.blocks@.len() == old(self).store.blocks@.len(),
            forall|b: int| 0 <= b < final(self).store.blocks@.len() && b != id as int ==>
                final(self).store.blocks@[b] == old(self).store.blocks@[b],
            forall|b: int| 0 <= b < final(self).store.blocks@.len() ==> {
                &&& final(self).store.blocks@[b].is_some() == old(self).store.blocks@[b].is_some()
                &&& (old(self).store.blocks@[b].is_some() ==> {
                    &&& final(self).store.blocks@[b].unwrap().runs@ == old(self).store.blocks@[b].unwrap().runs@
                    &&& final(self).store.blocks@[b].unwrap().paged == old(self).store.blocks@[b].unwrap().paged
                })
            },
            ((id as int) < final(self).store.blocks@.len() && final(self).store.blocks@[id as int].is_some())
                ==> final(self).store.blocks@[id as int].unwrap().valid == valid,
    {
        if id < self.store.blocks.len() {
            let ghost pre_blocks_vec = self.store.blocks;
        let ghost pre_blocks = self.store.blocks@;
            let mut slot = self.store.blocks[id].take();
            if let Some(mut b) = slot {
                b.valid = valid;
                slot = Some(b);
            }
            self.store.blocks.set(id, slot);
            proof {
                lemma_regions_covered_same_runs(self.topology.regions@, pre_blocks, self.store.blocks@);
                lemma_free_blocks_same_slots(self.store.free_blocks@, pre_blocks, self.store.blocks@);
                lemma_extents_unheld_sound_blocks_monotone(
                    self.paging.ledgers.map_view(),
                    self.paging.places.map_view(),
                    pre_blocks,
                    self.store.blocks@,
                    self.store.cache.vals_spec(),
                    self.handoffs.imported_by_block.dom_spec(),
                );
                lemma_read_sets_inv_blocks_same_set(
                    pre_blocks_vec,
                    self.store.blocks,
                    self.workload.copies,
                    self.handoffs.borrows,
                    self.paging.held_ends,
                    self.paging.ledgers,
                    self.handoffs.imported_sources,
                    self.read_sets,
                );
                assert forall|bid: BlockId| #[trigger] block_refs_ok_fields(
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
                ) by {
                    assert(block_refs_ok_fields(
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
                        bid,
                    ));
                };
                if valid.nonempty_spec()
                    || pre_blocks[id as int].is_none()
                    || !pre_blocks[id as int].unwrap().valid.nonempty_spec()
                {
                    lemma_blocks_meta_preserves_roles_inv(
                        pre_blocks,
                        self.store.blocks@,
                        self.store.cache.vals_spec(),
                        self.workload.owners.vals_spec(),
                        self.workload.owners.map_view(),
                        self.workload.groups.vals_spec(),
                        self.workload.copies.vals_spec(),
                    );
                    lemma_blocks_meta_preserves_imported_sources(
                        pre_blocks,
                        self.store.blocks@,
                        self.handoffs.imported_sources.keys_spec(),
                        self.handoffs.imported_sources.vals_spec(),
                        self.workload.owners.map_view(),
                        self.topology.sessions.map_view(),
                    );
                } else {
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
                        id,
                    ));
                    assert(cache_entries_wf(self.store.cache.vals_spec(), self.store.blocks@)) by {
                        assert forall|ci: int| 0 <= ci < self.store.cache.vals_spec().len() implies {
                            let dev = (#[trigger] self.store.cache.vals_spec()[ci]).device@;
                            &&& forall|d: int| 0 <= d < dev.len() ==> {
                                let bid = (#[trigger] dev[d]).0;
                                (bid as int) < self.store.blocks@.len()
                                    && self.store.blocks@[bid as int].is_some()
                                    && self.store.blocks@[bid as int].unwrap().valid.nonempty_spec()
                                    && self.store.blocks@[bid as int].unwrap().has_storage_spec()
                            }
                            &&& forall|d1: int, d2: int|
                                #![trigger dev[d1], dev[d2]]
                                0 <= d1 < d2 < dev.len() ==> {
                                    let b1 = dev[d1].0;
                                    let b2 = dev[d2].0;
                                    self.store.blocks@[b1 as int].unwrap().region_spec()
                                        != self.store.blocks@[b2 as int].unwrap().region_spec()
                                }
                        } by {
                            let dev = self.store.cache.vals_spec()[ci].device@;
                            assert forall|d: int| 0 <= d < dev.len() implies dev[d].0 != id by {
                                if dev[d].0 == id {
                                    lemma_seq_sum_at(dev, d, f_device_refs(id));
                                    lemma_seq_sum_at(self.store.cache.vals_spec(), ci, f_entry_device_refs(id));
                                }
                            };
                        };
                    };
                    assert(deferred_commits_wf(
                        self.workload.groups.vals_spec(),
                        self.workload.owners.vals_spec(),
                        self.workload.owners.map_view(),
                        self.store.blocks@,
                    )) by {
                        assert forall|gi: int, di: int|
                            0 <= gi < self.workload.groups.vals_spec().len()
                                && 0 <= di < (#[trigger] self.workload.groups.vals_spec()[gi]).deferred@.len()
                        implies deferred_item_wf(
                            self.workload.owners.vals_spec(),
                            self.workload.owners.map_view(),
                            self.store.blocks@,
                            (#[trigger] self.workload.groups.vals_spec()[gi].deferred@[di]).1,
                        ) by {
                            let d = self.workload.groups.vals_spec()[gi].deferred@[di].1;
                            assert(deferred_item_wf(self.workload.owners.vals_spec(), self.workload.owners.map_view(), pre_blocks, d));
                            match d {
                                Deferred::Commit { block, .. } | Deferred::Seal { block, .. } => {
                                    if block == id {
                                        lemma_seq_sum_at(
                                            self.workload.groups.vals_spec()[gi].deferred@,
                                            di,
                                            f_deferred_pair_commit_refs(id),
                                        );
                                        lemma_seq_sum_at(
                                            self.workload.groups.vals_spec(),
                                            gi,
                                            f_group_commit_refs(id),
                                        );
                                    }
                                }
                                _ => {}
                            }
                        };
                    };
                    assert(owners_priv_valid_wf(self.workload.owners.vals_spec(), self.store.blocks@)) by {
                        assert forall|oi: int, cls: int, j: int|
                            0 <= oi < self.workload.owners.vals_spec().len()
                                && 0 <= cls < (#[trigger] self.workload.owners.vals_spec()[oi]).tables@.len()
                                && 0 <= j < (#[trigger] self.workload.owners.vals_spec()[oi].tables@[cls])@.len()
                        implies match (#[trigger] self.workload.owners.vals_spec()[oi].tables@[cls]@[j]).1 {
                            Held::Private(bid) => (bid as int) < self.store.blocks@.len()
                                && self.store.blocks@[bid as int].is_some()
                                && self.store.blocks@[bid as int].unwrap().valid.nonempty_spec(),
                            Held::Shared(_) => true,
                        } by {
                            match self.workload.owners.vals_spec()[oi].tables@[cls]@[j].1 {
                                Held::Private(bid) => {
                                    if bid == id {
                                        lemma_seq_sum_at(
                                            self.workload.owners.vals_spec()[oi].tables@[cls]@,
                                            j,
                                            f_held_priv_refs(id),
                                        );
                                        lemma_seq_sum_at(
                                            self.workload.owners.vals_spec()[oi].tables@,
                                            cls,
                                            f_owner_table_priv_refs(id),
                                        );
                                        lemma_seq_sum_at(
                                            self.workload.owners.vals_spec(),
                                            oi,
                                            f_owner_priv_refs(id),
                                        );
                                    }
                                }
                                Held::Shared(_) => {}
                            }
                        };
                    };
                    assert(copies_valid_mem_wf(self.workload.copies.vals_spec(), self.store.blocks@)) by {
                        assert forall|ti: int, ci: int|
                            0 <= ti < self.workload.copies.vals_spec().len()
                                && 0 <= ci < (#[trigger] self.workload.copies.vals_spec()[ti])@.len()
                        implies {
                            let cp = (#[trigger] self.workload.copies.vals_spec()[ti]@[ci]);
                            match cp.to {
                                Target::Owner { key, .. } => {
                                    &&& cp.memory.0 != 0
                                    &&& (key.is_some() && !cp.fill ==> (cp.write as int) < self.store.blocks@.len()
                                        && self.store.blocks@[cp.write as int].is_some()
                                        && self.store.blocks@[cp.write as int].unwrap().has_storage_spec())
                                }
                                Target::Import { .. } => {
                                    &&& (cp.write as int) < self.store.blocks@.len()
                                    && self.store.blocks@[cp.write as int].is_some()
                                    && self.store.blocks@[cp.write as int].unwrap().valid.nonempty_spec()
                                    && self.store.blocks@[cp.write as int].unwrap().has_storage_spec()
                                }
                                _ => true,
                            }
                        } by {
                            let cp = self.workload.copies.vals_spec()[ti]@[ci];
                            match cp.to {
                                Target::Import { .. } => {
                                    if cp.write == id {
                                        assert(!cp.fill);
                                        lemma_seq_sum_at(
                                            self.workload.copies.vals_spec()[ti]@,
                                            ci,
                                            f_copy_priv_write_refs(id),
                                        );
                                        lemma_seq_sum_at(
                                            self.workload.copies.vals_spec(),
                                            ti,
                                            f_copy_list_priv_write_refs(id),
                                        );
                                    }
                                }
                                _ => {}
                            }
                        };
                    };
                    assert(imported_sources_wf(
                        self.handoffs.imported_sources.keys_spec(),
                        self.handoffs.imported_sources.vals_spec(),
                        self.store.blocks@,
                        self.workload.owners.map_view(),
                        self.topology.sessions.map_view(),
                    )) by {
                        reveal(imported_sources_wf);
                        self.handoffs.imported_sources.lemma_wf_lens();
                        assert forall|i: int| 0 <= i < self.handoffs.imported_sources.keys_spec().len() implies
                            imported_entry_wf(
                                #[trigger] self.handoffs.imported_sources.keys_spec()[i],
                                self.handoffs.imported_sources.vals_spec()[i],
                                self.store.blocks@,
                                self.workload.owners.map_view(),
                                self.topology.sessions.map_view(),
                            )
                        by {
                            let key = self.handoffs.imported_sources.keys_spec()[i];
                            let bid = self.handoffs.imported_sources.vals_spec()[i];
                            assert(imported_entry_wf(
                                key,
                                bid,
                                pre_blocks,
                                self.workload.owners.map_view(),
                                self.topology.sessions.map_view(),
                            ));
                            if bid == id {
                                lemma_seq_sum_at(self.handoffs.imported_sources.vals_spec(), i, f_bid_count(id));
                            }
                            assert(bid != id);
                        };
                    };
                }
            }
        }
        proof {
            if old(self).roles_inv() {
                super::swap::lemma_host_lent_meta(*old(self), *self);
            }
        }
    }

    /// Updates `cached` of a live arena block (requires only `struct_inv` so `recount` may call it).
    pub(crate) fn set_block_cached(&mut self, id: BlockId, cached: Option<Key>)
        requires
            old(self).struct_inv(),
        ensures
            final(self).handoffs.lends == old(self).handoffs.lends,
            forall|b: BlockId| #[trigger] final(self).on_host_spec(b) == old(self).on_host_spec(b),
            final(self).topology.sessions == old(self).topology.sessions,
            final(self).struct_inv(),
            old(self).refs_balanced() ==> final(self).refs_balanced(),
            regions_covered(old(self).topology.regions@, old(self).store.blocks@)
                ==> regions_covered(final(self).topology.regions@, final(self).store.blocks@),
            old(self).roles_inv() ==> final(self).roles_inv(),
            extents_unheld_sound(
                old(self).paging.ledgers.map_view(),
                old(self).paging.places.map_view(),
                old(self).store.blocks@,
                old(self).store.cache.vals_spec(),
                old(self).handoffs.imported_by_block.dom_spec(),
            ) ==> extents_unheld_sound(
                final(self).paging.ledgers.map_view(),
                final(self).paging.places.map_view(),
                final(self).store.blocks@,
                final(self).store.cache.vals_spec(),
                final(self).handoffs.imported_by_block.dom_spec(),
            ),
            old(self).read_sets_inv() ==> final(self).read_sets_inv(),
            final(self)._ghost_held@ == old(self)._ghost_held@,
            final(self)._ghost_priv@ == old(self)._ghost_priv@,
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            same_state(*old(self), *final(self)),
            keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@ == old(self).topology.regions@,
            final(self).topology.sessions == old(self).topology.sessions,
            final(self).workload.groups == old(self).workload.groups,
            final(self).workload.owners == old(self).workload.owners,
            final(self).store.cache == old(self).store.cache,
            final(self).store.holds == old(self).store.holds,
            final(self).handoffs.borrows == old(self).handoffs.borrows,
            final(self).paging.placing == old(self).paging.placing,
            final(self).workload.copies == old(self).workload.copies,
            final(self).handoffs.imported_sources == old(self).handoffs.imported_sources,
            final(self).handoffs.imported_by_block == old(self).handoffs.imported_by_block,
            final(self).paging.ledgers == old(self).paging.ledgers,
            final(self).paging.places == old(self).paging.places,
            final(self).store.blocks@.len() == old(self).store.blocks@.len(),
            forall|b: int| 0 <= b < final(self).store.blocks@.len() ==> {
                &&& final(self).store.blocks@[b].is_some() == old(self).store.blocks@[b].is_some()
                &&& (final(self).store.blocks@[b].is_some() ==> {
                    &&& final(self).store.blocks@[b].unwrap().refs == old(self).store.blocks@[b].unwrap().refs
                    &&& final(self).store.blocks@[b].unwrap().valid == old(self).store.blocks@[b].unwrap().valid
                    &&& final(self).store.blocks@[b].unwrap().runs@ == old(self).store.blocks@[b].unwrap().runs@
                    &&& final(self).store.blocks@[b].unwrap().paged == old(self).store.blocks@[b].unwrap().paged
                })
            },
    {
        if id < self.store.blocks.len() {
            let ghost pre_blocks_vec = self.store.blocks;
        let ghost pre_blocks = self.store.blocks@;
            let mut slot = self.store.blocks[id].take();
            if let Some(mut b) = slot {
                b.cached = cached;
                slot = Some(b);
            }
            self.store.blocks.set(id, slot);
            proof {
                lemma_free_blocks_same_slots(self.store.free_blocks@, pre_blocks, self.store.blocks@);
                assert(blocks_state(self.store.blocks@) =~= blocks_state(old(self).store.blocks@));
                if regions_covered(old(self).topology.regions@, pre_blocks) {
                    lemma_regions_covered_same_runs(self.topology.regions@, pre_blocks, self.store.blocks@);
                }
                if old(self).refs_balanced() {
                    assert forall|bid: BlockId| #[trigger] block_refs_ok_fields(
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
                    ) by {
                        assert(block_refs_ok_fields(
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
                            bid,
                        ));
                    };
                }
                if old(self).roles_inv() {
                    lemma_blocks_meta_preserves_roles_inv(
                        pre_blocks,
                        self.store.blocks@,
                        self.store.cache.vals_spec(),
                        self.workload.owners.vals_spec(),
                        self.workload.owners.map_view(),
                        self.workload.groups.vals_spec(),
                        self.workload.copies.vals_spec(),
                    );
                    lemma_blocks_meta_preserves_imported_sources(
                        pre_blocks,
                        self.store.blocks@,
                        self.handoffs.imported_sources.keys_spec(),
                        self.handoffs.imported_sources.vals_spec(),
                        self.workload.owners.map_view(),
                        self.topology.sessions.map_view(),
                    );
                }
                if extents_unheld_sound(
                    self.paging.ledgers.map_view(),
                    self.paging.places.map_view(),
                    pre_blocks,
                    self.store.cache.vals_spec(),
                    self.handoffs.imported_by_block.dom_spec(),
                ) {
                    lemma_extents_unheld_sound_blocks_monotone(
                        self.paging.ledgers.map_view(),
                        self.paging.places.map_view(),
                        pre_blocks,
                        self.store.blocks@,
                        self.store.cache.vals_spec(),
                        self.handoffs.imported_by_block.dom_spec(),
                    );
                }
                if old(self).read_sets_inv() {
                    lemma_read_sets_inv_blocks_same_set(
                        pre_blocks_vec,
                        self.store.blocks,
                        self.workload.copies,
                        self.handoffs.borrows,
                        self.paging.held_ends,
                        self.paging.ledgers,
                        self.handoffs.imported_sources,
                        self.read_sets,
                    );
                }
            }
        }
        proof {
            if old(self).roles_inv() {
                super::swap::lemma_host_lent_meta(*old(self), *self);
            }
        }
    }

    /// Marks a live arena block committed ([`Block::committed`]): a commit left it with its owner
    /// as a duplicate of a cached key, its bytes final.
    pub(crate) fn set_block_committed(&mut self, id: BlockId)
        requires
            old(self).struct_inv(),
        ensures
            final(self).handoffs.lends == old(self).handoffs.lends,
            forall|b: BlockId| #[trigger] final(self).on_host_spec(b) == old(self).on_host_spec(b),
            final(self).topology.sessions == old(self).topology.sessions,
            final(self).struct_inv(),
            old(self).refs_balanced() ==> final(self).refs_balanced(),
            regions_covered(old(self).topology.regions@, old(self).store.blocks@)
                ==> regions_covered(final(self).topology.regions@, final(self).store.blocks@),
            old(self).roles_inv() ==> final(self).roles_inv(),
            extents_unheld_sound(
                old(self).paging.ledgers.map_view(),
                old(self).paging.places.map_view(),
                old(self).store.blocks@,
                old(self).store.cache.vals_spec(),
                old(self).handoffs.imported_by_block.dom_spec(),
            ) ==> extents_unheld_sound(
                final(self).paging.ledgers.map_view(),
                final(self).paging.places.map_view(),
                final(self).store.blocks@,
                final(self).store.cache.vals_spec(),
                final(self).handoffs.imported_by_block.dom_spec(),
            ),
            old(self).read_sets_inv() ==> final(self).read_sets_inv(),
            final(self)._ghost_held@ == old(self)._ghost_held@,
            final(self)._ghost_priv@ == old(self)._ghost_priv@,
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            final(self).same_but_blocks(&*old(self)),
            keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@ == old(self).topology.regions@,
            final(self).topology.sessions == old(self).topology.sessions,
            final(self).workload.groups == old(self).workload.groups,
            final(self).workload.owners == old(self).workload.owners,
            final(self).store.cache == old(self).store.cache,
            final(self).store.holds == old(self).store.holds,
            final(self).handoffs.borrows == old(self).handoffs.borrows,
            final(self).paging.placing == old(self).paging.placing,
            final(self).workload.copies == old(self).workload.copies,
            final(self).handoffs.imported_sources == old(self).handoffs.imported_sources,
            final(self).handoffs.imported_by_block == old(self).handoffs.imported_by_block,
            final(self).paging.ledgers == old(self).paging.ledgers,
            final(self).paging.places == old(self).paging.places,
            final(self).store.blocks@.len() == old(self).store.blocks@.len(),
            (id as int) < final(self).store.blocks@.len() && final(self).store.blocks@[id as int].is_some()
                ==> final(self).store.blocks@[id as int].unwrap().committed,
            forall|b: int| 0 <= b < final(self).store.blocks@.len() ==> {
                &&& final(self).store.blocks@[b].is_some() == old(self).store.blocks@[b].is_some()
                &&& (final(self).store.blocks@[b].is_some() ==> {
                    &&& final(self).store.blocks@[b].unwrap().refs == old(self).store.blocks@[b].unwrap().refs
                    &&& final(self).store.blocks@[b].unwrap().valid == old(self).store.blocks@[b].unwrap().valid
                    &&& final(self).store.blocks@[b].unwrap().runs@ == old(self).store.blocks@[b].unwrap().runs@
                    &&& final(self).store.blocks@[b].unwrap().paged == old(self).store.blocks@[b].unwrap().paged
                    &&& final(self).store.blocks@[b].unwrap().encoding == old(self).store.blocks@[b].unwrap().encoding
                    &&& final(self).store.blocks@[b].unwrap().cached == old(self).store.blocks@[b].unwrap().cached
                    &&& final(self).store.blocks@[b].unwrap().owned == old(self).store.blocks@[b].unwrap().owned
                    &&& final(self).store.blocks@[b].unwrap().class == old(self).store.blocks@[b].unwrap().class
                })
            },
    {
        if id < self.store.blocks.len() {
            let ghost pre_blocks_vec = self.store.blocks;
        let ghost pre_blocks = self.store.blocks@;
            let mut slot = self.store.blocks[id].take();
            if let Some(mut b) = slot {
                b.committed = true;
                slot = Some(b);
            }
            self.store.blocks.set(id, slot);
            proof {
                lemma_free_blocks_same_slots(self.store.free_blocks@, pre_blocks, self.store.blocks@);
                if regions_covered(old(self).topology.regions@, pre_blocks) {
                    lemma_regions_covered_same_runs(self.topology.regions@, pre_blocks, self.store.blocks@);
                }
                if old(self).refs_balanced() {
                    assert forall|bid: BlockId| #[trigger] block_refs_ok_fields(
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
                    ) by {
                        assert(block_refs_ok_fields(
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
                            bid,
                        ));
                    };
                }
                if old(self).roles_inv() {
                    lemma_blocks_meta_preserves_roles_inv(
                        pre_blocks,
                        self.store.blocks@,
                        self.store.cache.vals_spec(),
                        self.workload.owners.vals_spec(),
                        self.workload.owners.map_view(),
                        self.workload.groups.vals_spec(),
                        self.workload.copies.vals_spec(),
                    );
                    lemma_blocks_meta_preserves_imported_sources(
                        pre_blocks,
                        self.store.blocks@,
                        self.handoffs.imported_sources.keys_spec(),
                        self.handoffs.imported_sources.vals_spec(),
                        self.workload.owners.map_view(),
                        self.topology.sessions.map_view(),
                    );
                }
                if extents_unheld_sound(
                    self.paging.ledgers.map_view(),
                    self.paging.places.map_view(),
                    pre_blocks,
                    self.store.cache.vals_spec(),
                    self.handoffs.imported_by_block.dom_spec(),
                ) {
                    lemma_extents_unheld_sound_blocks_monotone(
                        self.paging.ledgers.map_view(),
                        self.paging.places.map_view(),
                        pre_blocks,
                        self.store.blocks@,
                        self.store.cache.vals_spec(),
                        self.handoffs.imported_by_block.dom_spec(),
                    );
                }
                if old(self).read_sets_inv() {
                    lemma_read_sets_inv_blocks_same_set(
                        pre_blocks_vec,
                        self.store.blocks,
                        self.workload.copies,
                        self.handoffs.borrows,
                        self.paging.held_ends,
                        self.paging.ledgers,
                        self.handoffs.imported_sources,
                        self.read_sets,
                    );
                }
            }
        }
        proof {
            if old(self).roles_inv() {
                super::swap::lemma_host_lent_meta(*old(self), *self);
            }
        }
    }

    /// Sets `owned` of a live arena block directly (for `recount`).
    pub(crate) fn set_block_owned(&mut self, id: BlockId, owned: u32)
        requires
            old(self).struct_inv(),
        ensures
            final(self).handoffs.lends == old(self).handoffs.lends,
            forall|b: BlockId| #[trigger] final(self).on_host_spec(b) == old(self).on_host_spec(b),
            final(self).struct_inv(),
            old(self).refs_balanced() ==> final(self).refs_balanced(),
            regions_covered(old(self).topology.regions@, old(self).store.blocks@)
                ==> regions_covered(final(self).topology.regions@, final(self).store.blocks@),
            old(self).roles_inv() ==> final(self).roles_inv(),
            extents_unheld_sound(
                old(self).paging.ledgers.map_view(),
                old(self).paging.places.map_view(),
                old(self).store.blocks@,
                old(self).store.cache.vals_spec(),
                old(self).handoffs.imported_by_block.dom_spec(),
            ) ==> extents_unheld_sound(
                final(self).paging.ledgers.map_view(),
                final(self).paging.places.map_view(),
                final(self).store.blocks@,
                final(self).store.cache.vals_spec(),
                final(self).handoffs.imported_by_block.dom_spec(),
            ),
            old(self).read_sets_inv() ==> final(self).read_sets_inv(),
            final(self)._ghost_held@ == old(self)._ghost_held@,
            final(self)._ghost_priv@ == old(self)._ghost_priv@,
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            same_state(*old(self), *final(self)),
            keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@ == old(self).topology.regions@,
            final(self).workload.groups == old(self).workload.groups,
            final(self).store.cache == old(self).store.cache,
            final(self).workload.owners == old(self).workload.owners,
            final(self).store.holds == old(self).store.holds,
            final(self).handoffs.borrows == old(self).handoffs.borrows,
            final(self).paging.placing == old(self).paging.placing,
            final(self).workload.copies == old(self).workload.copies,
            final(self).handoffs.imported_sources == old(self).handoffs.imported_sources,
            final(self).handoffs.imported_by_block == old(self).handoffs.imported_by_block,
            final(self).paging.ledgers == old(self).paging.ledgers,
            final(self).paging.places == old(self).paging.places,
            final(self).store.blocks@.len() == old(self).store.blocks@.len(),
            forall|b: int| 0 <= b < final(self).store.blocks@.len() ==> {
                &&& final(self).store.blocks@[b].is_some() == old(self).store.blocks@[b].is_some()
                &&& (final(self).store.blocks@[b].is_some() ==> {
                    &&& final(self).store.blocks@[b].unwrap().refs == old(self).store.blocks@[b].unwrap().refs
                    &&& final(self).store.blocks@[b].unwrap().valid == old(self).store.blocks@[b].unwrap().valid
                    &&& final(self).store.blocks@[b].unwrap().runs@ == old(self).store.blocks@[b].unwrap().runs@
                    &&& final(self).store.blocks@[b].unwrap().paged == old(self).store.blocks@[b].unwrap().paged
                })
            },
    {
        if id < self.store.blocks.len() {
            let ghost pre_blocks_vec = self.store.blocks;
        let ghost pre_blocks = self.store.blocks@;
            let mut slot = self.store.blocks[id].take();
            if let Some(mut b) = slot {
                b.owned = owned;
                slot = Some(b);
            }
            self.store.blocks.set(id, slot);
            proof {
                lemma_free_blocks_same_slots(self.store.free_blocks@, pre_blocks, self.store.blocks@);
                assert(blocks_state(self.store.blocks@) =~= blocks_state(old(self).store.blocks@));
                if regions_covered(old(self).topology.regions@, pre_blocks) {
                    lemma_regions_covered_same_runs(self.topology.regions@, pre_blocks, self.store.blocks@);
                }
                if old(self).refs_balanced() {
                    assert forall|bid: BlockId| #[trigger] block_refs_ok_fields(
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
                    ) by {
                        assert(block_refs_ok_fields(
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
                            bid,
                        ));
                    };
                }
                if old(self).roles_inv() {
                    lemma_blocks_meta_preserves_roles_inv(
                        pre_blocks,
                        self.store.blocks@,
                        self.store.cache.vals_spec(),
                        self.workload.owners.vals_spec(),
                        self.workload.owners.map_view(),
                        self.workload.groups.vals_spec(),
                        self.workload.copies.vals_spec(),
                    );
                    lemma_blocks_meta_preserves_imported_sources(
                        pre_blocks,
                        self.store.blocks@,
                        self.handoffs.imported_sources.keys_spec(),
                        self.handoffs.imported_sources.vals_spec(),
                        self.workload.owners.map_view(),
                        self.topology.sessions.map_view(),
                    );
                }
                if extents_unheld_sound(
                    self.paging.ledgers.map_view(),
                    self.paging.places.map_view(),
                    pre_blocks,
                    self.store.cache.vals_spec(),
                    self.handoffs.imported_by_block.dom_spec(),
                ) {
                    lemma_extents_unheld_sound_blocks_monotone(
                        self.paging.ledgers.map_view(),
                        self.paging.places.map_view(),
                        pre_blocks,
                        self.store.blocks@,
                        self.store.cache.vals_spec(),
                        self.handoffs.imported_by_block.dom_spec(),
                    );
                }
                if old(self).read_sets_inv() {
                    lemma_read_sets_inv_blocks_same_set(
                        pre_blocks_vec,
                        self.store.blocks,
                        self.workload.copies,
                        self.handoffs.borrows,
                        self.paging.held_ends,
                        self.paging.ledgers,
                        self.handoffs.imported_sources,
                        self.read_sets,
                    );
                }
            }
        }
        proof {
            if old(self).roles_inv() {
                super::swap::lemma_host_lent_meta(*old(self), *self);
            }
        }
    }

    /// Sets `refs` of a live arena block directly (must be `>= 1`, for `recount` and `reclaim`).
    pub(crate) fn set_block_refs(&mut self, id: BlockId, refs: u32)
        requires
            old(self).struct_inv(),
            refs > 0,
        ensures
            final(self).handoffs.lends == old(self).handoffs.lends,
            forall|b: BlockId| #[trigger] final(self).on_host_spec(b) == old(self).on_host_spec(b),
            final(self).topology.sessions == old(self).topology.sessions,
            final(self).handoffs.imports == old(self).handoffs.imports,
            final(self).struct_inv(),
            regions_covered(old(self).topology.regions@, old(self).store.blocks@)
                ==> regions_covered(final(self).topology.regions@, final(self).store.blocks@),
            old(self).roles_inv() ==> final(self).roles_inv(),
            final(self).read_sets == old(self).read_sets,
            final(self)._ghost_held@ == old(self)._ghost_held@,
            final(self)._ghost_priv@ == old(self)._ghost_priv@,
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            same_state(*old(self), *final(self)),
            keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@ == old(self).topology.regions@,
            final(self).workload.groups == old(self).workload.groups,
            final(self).store.cache == old(self).store.cache,
            final(self).workload.owners == old(self).workload.owners,
            final(self).store.holds == old(self).store.holds,
            final(self).handoffs.borrows == old(self).handoffs.borrows,
            final(self).paging.placing == old(self).paging.placing,
            final(self).workload.copies == old(self).workload.copies,
            final(self).handoffs.imported_sources == old(self).handoffs.imported_sources,
            final(self).handoffs.imported_by_block == old(self).handoffs.imported_by_block,
            final(self).paging.ledgers == old(self).paging.ledgers,
            final(self).paging.places == old(self).paging.places,
            final(self).store.blocks@.len() == old(self).store.blocks@.len(),
            forall|b: int| 0 <= b < final(self).store.blocks@.len() && b != id as int ==>
                final(self).store.blocks@[b] == old(self).store.blocks@[b],
            (id as int) < old(self).store.blocks@.len() ==> match old(self).store.blocks@[id as int] {
                Some(ob) => final(self).store.blocks@[id as int].is_some()
                    && final(self).store.blocks@[id as int].unwrap().refs == refs
                    && final(self).store.blocks@[id as int].unwrap().valid == ob.valid
                    && final(self).store.blocks@[id as int].unwrap().runs@ == ob.runs@
                    && final(self).store.blocks@[id as int].unwrap().paged == ob.paged,
                None => final(self).store.blocks@[id as int].is_none(),
            },
    {
        if id < self.store.blocks.len() {
            let ghost pre_blocks = self.store.blocks@;
            let mut slot = self.store.blocks[id].take();
            if let Some(mut b) = slot {
                b.refs = refs;
                slot = Some(b);
            }
            self.store.blocks.set(id, slot);
            proof {
                lemma_free_blocks_same_slots(self.store.free_blocks@, pre_blocks, self.store.blocks@);
                assert(blocks_state(self.store.blocks@) =~= blocks_state(old(self).store.blocks@));
                if regions_covered(old(self).topology.regions@, pre_blocks) {
                    lemma_regions_covered_same_runs(self.topology.regions@, pre_blocks, self.store.blocks@);
                }
                if old(self).roles_inv() {
                    lemma_blocks_meta_preserves_roles_inv(
                        pre_blocks,
                        self.store.blocks@,
                        self.store.cache.vals_spec(),
                        self.workload.owners.vals_spec(),
                        self.workload.owners.map_view(),
                        self.workload.groups.vals_spec(),
                        self.workload.copies.vals_spec(),
                    );
                    lemma_blocks_meta_preserves_imported_sources(
                        pre_blocks,
                        self.store.blocks@,
                        self.handoffs.imported_sources.keys_spec(),
                        self.handoffs.imported_sources.vals_spec(),
                        self.workload.owners.map_view(),
                        self.topology.sessions.map_view(),
                    );
                }
            }
        }
        proof {
            if old(self).roles_inv() {
                super::swap::lemma_host_lent_meta(*old(self), *self);
            }
        }
    }

    /// Decrements `refs` of live block `id` from `refs` (`> 1`) to `refs - 1` and, when `refs == 2`
    /// and `id` is in `handoffs.imported_by_block`, adds it to `read_sets.unheld_imported` in O(1)
    /// so `reclaim_with` preserves [`Self::read_sets_inv`] without exposing index quantifiers.
    fn dec_refs_for_reclaim(&mut self, id: BlockId, refs: u32)
        requires
            old(self).inv(),
            refs > 1,
            (id as int) < old(self).store.blocks@.len(),
            old(self).store.blocks@[id as int].is_some(),
        ensures
            final(self).handoffs.lends == old(self).handoffs.lends,
            forall|b: BlockId| #[trigger] final(self).on_host_spec(b) == old(self).on_host_spec(b),
            final(self).topology.sessions == old(self).topology.sessions,
            final(self).handoffs.imports == old(self).handoffs.imports,
            final(self).struct_inv(),
            regions_covered(final(self).topology.regions@, final(self).store.blocks@),
            final(self).roles_inv(),
            final(self).read_sets_inv(),
            final(self)._ghost_held@ == old(self)._ghost_held@,
            final(self)._ghost_priv@ == old(self)._ghost_priv@,
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            same_state(*old(self), *final(self)),
            keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@ == old(self).topology.regions@,
            final(self).workload.groups == old(self).workload.groups,
            final(self).store.cache == old(self).store.cache,
            final(self).workload.owners == old(self).workload.owners,
            final(self).store.holds == old(self).store.holds,
            final(self).handoffs.borrows == old(self).handoffs.borrows,
            final(self).paging.placing == old(self).paging.placing,
            final(self).workload.copies == old(self).workload.copies,
            final(self).handoffs.imported_sources == old(self).handoffs.imported_sources,
            final(self).handoffs.imported_by_block == old(self).handoffs.imported_by_block,
            final(self).paging.ledgers == old(self).paging.ledgers,
            final(self).paging.places == old(self).paging.places,
            final(self).store.blocks@.len() == old(self).store.blocks@.len(),
            forall|b: int| 0 <= b < final(self).store.blocks@.len() && b != id as int ==>
                final(self).store.blocks@[b] == old(self).store.blocks@[b],
            final(self).store.blocks@[id as int].is_some(),
            final(self).store.blocks@[id as int].unwrap().refs == refs - 1,
            final(self).store.blocks@[id as int].unwrap().valid
                == old(self).store.blocks@[id as int].unwrap().valid,
            final(self).store.blocks@[id as int].unwrap().runs@
                == old(self).store.blocks@[id as int].unwrap().runs@,
            final(self).store.blocks@[id as int].unwrap().paged
                == old(self).store.blocks@[id as int].unwrap().paged,
    {
        let ghost pre_blocks_vec = self.store.blocks;
        let ghost pre_read_sets = self.read_sets;
        self.set_block_refs(id, refs - 1);
        if refs == 2 {
            proof {
                reveal(imported_by_block_wf);
                lemma_read_sets_inv_unheld_wf(
                    pre_blocks_vec,
                    self.workload.copies,
                    self.handoffs.borrows,
                    self.paging.held_ends,
                    self.paging.ledgers,
                    self.handoffs.imported_sources,
                    pre_read_sets,
                );
            }
            if let Some(key_ref) = self.handoffs.imported_by_block.get(&id) {
                let key = *key_ref;
                let reg = self.store.region(id);
                self.read_sets.unheld_imported_add((key.client, reg), key);
            }
        }
        proof {
            lemma_read_sets_inv_unheld_wf(
                pre_blocks_vec,
                self.workload.copies,
                self.handoffs.borrows,
                self.paging.held_ends,
                self.paging.ledgers,
                self.handoffs.imported_sources,
                pre_read_sets,
            );
            lemma_read_sets_inv_reclaim_dec(
                pre_blocks_vec,
                self.store.blocks,
                id,
                refs,
                self.workload.copies,
                self.handoffs.borrows,
                self.paging.held_ends,
                self.paging.ledgers,
                self.handoffs.imported_sources,
                self.handoffs.imported_by_block,
                pre_read_sets,
                self.read_sets,
            );
        }
    }

    /// Allocates a free slot in `self.store.blocks` (reusing `self.store.free_blocks` when possible)
    /// and stores `block` into it, adding `block.refs` temporary ghost references and `1`
    /// in-flight private destination token for the new id.
    fn insert_arena_block(&mut self, block: Block) -> (id: BlockId)
        requires
            old(self).struct_inv(),
            old(self).refs_balanced(),
            regions_covered_except(old(self).topology.regions@, old(self).store.blocks@, block.runs@),
            old(self).roles_inv(),
            extents_unheld_sound(
                old(self).paging.ledgers.map_view(),
                old(self).paging.places.map_view(),
                old(self).store.blocks@,
                old(self).store.cache.vals_spec(),
                old(self).handoffs.imported_by_block.dom_spec(),
            ),
            old(self).read_sets_inv(),
            block.wf(old(self).topology.regions@),
            forall|b2: int, k1: int, k2: int|
                0 <= b2 < old(self).store.blocks@.len()
                    && old(self).store.blocks@[b2].is_some()
                    && 0 <= k1 < block.runs@.len()
                    && 0 <= k2 < old(self).store.blocks@[b2].unwrap().runs@.len()
                    && block.runs@[k1].region == old(self).store.blocks@[b2].unwrap().runs@[k2].region
                ==> block.runs@[k1].unit_set().disjoint(
                    old(self).store.blocks@[b2].unwrap().runs@[k2].unit_set(),
                ),
        ensures
            final(self).inv(),
            final(self).handoffs.lends == old(self).handoffs.lends,
            held_eq(final(self)._ghost_held@, held_inc(old(self)._ghost_held@, id, block.refs as nat)),
            held_eq(final(self)._ghost_priv@, held_inc(old(self)._ghost_priv@, id, 1)),
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@ == old(self).topology.regions@,
            final(self).topology.sessions == old(self).topology.sessions,
            final(self).workload.groups == old(self).workload.groups,
            final(self).workload.owners == old(self).workload.owners,
            final(self).store.cache == old(self).store.cache,
            final(self).store.holds == old(self).store.holds,
            final(self).handoffs.borrows == old(self).handoffs.borrows,
            final(self).paging.placing == old(self).paging.placing,
            final(self).workload.copies == old(self).workload.copies,
            final(self).topology.classes == old(self).topology.classes,
            final(self).topology.sessions == old(self).topology.sessions,
            final(self).handoffs.imports == old(self).handoffs.imports,
            id < final(self).store.blocks@.len(),
            final(self).store.blocks@[id as int] == Some(block),
            final(self).store.blocks@.len() >= old(self).store.blocks@.len(),
            forall|b: int| 0 <= b < old(self).store.blocks@.len() && old(self).store.blocks@[b].is_some()
                ==> final(self).store.blocks@[b] == old(self).store.blocks@[b],
    {
        // The free list names exactly the empty slots (`free_blocks_wf`), so its last entry is
        // an empty slot to reuse, and an empty list means the table has none.
        let ghost pre_free = self.store.free_blocks@;
        let ghost old_blocks = self.store.blocks@;
        proof {
            if pre_free.len() > 0 {
                lemma_free_blocks_reuse(pre_free, old_blocks, block);
            } else {
                lemma_free_blocks_append(pre_free, old_blocks, block);
            }
        }
        let reused = self.store.free_blocks.pop();
        let ghost pre_gh = self._ghost_held@;
        let ghost pre_gp = self._ghost_priv@;
        let ghost bref = block.refs;
        let id = match reused {
            Some(slot) => {
                proof {
                    assert(pre_free.drop_last() =~= self.store.free_blocks@);
                }
                self.store.blocks.set(slot, Some(block));
                slot
            }
            None => {
                let id = self.store.blocks.len();
                self.store.blocks.push(Some(block));
                id
            }
        };
        proof {
            self._ghost_held = Ghost(held_inc(pre_gh, id, bref as nat));
            self._ghost_priv = Ghost(held_inc(pre_gp, id, 1));
            lemma_extents_unheld_sound_blocks_monotone(
                self.paging.ledgers.map_view(),
                self.paging.places.map_view(),
                old_blocks,
                self.store.blocks@,
                self.store.cache.vals_spec(),
                self.handoffs.imported_by_block.dom_spec(),
            );
            assert(block_refs_ok_fields(
                old_blocks,
                pre_gh,
                self.store.cache.vals_spec(),
                self.workload.owners.vals_spec(),
                self.workload.groups.vals_spec(),
                self.store.holds.vals_spec(),
                self.handoffs.borrows.vals_spec(),
                self.paging.placing.vals_spec(),
                self.workload.copies.vals_spec(),
                self.handoffs.imported_sources.vals_spec(),
                id,
            ));
            lemma_read_sets_inv_blocks_unreferenced(
                old(self).store.blocks,
                self.store.blocks,
                id,
                self.workload.copies,
                self.handoffs.borrows,
                self.paging.held_ends,
                self.paging.ledgers,
                self.handoffs.imported_sources,
                self.read_sets,
            );
            assert(regions_covered(self.topology.regions@, self.store.blocks@)) by {
                assert forall|r: int, u: int|
                    0 <= r < self.topology.regions@.len()
                        && (#[trigger] self.topology.regions@[r].member_set().contains(u))
                        && !self.topology.regions@[r].free_set().contains(u)
                    implies (
                        runs_hold_unit(Seq::empty(), r as u8, u)
                        || exists|bid: int|
                            0 <= bid < self.store.blocks@.len()
                                && (#[trigger] self.store.blocks@[bid]).is_some()
                                && runs_hold_unit(self.store.blocks@[bid].unwrap().runs@, r as u8, u)
                    )
                by {
                    if runs_hold_unit(block.runs@, r as u8, u) {
                        assert(self.store.blocks@[id as int] == Some(block));
                    } else {
                        let bid = choose|bid: int|
                            0 <= bid < old_blocks.len()
                                && (#[trigger] old_blocks[bid]).is_some()
                                && runs_hold_unit(old_blocks[bid].unwrap().runs@, r as u8, u);
                        assert(bid != id as int);
                        assert(self.store.blocks@[bid] == old_blocks[bid]);
                    }
                };
            };
            assert(blocks_disjoint(self.store.blocks@)) by {
                assert forall|b1: int, b2: int, k1: int, k2: int|
                    0 <= b1 < self.store.blocks@.len()
                        && 0 <= b2 < self.store.blocks@.len()
                        && b1 != b2
                        && self.store.blocks@[b1].is_some()
                        && self.store.blocks@[b2].is_some()
                        && 0 <= k1 < self.store.blocks@[b1].unwrap().runs@.len()
                        && 0 <= k2 < self.store.blocks@[b2].unwrap().runs@.len()
                        && self.store.blocks@[b1].unwrap().runs@[k1].region
                            == self.store.blocks@[b2].unwrap().runs@[k2].region
                    implies self.store.blocks@[b1].unwrap().runs@[k1].unit_set().disjoint(
                        self.store.blocks@[b2].unwrap().runs@[k2].unit_set(),
                    )
                by {
                    if b1 == id as int {
                        assert(self.store.blocks@[b1].unwrap() == block);
                        assert(self.store.blocks@[b2] == old_blocks[b2]);
                    } else if b2 == id as int {
                        assert(self.store.blocks@[b2].unwrap() == block);
                        assert(self.store.blocks@[b1] == old_blocks[b1]);
                        assert(block.runs@[k2].unit_set().disjoint(
                            old_blocks[b1].unwrap().runs@[k1].unit_set(),
                        ));
                    } else {
                        assert(self.store.blocks@[b1] == old_blocks[b1]);
                        assert(self.store.blocks@[b2] == old_blocks[b2]);
                    }
                };
            };
            assert forall|bid: BlockId| #[trigger] block_refs_ok_fields(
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
            ) by {
                assert(block_refs_ok_fields(
                    old_blocks,
                    pre_gh,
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
            };
            assert(roles_ok_fields(
                self.store.cache.vals_spec(),
                self.workload.owners.vals_spec(),
                self.workload.groups.vals_spec(),
                self.store.holds.vals_spec(),
                self.workload.copies.vals_spec(),
                self.handoffs.imported_sources.vals_spec(),
                self._ghost_held@,
                self._ghost_priv@,
                self._ghost_commit@,
            )) by {
                assert forall|bid: BlockId| #[trigger] block_roles_ok_fields(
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
                ) by {
                    assert(block_roles_ok_fields(
                        self.store.cache.vals_spec(),
                        self.workload.owners.vals_spec(),
                        self.workload.groups.vals_spec(),
                        self.store.holds.vals_spec(),
                        self.workload.copies.vals_spec(),
                        self.handoffs.imported_sources.vals_spec(),
                        pre_gh,
                        pre_gp,
                        self._ghost_commit@,
                        bid,
                    ));
                    if bid == id {
                        assert(block_refs_ok_fields(
                            old_blocks,
                            pre_gh,
                            self.store.cache.vals_spec(),
                            self.workload.owners.vals_spec(),
                            self.workload.groups.vals_spec(),
                            self.store.holds.vals_spec(),
                            self.handoffs.borrows.vals_spec(),
                            self.paging.placing.vals_spec(),
                            self.workload.copies.vals_spec(),
                            self.handoffs.imported_sources.vals_spec(),
                            id,
                        ));
                        lemma_subcounts_from_principal_refs(
                            self.store.cache.vals_spec(),
                            self.workload.owners.vals_spec(),
                            self.workload.groups.vals_spec(),
                            self.workload.copies.vals_spec(),
                            id,
                        );
                    }
                };
            };
            lemma_blocks_meta_preserves_roles_inv(
                old_blocks,
                self.store.blocks@,
                self.store.cache.vals_spec(),
                self.workload.owners.vals_spec(),
                self.workload.owners.map_view(),
                self.workload.groups.vals_spec(),
                self.workload.copies.vals_spec(),
            );
            lemma_blocks_meta_preserves_imported_sources(
                old_blocks,
                self.store.blocks@,
                self.handoffs.imported_sources.keys_spec(),
                self.handoffs.imported_sources.vals_spec(),
                self.workload.owners.map_view(),
                self.topology.sessions.map_view(),
            );
        }
        proof { super::swap::lemma_host_lent_frame(*old(self), *self); }
        id
    }

    /// Takes `size` contiguous units from `region` and allocates a new block in the arena: units
    /// of reservation `reservation` `(session, number)` when it names one, else units no
    /// reservation holds.
    pub(crate) fn take_and_alloc_block(
        &mut self,
        (region, reservation): (u8, Option<(ClientId, u64)>),
        class: u8,
        encoding: Encoding,
        size: u32,
        valid: Validity,
        owned: u32,
    ) -> (res: Option<BlockId>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            match res {
                Some(id) => {
                    &&& held_eq(final(self)._ghost_held@, held_inc(old(self)._ghost_held@, id, 1))
                    &&& held_eq(final(self)._ghost_priv@, held_inc(old(self)._ghost_priv@, id, 1))
                    &&& (id as int) < final(self).store.blocks@.len()
                    &&& final(self).store.blocks@[id as int].is_some()
                    &&& final(self).store.blocks@[id as int].unwrap().valid == valid
                    &&& final(self).store.blocks@[id as int].unwrap().has_storage_spec()
                }
                None => {
                    &&& final(self)._ghost_held@ == old(self)._ghost_held@
                    &&& final(self)._ghost_priv@ == old(self)._ghost_priv@
                }
            },
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@.len() == old(self).topology.regions@.len(),
            final(self).workload.groups == old(self).workload.groups,
            final(self).workload.owners == old(self).workload.owners,
            final(self).store.cache == old(self).store.cache,
            final(self).store.holds == old(self).store.holds,
            final(self).handoffs.borrows == old(self).handoffs.borrows,
            final(self).paging.placing == old(self).paging.placing,
            final(self).workload.copies == old(self).workload.copies,
            final(self).topology.classes == old(self).topology.classes,
            final(self).topology.sessions == old(self).topology.sessions,
            final(self).handoffs.imports == old(self).handoffs.imports,
            final(self).store.blocks@.len() >= old(self).store.blocks@.len(),
            forall|b: int| 0 <= b < old(self).store.blocks@.len() && old(self).store.blocks@[b].is_some()
                ==> final(self).store.blocks@[b] == old(self).store.blocks@[b],
    {
        let r_idx = region as usize;
        if r_idx >= self.topology.regions.len() || size == 0 {
            return None;
        }
        let ghost old_regions = self.topology.regions@;
        let ghost pre_host = *self;
        let taken = match reservation {
            Some((session, number)) => self.topology.regions[r_idx].take_reserved(number, session, size),
            None => self.topology.regions[r_idx].take(size),
        };
        let run = match taken {
            Some(r) => r,
            None => {
                proof {
                    super::swap::lemma_host_lent_meta(pre_host, *self);
                    lemma_regions_covered_same_nonfree(old_regions, self.topology.regions@, self.store.blocks@, r_idx as int);
                    lemma_immutable_partners_wf_frame(old_regions, self.topology.regions@, self.workload.groups.vals_spec(), self.workload.groups.vals_spec());
                }
                return None;
            }
        };
        proof { super::swap::lemma_host_lent_meta(pre_host, *self); }
        proof {
            lemma_immutable_partners_wf_frame(old_regions, self.topology.regions@, self.workload.groups.vals_spec(), self.workload.groups.vals_spec());
            // Prove every existing block remains well-formed and disjoint from `run`.
            assert forall|bid: int| 0 <= bid < self.store.blocks@.len() implies
                match #[trigger] self.store.blocks@[bid] {
                    None => true,
                    Some(b) => b.wf(self.topology.regions@),
                }
            by {
                if let Some(b) = self.store.blocks@[bid] {
                    assert forall|k: int| 0 <= k < b.runs@.len() implies {
                        let br = #[trigger] b.runs@[k];
                        &&& (br.region as int) < self.topology.regions@.len()
                        &&& br.wf(
                            br.region,
                            self.topology.regions@[br.region as int].span_spec().0,
                            self.topology.regions@[br.region as int].span_spec().1,
                        )
                        &&& self.topology.regions@[br.region as int].free_set().disjoint(br.unit_set())
                        &&& self.topology.regions@[br.region as int].outside_set().disjoint(br.unit_set())
                    } by {
                        let br = b.runs@[k];
                        if br.region as int == r_idx as int {
                            assert(self.topology.regions@[r_idx as int].free_set().subset_of(
                                old_regions[r_idx as int].free_set(),
                            ));
                        }
                    };
                }
            };
        }
        let mut runs: Vec<Run> = Vec::with_capacity(1);
        runs.push(run);
        let uid = self.store.next_block_uid;
        if self.store.next_block_uid < u64::MAX {
            self.store.next_block_uid = self.store.next_block_uid + 1;
        }
        let block = Block::new(Some(class), runs, encoding, valid, owned, 1, uid);
        proof {
            assert(block.wf(self.topology.regions@));
            assert(regions_covered_except(self.topology.regions@, self.store.blocks@, block.runs@)) by {
                assert forall|r: int, u: int|
                    0 <= r < self.topology.regions@.len()
                        && (#[trigger] self.topology.regions@[r].member_set().contains(u))
                        && !self.topology.regions@[r].free_set().contains(u)
                    implies (
                        runs_hold_unit(block.runs@, r as u8, u)
                        || exists|bid: int|
                            0 <= bid < self.store.blocks@.len()
                                && (#[trigger] self.store.blocks@[bid]).is_some()
                                && runs_hold_unit(self.store.blocks@[bid].unwrap().runs@, r as u8, u)
                    )
                by {
                    if r == r_idx as int && run.unit_set().contains(u) {
                        assert(block.runs@[0] == run);
                    } else {
                        assert(old_regions[r].member_set().contains(u));
                        assert(!old_regions[r].free_set().contains(u));
                    }
                };
            };
            assert forall|b2: int, k1: int, k2: int|
                0 <= b2 < self.store.blocks@.len()
                    && self.store.blocks@[b2].is_some()
                    && 0 <= k1 < block.runs@.len()
                    && 0 <= k2 < self.store.blocks@[b2].unwrap().runs@.len()
                    && block.runs@[k1].region == self.store.blocks@[b2].unwrap().runs@[k2].region
                implies block.runs@[k1].unit_set().disjoint(
                    self.store.blocks@[b2].unwrap().runs@[k2].unit_set(),
                )
            by {
                assert(k1 == 0);
                assert(run.unit_set().subset_of(old_regions[r_idx as int].free_set()));
                assert(old_regions[r_idx as int].free_set().disjoint(
                    self.store.blocks@[b2].unwrap().runs@[k2].unit_set(),
                ));
            };
        }
        Some(self.insert_arena_block(block))
    }

    /// Takes a slot row from `slots` and allocates a new slot block in the arena (`owned = 1`).
    pub(crate) fn take_row_and_alloc_block(&mut self, slots: u8) -> (res: Option<(BlockId, u32)>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            match res {
                Some((id, _)) => {
                    &&& held_eq(final(self)._ghost_held@, held_inc(old(self)._ghost_held@, id, 1))
                    &&& held_eq(final(self)._ghost_priv@, held_inc(old(self)._ghost_priv@, id, 1))
                    &&& (id as int) < final(self).store.blocks@.len()
                    &&& final(self).store.blocks@[id as int].is_some()
                }
                None => {
                    &&& final(self)._ghost_held@ == old(self)._ghost_held@
                    &&& final(self)._ghost_priv@ == old(self)._ghost_priv@
                }
            },
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@.len() == old(self).topology.regions@.len(),
            final(self).workload.groups == old(self).workload.groups,
            final(self).workload.owners == old(self).workload.owners,
            final(self).store.blocks@.len() >= old(self).store.blocks@.len(),
            forall|b: int| 0 <= b < old(self).store.blocks@.len() && old(self).store.blocks@[b].is_some()
                ==> final(self).store.blocks@[b] == old(self).store.blocks@[b],
    {
        let r_idx = slots as usize;
        if r_idx >= self.topology.regions.len() {
            return None;
        }
        let ghost old_regions = self.topology.regions@;
        let ghost pre_host = *self;
        let run = match self.topology.regions[r_idx].take_row() {
            Some(r) => r,
            None => {
                proof {
                    super::swap::lemma_host_lent_meta(pre_host, *self);
                    lemma_regions_covered_same_nonfree(old_regions, self.topology.regions@, self.store.blocks@, r_idx as int);
                    lemma_immutable_partners_wf_frame(old_regions, self.topology.regions@, self.workload.groups.vals_spec(), self.workload.groups.vals_spec());
                }
                return None;
            }
        };
        proof { super::swap::lemma_host_lent_meta(pre_host, *self); }
        let slot_unit = run.first();
        proof {
            lemma_immutable_partners_wf_frame(old_regions, self.topology.regions@, self.workload.groups.vals_spec(), self.workload.groups.vals_spec());
            assert forall|bid: int| 0 <= bid < self.store.blocks@.len() implies
                match #[trigger] self.store.blocks@[bid] {
                    None => true,
                    Some(b) => b.wf(self.topology.regions@),
                }
            by {
                if let Some(b) = self.store.blocks@[bid] {
                    assert forall|k: int| 0 <= k < b.runs@.len() implies {
                        let br = #[trigger] b.runs@[k];
                        &&& (br.region as int) < self.topology.regions@.len()
                        &&& br.wf(
                            br.region,
                            self.topology.regions@[br.region as int].span_spec().0,
                            self.topology.regions@[br.region as int].span_spec().1,
                        )
                        &&& self.topology.regions@[br.region as int].free_set().disjoint(br.unit_set())
                        &&& self.topology.regions@[br.region as int].outside_set().disjoint(br.unit_set())
                    } by {
                        let br = b.runs@[k];
                        if br.region as int == r_idx as int {
                            assert(self.topology.regions@[r_idx as int].free_set().subset_of(
                                old_regions[r_idx as int].free_set(),
                            ));
                        }
                    };
                }
            };
        }
        let mut runs: Vec<Run> = Vec::with_capacity(1);
        runs.push(run);
        let uid = self.store.next_block_uid;
        if self.store.next_block_uid < u64::MAX {
            self.store.next_block_uid = self.store.next_block_uid + 1;
        }
        let block = Block::new(None, runs, ([0u8; 32], [0u8; 32]), Validity::Everywhere, 1, 1, uid);
        proof {
            assert(block.wf(self.topology.regions@));
            assert(regions_covered_except(self.topology.regions@, self.store.blocks@, block.runs@)) by {
                assert forall|r: int, u: int|
                    0 <= r < self.topology.regions@.len()
                        && (#[trigger] self.topology.regions@[r].member_set().contains(u))
                        && !self.topology.regions@[r].free_set().contains(u)
                    implies (
                        runs_hold_unit(block.runs@, r as u8, u)
                        || exists|bid: int|
                            0 <= bid < self.store.blocks@.len()
                                && (#[trigger] self.store.blocks@[bid]).is_some()
                                && runs_hold_unit(self.store.blocks@[bid].unwrap().runs@, r as u8, u)
                    )
                by {
                    if r == r_idx as int && run.unit_set().contains(u) {
                        assert(block.runs@[0] == run);
                    } else {
                        assert(old_regions[r].member_set().contains(u));
                        assert(!old_regions[r].free_set().contains(u));
                    }
                };
            };
            assert forall|b2: int, k1: int, k2: int|
                0 <= b2 < self.store.blocks@.len()
                    && self.store.blocks@[b2].is_some()
                    && 0 <= k1 < block.runs@.len()
                    && 0 <= k2 < self.store.blocks@[b2].unwrap().runs@.len()
                    && block.runs@[k1].region == self.store.blocks@[b2].unwrap().runs@[k2].region
                implies block.runs@[k1].unit_set().disjoint(
                    self.store.blocks@[b2].unwrap().runs@[k2].unit_set(),
                )
            by {
                assert(k1 == 0);
                assert(run.unit_set().subset_of(old_regions[r_idx as int].free_set()));
                assert(old_regions[r_idx as int].free_set().disjoint(
                    self.store.blocks@[b2].unwrap().runs@[k2].unit_set(),
                ));
            };
        }
        let bid = self.insert_arena_block(block);
        Some((bid, slot_unit))
    }

    /// Takes `size` contiguous units from `region` and appends that run to existing arena block `id`.
    #[verifier::spinoff_prover]
    pub(crate) fn take_and_append_run(&mut self, id: BlockId, region: u8, size: u32) -> (ok: bool)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self)._ghost_held@ == old(self)._ghost_held@,
            final(self)._ghost_priv@ == old(self)._ghost_priv@,
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@.len() == old(self).topology.regions@.len(),
            final(self).workload.groups == old(self).workload.groups,
            final(self).store.blocks@.len() == old(self).store.blocks@.len(),
            forall|b: int| 0 <= b < final(self).store.blocks@.len() ==>
                final(self).store.blocks@[b].is_some() == old(self).store.blocks@[b].is_some(),
    {
        let r_idx = region as usize;
        if id >= self.store.blocks.len() || self.store.blocks[id].is_none() || r_idx >= self.topology.regions.len() || size == 0 {
            return false;
        }
        // A crossing copies a block between device memories (one rank's product buffer into
        // another's); a block in host memory is a lent owner's alone (P9), and none is given one.
        if medium_eq(self.topology.regions[r_idx].tier, Medium::Host) {
            return false;
        }
        let ghost old_regions = self.topology.regions@;
        let ghost old_blocks = self.store.blocks@;
        let ghost pre_host = *self;
        let run = match self.topology.regions[r_idx].take(size) {
            Some(r) => r,
            None => {
                proof {
                    super::swap::lemma_host_lent_meta(pre_host, *self);
                    lemma_regions_covered_same_nonfree(old_regions, self.topology.regions@, self.store.blocks@, r_idx as int);
                    lemma_immutable_partners_wf_frame(old_regions, self.topology.regions@, self.workload.groups.vals_spec(), self.workload.groups.vals_spec());
                }
                return false;
            }
        };
        proof { super::swap::lemma_host_lent_meta(pre_host, *self); }
        let mut slot = self.store.blocks[id].take();
        if let Some(mut b) = slot {
            b.runs.push(run);
            slot = Some(b);
        }
        self.store.blocks.set(id, slot);
        proof {
            lemma_free_blocks_same_slots(self.store.free_blocks@, old_blocks, self.store.blocks@);
            lemma_immutable_partners_wf_frame(old_regions, self.topology.regions@, self.workload.groups.vals_spec(), self.workload.groups.vals_spec());
            lemma_extents_unheld_sound_blocks_monotone(
                self.paging.ledgers.map_view(),
                self.paging.places.map_view(),
                old(self).store.blocks@,
                self.store.blocks@,
                self.store.cache.vals_spec(),
                self.handoffs.imported_by_block.dom_spec(),
            );
            assert(unheld_imported_sound(
                self.store.blocks@,
                self.handoffs.imported_sources,
                self.read_sets.unheld_imported,
            )) by {
                reveal(read_sets_inv_fields);
                reveal(unheld_imported_sound);
                reveal(imported_sources_wf);
                self.handoffs.imported_sources.lemma_wf_lens();
                assert forall|k2: ImportSourceKey|
                    #[trigger] self.handoffs.imported_sources.dom_spec().contains(k2)
                implies {
                    let b2 = self.handoffs.imported_sources.map_view()[k2];
                    ((b2 as int) < self.store.blocks@.len()
                        && self.store.blocks@[b2 as int].is_some()
                        && self.store.blocks@[b2 as int].unwrap().refs == 1)
                        ==> unheld_imported_has(
                            self.read_sets.unheld_imported,
                            (k2.client, self.store.blocks@[b2 as int].unwrap().region_spec()),
                            k2,
                        )
                } by {
                    let b2 = self.handoffs.imported_sources.map_view()[k2];
                    if (b2 as int) < self.store.blocks@.len()
                        && self.store.blocks@[b2 as int].is_some()
                        && self.store.blocks@[b2 as int].unwrap().refs == 1
                    {
                        if b2 == id {
                            let j = choose|j: int|
                                0 <= j < self.handoffs.imported_sources.keys_spec().len()
                                    && self.handoffs.imported_sources.keys_spec()[j] == k2;
                            self.handoffs.imported_sources.lemma_map_view_at(j);
                            assert(imported_entry_wf(
                                k2,
                                b2,
                                old_blocks,
                                self.workload.owners.map_view(),
                                self.topology.sessions.map_view(),
                            ));
                            assert(old_blocks[id as int].unwrap().has_storage_spec());
                            assert(self.store.blocks@[id as int].unwrap().region_spec()
                                == old_blocks[id as int].unwrap().region_spec());
                        } else {
                            assert(self.store.blocks@[b2 as int] == old_blocks[b2 as int]);
                        }
                    }
                };
            };
            lemma_read_sets_inv_blocks_same_set_imp(
                old(self).store.blocks,
                self.store.blocks,
                self.workload.copies,
                self.handoffs.borrows,
                self.paging.held_ends,
                self.paging.ledgers,
                self.handoffs.imported_sources,
                self.read_sets,
                self.read_sets,
            );
            assert(run.unit_set().subset_of(old_regions[r_idx as int].free_set()));
            assert(regions_covered(self.topology.regions@, self.store.blocks@)) by {
                assert forall|r: int, u: int|
                    0 <= r < self.topology.regions@.len()
                        && (#[trigger] self.topology.regions@[r].member_set().contains(u))
                        && !self.topology.regions@[r].free_set().contains(u)
                    implies (
                        runs_hold_unit(Seq::empty(), r as u8, u)
                        || exists|bid: int|
                            0 <= bid < self.store.blocks@.len()
                                && (#[trigger] self.store.blocks@[bid]).is_some()
                                && runs_hold_unit(self.store.blocks@[bid].unwrap().runs@, r as u8, u)
                    )
                by {
                    if r == r_idx as int && run.unit_set().contains(u) {
                        let new_b = self.store.blocks@[id as int].unwrap();
                        assert(new_b.runs@[new_b.runs@.len() - 1] == run);
                        assert(runs_hold_unit(new_b.runs@, r as u8, u));
                    } else {
                        assert(old_regions[r].member_set().contains(u));
                        assert(!old_regions[r].free_set().contains(u));
                        let bid = choose|bid: int|
                            0 <= bid < old_blocks.len()
                                && (#[trigger] old_blocks[bid]).is_some()
                                && runs_hold_unit(old_blocks[bid].unwrap().runs@, r as u8, u);
                        assert(self.store.blocks@[bid].is_some());
                        if bid == id as int {
                            let k = choose|k: int|
                                0 <= k < old_blocks[bid].unwrap().runs@.len()
                                    && (#[trigger] old_blocks[bid].unwrap().runs@[k]).region == r as u8
                                    && old_blocks[bid].unwrap().runs@[k].unit_set().contains(u);
                            assert(self.store.blocks@[bid].unwrap().runs@[k] == old_blocks[bid].unwrap().runs@[k]);
                        }
                    }
                };
            };
            assert forall|bid: int| 0 <= bid < self.store.blocks@.len() implies
                match #[trigger] self.store.blocks@[bid] {
                    None => true,
                    Some(b) => b.wf(self.topology.regions@),
                }
            by {
                if let Some(b) = self.store.blocks@[bid] {
                    assert forall|k: int| 0 <= k < b.runs@.len() implies {
                        let br = #[trigger] b.runs@[k];
                        &&& (br.region as int) < self.topology.regions@.len()
                        &&& br.wf(
                            br.region,
                            self.topology.regions@[br.region as int].span_spec().0,
                            self.topology.regions@[br.region as int].span_spec().1,
                        )
                        &&& self.topology.regions@[br.region as int].free_set().disjoint(br.unit_set())
                        &&& self.topology.regions@[br.region as int].outside_set().disjoint(br.unit_set())
                    } by {
                        let br = b.runs@[k];
                        if bid == id as int && k == b.runs@.len() - 1 {
                            assert(br == run);
                        } else if br.region as int == r_idx as int {
                            assert(self.topology.regions@[r_idx as int].free_set().subset_of(
                                old_regions[r_idx as int].free_set(),
                            ));
                        }
                    };
                    assert forall|i: int, j: int|
                        0 <= i < j < b.runs@.len() && b.runs@[i].region == b.runs@[j].region
                        implies b.runs@[i].unit_set().disjoint(b.runs@[j].unit_set())
                    by {
                        if bid == id as int && j == b.runs@.len() - 1 {
                            assert(b.runs@[j] == run);
                            let prev = old_blocks[id as int].unwrap().runs@[i];
                            assert(prev == b.runs@[i]);
                            assert(old_regions[r_idx as int].free_set().disjoint(prev.unit_set()));
                        }
                    };
                }
            };
            assert(blocks_disjoint(self.store.blocks@)) by {
                assert forall|b1: int, b2: int, k1: int, k2: int|
                    0 <= b1 < self.store.blocks@.len()
                        && 0 <= b2 < self.store.blocks@.len()
                        && b1 != b2
                        && self.store.blocks@[b1].is_some()
                        && self.store.blocks@[b2].is_some()
                        && 0 <= k1 < self.store.blocks@[b1].unwrap().runs@.len()
                        && 0 <= k2 < self.store.blocks@[b2].unwrap().runs@.len()
                        && self.store.blocks@[b1].unwrap().runs@[k1].region
                            == self.store.blocks@[b2].unwrap().runs@[k2].region
                    implies self.store.blocks@[b1].unwrap().runs@[k1].unit_set().disjoint(
                        self.store.blocks@[b2].unwrap().runs@[k2].unit_set(),
                    )
                by {
                    if b1 == id as int && k1 == self.store.blocks@[b1].unwrap().runs@.len() - 1 {
                        assert(self.store.blocks@[b1].unwrap().runs@[k1] == run);
                        assert(old_regions[r_idx as int].free_set().disjoint(
                            old_blocks[b2].unwrap().runs@[k2].unit_set(),
                        ));
                    } else if b2 == id as int && k2 == self.store.blocks@[b2].unwrap().runs@.len() - 1 {
                        assert(self.store.blocks@[b2].unwrap().runs@[k2] == run);
                        assert(old_regions[r_idx as int].free_set().disjoint(
                            old_blocks[b1].unwrap().runs@[k1].unit_set(),
                        ));
                    }
                };
            };
            assert forall|bid: BlockId| #[trigger] block_refs_ok_fields(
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
            ) by {
                assert(block_refs_ok_fields(
                    old_blocks,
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
            };
            lemma_blocks_meta_preserves_roles_inv(
                old_blocks,
                self.store.blocks@,
                self.store.cache.vals_spec(),
                self.workload.owners.vals_spec(),
                self.workload.owners.map_view(),
                self.workload.groups.vals_spec(),
                self.workload.copies.vals_spec(),
            );
            lemma_blocks_meta_preserves_imported_sources(
                old_blocks,
                self.store.blocks@,
                self.handoffs.imported_sources.keys_spec(),
                self.handoffs.imported_sources.vals_spec(),
                self.workload.owners.map_view(),
                self.topology.sessions.map_view(),
            );
        }
        proof {
            // The block keeps its first run, or, with none before, its first run lies in a device
            // region: every block an owner names lies where it lay (P9).
            super::swap::lemma_owner_entries_live(*old(self));
            assert forall|o: (ClientId, crate::storage::OwnerId), c: int, p: u32|
                self.workload.owners.map_view().dom().contains(o)
                    && #[trigger] owner_names_host(self.workload.owners.map_view()[o], c, p, self.store.blocks@, self.topology.regions@)
                implies self.handoffs.lends.dom_spec().contains(o) || (
                    old(self).workload.owners.map_view().dom().contains(o)
                        && owner_names_host(old(self).workload.owners.map_view()[o], c, p, old(self).store.blocks@, old(self).topology.regions@)
                        && (old(self).handoffs.lends.dom_spec().contains(o) ==> self.handoffs.lends.dom_spec().contains(o))
                )
            by {
                let b = table_lookup_spec(self.workload.owners.map_view()[o].tables@[c]@, p).unwrap().block_id_spec();
                let pre_blk = old(self).store.blocks@[b as int].unwrap();
                assert(pre_blk.wf(old(self).topology.regions@));
                if b == id && pre_blk.runs@.len() == 0 {
                    assert(self.store.blocks@[b as int].unwrap().runs@[0] == run);
                    assert(self.topology.regions@[r_idx as int].tier == old(self).topology.regions@[r_idx as int].tier);
                } else {
                    assert(self.store.blocks@[b as int].unwrap().runs@[0] == pre_blk.runs@[0]);
                    let r = pre_blk.runs@[0].region as int;
                    assert(self.topology.regions@[r].tier == old(self).topology.regions@[r].tier);
                }
            };
            lemma_host_blocks_lent(
                old(self).workload.owners.map_view(),
                old(self).handoffs.lends.dom_spec(),
                old(self).store.blocks@,
                old(self).topology.regions@,
                self.workload.owners.map_view(),
                self.handoffs.lends.dom_spec(),
                self.store.blocks@,
                self.topology.regions@,
            );
        }
        true
    }

    /// R2: runs return to a region only here, and only with the last
    /// reference to the block; otherwise the block lives on with its other
    /// holders.
    ///
    /// A closed region drains: no session names it, so no hit may find a copy in it and no block
    /// takes its units again. A cached block of a closed region whose other holders let go of it
    /// leaves the cache with them, and the units a block of a closed region returns leave the
    /// region, their bytes back in its memory space's quota. So a closed region's units count
    /// exactly the units its live blocks hold, and once none does it is retired
    /// ([`Self::retired`]).
    #[verifier::spinoff_prover]
    pub(crate) fn reclaim(&mut self, id: BlockId)
        requires
            old(self).inv(),
            held_at(old(self)._ghost_held@, id) >= 1,
            held_at(old(self)._ghost_priv@, id) < held_at(old(self)._ghost_held@, id),
            held_at(old(self)._ghost_commit@, id) < held_at(old(self)._ghost_held@, id),
        ensures
            forall|b: BlockId| #[trigger] device_copies_kept(old(self).store.cache.map_view(), final(self).store.cache.map_view(), b),
            final(self).inv(),
            held_eq(final(self)._ghost_held@, held_dec(old(self)._ghost_held@, id, 1)),
            final(self)._ghost_priv@ == old(self)._ghost_priv@,
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            keeps_pending_commits(*old(self), *final(self)),
            keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@.len() == old(self).topology.regions@.len(),
            regions_units_le(old(self).topology.regions@, final(self).topology.regions@),
            final(self).workload.groups == old(self).workload.groups,
            final(self).workload.owners == old(self).workload.owners,
            final(self).workload.copies == old(self).workload.copies,
            final(self).handoffs.borrows == old(self).handoffs.borrows,
            final(self).handoffs.lends == old(self).handoffs.lends,
            final(self).paging.placing == old(self).paging.placing,
            blocks_runs_monotone_free(old(self).store.blocks@, final(self).store.blocks@),
            reclaim_frame(*old(self), *final(self)),
            final(self).topology.sessions == old(self).topology.sessions,
            final(self).handoffs.imports == old(self).handoffs.imports,
            final(self).handoffs.imported_sources.dom_spec().subset_of(old(self).handoffs.imported_sources.dom_spec()),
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
        self.reclaim_with(id, None);
    }

    /// Reclaims one reference to `id`, either releasing its pages or starting zero-copy page-table
    /// repoint flights to `repoint_to` when this drops the final reference (`refs == 1`).
    #[verifier::spinoff_prover]
    pub(crate) fn reclaim_with(&mut self, id: BlockId, repoint_to: Option<Vec<crate::storage::Page>>)
        requires
            old(self).inv(),
            held_at(old(self)._ghost_held@, id) >= 1,
            held_at(old(self)._ghost_priv@, id) < held_at(old(self)._ghost_held@, id),
            held_at(old(self)._ghost_commit@, id) < held_at(old(self)._ghost_held@, id),
        ensures
            forall|b: BlockId| #[trigger] device_copies_kept(old(self).store.cache.map_view(), final(self).store.cache.map_view(), b),
            final(self).inv(),
            held_eq(final(self)._ghost_held@, held_dec(old(self)._ghost_held@, id, 1)),
            final(self)._ghost_priv@ == old(self)._ghost_priv@,
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            keeps_pending_commits(*old(self), *final(self)),
            keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@.len() == old(self).topology.regions@.len(),
            regions_units_le(old(self).topology.regions@, final(self).topology.regions@),
            final(self).workload.groups == old(self).workload.groups,
            final(self).workload.owners == old(self).workload.owners,
            final(self).workload.copies == old(self).workload.copies,
            final(self).handoffs.borrows == old(self).handoffs.borrows,
            final(self).handoffs.lends == old(self).handoffs.lends,
            final(self).paging.placing == old(self).paging.placing,
            blocks_runs_monotone_free(old(self).store.blocks@, final(self).store.blocks@),
            reclaim_frame(*old(self), *final(self)),
            final(self).topology.sessions == old(self).topology.sessions,
            final(self).handoffs.imports == old(self).handoffs.imports,
            final(self).handoffs.imported_sources.dom_spec().subset_of(old(self).handoffs.imported_sources.dom_spec()),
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
            lemma_kept_refl(self.store.cache.map_view());
        }
        proof {
            self.lemma_held_is_live(id);
        }
        if id >= self.store.blocks.len() {
            return;
        }
        let refs = match &self.store.blocks[id] {
            Some(b) => b.refs,
            None => return,
        };
        if refs == u32::MAX {
            // Sticky `u32::MAX` saturation: keep block alive, consume the caller's ghost ref.
            let ghost pre_gh = self._ghost_held@;
            proof {
                self._ghost_held = Ghost(held_dec(pre_gh, id, 1));
                assert forall|bid: BlockId| #[trigger] block_refs_ok_fields(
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
                ) by {
                    assert(block_refs_ok_fields(
                        self.store.blocks@,
                        pre_gh,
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
                };
                assert forall|b: BlockId| #[trigger] held_at(self._ghost_priv@, b) <= held_at(self._ghost_held@, b)
                    && held_at(self._ghost_commit@, b) <= held_at(self._ghost_held@, b)
                by {
                    assert(block_roles_ok_fields(
                        self.store.cache.vals_spec(),
                        self.workload.owners.vals_spec(),
                        self.workload.groups.vals_spec(),
                        self.store.holds.vals_spec(),
                        self.workload.copies.vals_spec(),
                        self.handoffs.imported_sources.vals_spec(),
                        pre_gh,
                        self._ghost_priv@,
                        self._ghost_commit@,
                        b,
                    ));
                };
                lemma_roles_ok_ghost_held_monotone(
                    self.store.cache.vals_spec(),
                    self.workload.owners.vals_spec(),
                    self.workload.groups.vals_spec(),
                    self.store.holds.vals_spec(),
                    self.workload.copies.vals_spec(),
                    self.handoffs.imported_sources.vals_spec(),
                    pre_gh,
                    self._ghost_held@,
                    self._ghost_priv@,
                    self._ghost_commit@,
                );
                assert forall|b: BlockId| held_at(self._ghost_held@, b) >= 1 implies
                    (b as int) < self.store.blocks@.len() && self.store.blocks@[b as int].is_some()
                by {
                    self.lemma_held_is_live(b);
                };
            }
            return;
        }
        if refs > 1 {
            let ghost pre_blocks = self.store.blocks@;
            let ghost pre_gh = self._ghost_held@;
            self.dec_refs_for_reclaim(id, refs);
            proof {
                self._ghost_held = Ghost(held_dec(pre_gh, id, 1));
                lemma_extents_unheld_sound_blocks_monotone(
                    self.paging.ledgers.map_view(),
                    self.paging.places.map_view(),
                    pre_blocks,
                    self.store.blocks@,
                    self.store.cache.vals_spec(),
                    self.handoffs.imported_by_block.dom_spec(),
                );
                assert forall|bid: BlockId| #[trigger] block_refs_ok_fields(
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
                ) by {
                    assert(block_refs_ok_fields(
                        pre_blocks,
                        pre_gh,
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
                };
                assert forall|b: BlockId| #[trigger] held_at(self._ghost_priv@, b) <= held_at(self._ghost_held@, b)
                    && held_at(self._ghost_commit@, b) <= held_at(self._ghost_held@, b)
                by {
                    assert(block_roles_ok_fields(
                        self.store.cache.vals_spec(),
                        self.workload.owners.vals_spec(),
                        self.workload.groups.vals_spec(),
                        self.store.holds.vals_spec(),
                        self.workload.copies.vals_spec(),
                        self.handoffs.imported_sources.vals_spec(),
                        pre_gh,
                        self._ghost_priv@,
                        self._ghost_commit@,
                        b,
                    ));
                };
                lemma_roles_ok_ghost_held_monotone(
                    self.store.cache.vals_spec(),
                    self.workload.owners.vals_spec(),
                    self.workload.groups.vals_spec(),
                    self.store.holds.vals_spec(),
                    self.workload.copies.vals_spec(),
                    self.handoffs.imported_sources.vals_spec(),
                    pre_gh,
                    self._ghost_held@,
                    self._ghost_priv@,
                    self._ghost_commit@,
                );
                assert forall|b: BlockId| held_at(self._ghost_held@, b) >= 1 implies
                    (b as int) < self.store.blocks@.len() && self.store.blocks@[b as int].is_some()
                by {
                    self.lemma_held_is_live(b);
                };
            }
            // The holder left was the cache (in a closed region) or a stale import-dedup entry:
            // let go of that last reference too so the block frees immediately.
            if refs != 2 || (!self.uncache_closed(id) && !self.unimport_stale(id)) {
                if refs == 2 {
                    self.mark_block_unheld(id);
                }
                return;
            }
        }
        // Last reference: its runs go back to their regions, its pages to their ledger.
        self.reclaim_last_with(id, repoint_to);
        proof {
            assert forall|b: BlockId| held_at(self._ghost_held@, b) >= 1 implies
                (b as int) < self.store.blocks@.len() && self.store.blocks@[b as int].is_some()
            by {
                self.lemma_held_is_live(b);
            };
        }
    }

    /// Reclaims the final reference to live block `id` (`refs == 1`): clears its slot,
    /// returns its runs to their regions (and closed regions to quota), and either releases its
    /// pages or starts zero-copy page-table repoint flights to `repoint_to`.
    pub(crate) fn reclaim_last_with(&mut self, id: BlockId, repoint_to: Option<Vec<crate::storage::Page>>)
        requires
            old(self).inv(),
            held_at(old(self)._ghost_held@, id) >= 1,
            held_at(old(self)._ghost_priv@, id) < held_at(old(self)._ghost_held@, id),
            held_at(old(self)._ghost_commit@, id) < held_at(old(self)._ghost_held@, id),
            (id as int) < old(self).store.blocks@.len(),
            old(self).store.blocks@[id as int].is_some(),
            old(self).store.blocks@[id as int].unwrap().refs == 1,
        ensures
            final(self).topology.sessions == old(self).topology.sessions,
            final(self).handoffs.imports == old(self).handoffs.imports,
            final(self).handoffs.imported_sources == old(self).handoffs.imported_sources,
            final(self).inv(),
            held_eq(final(self)._ghost_held@, held_dec(old(self)._ghost_held@, id, 1)),
            held_at(final(self)._ghost_held@, id) == 0,
            final(self)._ghost_priv@ == old(self)._ghost_priv@,
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            keeps_pending_commits(*old(self), *final(self)),
            keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@.len() == old(self).topology.regions@.len(),
            regions_units_le(old(self).topology.regions@, final(self).topology.regions@),
            final(self).workload.groups == old(self).workload.groups,
            final(self).workload.owners == old(self).workload.owners,
            final(self).workload.copies == old(self).workload.copies,
            final(self).handoffs.borrows == old(self).handoffs.borrows,
            final(self).handoffs.lends == old(self).handoffs.lends,
            final(self).paging.placing == old(self).paging.placing,
            final(self).store.cache == old(self).store.cache,
            final(self).store.blocks@.len() == old(self).store.blocks@.len(),
            final(self).store.blocks@[id as int].is_none(),
            forall|b: int| 0 <= b < final(self).store.blocks@.len() && b != id as int ==>
                final(self).store.blocks@[b] == old(self).store.blocks@[b],
    {
        self.clear_block_unheld(id);
        let ghost pre_blocks_vec = self.store.blocks;
        let ghost pre_blocks = self.store.blocks@;
        let ghost pre_gh = self._ghost_held@;
        proof {
            assert(block_refs_ok_fields(
                pre_blocks,
                pre_gh,
                self.store.cache.vals_spec(),
                self.workload.owners.vals_spec(),
                self.workload.groups.vals_spec(),
                self.store.holds.vals_spec(),
                self.handoffs.borrows.vals_spec(),
                self.paging.placing.vals_spec(),
                self.workload.copies.vals_spec(),
                self.handoffs.imported_sources.vals_spec(),
                id,
            ));
            assert(held_at(pre_gh, id) >= 1);
            assert(pre_blocks[id as int].is_some() && pre_blocks[id as int].unwrap().refs == 1);
            assert(self.principal_refs(id) == 0 && held_at(pre_gh, id) == 1);
        }
        let ghost pre_free = self.store.free_blocks@;
        let taken = crate::collections::vec_replace(&mut self.store.blocks, id, None);
        self.store.free_blocks.push(id);
        proof {
            lemma_free_blocks_reclaim(pre_free, pre_blocks, id);
            assert(self.store.blocks@ =~= pre_blocks.update(id as int, None));
            reveal(extents_unheld_sound);
            lemma_read_sets_inv_blocks_unreferenced(
                pre_blocks_vec,
                self.store.blocks,
                id,
                self.workload.copies,
                self.handoffs.borrows,
                self.paging.held_ends,
                self.paging.ledgers,
                self.handoffs.imported_sources,
                self.read_sets,
            );
            self._ghost_held = Ghost(held_dec(pre_gh, id, 1));
            assert forall|bid: BlockId| #[trigger] block_refs_ok_fields(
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
            ) by {
                assert(block_refs_ok_fields(
                    pre_blocks,
                    pre_gh,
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
            };
            assert forall|b: BlockId|
                held_at(self._ghost_priv@, b) <= held_at(self._ghost_held@, b)
                    && held_at(self._ghost_commit@, b) <= held_at(self._ghost_held@, b)
            by {
                assert(block_roles_ok_fields(
                    self.store.cache.vals_spec(),
                    self.workload.owners.vals_spec(),
                    self.workload.groups.vals_spec(),
                    self.store.holds.vals_spec(),
                    self.workload.copies.vals_spec(),
                    self.handoffs.imported_sources.vals_spec(),
                    pre_gh,
                    self._ghost_priv@,
                    self._ghost_commit@,
                    b,
                ));
            };
            lemma_roles_ok_ghost_held_monotone(
                self.store.cache.vals_spec(),
                self.workload.owners.vals_spec(),
                self.workload.groups.vals_spec(),
                self.store.holds.vals_spec(),
                self.workload.copies.vals_spec(),
                self.handoffs.imported_sources.vals_spec(),
                pre_gh,
                self._ghost_held@,
                self._ghost_priv@,
                self._ghost_commit@,
            );
            lemma_reclaim_last_preserves_roles_inv(
                pre_blocks,
                self.store.blocks@,
                self.store.cache.vals_spec(),
                self.workload.owners.vals_spec(),
                self.workload.owners.map_view(),
                self.workload.groups.vals_spec(),
                self.store.holds.vals_spec(),
                self.handoffs.borrows.vals_spec(),
                self.paging.placing.vals_spec(),
                self.workload.copies.vals_spec(),
                self.handoffs.imported_sources.keys_spec(),
                self.handoffs.imported_sources.vals_spec(),
                self.topology.sessions.map_view(),
                id,
            );
        }
        let block = match taken {
            Some(b) => b,
            None => return,
        };
        let is_row = block.class.is_none();
        let paged = block.paged;
        let runs = block.runs;
        proof {
            assert(runs@.subrange(0, runs@.len() as int) =~= runs@);
            assert(regions_covered_except(self.topology.regions@, self.store.blocks@, runs@.subrange(0, runs@.len() as int))) by {
                assert forall|r: int, u: int|
                    0 <= r < self.topology.regions@.len()
                        && (#[trigger] self.topology.regions@[r].member_set().contains(u))
                        && !self.topology.regions@[r].free_set().contains(u)
                    implies (
                        runs_hold_unit(runs@.subrange(0, runs@.len() as int), r as u8, u)
                        || exists|bid: int|
                            0 <= bid < self.store.blocks@.len()
                                && (#[trigger] self.store.blocks@[bid]).is_some()
                                && runs_hold_unit(self.store.blocks@[bid].unwrap().runs@, r as u8, u)
                    )
                by {
                    let bid = choose|bid: int|
                        0 <= bid < pre_blocks.len()
                            && (#[trigger] pre_blocks[bid]).is_some()
                            && runs_hold_unit(pre_blocks[bid].unwrap().runs@, r as u8, u);
                    if bid == id as int {
                        assert(pre_blocks[bid].unwrap().runs@ == runs@);
                    } else {
                        assert(self.store.blocks@[bid] == pre_blocks[bid]);
                    }
                };
            };
        }
        let mut i: usize = 0;
        proof { super::swap::lemma_host_lent_frame(*old(self), *self); }
        while i < runs.len()
            invariant
                self.topology.sessions == old(self).topology.sessions,
                self.handoffs.imports == old(self).handoffs.imports,
                self.handoffs.imported_sources == old(self).handoffs.imported_sources,
                self.struct_inv(),
                self.refs_balanced(),
                regions_covered_except(self.topology.regions@, self.store.blocks@, runs@.subrange(i as int, runs@.len() as int)),
                self.roles_inv(),
                held_eq(self._ghost_held@, held_dec(old(self)._ghost_held@, id, 1)),
                self._ghost_priv@ == old(self)._ghost_priv@,
                self._ghost_commit@ == old(self)._ghost_commit@,
                keeps_pending_commits(*old(self), *self),
                keeps_outputs(*old(self), *self),
                self.workload.now == old(self).workload.now,
                self.topology.regions@.len() == old(self).topology.regions@.len(),
                regions_units_le(old(self).topology.regions@, self.topology.regions@),
                self.workload.groups == old(self).workload.groups,
                self.workload.owners == old(self).workload.owners,
                self.workload.copies == old(self).workload.copies,
                self.handoffs.borrows == old(self).handoffs.borrows,
                self.handoffs.lends == old(self).handoffs.lends,
                self.paging.placing == old(self).paging.placing,
                self.store.cache == old(self).store.cache,
                self.store.blocks@.len() == old(self).store.blocks@.len(),
                self.store.blocks@[id as int].is_none(),
                forall|b: int| 0 <= b < self.store.blocks@.len() && b != id as int ==>
                    self.store.blocks@[b] == old(self).store.blocks@[b],
                0 <= i <= runs@.len(),
                forall|k: int| i <= k < runs@.len() ==> {
                    let run = #[trigger] runs@[k];
                    &&& (run.region as int) < self.topology.regions@.len()
                    &&& run.wf(
                        run.region,
                        self.topology.regions@[run.region as int].span_spec().0,
                        self.topology.regions@[run.region as int].span_spec().1,
                    )
                    &&& self.topology.regions@[run.region as int].free_set().disjoint(run.unit_set())
                    &&& self.topology.regions@[run.region as int].outside_set().disjoint(run.unit_set())
                },
                forall|a: int, b: int|
                    #![trigger runs@[a], runs@[b]]
                    i <= a < b < runs@.len() && runs@[a].region == runs@[b].region ==>
                        runs@[a].unit_set().disjoint(runs@[b].unit_set()),
                forall|bid: int, k1: int, k2: int|
                    0 <= bid < self.store.blocks@.len()
                        && self.store.blocks@[bid].is_some()
                        && i <= k1 < runs@.len()
                        && 0 <= k2 < self.store.blocks@[bid].unwrap().runs@.len()
                        && runs@[k1].region == self.store.blocks@[bid].unwrap().runs@[k2].region
                    ==> runs@[k1].unit_set().disjoint(
                        self.store.blocks@[bid].unwrap().runs@[k2].unit_set(),
                    ),
            decreases runs@.len() - i,
        {
            let run = runs[i];
            let r_idx = run.region as usize;
            let ghost prev_regions = self.topology.regions@;
            if is_row {
                let ghost pre_host = *self;
                self.topology.regions[r_idx].give_row(run);
                proof { super::swap::lemma_host_lent_meta(pre_host, *self); }
            } else {
                let ghost pre_host = *self;
                self.topology.regions[r_idx].give(run);
                proof { super::swap::lemma_host_lent_meta(pre_host, *self); }
            }
            proof {
                lemma_immutable_partners_wf_frame(prev_regions, self.topology.regions@, self.workload.groups.vals_spec(), self.workload.groups.vals_spec());
                assert(self.topology.regions@[r_idx as int].free_set()
                    =~= prev_regions[r_idx as int].free_set().union(run.unit_set()));
                assert(self.topology.regions@[r_idx as int].outside_set()
                    =~= prev_regions[r_idx as int].outside_set());
                assert(regions_covered_except(
                    self.topology.regions@,
                    self.store.blocks@,
                    runs@.subrange(i as int + 1, runs@.len() as int),
                )) by {
                    assert forall|r: int, u: int|
                        0 <= r < self.topology.regions@.len()
                            && (#[trigger] self.topology.regions@[r].member_set().contains(u))
                            && !self.topology.regions@[r].free_set().contains(u)
                        implies (
                            runs_hold_unit(runs@.subrange(i as int + 1, runs@.len() as int), r as u8, u)
                            || exists|bid: int|
                                0 <= bid < self.store.blocks@.len()
                                    && (#[trigger] self.store.blocks@[bid]).is_some()
                                    && runs_hold_unit(self.store.blocks@[bid].unwrap().runs@, r as u8, u)
                        )
                    by {
                        assert(prev_regions[r].member_set().contains(u));
                        assert(!prev_regions[r].free_set().contains(u));
                        if runs_hold_unit(runs@.subrange(i as int, runs@.len() as int), r as u8, u) {
                            let k = choose|k: int|
                                0 <= k < runs@.subrange(i as int, runs@.len() as int).len()
                                    && (#[trigger] runs@.subrange(i as int, runs@.len() as int)[k]).region == r as u8
                                    && runs@.subrange(i as int, runs@.len() as int)[k].unit_set().contains(u);
                            if k == 0 {
                                assert(runs@.subrange(i as int, runs@.len() as int)[0] == run);
                                assert(r == r_idx as int && run.unit_set().contains(u));
                                assert(self.topology.regions@[r_idx as int].free_set().contains(u));
                            } else {
                                assert(runs@.subrange(i as int + 1, runs@.len() as int)[k - 1]
                                    == runs@.subrange(i as int, runs@.len() as int)[k]);
                            }
                        }
                    };
                };
                assert forall|bid: int| 0 <= bid < self.store.blocks@.len() implies
                    match #[trigger] self.store.blocks@[bid] {
                        None => true,
                        Some(b) => b.wf(self.topology.regions@),
                    }
                by {
                    if let Some(b) = self.store.blocks@[bid] {
                        assert forall|k: int| 0 <= k < b.runs@.len() implies {
                            let br = #[trigger] b.runs@[k];
                            &&& (br.region as int) < self.topology.regions@.len()
                            &&& br.wf(
                                br.region,
                                self.topology.regions@[br.region as int].span_spec().0,
                                self.topology.regions@[br.region as int].span_spec().1,
                            )
                            &&& self.topology.regions@[br.region as int].free_set().disjoint(br.unit_set())
                            &&& self.topology.regions@[br.region as int].outside_set().disjoint(br.unit_set())
                        } by {
                            let br = b.runs@[k];
                            if br.region as int == r_idx as int {
                                assert(run.unit_set().disjoint(br.unit_set()));
                                assert(prev_regions[r_idx as int].free_set().disjoint(br.unit_set()));
                            }
                        };
                    }
                };
                assert forall|k: int| i + 1 <= k < runs@.len() implies {
                    let rk = #[trigger] runs@[k];
                    &&& (rk.region as int) < self.topology.regions@.len()
                    &&& rk.wf(
                        rk.region,
                        self.topology.regions@[rk.region as int].span_spec().0,
                        self.topology.regions@[rk.region as int].span_spec().1,
                    )
                    &&& self.topology.regions@[rk.region as int].free_set().disjoint(rk.unit_set())
                    &&& self.topology.regions@[rk.region as int].outside_set().disjoint(rk.unit_set())
                } by {
                    let rk = runs@[k];
                    if rk.region as int == r_idx as int {
                        assert(runs@[i as int].unit_set().disjoint(rk.unit_set()));
                    }
                };
            }
            i = i + 1;
        }
        proof {
            assert(runs@.subrange(runs@.len() as int, runs@.len() as int) =~= Seq::<Run>::empty());
            assert(regions_covered(self.topology.regions@, self.store.blocks@));
        }
        // The units returned to a closed region leave it, their bytes back in its quota.
        let mut j: usize = 0;
        while j < runs.len()
            invariant
                self.topology.sessions == old(self).topology.sessions,
                self.handoffs.imports == old(self).handoffs.imports,
                self.handoffs.imported_sources == old(self).handoffs.imported_sources,
                self.inv(),
                held_eq(self._ghost_held@, held_dec(old(self)._ghost_held@, id, 1)),
                self._ghost_priv@ == old(self)._ghost_priv@,
                self._ghost_commit@ == old(self)._ghost_commit@,
                keeps_pending_commits(*old(self), *self),
                keeps_outputs(*old(self), *self),
                self.workload.now == old(self).workload.now,
                self.topology.regions@.len() == old(self).topology.regions@.len(),
                regions_units_le(old(self).topology.regions@, self.topology.regions@),
                self.workload.groups == old(self).workload.groups,
                self.workload.owners == old(self).workload.owners,
                self.workload.copies == old(self).workload.copies,
                self.handoffs.borrows == old(self).handoffs.borrows,
                self.handoffs.lends == old(self).handoffs.lends,
                self.paging.placing == old(self).paging.placing,
                self.store.cache == old(self).store.cache,
                self.store.blocks@.len() == old(self).store.blocks@.len(),
                self.store.blocks@[id as int].is_none(),
                forall|b: int| 0 <= b < self.store.blocks@.len() && b != id as int ==>
                    self.store.blocks@[b] == old(self).store.blocks@[b],
                0 <= j <= runs@.len(),
            decreases runs@.len() - j,
        {
            let region = runs[j].region;
            if (region as usize) < self.topology.regions.len() && self.topology.regions[region as usize].is_closed() {
                self.close_region_and_return_quota(region);
            }
            j = j + 1;
        }
        match repoint_to {
            Some(dest) => self.repoint_pages(paged, dest),
            None => self.release_pages(paged),
        }
    }

    /// Takes block `id` out of the cache when it is a copy of a closed region whose only holder
    /// left is the cache (its count of references is 1 and a cache entry names it): the copy
    /// leaves its entry, the entry goes with its last copy, and the block names no key. Returns
    /// whether it did; the caller then drops the block's last reference. Nothing else changes.
    #[verifier::spinoff_prover]
    fn uncache_closed(&mut self, id: BlockId) -> (res: bool)
        requires
            old(self).inv(),
        ensures
            res ==> forall|b: BlockId| #[trigger] device_copies_kept(old(self).store.cache.map_view(), final(self).store.cache.map_view(), b),
            final(self).topology.sessions == old(self).topology.sessions,
            final(self).handoffs.imports == old(self).handoffs.imports,
            final(self).handoffs.imported_sources == old(self).handoffs.imported_sources,
            final(self).inv(),
            res ==> (
                held_at(old(self)._ghost_held@, id) == 0
                && held_eq(final(self)._ghost_held@, held_inc(old(self)._ghost_held@, id, 1))
                && (id as int) < final(self).store.blocks@.len()
                && final(self).store.blocks@[id as int].is_some()
                && final(self).store.blocks@[id as int].unwrap().refs == 1
            ),
            !res ==> final(self)._ghost_held@ == old(self)._ghost_held@
                && final(self).store.cache == old(self).store.cache,
            forall|b: BlockId| b != id ==>
                seq_sum(final(self).store.cache.vals_spec(), f_entry_device_refs(b))
                    == seq_sum(old(self).store.cache.vals_spec(), f_entry_device_refs(b))
                && seq_sum(final(self).store.cache.vals_spec(), f_entry_host_refs(b))
                    == seq_sum(old(self).store.cache.vals_spec(), f_entry_host_refs(b)),
            final(self)._ghost_priv@ == old(self)._ghost_priv@,
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@ == old(self).topology.regions@,
            final(self).workload.groups == old(self).workload.groups,
            final(self).workload.owners == old(self).workload.owners,
            final(self).workload.copies == old(self).workload.copies,
            final(self).handoffs.borrows == old(self).handoffs.borrows,
            final(self).handoffs.lends == old(self).handoffs.lends,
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
    {
        if self.store.refs(id) != 1 {
            return false;
        }
        let key = match self.store.cached(id) {
            Some(key) => key,
            None => return false,
        };
        if !self.block_in_closed_region(id) {
            return false;
        }
        let cidx = match self.store.cache_find(&key) {
            Some(i) => i,
            None => return false,
        };
        let mut dev_at: Option<usize> = None;
        let mut i: usize = 0;
        let dev_len = self.store.cache.val_at(cidx).device.len();
        while i < dev_len
            invariant_except_break
                dev_at.is_none(),
            invariant
                self.inv(),
                self._ghost_held@ == old(self)._ghost_held@,
                self.store.blocks@ == old(self).store.blocks@,
                self.store.cache == old(self).store.cache,
                self.handoffs.imported_sources == old(self).handoffs.imported_sources,
                cidx < self.store.cache.keys_spec().len(),
                dev_len == self.store.cache.vals_spec()[cidx as int].device@.len(),
                0 <= i <= dev_len,
            ensures
                match dev_at {
                    Some(at) => at < self.store.cache.vals_spec()[cidx as int].device@.len()
                        && self.store.cache.vals_spec()[cidx as int].device@[at as int].0 == id,
                    None => true,
                },
            decreases dev_len - i,
        {
            if self.store.cache.val_at(cidx).device[i].0 == id {
                dev_at = Some(i);
                break;
            }
            i = i + 1;
        }
        let host_at = match self.store.cache.val_at(cidx).host {
            Some((hid, _, _)) => dev_at.is_none() && hid == id,
            None => false,
        };
        if dev_at.is_none() && !host_at {
            return false;
        }
        // The cache's copy of `id` is the block's only reference: it leaves the cache (the
        // entry has that copy, so the eviction always finds it).
        if self.cache_evict_at(cidx, dev_at).is_none() {
            return false;
        }
        self.set_block_cached(id, None);
        true
    }

    /// A paged block of class `class`, valid in `valid`, whose pages `paged` names: held by the
    /// owner's table and by its placement (`refs == 2`), private to the owner.
    pub(crate) fn alloc_paged_block(
        &mut self,
        class: u8,
        encoding: Encoding,
        valid: Validity,
        paged: PageTable,
    ) -> (id: BlockId)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            held_eq(final(self)._ghost_held@, held_inc(old(self)._ghost_held@, id, 2)),
            held_eq(final(self)._ghost_priv@, held_inc(old(self)._ghost_priv@, id, 1)),
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@ == old(self).topology.regions@,
            final(self).topology.sessions == old(self).topology.sessions,
            final(self).workload.groups == old(self).workload.groups,
            final(self).workload.owners == old(self).workload.owners,
            final(self).store.cache == old(self).store.cache,
            final(self).store.holds == old(self).store.holds,
            final(self).handoffs.borrows == old(self).handoffs.borrows,
            final(self).paging.placing == old(self).paging.placing,
            final(self).workload.copies == old(self).workload.copies,
            final(self).topology.classes == old(self).topology.classes,
            final(self).topology.sessions == old(self).topology.sessions,
            final(self).handoffs.imports == old(self).handoffs.imports,
            id < final(self).store.blocks@.len(),
            final(self).store.blocks@[id as int].is_some(),
            final(self).store.blocks@[id as int].unwrap().valid == valid,
            final(self).store.blocks@[id as int].unwrap().has_storage_spec(),
            final(self).store.blocks@[id as int].unwrap().paged.is_some(),
            final(self).handoffs.lends == old(self).handoffs.lends,
            final(self).store.blocks@.len() >= old(self).store.blocks@.len(),
            forall|b: int| 0 <= b < old(self).store.blocks@.len() && old(self).store.blocks@[b].is_some()
                ==> final(self).store.blocks@[b] == old(self).store.blocks@[b],
    {
        let uid = self.store.next_block_uid;
        if self.store.next_block_uid < u64::MAX {
            self.store.next_block_uid = self.store.next_block_uid + 1;
        }
        let mut block = Block::new(Some(class), Vec::new(), encoding, valid, 1, 2, uid);
        block.paged = Some(paged);
        self.insert_arena_block(block)
    }


}

} // verus!
