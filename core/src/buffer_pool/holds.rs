//! What the KV program's moves hold: a move of host copies into Mooncake Store
//! (`crate::programs`) holds the copies it reads while its connector tasks run. A hold is a
//! reference to the block like a pin: eviction skips the block, and no reclaim returns its runs
//! while the hold stands. The holds of one holder end together, with its release.

use vstd::prelude::*;

use crate::key::Key;

use super::{BlockId, BufferPool, Memories};

verus! {

impl BufferPool {
    /// Holds for `holder` the host copies of `keys` that every epoch may use:
    /// a copy an epoch on trial made is its own until its update is
    /// committed (R8). Returns, for each key held, the run of its host
    /// block. A key without such a copy is left out.
    pub fn hold(&mut self, holder: u64, keys: &[Key]) -> (held: Vec<(Key, crate::storage::Run)>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            super::keeps_outputs(*old(self), *final(self)),
            final(self).now_spec() == old(self).now_spec(),
            final(self).num_regions_spec() == old(self).num_regions_spec(),
    {
        let mut held: Vec<(Key, crate::storage::Run)> = Vec::new();
        let mut i: usize = 0;
        while i < keys.len()
            invariant
                self.inv(),
                super::keeps_outputs(*old(self), *self),
                self.now == old(self).now,
                self.regions@.len() == old(self).regions@.len(),
                0 <= i <= keys@.len(),
            decreases keys@.len() - i,
        {
            let key = keys[i];
            let host_id: Option<BlockId> = match self.cache_get(&key) {
                Some(entry) => match entry.host {
                    Some((block_id, None, _)) => Some(block_id),
                    _ => None,
                },
                None => None,
            };
            if let Some(block_id) = host_id {
                // A host block is one run: its units in every part of its region.
                if let Some(run) = self.block_single_run(block_id) {
                    held.push((key, run));
                    self.retain_block(block_id);
                    // A hold is a holder: the copy is no longer evictable.
                    self.touch(block_id);
                    self.holds_push(holder, block_id);
                }
            }
            i = i + 1;
        }
        self.settle_counts();
        held
    }

    /// The host parts that hold the host copy of `key`, by host and part index: none for a key
    /// without one, and for a copy of groups that state no host parts.
    pub fn held_on(&self, key: &Key) -> Vec<(&str, u32)>
        requires
            self.inv(),
    {
        let mut out: Vec<(&str, u32)> = Vec::new();
        let block_id = match self.cache_get(key) {
            Some(entry) => match entry.host {
                Some((id, _, _)) => id,
                None => return out,
            },
            None => return out,
        };
        let valid = match self.block_valid(block_id).memories() {
            Some(m) => m,
            None => Memories::NONE,
        };
        let parts = valid.to_vec();
        let mut i: usize = 0;
        while i < parts.len()
            invariant
                self.inv(),
                0 <= i <= parts@.len(),
            decreases parts@.len() - i,
        {
            if let Some(found) = self.host_part(parts[i]) {
                out.push(found);
            }
            i = i + 1;
        }
        out
    }

    /// Ends every hold of `holder`; a block whose last holder this was is
    /// reclaimed. Returns whether the holder held anything.
    pub fn release_holds(&mut self, holder: u64) -> (changed: bool)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            super::keeps_outputs(*old(self), *final(self)),
            final(self).now_spec() == old(self).now_spec(),
            final(self).num_regions_spec() == old(self).num_regions_spec(),
    {
        let blocks = match self.holds_remove(holder) {
            Some(blocks) => blocks,
            None => return false,
        };
        let mut i: usize = 0;
        while i < blocks.len()
            invariant
                self.inv(),
                super::keeps_outputs(*old(self), *self),
                self.now == old(self).now,
                self.regions@.len() == old(self).regions@.len(),
                0 <= i <= blocks@.len(),
            decreases blocks@.len() - i,
        {
            self.reclaim(blocks[i]);
            i = i + 1;
        }
        self.settle_counts();
        true
    }
}

} // verus!
