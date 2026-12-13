//! What a rank reports of its arena: the segments its region's memory is made of, and where each
//! unit's bytes lie for copies between processes.

use serde::{Deserialize, Serialize};

pub(crate) use crate::storage::exclusive::CacheSegment;

/// The exact segments a rank's arena is made of, and how many of the leading ones exist: a
/// relaunched rank of the same epoch, or a standby rank group's, lays its arena out alike and
/// takes them.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct CacheTable {
    pub segments: Vec<CacheSegment>,
    /// The segments `[0, held)` owned by this subregion; `[held..]` remain unallocated (used for
    /// capacity/quota budgeting in `fitting_segments`, `grow_segments`, and `whole`).
    pub held: u32,
    /// The leading segments `[0, mapped)` actually mapped in this subregion's VMM VA space in
    /// exact slot order. For dual-arena `Immutable` (`kv_ro`), parked `free_slots` and
    /// `rw_slots`-borrowed handles reside in `[mapped, held)` and must never be granted into
    /// `BufferPool::segments`.
    pub mapped: u32,
}

/// What the ranks of one KV region hold of their arenas and have room for, every count of
/// segments from each arena's first: a grow has every rank hold the same segments, those before
/// one count between `fewest` and `reach` (`WeightBinding::grow_segments`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct SegmentReach {
    /// The fewest segments any rank holds; the head has granted no more than these.
    pub fewest: u32,
    /// The most segments any rank holds.
    pub most: u32,
    /// The fewest segments any rank holds once it created again the given-back segments its
    /// GPU's quota and its device have room for, never fewer than it holds.
    pub reach: u32,
}

impl SegmentReach {
    /// One rank's: it holds `held` segments and has room for `fits` more.
    pub(crate) fn of(held: u32, fits: u32) -> Self {
        Self {
            fewest: held,
            most: held,
            reach: held.saturating_add(fits),
        }
    }

    /// The reach of the ranks of `self` and of `other` together.
    pub(crate) fn join(self, other: Self) -> Self {
        Self {
            fewest: self.fewest.min(other.fewest),
            most: self.most.max(other.most),
            reach: self.reach.min(other.reach),
        }
    }
}

/// Authoritative dual-arena [`hlse_core::dual_pool::DualPool`] layout snapshot for one subregion
/// (`Immutable` or `Mutable`) used by switch reclaim, shrink, and sleep so callers always bound
/// mapped coordinates and return peer-borrowed handles before detaching.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct DualLayout {
    /// Buffer-pool region number of the opposite dual-arena subregion (`kv_rw` for `kv_ro` and
    /// vice versa).
    pub peer_region: u8,
    /// Currently mapped segments of this subregion (`ro_held` or `rw_held`).
    pub mapped: u32,
    /// Currently mapped segments of `peer_region`.
    pub peer_mapped: u32,
    /// Handles owned by this subregion currently borrowed and mapped inside `peer_region`.
    pub peer_borrowed: u32,
    /// Lowest mapped slot index inside `peer_region` holding a handle owned by this subregion, or
    /// `peer_mapped` when `peer_borrowed == 0`.
    pub peer_borrowed_floor: u32,
    /// Ascending mapped slot indices inside `peer_region` holding handles owned by this subregion,
    /// read directly from [`hlse_core::dual_pool::DualPool::relocation_plan`]. Empty when
    /// `peer_borrowed == 0`.
    #[serde(default)]
    pub peer_borrowed_slots: Vec<u32>,
    /// Verified `(src_slot, dst_slot)` alias pairs inside `peer_region` that
    /// `DualPoolInput::Relocate` establishes, read directly from
    /// [`hlse_core::dual_pool::DualPool::relocation_plan`].
    #[serde(default)]
    pub peer_relocation_aliases: Vec<(u32, u32)>,
    /// Handles owned by this subregion currently parked in `DualPool::free_slots`.
    pub parked_owned: u32,
    /// Handles owned by `peer_region` currently parked in `DualPool::free_slots`.
    pub peer_parked_owned: u32,
    /// Handles owned by `peer_region` currently borrowed at the tail of this subregion.
    pub borrowed_tail: u32,
    /// Total handles owned by this subregion across mapped and parked slots.
    pub owned: u32,
    /// Units per physical segment.
    pub seg_units: u32,
}

impl DualLayout {
    /// Returns the smallest `keep_owned` count at or above `from` that `DualPool::detach` can
    /// accept without shrinking mapped slots below `bounded_mapped` or dropping `peer_borrowed`
    /// handles (`NoUnboundedDetach` + `MutablePeerPreserved`).
    pub(crate) fn safe_keep_owned(&self, from: u32, bounded_mapped: u32) -> u32 {
        let shrink_mapped_budget = self
            .mapped
            .saturating_sub(bounded_mapped)
            .saturating_sub(self.borrowed_tail);
        let max_releasable = self.parked_owned.saturating_add(shrink_mapped_budget);
        let safe_keep = self.owned.saturating_sub(max_releasable);
        from.max(safe_keep).max(self.peer_borrowed)
    }

    /// Borrowed slot indices in `peer_region` (ascending), straight from `DualPool::relocation_plan`.
    pub(crate) fn borrowed_slots(&self) -> &[u32] {
        &self.peer_borrowed_slots
    }

    /// New mapped slot count of `peer_region` after relocating its own handles out of borrowed
    /// slots (`L' = peer_mapped - peer_borrowed`).
    pub(crate) fn peer_relocated_slots(&self) -> u32 {
        self.peer_mapped.saturating_sub(self.peer_borrowed)
    }

    /// Verified `(src_slot, dst_slot)` alias pairs in `peer_region` straight from
    /// [`hlse_core::dual_pool::DualPool::relocation_plan`].
    pub(crate) fn relocation_aliases(&self) -> &[(u32, u32)] {
        &self.peer_relocation_aliases
    }
}
