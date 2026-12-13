//! Shared storage arena state synchronization base.
//!
//! Every storage allocator in this crate mirrors the host's storage arenas lazily (in WebAssembly)
//! or directly (in native Rust):
//!
//! 1. At the start of each [`hlse::allocator::Allocator`] call, [`ArenaTable::begin`] snapshots
//!    `hlse::allocator::arenas()` once (avoiding repeated module-boundary crossings per demand or
//!    page) and initializes or synchronizes every distinct arena named by the call so the fuel
//!    the host grants on first touch or resize is always spent immediately.
//! 2. On first mention of an arena, [`ArenaState::init`] receives its `(arena, bytes, pages,
//!    granularity)` descriptor fields together with the lazy batch iterator
//!    `hlse::allocator::held(arena)` of pages the host already holds.
//! 3. On subsequent calls, [`ArenaState::sync`] receives the updated byte capacity so allocators
//!    that track dynamic arena growth and shrinkage (such as [`super::slab::Slabs`]) stay aligned with
//!    the host's storage quota.

use hlse::allocator::{self, Arena, Demand, Page};

/// Per-arena storage layout managed by [`ArenaTable`].
pub trait ArenaState: Sized {
    /// Initializes storage state for `arena` of `bytes` capacity, declared `(page_bytes, align)`
    /// pairs `pages`, and host-reported backing allocation `granularity` (`0` when unspecified),
    /// seeded from the pages the host already holds (`hlse::allocator::held`).
    fn init(
        arena: u32,
        bytes: u64,
        pages: &[(u64, u64)],
        granularity: u64,
        held: impl IntoIterator<Item = Page>,
    ) -> Self;

    /// Synchronizes storage state when the host's arena descriptor updates (for example,
    /// after arena capacity growth/shrinkage or when `pages`/`granularity` first arrive).
    fn sync(&mut self, _bytes: u64, _pages: &[(u64, u64)], _granularity: u64) {}

    /// Updates byte intervals `[start, end)` within this arena where no new page may be placed
    /// (hole fences). Default no-op for allocators without hole-fence tracking.
    fn set_fenced(&mut self, _fenced: &[(u64, u64)]) {}
}

/// Rounds `bytes` up to a whole multiple of `align.max(1)`, saturating at `u64::MAX`.
pub fn aligned_size(bytes: u64, align: u64) -> u64 {
    let align = u128::from(align.max(1));
    let rounded = u128::from(bytes).div_ceil(align) * align;
    u64::try_from(rounded).unwrap_or(u64::MAX)
}

/// Rounds a [`Demand`]'s byte size up to its required alignment.
pub fn demand_size(demand: &Demand) -> u64 {
    aligned_size(demand.bytes, demand.align)
}

/// Per-arena state table with once-per-call host snapshot caching and lazy `held` adoption.
#[derive(Debug)]
pub struct ArenaTable<S> {
    /// Host storage arenas snapshotted at the start of the current call.
    arenas: Vec<Arena>,
    /// Per-arena states indexed by linear scan (a host exposes only a handful of arenas).
    entries: Vec<(u32, S)>,
}

impl<S> Default for ArenaTable<S> {
    fn default() -> Self {
        Self::new()
    }
}

impl<S> ArenaTable<S> {
    /// Creates an empty arena table with no initialized arenas.
    pub fn new() -> Self {
        Self {
            arenas: Vec::new(),
            entries: Vec::new(),
        }
    }

    /// Looks up an already-initialized arena state without initializing or resizing it.
    pub fn get(&self, arena: u32) -> Option<&S> {
        self.entries
            .iter()
            .find(|(index, _)| *index == arena)
            .map(|(_, state)| state)
    }

    /// Iterates mutably over all initialized arena states in initialization order.
    pub fn iter_mut(&mut self) -> impl Iterator<Item = &mut S> {
        self.entries.iter_mut().map(|(_, state)| state)
    }

    /// Replaces the host arena descriptor list directly (native mode, without calling host imports).
    pub fn set_arenas(&mut self, arenas: Vec<Arena>) {
        self.arenas = arenas;
    }

    /// Returns the currently known arena descriptors.
    pub fn arenas(&self) -> &[Arena] {
        &self.arenas
    }

    /// Returns the declared `(page_bytes, align)` pairs of `arena`.
    pub fn pages_of(&self, arena: u32) -> &[(u64, u64)] {
        self.arenas
            .iter()
            .find(|known| known.index == arena)
            .map_or(&[], |known| known.pages.as_slice())
    }

    /// Returns the currently stated byte capacity of `arena`.
    pub fn bytes_of(&self, arena: u32) -> u64 {
        self.arenas
            .iter()
            .find(|known| known.index == arena)
            .map_or(0, |known| known.bytes)
    }

    /// Extracts `(bytes, pages, granularity, fenced)` from the cached host snapshot for `arena`.
    #[allow(clippy::type_complexity)]
    fn descriptor(arenas: &[Arena], arena: u32) -> (u64, &[(u64, u64)], u64, &[(u64, u64)]) {
        match arenas.iter().find(|known| known.index == arena) {
            Some(known) => (
                known.bytes,
                known.pages.as_slice(),
                known.granularity,
                known.fenced.as_slice(),
            ),
            None => (0, &[], 0, &[]),
        }
    }
}

impl<S: ArenaState> ArenaTable<S> {
    /// Refreshes the host arena snapshot once and initializes or synchronizes each distinct arena
    /// named in `named`.
    pub fn begin(&mut self, named: impl IntoIterator<Item = u32>) {
        self.arenas = allocator::arenas();

        // A call typically names a few arenas across many demands or pages.
        let mut synced: Vec<u32> = Vec::new();
        for arena in named {
            if !synced.contains(&arena) {
                synced.push(arena);
                let _ = self.get_mut(arena);
            }
        }
    }

    /// Initializes or synchronizes every arena present in the current host snapshot so bound
    /// changes take effect even on calls that name no demands (such as periodic `migrate(&[])`).
    pub fn sync_all(&mut self) {
        for index in 0..self.arenas.len() {
            let arena = self.arenas[index].index;
            let _ = self.get_mut(arena);
        }
    }

    /// Returns mutable access to `arena`'s state, initializing it lazily from `allocator::held`
    /// on first touch or synchronizing it against the current arena capacity.
    pub fn get_mut(&mut self, arena: u32) -> &mut S {
        let index = match self.entries.iter().position(|(id, _)| *id == arena) {
            Some(index) => {
                let (bytes, pages, granularity, fenced) = Self::descriptor(&self.arenas, arena);
                self.entries[index].1.sync(bytes, pages, granularity);
                self.entries[index].1.set_fenced(fenced);
                index
            }
            None => {
                let (bytes, pages, granularity, fenced) = Self::descriptor(&self.arenas, arena);
                let mut state = S::init(arena, bytes, pages, granularity, allocator::held(arena));
                state.set_fenced(fenced);
                self.entries.push((arena, state));
                self.entries.len() - 1
            }
        };

        &mut self.entries[index].1
    }

    /// Updates `arena`'s stated byte capacity directly (native mode) and synchronizes its state
    /// if already initialized.
    pub fn update_arena_bytes(&mut self, arena: u32, bytes: u64) {
        if let Some(known) = self.arenas.iter_mut().find(|known| known.index == arena) {
            known.bytes = bytes;
        }
        if let Some(index) = self.entries.iter().position(|(id, _)| *id == arena) {
            let (bytes, pages, granularity, fenced) = Self::descriptor(&self.arenas, arena);
            self.entries[index].1.sync(bytes, pages, granularity);
            self.entries[index].1.set_fenced(fenced);
        }
    }

    /// Updates `arena`'s fenced byte intervals directly (native mode) and synchronizes its state
    /// if already initialized.
    pub fn update_arena_fenced(&mut self, arena: u32, fenced: Vec<(u64, u64)>) {
        if let Some(known) = self.arenas.iter_mut().find(|known| known.index == arena) {
            known.fenced = fenced;
        }
        if let Some(index) = self.entries.iter().position(|(id, _)| *id == arena) {
            let (_, _, _, fenced) = Self::descriptor(&self.arenas, arena);
            self.entries[index].1.set_fenced(fenced);
        }
    }

    /// Replaces `arena`'s state from an authoritative `held` snapshot directly (native mode,
    /// without invoking WebAssembly host imports).
    pub fn replace_held(&mut self, arena: u32, held: impl IntoIterator<Item = Page>) {
        let (bytes, pages, granularity, fenced) = Self::descriptor(&self.arenas, arena);
        let mut state = S::init(arena, bytes, pages, granularity, held);
        state.set_fenced(fenced);
        if let Some(index) = self.entries.iter().position(|(id, _)| *id == arena) {
            self.entries[index].1 = state;
        } else {
            self.entries.push((arena, state));
        }
    }

    /// Returns mutable access to `arena`'s state in native mode, initializing an empty state from
    /// the local arena table without invoking WebAssembly host imports.
    pub fn get_native_mut(&mut self, arena: u32) -> &mut S {
        let index = match self.entries.iter().position(|(id, _)| *id == arena) {
            Some(index) => {
                let (bytes, pages, granularity, fenced) = Self::descriptor(&self.arenas, arena);
                self.entries[index].1.sync(bytes, pages, granularity);
                self.entries[index].1.set_fenced(fenced);
                index
            }
            None => {
                let (bytes, pages, granularity, fenced) = Self::descriptor(&self.arenas, arena);
                let mut state = S::init(arena, bytes, pages, granularity, std::iter::empty());
                state.set_fenced(fenced);
                self.entries.push((arena, state));
                self.entries.len() - 1
            }
        };
        &mut self.entries[index].1
    }
}

#[cfg(test)]
mod tests {
    use super::aligned_size;

    #[test]
    fn aligned_size_rounds_up_and_handles_zero_alignment() {
        assert_eq!(aligned_size(0, 256), 0);
        assert_eq!(aligned_size(1, 256), 256);
        assert_eq!(aligned_size(256, 256), 256);
        assert_eq!(aligned_size(257, 256), 512);
        assert_eq!(aligned_size(13, 0), 13);
    }
}
