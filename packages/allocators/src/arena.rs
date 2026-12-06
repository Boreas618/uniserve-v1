//! Shared storage arena view and lazy per-arena state synchronization base.
//!
//! Every storage allocator in this crate mirrors the host's storage arenas lazily:
//!
//! 1. At the start of each [`hlse::allocator::Allocator`] call, [`ArenaTable::begin`] snapshots
//!    `hlse::allocator::arenas()` once (avoiding repeated module-boundary crossings per demand or
//!    page) and initializes or synchronizes every distinct arena named by the call so the fuel
//!    the host grants on first touch or resize is always spent immediately.
//! 2. On first mention of an arena, [`ArenaState::init`] receives its [`ArenaView`] together with
//!    the lazy batch iterator `hlse::allocator::held(arena)` of pages the host already holds.
//! 3. On subsequent calls, [`ArenaState::sync`] receives the updated [`ArenaView`] so allocators
//!    that track dynamic arena growth and shrinkage (such as [`crate::Slabs`]) stay aligned with
//!    the host's storage quota.

use hlse::allocator::{self, Arena, Demand, Page};

/// Borrowed snapshot of one storage arena as reported by the host at call start.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ArenaView<'a> {
    /// Arena index in the host's storage table.
    pub index: u32,
    /// Current byte capacity of the arena (`0` if the host does not report it).
    pub bytes: u64,
    /// Declared `(page_bytes, align)` pairs the host places in this arena.
    pub pages: &'a [(u64, u64)],
}

/// Per-arena storage layout managed by [`ArenaTable`].
pub trait ArenaState: Sized {
    /// Initializes storage state for `view` from the pages the host already holds there
    /// (`hlse::allocator::held`), delivered in batches.
    fn init(view: ArenaView<'_>, held: impl IntoIterator<Item = Page>) -> Self;

    /// Synchronizes storage state when the host's reported [`ArenaView`] changes (for example,
    /// after arena capacity growth or shrinkage).
    fn sync(&mut self, _view: ArenaView<'_>) {}
}

/// Rounds `bytes` up to a whole multiple of `align.max(1)`.
pub fn aligned_size(bytes: u64, align: u64) -> u64 {
    let align = align.max(1);
    bytes.div_ceil(align) * align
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

    /// Builds an [`ArenaView`] from the cached host snapshot for `arena`.
    fn view(arenas: &[Arena], arena: u32) -> ArenaView<'_> {
        match arenas.iter().find(|known| known.index == arena) {
            Some(known) => ArenaView {
                index: arena,
                bytes: known.bytes,
                pages: known.pages.as_slice(),
            },
            None => ArenaView {
                index: arena,
                bytes: 0,
                pages: &[],
            },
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
    /// on first touch or synchronizing it against the current [`ArenaView`].
    pub fn get_mut(&mut self, arena: u32) -> &mut S {
        let index = match self.entries.iter().position(|(id, _)| *id == arena) {
            Some(index) => {
                let view = Self::view(&self.arenas, arena);
                self.entries[index].1.sync(view);
                index
            }
            None => {
                let view = Self::view(&self.arenas, arena);
                let state = S::init(view, allocator::held(arena));
                self.entries.push((arena, state));
                self.entries.len() - 1
            }
        };

        &mut self.entries[index].1
    }
}

#[cfg(test)]
mod tests {
    use hlse::allocator::Medium;
    use hlse_testing::Base;

    use super::*;

    #[derive(Debug)]
    struct Recorded {
        bytes: u64,
        declared_pages: usize,
        held_count: usize,
        sync_calls: usize,
    }

    impl ArenaState for Recorded {
        fn init(view: ArenaView<'_>, held: impl IntoIterator<Item = Page>) -> Self {
            Self {
                bytes: view.bytes,
                declared_pages: view.pages.len(),
                held_count: held.into_iter().count(),
                sync_calls: 0,
            }
        }

        fn sync(&mut self, view: ArenaView<'_>) {
            self.bytes = view.bytes;
            self.sync_calls += 1;
        }
    }

    #[test]
    fn arena_table_initializes_once_per_arena_and_syncs_capacity_changes() {
        let mut base = Base::default();
        base.arena(Arena {
            index: 0,
            medium: Medium::Device,
            bytes: 4 << 20,
            pages: vec![(4096, 256)],
        });
        base.hold(Page {
            arena: 0,
            offset: 0,
            bytes: 4096,
        });

        let mut table: ArenaTable<Recorded> = ArenaTable::new();
        assert!(table.get(0).is_none());

        base.run(|| {
            // Naming arena 0 twice in one call initializes it once and does not double-sync.
            table.begin([0, 0]);
        });
        let first = table.get(0).unwrap();
        assert_eq!(first.bytes, 4 << 20);
        assert_eq!(first.declared_pages, 1);
        assert_eq!(first.held_count, 1);
        assert_eq!(first.sync_calls, 0);

        // Resizing the host arena is picked up by the next `begin`.
        base.arena(Arena {
            index: 0,
            medium: Medium::Device,
            bytes: 8 << 20,
            pages: vec![(4096, 256)],
        });
        base.run(|| table.begin([0]));
        let resized = table.get(0).unwrap();
        assert_eq!(resized.bytes, 8 << 20);
        assert_eq!(resized.sync_calls, 1);
    }

    #[test]
    fn aligned_size_rounds_up_and_handles_zero_alignment() {
        assert_eq!(aligned_size(0, 256), 0);
        assert_eq!(aligned_size(1, 256), 256);
        assert_eq!(aligned_size(256, 256), 256);
        assert_eq!(aligned_size(257, 256), 512);
        assert_eq!(aligned_size(13, 0), 13);
    }
}
