//! WebAssembly storage allocators over the shared SDK arena state base (`hlse::allocator::arena`).
//!
//! - [`arena`]: re-exported [`ArenaState`], [`ArenaTable`], and aligned slot sizing from `hlse`.
//! - [`slab`]: WebAssembly registration for the built-in cell slab allocator (`hlse::allocator::slab::Slabs`).
//! - [`bands`]: dual-frontier two-band storage allocator (`Bands`).

pub use hlse::allocator::arena;
pub mod bands;
pub mod slab;

pub use arena::{ArenaState, ArenaTable, aligned_size, demand_size};
pub use bands::Bands;
pub use slab::Slabs;

#[cfg(test)]
mod tests {
    use hlse::allocator::{Arena, Medium, Page};
    use hlse_testing::Base;

    use super::{ArenaState, ArenaTable};

    #[derive(Debug)]
    struct Recorded {
        bytes: u64,
        declared_pages: usize,
        held_count: usize,
        sync_calls: usize,
    }

    impl ArenaState for Recorded {
        fn init(
            _arena: u32,
            bytes: u64,
            pages: &[(u64, u64)],
            _granularity: u64,
            held: impl IntoIterator<Item = Page>,
        ) -> Self {
            Self {
                bytes,
                declared_pages: pages.len(),
                held_count: held.into_iter().count(),
                sync_calls: 0,
            }
        }

        fn sync(&mut self, bytes: u64, _pages: &[(u64, u64)], _granularity: u64) {
            self.bytes = bytes;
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
            granularity: 2 << 20,
            fenced: Vec::new(),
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
            granularity: 2 << 20,
            fenced: Vec::new(),
        });
        base.run(|| table.begin([0]));
        let resized = table.get(0).unwrap();
        assert_eq!(resized.bytes, 8 << 20);
        assert_eq!(resized.sync_calls, 1);
    }
}
