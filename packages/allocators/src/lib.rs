//! WebAssembly storage allocators over a shared arena state base.
//!
//! - [`arena`]: shared [`ArenaView`] snapshot, [`ArenaState`] trait, [`ArenaTable`] lazy
//!   per-arena initialization and capacity sync, and aligned slot sizing.
//! - [`slab`]: built-in 2 MiB cell slab allocator (`Slabs`).
//! - [`bands`]: dual-frontier two-band storage allocator (`Bands`).

pub mod arena;
pub mod bands;
pub mod slab;

pub use arena::{ArenaState, ArenaTable, ArenaView, aligned_size, demand_size};
pub use bands::Bands;
pub use slab::{COMPACTION_CELLS, SLAB, Slabs};
