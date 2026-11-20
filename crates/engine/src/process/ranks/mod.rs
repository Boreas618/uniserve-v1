//! Starting this process's ranks around the buffer-pool session.

mod layout;
mod load;
mod memory;
mod model;
mod open;
mod placement;
mod text;
mod video;

pub use self::layout::text_layout;
pub(crate) use self::layout::{group_numbers, keep_warm_slots, kept_regions, layout};
pub(crate) use self::load::{Backing, FIRST_GENERATION, LoadedRank, Meeting, Resolved, load_ranks};
pub(crate) use self::model::{ModelRunner, graph_buckets, placed_ranks, standby};
pub(crate) use self::open::{Place, bind, capacities, open_ranks, served, spawn};
pub(crate) use self::text::Keys;

#[cfg(test)]
pub(crate) mod tests;
