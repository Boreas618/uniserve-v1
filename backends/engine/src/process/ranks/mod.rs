//! Starting this process's ranks around the buffer-pool session.

mod layout;
mod load;
mod memory;
mod model;
mod open;
mod split;
mod text;

pub use self::layout::text_layout;
pub(crate) use self::layout::{group_numbers, layout};
pub(crate) use self::load::{
    Backing, FIRST_GENERATION, LoadedRank, Meeting, Resolved, group_over, load_ranks, meetings,
    meta_owners, step_barriers,
};
pub(crate) use self::memory::fewest_units;
pub(crate) use self::model::{ModelRunner, graph_buckets, placed_ranks, standby};
pub(crate) use self::open::{Place, bind, capacities, open_ranks, served, spawn};
pub(crate) use self::text::{Keys, encoder_class, keys, profile};

#[cfg(test)]
pub(crate) mod tests;
