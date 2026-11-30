//! Starting this process's ranks around the buffer-pool session.

mod blocks;
mod layout;
mod load;
mod media;
mod member;
mod memory;
mod model;
mod open;
mod text;

pub(crate) use self::blocks::Partitioning;
pub use self::layout::text_layout;
pub(crate) use self::layout::{group_numbers, layout};
pub(crate) use self::load::{
    Backing, FIRST_GENERATION, LeadGuard, Loaded, LoadedRank, Meeting, ProfileRole, ProfileShare,
    Resolve, Resolved, is_symmetric_tp, load_model_weights, load_ranks,
};
pub(crate) use self::media::Placement;
pub(crate) use self::model::{ModelRunner, graph_buckets, members, read_checkpoint, standby};
pub(crate) use self::open::{
    Place, Placing, bind, capacities, open_ranks, open_shadow_ranks, served, spawn,
};
pub(crate) use self::text::Keys;

/// The rule a rank's arena takes its cache element type by, which the package profile tests
/// apply to the released packages' declarations.
#[cfg(test)]
pub(crate) use self::memory::stored_types;

#[cfg(test)]
pub(crate) mod tests;
