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
pub(crate) use self::layout::{
    SwitchHostAttachment, group_numbers, layout, switch_host_attachments,
};
pub(crate) use self::load::{
    Backing, FIRST_GENERATION, Loaded, LoadedRank, Meeting, load_model_weights, load_ranks,
    load_ranks_with_hook,
};
pub(crate) use self::media::Placement;
pub(crate) use self::memory::fewest_units;
pub(crate) use self::model::{
    ModelRunner, beside, drafter_identity, graph_buckets, host_threads, members, read_checkpoint,
    standby,
};
pub(crate) use self::open::{
    Place, Placing, bind, capacities, open_ranks_with, served, spawn_with,
};
#[cfg(test)]
pub(crate) use self::open::{open_ranks, spawn};
pub(crate) use self::text::Keys;

#[cfg(test)]
pub(crate) mod tests;
