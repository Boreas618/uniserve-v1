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
pub(crate) use self::model::{
    ModelRunner, beside, drafter_identity, graph_buckets, host_threads, members, read_checkpoint,
    standby,
};
pub(crate) use self::open::{
    Place, Placing, bind, capacities, open_ranks, open_sanitizer_ranks, sanitizer_comparison,
    sanitizer_diagnostic_bytes, sanitizer_fixed_bytes, sanitizer_region_bytes, served, spawn,
};
pub(crate) use self::text::Keys;

/// The launch generation the sanitizer's ranks connect to the Storage Server under: one no engine
/// launch takes (the daemon numbers those from one), so the sanitizer's connections never stand
/// for a rank of the serving epoch.
pub(crate) const SANITIZER_ENGINE_ID: u64 = u64::MAX - 1;

/// One block of the sanitizer's active slots: its slot, its class, its position in the slot's
/// table of the class, and its pages in the sanitizer's `PoisonPool` arena, in the order a
/// placement states them.
pub(crate) type ProbeBlock = (u32, u8, u32, Vec<storage::runtime::Page>);

#[cfg(test)]
pub(crate) mod tests;
