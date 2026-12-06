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
pub(crate) use self::layout::{group_numbers, layout, switch_host_attachments};
pub(crate) use self::load::{
    Backing, FIRST_GENERATION, Loaded, LoadedRank, Meeting, Resolve, Resolved, load_model_weights,
    load_ranks,
};
pub(crate) use self::media::Placement;
pub(crate) use self::model::{
    ModelRunner, beside, drafter_identity, graph_buckets, host_threads, members, read_checkpoint,
    standby,
};
pub(crate) use self::open::{
    Place, Placing, bind, capacities, open_ranks, open_shadow_ranks, served, shadow_comparison,
    spawn,
};
pub(crate) use self::text::Keys;

/// The launch generation the sandbox's ranks connect to the Storage Server under: one no engine
/// launch takes (the daemon numbers those from one), so the sandbox's connections never stand
/// for a rank of the serving epoch.
pub(crate) const SHADOW_ENGINE_ID: u64 = u64::MAX - 1;

/// One block of the sandbox's probe slots: its slot, its class, its position in the slot's table
/// of the class, and its pages in the sandbox's arena, in the order a placement states them.
pub(crate) type ProbeBlock = (u32, u8, u32, Vec<storage::runtime::Page>);

/// The blocks the probe slots `1..=pages.len()` hold in a sandbox's arena of `layout`, and the
/// bytes of the region they take: slot `s` `pages[s - 1]` blocks of every appended context,
/// positions `0..pages[s - 1]`, and the live block (position 0) of every overwritten context.
/// Every page lies at a multiple of its alignment, the slots' blocks interleaved so a step that
/// read a slot's pages as if they were consecutive would read another slot's.
///
/// A recurrent state's checkpoints are positions no probe block names: a step that would write
/// one finds no page there and writes none.
pub(crate) fn probe_placement(
    layout: &crate::memory::pool::CacheLayout,
    pages: &[u32],
) -> (Vec<ProbeBlock>, u64) {
    let mut end = 0_u64;
    let mut place = |(bytes, align): (u64, u64)| {
        let offset = end.next_multiple_of(align.max(1));
        end = offset + bytes;
        storage::runtime::Page {
            arena: 0,
            offset,
            bytes,
        }
    };

    let mut blocks = Vec::new();
    for (class, _) in layout.appended() {
        let shape = layout.classes[usize::from(class)].pages();
        let furthest = pages.iter().copied().max().unwrap_or(0);
        for position in 0..furthest {
            for (slot, &taken) in (1..).zip(pages) {
                if position < taken {
                    let placed = shape.iter().map(|&page| place(page)).collect();
                    blocks.push((slot, class, position, placed));
                }
            }
        }
    }
    for (class, _) in layout.overwritten() {
        let shape = layout.classes[usize::from(class)].pages();
        for slot in (1..).take(pages.len()) {
            let placed = shape.iter().map(|&page| place(page)).collect();
            blocks.push((slot, class, 0, placed));
        }
    }
    (blocks, end)
}

#[cfg(test)]
pub(crate) mod tests;
