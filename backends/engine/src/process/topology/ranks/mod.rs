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
    Backing, Loaded, LoadedRank, Meeting, load_model_weights, load_ranks, load_ranks_with_hook,
};
pub(crate) use self::media::Placement;
pub(crate) use self::memory::fewest_units;
pub(crate) use self::model::{
    ModelRunner, beside, drafter_identity, graph_buckets, graph_buckets_with_modules, host_threads,
    member_order, members, read_checkpoint, standby,
};
pub(crate) use self::open::{
    Place, Placing, SpawnedWorkers, bind, capacities, open_ranks_with, served, spawn_workers,
};
#[cfg(test)]
pub(crate) use self::open::{open_ranks, spawn};

#[cfg(test)]
pub(crate) mod tests;

/// Sentinel message emitted when a rank aborts only because a sibling rank already failed.
pub(super) const SIBLING_ABORT_MSG: &str = "aborted after a sibling rank failed to open";

/// Summarizes per-rank failures into an O(1)-bounded error string suitable for a single daemon
/// control frame. Logs every failed rank's full error locally, prefers the first non-sibling
/// root cause, and appends only the count of remaining failed ranks rather than concatenating
/// every rank's full error message.
pub(super) fn summarize_rank_failures(phase: &str, failures: &[(u32, String)]) -> Option<String> {
    if failures.is_empty() {
        return None;
    }
    for (rank, error) in failures {
        tracing::warn!(phase, rank, error = %error, "rank failed");
    }
    let is_secondary =
        |error: &str| error.contains(SIBLING_ABORT_MSG) || error.contains("host group aborted");
    let (rank, primary) = failures
        .iter()
        .find(|(_, error)| !is_secondary(error))
        .unwrap_or(&failures[0]);
    let others = failures.len() - 1;
    if others == 0 {
        Some(format!("{phase}: rank {rank}: {primary}"))
    } else {
        Some(format!(
            "{phase}: rank {rank}: {primary} (+ {others} other failed rank(s))"
        ))
    }
}
