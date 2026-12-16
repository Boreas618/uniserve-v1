//! The epoch's jobs: the drain that ends an epoch's serving beside the
//! epoch that serves next, the release of the KV planes' segments a drain to another layout gives
//! back, the growth of the regions into memory the quota frees, and the promotion that opens
//! admission.
//!
//! A drain to an epoch of another layout gives the device memory back as its requests end: each
//! scheduler shrinks its device regions by `Resize` and reports each shrink (`Output::Shrunk`);
//! the engine then releases the segments of the KV planes the region no longer covers
//! ([`release`]) on every rank of the region, its peers' included, and reports the release to its
//! daemon once per host the ranks lie on ([`by_host`]); the daemon has the scheduler node of each
//! engine of the other epoch with ranks on that host grow into it on every rank it holds
//! ([`grow`]). Memory moves between the epochs' regions one segment at a time, and only through
//! the GPU's quota.
//!
//! The session's layout states which memory each region is: the head's view of it
//! ([`StorageClient::session`]) is where these jobs read a region's name, its reserved units,
//! the units it serves, its segment table and the worker groups whose ranks map it. A region of
//! the KV planes serves the epoch's capacity, within the numbering the buffer pool holds for it:
//! an epoch of the same layout shares the regions of the epoch it succeeds, which keep the
//! serving epoch's sizes through the target's start, and resizes them to its own capacity when
//! it is promoted ([`promote`]). A promotion of the epoch it succeeds, at a rollback, resizes them
//! to that epoch's sizes again, within the segments its own ranks map: the target's segments past
//! them leave the region, and the space once the target's storage is gone. An update abandoned
//! before its switch resizes nothing. A model that keeps a recurrent state keeps its state blocks
//! in the KV region beside its pages, so every job names a KV region whose memory the ranks
//! change.

mod demand;
mod dual_arena;
mod growth;
mod lifecycle;
mod rpc;

pub(crate) use demand::answer_demand;
#[cfg(test)]
pub(super) use dual_arena::dual_pair_sessions;
pub(crate) use dual_arena::{
    ExpandRequest, dual_immutable_regions, dual_mutable_regions, expand_arena,
    expand_arena_with_fence, region_segment_table, release_overflow_dual_rw,
    release_parked_dual_segments,
};
pub(super) use dual_arena::{
    PeerReturnOptions, PeerReturnTarget, PeerTailReturn, TailWait, return_peer_borrowed_tail,
};

pub(crate) use growth::{
    create_fitting, grow_round, settle_warm, state_growth, sync_mapped_tables,
};
#[cfg(test)]
pub(super) use growth::{grant_held, grant_held_with_blocked, grow_regions, is_unit_already_held};
pub(super) use growth::{withdraw_from, withdraw_from_reclaim};

pub(crate) use lifecycle::{
    Opening, Transfers, by_host, drain, drain_for, end_transfers, open_transfers, promote,
    ready_promotion, release, trim_unheld_kv_tail,
};

#[cfg(test)]
pub(super) use rpc::unshared_kv_units;
pub(super) use rpc::{
    ask, ask_resizes, bounded_mapped_segments, every, groups_of, min_live_segments, receive,
    resume, scheduler_of, segments_covering, session, stopped,
};
pub(in crate::process) use rpc::{ask_resizes_for, kv_regions, reached};
pub(crate) use rpc::{at_boundary, at_halt};

#[cfg(test)]
mod tests;
