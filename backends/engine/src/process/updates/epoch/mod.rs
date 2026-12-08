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

use std::collections::{BTreeSet, HashMap};
use std::sync::{Condvar, Mutex};
use std::time::{Duration, Instant};

use crate::storage::pool::info::CacheTable;
use anyhow::{Context as _, Result, anyhow, bail};
use crossbeam_channel::{Receiver, Sender};
use proto::config::ParallelConfig;
use proto::request::MigrationCause;
use service::lock;
use storage::Segment;
use storage::runtime::{GroupId, Medium, Open, Opened, Segments};

use crate::process::topology::binding::{Released, WeightBinding};
use crate::scheduler::{self, Message};
use crate::storage::client::StorageClient;

/// Starts the drain of every scheduler: each admits nothing
/// new from here on, ends its waiting requests as migratable at once and its running ones by
/// themselves or at `deadline`; with no deadline (a complete drain, before an epoch that processes
/// requests otherwise) it runs every request it holds to its end, admitting the queued ones in
/// their turn. With `shrink` it gives its device regions back as they end.
/// Returns each scheduler's reply, in the schedulers' order, which arrives once it holds no
/// request (and with `shrink`, once its regions responded to their last `Resize`); a drained
/// scheduler then forms no batch until it is resumed ([`promote`]).
///
/// The replies are the caller's to wait for: a request ends only once the daemon acknowledged
/// its last tokens, which reach the daemon through the control thread.
///
/// # Errors
///
/// When a scheduler has stopped.
pub(crate) fn drain(
    schedulers: &[Sender<Message>],
    deadline: Option<Instant>,
    shrink: bool,
    lend: bool,
) -> Result<Vec<Receiver<()>>> {
    drain_for(MigrationCause::Drain, schedulers, deadline, shrink, lend)
}

/// [`drain`] for `cause`: the requests that leave by the deadline are migratable for it. With
/// `lend`, a request still running at the deadline leaves with a lend of its positions, for the
/// KV cache's lease (`Message::Drain`).
pub(crate) fn drain_for(
    cause: MigrationCause,
    schedulers: &[Sender<Message>],
    deadline: Option<Instant>,
    shrink: bool,
    lend: bool,
) -> Result<Vec<Receiver<()>>> {
    let mut replies = Vec::with_capacity(schedulers.len());
    for (index, inbox) in schedulers.iter().enumerate() {
        let (reply, replied) = crossbeam_channel::bounded(1);
        inbox
            .send(Message::Drain(cause, deadline, shrink, lend, reply))
            .map_err(|_| stopped(index))?;
        replies.push(replied);
    }
    Ok(replies)
}

/// Releases what a shrink of device region `region` to `units` units gave back
/// (`Output::Shrunk`): the head withdraws the segments of the KV planes the region no longer
/// covers, the last first, and the ranks of the worker groups that map the region release them,
/// here and on the peers. Returns, for this process (`None`) and each peer that holds such
/// ranks (by its first rank), the CUDA ordinals of the devices whose ranks gave segments back,
/// and the bytes released on each, which the daemon is told per host (`Shrunk`, [`by_host`]);
/// no process and no byte when nothing was released.
///
/// A shrink to `units` gives back the region's units from `reserved + units` on, so a segment
/// none of whose units past the reserved ones lies below `reserved + units` holds none of the
/// region's once nothing holds a block there. A held block keeps its units in the region until
/// it is let go: the Storage Server then refuses that segment's withdrawal, and it and the
/// segments below it stay for a later shrink.
///
/// # Errors
///
/// A region the session does not state, or a rank's failure to release what the head withdrew.
pub(crate) fn release(
    schedulers: &[Sender<Message>],
    head: &Mutex<StorageClient>,
    binding: &WeightBinding,
    region: u8,
    units: u32,
) -> Result<(Released, u64)> {
    let (index, unsegmented, reserved, part_bytes, groups, mut table) = {
        let head = lock(head);
        let (open, opened) = session(&head)?;
        let index = index_of(opened, region)?;
        let stated = open
            .regions
            .get(index)
            .context("the session states no such region")?;
        let unsegmented = dual_mutable_regions(open).contains(&index);
        let groups = groups_of(open, index);
        let table = region_segment_table(open, opened, binding, index, region, &groups)?;
        (
            index,
            unsegmented,
            stated.reserved,
            stated.part_bytes,
            groups,
            table,
        )
    };

    let bounded_mapped = crate::process::updates::operations::reclaim::bounded_mapped_segments(
        &table, reserved, units,
    );

    let mut dual_info: Option<crate::storage::pool::info::DualReclaimInfo> = None;
    let mut owned_before_dual: Option<(u32, u32)> = None;
    if let Some(mut info) = binding.dual_reclaim_info(&groups, region)? {
        if info.peer_borrowed > 0 && info.seg_units > 0 {
            if !unsegmented {
                // Segmented `Immutable` (`kv_ro`): under `ExpandSingleSession`, withdraw already-
                // unmapped tail segments past `info.mapped` and atomically transfer ownership to
                // `Mutable` (`Rehome`) so `kv_ro` releases without starving `kv_rw`.
                let (ro_name, ro_sched) = {
                    let head = lock(head);
                    let (open, opened) = session(&head)?;
                    let name = open
                        .regions
                        .get(index)
                        .map(|r| r.name.clone())
                        .unwrap_or_default();
                    (name, scheduler_of(open, opened, region).ok())
                };
                let single_session = {
                    let head = lock(head);
                    head.server_region_state(&ro_name)
                        .ok()
                        .and_then(|(_, _, sessions)| sessions)
                        .is_some_and(|sessions| sessions <= 1)
                };
                if single_session {
                    if let Some(inbox) = ro_sched.and_then(|s| schedulers.get(s)) {
                        let mapped_usable = info
                            .mapped
                            .saturating_mul(info.seg_units)
                            .saturating_sub(reserved);
                        let (tx, rx) = crossbeam_channel::bounded(1);
                        if inbox
                            .send(Message::Resize(region, mapped_usable, tx))
                            .is_ok()
                        {
                            let _ = rx.recv();
                        }
                    }
                    let (w_from, w_res) =
                        withdraw_from(&mut lock(head), index, info.mapped as usize);
                    if w_res.is_ok() && w_from <= info.mapped as usize {
                        let _ = binding.rehome_dual_segments(&groups, info.peer_region)?;
                        binding.place_peers(&mut lock(head), Some(&groups))?;
                        if let Some(updated) = binding.dual_reclaim_info(&groups, region)? {
                            info = updated;
                        }
                        let head = lock(head);
                        let (open, opened) = session(&head)?;
                        table =
                            region_segment_table(open, opened, binding, index, region, &groups)?;
                    }
                }
                if info.peer_borrowed > 0 {
                    tracing::info!(
                        region,
                        units,
                        peer_region = info.peer_region,
                        peer_borrowed = info.peer_borrowed,
                        "deferring dual-arena segment withdrawal while peer subregion still borrows handles"
                    );
                    return Ok((Vec::new(), 0));
                }
            } else {
                // Unsegmented `Mutable` (`kv_rw`): first non-preemptively park any unheld borrowed
                // `Mutable` tail from retained `kv_ro` (`info.peer_region`) into `free_slots`,
                // then proceed into `DualPool::detach(Mutable)` (which releases `free_slots` +
                // unborrowed `rw_slots` tail while keeping any still-pinned `ro_slots` intact).
                let (peer_sched, peer_reserved) = {
                    let head = lock(head);
                    let (open, opened) = session(&head)?;
                    let sched = scheduler_of(open, opened, info.peer_region).ok();
                    let res = index_of(opened, info.peer_region)
                        .ok()
                        .and_then(|idx| open.regions.get(idx))
                        .map_or(0, |r| r.reserved);
                    (sched, res)
                };
                let target_peer_segs = info.peer_borrowed_floor.min(info.peer_mapped);
                if target_peer_segs < info.peer_mapped
                    && let Some(peer_inbox) = peer_sched.and_then(|s| schedulers.get(s))
                {
                    let target_peer_units = target_peer_segs
                        .saturating_mul(info.seg_units)
                        .saturating_sub(peer_reserved);
                    let (bound_tx, bound_rx) = crossbeam_channel::bounded(1);
                    if peer_inbox
                        .send(Message::Bound(
                            info.peer_region,
                            target_peer_units,
                            Instant::now() + Duration::from_millis(50),
                            false,
                            bound_tx,
                        ))
                        .is_ok()
                        && let Ok(bounded) = bound_rx.recv()
                    {
                        let kept_peer_units = match bounded {
                            scheduler::Bounded::Reached(u)
                            | scheduler::Bounded::Held { units: u, .. }
                            | scheduler::Bounded::Ended(u) => u.saturating_add(peer_reserved),
                            scheduler::Bounded::Unkept { .. } => {
                                info.peer_mapped.saturating_mul(info.seg_units)
                            }
                        };
                        let kept_peer_segs = kept_peer_units
                            .div_ceil(info.seg_units)
                            .max(target_peer_segs)
                            .min(info.peer_mapped);
                        let parkable_peer = info.peer_mapped.saturating_sub(kept_peer_segs);
                        if parkable_peer > 0 {
                            let _ = binding.park_dual_segments(
                                &groups,
                                info.peer_region,
                                parkable_peer,
                            )?;
                            binding.place_peers(&mut lock(head), Some(&groups))?;
                            if let Some(updated) = binding.dual_reclaim_info(&groups, region)? {
                                info = updated;
                            }
                        }
                    }
                }
            }
        }
        owned_before_dual = Some((info.owned, info.seg_units));
        // Park any borrowed peer tail above `bounded_mapped` into `DualPool::free_slots` so the
        // peer subregion can detach without holes and `Detach` never needs to cross
        // `bounded_mapped` when parking a borrowed tail longer than `mapped - bounded_mapped`.
        if info.borrowed_tail > 0 && bounded_mapped < info.mapped {
            let parkable = info
                .mapped
                .saturating_sub(bounded_mapped)
                .min(info.borrowed_tail);
            if parkable > 0 && (unsegmented || (bounded_mapped as usize) >= table.len()) {
                binding.park_dual_segments(&groups, region, parkable)?;
                binding.place_peers(&mut lock(head), Some(&groups))?;
                if !unsegmented && (bounded_mapped as usize) >= table.len() {
                    return Ok((Vec::new(), 0));
                }
                if let Some(updated) = binding.dual_reclaim_info(&groups, region)? {
                    info = updated;
                }
            }
        }
        dual_info = Some(info);
    }

    let (from, mut released) = {
        let mut head = lock(head);
        let end = reserved.saturating_add(units);
        let first = table
            .iter()
            .position(|&(_, start, _)| start.max(reserved) >= end)
            .unwrap_or(table.len());

        let (from, withdrawn) = if unsegmented {
            (first, Ok(()))
        } else {
            withdraw_from(&mut head, index, first)
        };
        if let Err(refusal) = withdrawn {
            tracing::info!(
                region,
                units,
                %refusal,
                "a segment past the shrunk region still holds a unit of it, and stays"
            );
        }
        let released: u64 = table
            .iter()
            .skip(from)
            .map(|&(_, _, units)| u64::from(units))
            .sum();
        (from, released)
    };
    let from_u32 = u32::try_from(from).unwrap_or(u32::MAX);
    // For dual-arena subregions, clamp `keep_owned` to the exact conservation floor that keeps
    // mapped slots `>= bounded_mapped` even when `peer_borrowed > 0` (e.g., `kv_ro` still maps
    // borrowed `Mutable` handles during `Drain`) or `borrowed_tail > 0`, preventing
    // `DualPoolRule::UnboundedMappedSlot` refusals while releasing every unborrowed parked and
    // tail handle above `bounded_mapped`.
    let keep_owned = dual_info.map_or(from_u32, |info| {
        info.safe_keep_owned(from_u32, bounded_mapped)
    });
    let dual_has_releasable = dual_info.is_some_and(|info| keep_owned < info.owned);
    if dual_info.is_some() && !dual_has_releasable {
        return Ok((Vec::new(), 0));
    }
    if released == 0 && !dual_has_releasable {
        return Ok((Vec::new(), 0));
    }

    let devices = binding.release_segments_bounded(&groups, region, keep_owned, bounded_mapped)?;
    if let Some((owned_before, seg_units)) = owned_before_dual
        && let Some(after) = binding.dual_reclaim_info(&groups, region)?
    {
        released = u64::from(owned_before.saturating_sub(after.owned))
            .saturating_mul(u64::from(seg_units));
    }
    binding.place_peers(&mut lock(head), Some(&groups))?;
    Ok((devices, released.saturating_mul(part_bytes)))
}

/// The devices a release freed ([`release`]) by host, each host once, as the daemon is told them
/// (`Shrunk`, one per host): this process's on `here`, its host, and a peer's on the host
/// `parallel` places the peer's first rank on (the deployment numbers its ranks over its groups
/// in their order). A host where no released rank holds a device is left out: no quota there
/// changed.
pub(crate) fn by_host(
    parallel: &ParallelConfig,
    here: &str,
    released: Released,
) -> Vec<(String, Vec<u32>)> {
    let mut hosts: Vec<(String, Vec<u32>)> = Vec::new();
    for (first, devices) in released {
        if devices.is_empty() {
            continue;
        }
        let host = match first {
            None => here,
            Some(first) => {
                let placed = parallel
                    .worker_groups
                    .iter()
                    .flat_map(|group| &group.ranks)
                    .nth(usize::try_from(first).unwrap_or(usize::MAX));
                let Some(placed) = placed else {
                    tracing::warn!(first, "a peer's first rank is placed on no host");
                    continue;
                };
                placed.host.as_str()
            }
        };
        match hosts.iter_mut().find(|(known, _)| known == host) {
            Some((_, known)) => known.extend(devices),
            None => hosts.push((host.to_owned(), devices)),
        }
    }
    hosts
}

/// Grows the engine's regions into the memory its GPUs' quotas hold now (`Promote { grow }`,
/// `ResizeCache { Grow }`): the ranks of each region of the KV planes create as many of the
/// segments they gave back as their quotas and devices have room for, the head grants them, and
/// every scheduler resizes its regions to the units the session states of them ([`grow_regions`]),
/// which each reaches as far as its space's free ranges go. Returns each region's number with the
/// units it reached.
///
/// The regions grow in rounds, each creating at most twice the segments per region of the round
/// before, from one, and resizing the schedulers' regions after it, until a round creates none.
/// The driver creates a segment's parts one at a time (one allocation per column of each plane,
/// some 6,000 for a 64-segment region of a data-parallel rank of a 48-layer model, which take
/// seconds), and the ranks of one process create no faster at once than one after another, so a
/// grow that created each region whole before resizing any left every region without units
/// until the last was created: a promotion of an engine whose drain gave all its memory back, a
/// rollback's, admitted nothing for as long. Rounds give every region units within the first,
/// and double what each holds every round after, in as many rounds as the bits of its count.
///
/// # Errors
///
/// A rank's failure or refusal, the Storage Server's refusal of a grant, or a scheduler that
/// stopped.
///
/// Maximum segments per region created in one live grow round: [`SplitRestore::run`] creates
/// segments off worker threads in `<= 8`-segment serialized slices with `4 * dt` closed-loop
/// quiet windows, so 16-segment rounds (2 slices/rank) keep each `Lane::Serial` occupancy brief
/// while regrowing tens of GiB cleanly at <= 20% GPU/RM duty cycle.
pub(crate) const MAX_GROW_ROUND: u32 = 16;

/// Target byte batch per rank when [`precopy_beside`] grows an unshared cross-layout target arena
/// to cover exact `Completion::Owners` demand before pre-copy begins.
const PRECOPY_GROW_BATCH_BYTES: u64 = 512 << 20;

/// Queries each scheduler for exact live `kv_rw` occupancy plus queued import/shortage demand
/// (`TailState::running_reach` + `TailState::pending_demand`) and updates every rank's
/// `DualShell::rw_demand_segments` floor so `epoch::grow_round` allocates directly into `kv_rw`
/// before filling `kv_ro` whenever active requests or handoff imports need writable workspace.
fn sync_dual_rw_demand(
    schedulers: &[Sender<Message>],
    head: &Mutex<StorageClient>,
    binding: &WeightBinding,
) -> Result<()> {
    let pairs: Vec<(usize, u8, u32, Vec<GroupId>)> = {
        let head = lock(head);
        let (open, opened) = session(&head)?;
        dual_pairs(open, opened)
            .into_iter()
            .filter_map(|(sched, rw_num, _ro_num, groups)| {
                let rw_idx = index_of(opened, rw_num).ok()?;
                let stated = open.regions.get(rw_idx)?;
                Some((sched, rw_num, stated.limit, groups))
            })
            .collect()
    };
    for (sched, rw_num, limit_units, groups) in pairs {
        let Some((_, _, _, seg_units)) = binding.dual_pool_units(&groups, rw_num)? else {
            continue;
        };
        if seg_units == 0 {
            continue;
        }
        let Some(inbox) = schedulers.get(sched) else {
            continue;
        };
        let (tx, rx) = crossbeam_channel::bounded(1);
        if inbox
            .send(Message::InspectTail(rw_num, 0, Vec::new(), tx))
            .is_err()
        {
            continue;
        }
        let Ok(tail) = rx.recv() else {
            continue;
        };
        let total_segs = limit_units / seg_units;
        let used_units = tail.running_reach.max(tail.reach);
        let base_units = used_units.saturating_add(tail.pending_demand);
        let base_segs = base_units.div_ceil(seg_units);
        let demand_segs = if tail.pending_demand > 0 {
            base_segs.saturating_add(hlse_core::buffer_pool::expand::low_watermark_units(
                total_segs,
            ))
        } else {
            base_segs
        };
        binding.set_dual_rw_demand(&groups, rw_num, demand_segs)?;
    }
    Ok(())
}

/// Executes one incremental grow round of at most `round` segments per region: updates exact live
/// `kv_rw` demand first, creates fitting segments (`kv_rw` prioritized before `kv_ro`), maps any
/// newly parked `free_slots` handles back into their owning subregion (so `Grow` never hoards
/// thousands of unmapped zombie segments in `free_slots`), grants segmented regions, and resizes
/// schedulers. Returns `(created, reached)`.
pub(crate) fn grow_round(
    schedulers: &[Sender<Message>],
    head: &Mutex<StorageClient>,
    binding: &WeightBinding,
    round: u32,
    blocked_grants: &mut BTreeSet<usize>,
) -> Result<(usize, Vec<(u8, u32)>)> {
    // Re-evaluate contiguous segment grants fresh on each round so a transient `"is free or in a
    // region"` overlap while another session drains or shrinks never freezes `BufferPool::mapped`
    // for the rest of the engine's lifetime.
    blocked_grants.clear();
    sync_dual_rw_demand(schedulers, head, binding)?;
    let created =
        create_fitting_with_blocked(&mut lock(head), binding, None, Some(round), blocked_grants)?;
    if created > 0 {
        map_parked_owned_after_grow(head, binding, blocked_grants)?;
    }
    let reached = grow_regions(schedulers, head, binding)?;
    Ok((created, reached))
}

/// Maps any owner-matched handles parked in `DualPool::free_slots` back into their owning
/// subregion after a grow round (`kv_rw` unconditionally; `kv_ro` only under single-session
/// ownership per `ExpandSingleSession`), preventing `GrowRoundJob` from accumulating unmapped
/// parked handles across rounds when `mapped != owned`. Also re-grants any newly mapped
/// `Immutable`-owned segments to `BufferPool::segments[kv_ro]` so `BufferPool::mapped` stays
/// strictly in lockstep with `ro_mapped` before `grow_regions` resizes `kv_ro`.
fn map_parked_owned_after_grow(
    head: &Mutex<StorageClient>,
    binding: &WeightBinding,
    blocked_grants: &mut BTreeSet<usize>,
) -> Result<()> {
    let pairs: Vec<(usize, u8, u8, String, Vec<GroupId>)> = {
        let head = lock(head);
        let (open, opened) = session(&head)?;
        dual_pairs(open, opened)
            .into_iter()
            .filter_map(|(_, rw_num, ro_num, groups)| {
                let ro_idx = index_of(opened, ro_num).ok()?;
                let ro_name = open.regions.get(ro_idx)?.name.clone();
                Some((ro_idx, rw_num, ro_num, ro_name, groups))
            })
            .collect()
    };
    for (ro_idx, rw_num, ro_num, ro_name, groups) in pairs {
        let mut mapped_any = false;
        let mut mapped_ro = false;
        if let Some(rw_info) = binding.dual_reclaim_info(&groups, rw_num)?
            && rw_info.parked_owned > 0
        {
            let _ = binding.map_free_segments(&groups, rw_num, rw_info.parked_owned)?;
            mapped_any = true;
        }
        if let Some(ro_info) = binding.dual_reclaim_info(&groups, ro_num)?
            && ro_info.parked_owned > 0
        {
            let single_session = {
                let head = lock(head);
                head.server_region_state(&ro_name)
                    .ok()
                    .and_then(|(_, _, sessions)| sessions)
                    .is_some_and(|sessions| sessions <= 1)
            };
            if single_session {
                let _ = binding.map_free_segments(&groups, ro_num, ro_info.parked_owned)?;
                mapped_any = true;
                mapped_ro = true;
            }
        }
        if mapped_any {
            binding.place_peers(&mut lock(head), Some(&groups))?;
        }
        if mapped_ro {
            let tables = binding.segment_tables(&groups, ro_num)?;
            let _ = grant_held_with_blocked(&mut lock(head), ro_idx, &tables, blocked_grants)?;
        }
    }
    Ok(())
}

/// Immediately releases all completely unmapped `DualPool::free_slots` handles owned by this
/// engine's dual-arena subregions when `Drain { shrink: true }` begins (`unmap_ms = 0`, zero
/// effect on running requests), returning freed `(devices, bytes)` entries so the daemon can grow
/// the incoming engine immediately instead of waiting until the last draining request finishes.
pub(crate) fn release_parked_dual_segments(
    head: &Mutex<StorageClient>,
    binding: &WeightBinding,
) -> Result<Vec<(Released, u64)>> {
    let regions: Vec<(usize, u8, bool, String, u64, Vec<GroupId>)> = {
        let head = lock(head);
        let (open, opened) = session(&head)?;
        let dual_mut = dual_mutable_regions(open);
        dual_pairs(open, opened)
            .into_iter()
            .flat_map(|(_, rw_num, ro_num, groups)| {
                let mut entries = Vec::with_capacity(2);
                for region in [rw_num, ro_num] {
                    if let Ok(idx) = index_of(opened, region)
                        && let Some(stated) = open.regions.get(idx)
                    {
                        entries.push((
                            idx,
                            region,
                            dual_mut.contains(&idx),
                            stated.name.clone(),
                            stated.part_bytes,
                            groups.clone(),
                        ));
                    }
                }
                entries
            })
            .collect()
    };

    let mut freed = Vec::new();
    for (index, region, unsegmented, name, part_bytes, groups) in regions {
        let Some(info) = binding.dual_reclaim_info(&groups, region)? else {
            continue;
        };
        if info.parked_owned == 0 || info.seg_units == 0 {
            continue;
        }
        if !unsegmented {
            if info.peer_borrowed > 0 {
                continue;
            }
            let single_session = {
                let head = lock(head);
                head.server_region_state(&name)
                    .ok()
                    .and_then(|(_, _, sessions)| sessions)
                    .is_some_and(|sessions| sessions <= 1)
            };
            if !single_session {
                continue;
            }
        }
        let target_keep = info
            .owned
            .saturating_sub(info.parked_owned)
            .max(info.peer_borrowed);
        let keep_owned = info.safe_keep_owned(target_keep, info.mapped);
        if keep_owned >= info.owned {
            continue;
        }
        let actual_keep = if unsegmented {
            keep_owned
        } else {
            let (from, withdrawn) = withdraw_from(&mut lock(head), index, keep_owned as usize);
            if withdrawn.is_err() {
                continue;
            }
            let from_u32 = u32::try_from(from).unwrap_or(u32::MAX);
            info.safe_keep_owned(from_u32, info.mapped)
        };
        if actual_keep >= info.owned {
            continue;
        }
        let devices =
            binding.release_segments_bounded(&groups, region, actual_keep, info.mapped)?;
        let released_segs = binding
            .dual_reclaim_info(&groups, region)?
            .map_or(0, |after| info.owned.saturating_sub(after.owned));
        binding.place_peers(&mut lock(head), Some(&groups))?;
        let released_bytes = u64::from(released_segs)
            .saturating_mul(u64::from(info.seg_units))
            .saturating_mul(part_bytes);
        if released_bytes > 0 {
            tracing::info!(
                region,
                parked_released = released_segs,
                released_bytes,
                "released parked dual-arena segments immediately at drain start"
            );
            freed.push((devices, released_bytes));
        }
    }
    Ok(freed)
}

pub(crate) fn grow(
    schedulers: &[Sender<Message>],
    head: &Mutex<StorageClient>,
    binding: &WeightBinding,
) -> Result<Vec<(u8, u32)>> {
    // The regions below their numbering grow while the rounds run: a request they cannot hold
    // yet waits for them, and is decided once the grow ended ([`state_growth`]).
    state_growth(schedulers, head, binding, true)?;
    let grown = (|| -> Result<Vec<(u8, u32)>> {
        let mut round = 1_u32;
        let mut blocked_grants: BTreeSet<usize> = BTreeSet::new();
        loop {
            let (created, reached) =
                grow_round(schedulers, head, binding, round, &mut blocked_grants)?;
            if created == 0 {
                return Ok(reached);
            }
            round = round.saturating_mul(2).min(MAX_GROW_ROUND);
        }
    })();
    let stated = state_growth(schedulers, head, binding, false);
    let reached = grown?;
    stated?;
    Ok(reached)
}

/// States to each scheduler the growth its device KV regions have outstanding
/// (`Message::Growing`): a region whose segments hold fewer units than it serves (its stated
/// units within the numbering it shares) grows toward them while `growing` (a grow's rounds run),
/// or while memory the deployment's other epochs hold on a rank's GPU (`Room::elsewhere`) returns
/// to the quota as they drain, which a `Grow` then creates the region's segments in; any other
/// region has none, and a request it cannot hold ends. The units a region holds are those its
/// space's segment table covers past its reserved units, as the head keeps the table through its
/// grants and withdrawals: a target promoted with its first segments, or a region a release
/// shrank, holds fewer than it serves. The growth is finite and known, never a wait on time.
///
/// # Errors
///
/// A rank's failure to read its room, or a scheduler that stopped.
pub(crate) fn state_growth(
    schedulers: &[Sender<Message>],
    head: &Mutex<StorageClient>,
    binding: &WeightBinding,
    growing: bool,
) -> Result<()> {
    let regions: Vec<(usize, u8, u32, u32, Vec<GroupId>, bool)> = {
        let head = lock(head);
        let (open, opened) = session(&head)?;
        let pairs = dual_pairs(open, opened);
        kv_regions(open)
            .into_iter()
            .filter_map(|index| {
                let stated = open.regions.get(index)?;
                let &(number, _) = opened.regions.get(index)?;
                let scheduler = scheduler_of(open, opened, number).ok()?;
                // The units the region serves, as a promotion resizes it ([`grow_regions`]),
                // and the units its segments hold now. For a dual-arena `(kv_rw, kv_ro)` pair
                // sharing one physical pool, compare combined `ro + rw + free` mapped units
                // against the shared ceiling so a 100% full pool never reports false outstanding
                // growth.
                let numbered = stated.limit.saturating_sub(stated.reserved);
                let serves = stated.units.min(numbered);
                let is_dual = pairs
                    .iter()
                    .any(|&(_, rw, ro, _)| number == rw || number == ro);
                let fallback_held = if is_dual {
                    if let Some(&(_, rw_num, ro_num, _)) = pairs
                        .iter()
                        .find(|&&(_, rw, ro, _)| number == rw || number == ro)
                    {
                        let peer_num = if number == rw_num { ro_num } else { rw_num };
                        let own_held = mapped_units(stated.reserved, opened.segments.get(index));
                        let peer_held = index_of(opened, peer_num).ok().map_or(0, |peer_idx| {
                            let peer_reserved = open
                                .regions
                                .get(peer_idx)
                                .map_or(0, |region| region.reserved);
                            mapped_units(peer_reserved, opened.segments.get(peer_idx))
                        });
                        // On Meta device (no `dual_pool_units`), epoch-private `kv_rw` is
                        // unsegmented so `ro_mapped > 0` already accounts for the full pair.
                        if own_held == 0 && peer_held > 0 {
                            serves
                        } else {
                            own_held.saturating_add(peer_held)
                        }
                    } else {
                        mapped_units(stated.reserved, opened.segments.get(index))
                    }
                } else {
                    mapped_units(stated.reserved, opened.segments.get(index))
                };
                Some((
                    scheduler,
                    number,
                    fallback_held,
                    serves,
                    groups_of(open, index),
                    is_dual,
                ))
            })
            .collect()
    };

    for (scheduler, number, fallback_held, serves, groups, is_dual) in regions {
        let held = if is_dual
            && let Some((ro_units, rw_units, free_units, _)) =
                binding.dual_pool_units(&groups, number)?
        {
            ro_units.saturating_add(rw_units).saturating_add(free_units)
        } else {
            fallback_held
        };
        let outstanding = held < serves
            && (growing
                || binding
                    .device_rooms(&groups, number)?
                    .iter()
                    .any(|(_, room, _)| room.elsewhere > 0));
        let inbox = schedulers
            .get(scheduler)
            .ok_or_else(|| stopped(scheduler))?;
        inbox
            .send(Message::Growing(number, outstanding.then_some(serves)))
            .map_err(|_| stopped(scheduler))?;
    }
    Ok(())
}

/// The ranks' side of a grow ([`grow`]) and of a warm start: the ranks of each device region of
/// the KV planes create as many of the segments they gave back as their quotas and devices have
/// room for, every rank up to the same segment ([`WeightBinding::grow_segments`]), and the head
/// grants them. A start creates only its regions' fewest segments before its warm-up, so what it
/// creates here, once its graphs are instantiated and its warm processes reserved
/// ([`settle_warm`]), is the rest of its cache; a relaunch, which created none past the memory its
/// lost predecessor left, creates here what its quota holds past it once its warm process has
/// taken that predecessor's reservation over.
///
/// `arena` is the bytes a deployment states each rank's device arena takes
/// (`kv_cache_config.arena_bytes`) when a start creates its regions: such a region is created
/// whole, and refused, naming the stated bytes and the warm processes of this process's ranks, when a rank's quota cannot hold what
/// it gave back even as the epochs it starts beside drain (`Room::elsewhere`); what those epochs
/// hold now it grows into by `Grow` as they drain. `limit` caps the segments each region creates
/// past the most any of its ranks holds, a round of a grow's ([`grow`]); `None` creates every one
/// that fits. Returns the segments the
/// head granted, over every region.
///
/// # Errors
///
/// A stated arena the quota cannot hold, a rank's failure or refusal, or the Storage
/// Server's refusal of a grant.
pub(crate) fn create_fitting(
    head: &mut StorageClient,
    binding: &WeightBinding,
    arena: Option<u64>,
    limit: Option<u32>,
) -> Result<usize> {
    let mut blocked_grants = BTreeSet::new();
    create_fitting_with_blocked(head, binding, arena, limit, &mut blocked_grants)
}

fn create_fitting_with_blocked(
    head: &mut StorageClient,
    binding: &WeightBinding,
    arena: Option<u64>,
    limit: Option<u32>,
    blocked_grants: &mut BTreeSet<usize>,
) -> Result<usize> {
    /// Maximum immediate retries for an auto-sized (`arena.is_none()`) batch if concurrent GPU
    /// allocations shrink available quota between `fitting_segments` and `create_segments`.
    const QUOTA_RETRIES: usize = 2;
    /// Maximum retries with `TRANSIENT_BACKOFF` when an unsplit startup/wake grow
    /// (`limit.is_none()`) hits a transient Storage Server deferral caused by an active GPU
    /// measurement window (e.g., `TransferServer` retaining its CUDA primary context after its
    /// idle grace) or active derivation.
    const TRANSIENT_RETRIES: usize = 25;
    const TRANSIENT_BACKOFF: std::time::Duration = std::time::Duration::from_millis(200);

    let grow_with_retries = |groups: &[GroupId],
                             number: u8,
                             name: &str,
                             batch_limit: Option<u32>|
     -> Result<
        Option<Vec<Option<crate::storage::pool::info::CacheTable>>>,
    > {
        let mut quota_attempt = 0;
        let mut transient_attempt = 0;
        loop {
            match binding.grow_segments(groups, number, batch_limit) {
                Ok(tables) => return Ok(tables),
                Err(error)
                    if limit.is_none()
                        && transient_attempt < TRANSIENT_RETRIES
                        && is_transient_deferral(&error) =>
                {
                    transient_attempt += 1;
                    tracing::info!(
                        region = %name,
                        attempt = transient_attempt,
                        %error,
                        "waiting for transient GPU measurement window or derivation before retrying grow"
                    );
                    std::thread::sleep(TRANSIENT_BACKOFF);
                }
                Err(error)
                    if arena.is_none()
                        && quota_attempt < QUOTA_RETRIES
                        && is_quota_refusal(&error) =>
                {
                    quota_attempt += 1;
                    tracing::info!(
                        region = %name,
                        attempt = quota_attempt,
                        %error,
                        "re-reading exact GPU quota after concurrent quota refusal during grow"
                    );
                }
                Err(error) => return Err(error.into()),
            }
        }
    };

    struct GrowCandidate {
        index: usize,
        number: u8,
        name: String,
        groups: Vec<GroupId>,
        is_primary: bool,
        held: u32,
        budget: u32,
    }

    let regions = device_regions(head)?;
    let dual_mutable = dual_mutable_regions(session(head)?.0);
    let primary_regions: BTreeSet<usize> = session(head)?
        .0
        .groups
        .iter()
        .flat_map(|group| group.regions.iter())
        .filter_map(|regions| regions.first().map(|&region| usize::from(region)))
        .collect();
    let mut ranked: Vec<GrowCandidate> = Vec::with_capacity(regions.len());
    let mut min_unfilled_primary: HashMap<Vec<GroupId>, u32> = HashMap::new();
    for (index, number, name, groups) in regions {
        let is_primary = primary_regions.contains(&index);
        let (held, budget) = if limit.is_some() {
            let tables = binding.segment_tables(&groups, number)?;
            let held = tables
                .iter()
                .flatten()
                .map(|table| table.held)
                .min()
                .unwrap_or(0);
            let budget = tables
                .iter()
                .flatten()
                .map(|table| table.segments.len() as u32)
                .min()
                .unwrap_or(0);
            if is_primary && held < budget {
                min_unfilled_primary
                    .entry(groups.clone())
                    .and_modify(|min_h| *min_h = (*min_h).min(held))
                    .or_insert(held);
            }
            (held, budget)
        } else {
            (0, 0)
        };
        ranked.push(GrowCandidate {
            index,
            number,
            name,
            groups,
            is_primary,
            held,
            budget,
        });
    }
    if limit.is_some() {
        // Fund primary (`kv_rw`) arenas first whenever they still have uncreated budget so active
        // decodes and cross-layout `Import` destinations never starve behind `kv_ro`.
        ranked.sort_by_key(|c| (!c.is_primary, c.held));
    }

    let mut grew_groups: BTreeSet<Vec<GroupId>> = BTreeSet::new();
    let mut progress = 0;
    for GrowCandidate {
        index,
        number,
        name,
        groups,
        is_primary,
        held,
        budget,
    } in ranked
    {
        // During incremental `epoch::grow` (`limit.is_some()`), when a read-only subregion
        // (`!is_primary`, i.e. `kv_ro`) is already ahead of a lagging primary subregion (`kv_rw`)
        // on the same worker groups that grew in this round, defer `kv_ro` until `kv_rw` catches
        // up. Never defer `kv_rw` behind `kv_ro`.
        if limit.is_some()
            && !is_primary
            && held < budget
            && min_unfilled_primary
                .get(&groups)
                .is_some_and(|&min_h| held > min_h)
            && grew_groups.contains(&groups)
        {
            continue;
        }
        let unsegmented = dual_mutable.contains(&index);
        // On an unsplit batch (`limit.is_none()`, i.e. startup settle or wake), prime one segment
        // first so every local and peer `TransferServer` retains its CUDA context and settles
        // exact `Item::TransferContext` before `fitting_segments` sizes the remaining segments.
        if limit.is_none()
            && let Some(tables) = grow_with_retries(&groups, number, &name, Some(1))?
        {
            binding.place_peers(head, Some(&groups))?;
            let granted = if unsegmented {
                0
            } else {
                grant_held_with_blocked(head, index, &tables, blocked_grants)?
            };
            progress += granted.max(1);
        }
        if let Some(bytes) = arena {
            whole(binding, &groups, number, (&name, bytes))?;
        }
        let tables = grow_with_retries(&groups, number, &name, limit)?;
        let Some(tables) = tables else {
            // During post-promotion/post-lift `epoch::grow` (`limit.is_some()`), a segmented
            // region whose ranks already hold their full segment budget may still have mapped
            // segments missing from the Storage Server's segment table. Re-grant them contiguously
            // without allocating new rank segments. Epoch-private `MutableArena` (`kv_rw`) is
            // unsegmented and never enters `BufferPool::segments`.
            if limit.is_some() && !unsegmented {
                let tables = binding.segment_tables(&groups, number)?;
                let granted = grant_held_with_blocked(head, index, &tables, blocked_grants)?;
                if granted > 0 {
                    progress += granted;
                    tracing::info!(
                        region = %name,
                        granted,
                        "re-granted already-mapped segments to the Storage Server"
                    );
                }
            }
            continue;
        };
        // Where the peers' ranks keep the created units is stated before they are granted.
        binding.place_peers(head, Some(&groups))?;
        let granted = if unsegmented {
            0
        } else {
            grant_held_with_blocked(head, index, &tables, blocked_grants)?
        };
        grew_groups.insert(groups.clone());
        // Pre-map newly parked dual-arena free-pool segments into `Mutable` (up to its warm
        // target) and `Immutable` (the remainder) right after both startup (`limit.is_none()`)
        // and post-switch `epoch::grow` (`limit.is_some()`) rounds so freed HBM from a retiring
        // predecessor is immediately usable by `grow_regions` without waiting for shortage relief.
        if let Some((_, _, free, _)) = binding.dual_pool_units(&groups, number)?
            && free > 0
            && binding.premap_dual_buffers(&groups, number)?.is_some()
        {
            binding.place_peers(head, Some(&groups))?;
        }
        progress += granted.max(1);
        tracing::info!(
            region = %name,
            granted,
            unsegmented,
            "the ranks created the segments their quotas hold"
        );
    }
    Ok(progress)
}

/// Synchronizes `head`'s local cached segment tables (`opened.segments`) to the segments every
/// rank actually mapped after `open_ranks` (for example after `pre_reclaim` shrank a shared
/// `ImmutableArena` table between `Open` and `Arena::open`). Releases any excess tail segments on
/// ranks that mapped further than a peer rank so every rank agrees on the same prefix.
pub(crate) fn sync_mapped_tables(head: &mut StorageClient, binding: &WeightBinding) -> Result<()> {
    let regions = device_regions(head)?;
    let dual_mutable = dual_mutable_regions(session(head)?.0);
    for (index, number, name, groups) in regions {
        let tables = binding.segment_tables(&groups, number)?;
        let Some(min_held) = tables.iter().flatten().map(|table| table.held).min() else {
            continue;
        };
        let max_held = tables
            .iter()
            .flatten()
            .map(|table| table.held)
            .max()
            .unwrap_or(min_held);
        if min_held < max_held {
            binding.release_segments(&groups, number, min_held)?;
            binding.place_peers(head, Some(&groups))?;
        }
        if dual_mutable.contains(&index) {
            continue;
        }
        let truncated = {
            let (_, opened) = session(head)?;
            let Some(local) = opened.segments.get(index) else {
                continue;
            };
            if local.len() <= min_held as usize {
                None
            } else {
                Some(local[..min_held as usize].to_vec())
            }
        };
        if let Some(entries) = truncated {
            tracing::info!(
                region = %name,
                mapped = entries.len(),
                "trimmed head's cached segment table to the segments the ranks actually mapped"
            );
            head.set_local_table(&name, entries);
        }
    }
    Ok(())
}

/// Whether `error` is a Storage Server `ErrorKind::Quota` refusal (locally typed or relayed over
/// a peer link).
fn is_quota_refusal(error: &crate::worker::Error) -> bool {
    let mut source: Option<&(dyn std::error::Error + 'static)> = Some(error);
    while let Some(current) = source {
        if let Some(storage::Error::Server {
            kind: storage::protocol::ErrorKind::Quota,
            ..
        }) = current.downcast_ref::<storage::Error>()
        {
            return true;
        }
        source = current.source();
    }
    matches!(
        error,
        crate::worker::Error::Transport {
            source: None,
            what,
        } if what.contains("quota") || what.contains("Quota")
    )
}

/// Whether `error` is a transient Storage Server deferral (`ErrorKind::Quota`) caused by an
/// in-flight GPU measurement window or active derivation rather than insufficient GPU room.
/// Matches both locally typed `ErrorKind::Quota` errors and peer-relayed transport messages.
fn is_transient_deferral(error: &crate::worker::Error) -> bool {
    let text = error.to_string();
    text.contains("deferred while")
        && (text.contains("measurement window") || text.contains("active derivation"))
}

/// The transfer session an epoch update's target holds from its start beside its predecessor
/// until the predecessor's storage is retired ([`StorageClient::open_transfers`]).
///
/// The imports of the switch (the positions the predecessor's drain lends its running requests,
/// which the target copies into its own pages) run on the Transfer Server, whose CUDA context
/// on a GPU otherwise starts at the first copy that needs it and takes a second or more: on
/// the switch's critical path, as every lent request waits for its import. The session starts
/// the contexts of both epochs' GPUs while the target prepares, and keeps them through the
/// switch; it ends once the predecessor's epoch holds no storage ([`end_transfers`]), when no
/// import of its lends remains, as a lent position's lease holds the predecessor's pages until
/// its import landed. A target whose process ends unpromoted closes it with its connection.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Transfers {
    /// The epoch whose retirement ends the session.
    pub(crate) predecessor: u64,
    /// The session the target's head opened.
    pub(crate) session: u64,
}

/// Opens the transfer session of a target that starts beside `predecessor` ([`Transfers`]),
/// `None` when this host holds none of the deployment's storage.
///
/// # Errors
///
/// The Storage Server's refusal: the target's start fails, as a failure of its settle does.
pub(crate) fn open_transfers(head: &StorageClient, predecessor: u64) -> Result<Option<Transfers>> {
    let Some(session) = head.open_transfers()? else {
        return Ok(None);
    };
    tracing::info!(
        predecessor,
        session,
        "the target holds the transfer contexts of both epochs' GPUs until the switch's imports \
         end"
    );
    Ok(Some(Transfers {
        predecessor,
        session,
    }))
}

/// Closes the target's transfer session once its predecessor's epoch holds no storage
/// ([`Transfers`]). Returns whether it closed: `false` while the predecessor's storage stands.
///
/// # Errors
///
/// A rank's quota that cannot be read, or the server's refusal of the close: the session
/// stands, and the next grow tries again.
pub(crate) fn end_transfers(
    head: &Mutex<StorageClient>,
    binding: &WeightBinding,
    transfers: Transfers,
) -> Result<bool> {
    if binding.holds_storage_of(transfers.predecessor)? {
        return Ok(false);
    }
    lock(head).close_transfers(transfers.session)?;
    tracing::info!(
        predecessor = transfers.predecessor,
        session = transfers.session,
        "the target closed its transfer session: its predecessor's storage is retired"
    );
    Ok(true)
}

/// Settles a start's memory once its ranks are warm, here and on every peer: the ranks
/// instantiate their graphs, the warm processes are reserved in their GPUs' quotas, and only then
/// does the KV cache take the quota past the fewest segments the start created before its
/// warm-up (`ModelRunner::divide`). Every start settles before it reports `Parked` or serves,
/// so its promotion admits at once.
///
/// Any GPU shortfall during graph instantiation or process reservation is handled directly by the
/// Storage Server's non-blocking reclaim queue (`Event::Reclaim` / temporary switch-time host
/// offload on any predecessor epoch).
///
/// # Errors
///
/// A driver that refuses an instantiation, a quota that refuses the reservation, or a stated arena
/// the quota cannot hold.
pub(crate) fn settle_warm(
    head: &mut StorageClient,
    binding: &WeightBinding,
    arena: Option<u64>,
) -> Result<()> {
    binding
        .instantiate_graphs()
        .context("instantiating the warm-up's graphs")?;
    binding
        .reserve_serving()
        .context("reserving the warm processes in their GPUs' quotas")?;
    import_shared_segments(head, binding)
        .context("importing deferred shared predecessor KV segments")?;
    sync_mapped_tables(head, binding)?;
    create_fitting(head, binding, arena, None)?;
    if arena.is_none() {
        raise_stated_units_to_mapped(head, binding)?;
    }
    Ok(())
}

/// When no explicit `kv_cache_config.arena_bytes` cap was stated, ensures each device KV region's
/// local `stated.units` covers every segment this engine's ranks actually map (for example, on
/// same-epoch rollback where startup `divide` saw the epoch's own existing shared `kv_ro`
/// segments deducted from `alone` and under-split `stated.units`).
fn raise_stated_units_to_mapped(head: &mut StorageClient, binding: &WeightBinding) -> Result<()> {
    let updates: Vec<(usize, u32)> = {
        let (open, opened) = session(head)?;
        let dual_mutable = dual_mutable_regions(open);
        let mut out = Vec::new();
        for index in kv_regions(open) {
            let (Some(stated), Some(&(number, _))) =
                (open.regions.get(index), opened.regions.get(index))
            else {
                continue;
            };
            let mapped = if dual_mutable.contains(&index) {
                let groups = groups_of(open, index);
                match binding.dual_pool_units(&groups, number)? {
                    Some((_, rw_units, _, _)) => rw_units,
                    None => mapped_units(stated.reserved, opened.segments.get(index)),
                }
            } else {
                mapped_units(stated.reserved, opened.segments.get(index))
            };
            if mapped > stated.units {
                out.push((index, mapped));
            }
        }
        out
    };
    for (index, mapped) in updates {
        head.set_region_units(index, mapped)?;
    }
    Ok(())
}

/// Zero-copy imports any predecessor-owned retained KV segments whose mapping was deferred past
/// `Arena::open` so the predecessor could reclaim unshared tail segments while `step_pages`,
/// `Slots`, warm-up, graph instantiation, and process reservation settled.
fn import_shared_segments(head: &mut StorageClient, binding: &WeightBinding) -> Result<()> {
    let (epoch, dual_mutable) = {
        let open = session(head)?.0;
        (open.epoch, dual_mutable_regions(open))
    };
    let regions = device_regions(head)?;
    for (index, number, name, groups) in regions {
        if dual_mutable.contains(&index) {
            continue;
        }
        let tables = binding.segment_tables(&groups, number)?;
        let held = tables.iter().flatten().map(|table| table.held).min();
        let (Some(table), Some(held)) = (tables.iter().flatten().next(), held) else {
            continue;
        };
        let server_table = head.server_segments(&name)?;
        let mut import_to = held as usize;
        while import_to < server_table.len() && import_to < table.segments.len() {
            let expected = table.segments[import_to];
            if expected.epoch == epoch {
                break;
            }
            let stated = Segment {
                epoch: expected.epoch,
                ordinal: expected.ordinal,
            };
            if server_table[import_to].0 != stated {
                break;
            }
            import_to += 1;
        }
        if import_to > held as usize {
            binding.import_segments(
                &groups,
                number,
                u32::try_from(import_to).unwrap_or(u32::MAX),
            )?;
            binding.place_peers(head, Some(&groups))?;
        }
    }
    Ok(())
}

/// Refuses a device region `name` (numbered `number`) of a deployment that states an arena of
/// `bytes` bytes whose ranks, those of the worker groups `groups`, cannot hold every segment
/// they gave back: what the deployment's quota
/// of a rank's GPU and its device have room for, with what other epochs of the deployment hold
/// there, which returns as they drain ([`create_fitting`]).
///
/// # Errors
///
/// The refusal, naming the stated arena, the bytes the given-back segments take on the rank's GPU, its
/// room, and the warm processes this process's ranks reserved; a rank's failure to state its
/// segments or its room.
fn whole(
    binding: &WeightBinding,
    groups: &[GroupId],
    number: u8,
    (name, stated): (&str, u64),
) -> Result<()> {
    // Every rank of a region holds the same segments; the units given back are the most any
    // rank's table leaves uncreated.
    let given_back: u64 = binding
        .segment_tables(groups, number)?
        .iter()
        .flatten()
        .map(|table| {
            table
                .segments
                .iter()
                .skip(table.held as usize)
                .map(|segment| u64::from(segment.units))
                .sum()
        })
        .max()
        .unwrap_or(0);
    if given_back == 0 {
        return Ok(());
    }

    for (gpu, room, unit_bytes) in binding.device_rooms(groups, number)? {
        let needed = given_back.saturating_mul(unit_bytes);
        if room.holds(needed, room.elsewhere) {
            continue;
        }
        let processes: Vec<String> = binding
            .warm_processes()
            .into_iter()
            .map(|(device, bytes)| format!("{bytes} bytes on device {}", device.0))
            .collect();
        let gpu: String = gpu.iter().map(|byte| format!("{byte:02x}")).collect();
        bail!(
            "kv_cache_config.arena_bytes = {stated} does not fit beside the warm process: \
             region {name} needs {needed} more bytes on GPU {gpu}, whose quota leaves {} and \
             whose device has {} free, with {} that other epochs hold; the warm processes of \
             this process's ranks hold {}",
            room.quota,
            room.free,
            room.elsewhere,
            if processes.is_empty() {
                "nothing reserved".to_owned()
            } else {
                processes.join(", ")
            }
        );
    }
    Ok(())
}

/// What an opening's parts took ([`promote`], [`ready_promotion`]), in milliseconds, and when
/// every scheduler was sent `Resume`: the end of the admission pause.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Opening {
    /// Restoring the graph pools a parked engine gave back.
    pub(crate) restore_ms: f64,
    /// Reserving what the ranks' processes hold beside their pools in their GPUs' quotas.
    pub(crate) reserve_ms: f64,
    /// Sending every scheduler its regions' resizes ([`ask_resizes`]).
    pub(crate) resize_ms: f64,
    /// Stating each region's growth outstanding ([`state_growth`]).
    pub(crate) growth_ms: f64,
    /// Resizing unshared KV regions and pre-copying the predecessor's running requests.
    pub(crate) precopy_ms: f64,
    /// Waiting, after `Resume`, for the resizes' replies ([`reached`]).
    pub(crate) resized_ms: f64,
    /// When every scheduler was sent `Resume`.
    pub(crate) resumed: Option<Instant>,
}

fn elapsed_ms(began: Instant) -> f64 {
    began.elapsed().as_secs_f64() * 1e3
}

/// Readies a start that parks for its promotion, after its shadow sandbox judged it and
/// immediately before it reports `Parked`, on the session's head (none on a peer, whose ranks the
/// head's call reaches over their links): what the ranks' processes hold beside their pools is
/// reserved in their GPUs' quotas, the start's schedulers and counters included, every scheduler
/// is told the growth its regions have outstanding ([`state_growth`]), any unshared device KV
/// region owned solely by `epoch` is resized to its already-granted segments, and every scheduler
/// pre-copies the committed KV of its predecessor's running requests into its own layout. Running
/// pre-copy here rather than before the shadow sandbox ensures the pre-copied holders hold the
/// requests still running at the switch, rather than requests that finished or grew far ahead
/// while the sandbox ran. So the promotion of a readied start resizes its regions and admits, and
/// nothing else ([`promote`]).
///
/// # Errors
///
/// A quota that refuses the reservation, a rank's failure to read its room, or a scheduler that
/// stopped; the start fails then.
pub(crate) fn ready_promotion(
    schedulers: &[Sender<Message>],
    head: &Mutex<StorageClient>,
    binding: &WeightBinding,
    epoch: u64,
) -> Result<Opening> {
    let mut opening = Opening::default();

    let began = Instant::now();
    binding
        .reserve_serving()
        .context("reserving what the ranks hold in their devices' quotas")?;
    opening.reserve_ms = elapsed_ms(began);

    let began = Instant::now();
    state_growth(schedulers, head, binding, false)
        .context("stating the parked engine's growth outstanding")?;
    opening.growth_ms = elapsed_ms(began);

    let began = Instant::now();
    precopy_beside(schedulers, head, binding, epoch)
        .context("pre-copying the predecessor's running requests")?;
    // For cross-layout updates whose immutable KV regions are unshared with any earlier epoch,
    // promote deduplicated hot shared prefixes (appended KV + boundary overwritten recurrent
    // checkpoints) from the live co-resident predecessor into the target's prefix cache right
    // after `precopy_beside` has populated `imported_sources` (zero duplicate HBM copy for
    // appended blocks, `< 5 ms` `CopyEngine` resharding for overwritten checkpoints).
    let (deployment, is_cross_layout) = {
        let head = lock(head);
        let (open, opened) = session(&head)?;
        let dual_mutable = dual_mutable_regions(open);
        let shared_kv = kv_regions(open).into_iter().any(|index| {
            !dual_mutable.contains(&index)
                && opened
                    .segments
                    .get(index)
                    .is_some_and(|segs| segs.iter().any(|(seg, ..)| seg.epoch != epoch))
        });
        (head.deployment().to_owned(), !shared_kv)
    };
    if is_cross_layout {
        let seeded =
            crate::scheduler::prefix_seed::seed_from_predecessors(&deployment, epoch, schedulers);
        if seeded.committed_blocks > 0 {
            tracing::info!(
                deployment = %deployment,
                epoch,
                prefixes = seeded.prefixes,
                imported_blocks = seeded.imported_blocks,
                committed_blocks = seeded.committed_blocks,
                elapsed_ms = seeded.elapsed_ms,
                "seeded cross-layout shared prefixes before parking"
            );
        }
    }
    opening.precopy_ms = elapsed_ms(began);
    Ok(opening)
}

/// Resizes each unshared device KV region owned solely by `epoch` to its already-granted segments
/// (leaving any region shared with the serving predecessor untouched until promotion) and runs
/// `Message::Precopy` on every scheduler concurrently.
fn precopy_beside(
    schedulers: &[Sender<Message>],
    head: &Mutex<StorageClient>,
    binding: &WeightBinding,
    epoch: u64,
) -> Result<()> {
    let (mut targets, unshared_dual_rw) = {
        let head = lock(head);
        let (open, opened) = session(&head)?;
        let targets: Vec<(usize, u8, u32)> = (0..schedulers.len())
            .flat_map(|scheduler| {
                unshared_kv_units(open, opened, scheduler, epoch)
                    .into_iter()
                    .map(move |(region, units)| (scheduler, region, units))
            })
            .collect();
        // Every dual-arena target (both same-layout and cross-layout) owns an epoch-private
        // `kv_rw` (`MutableArena`); include `kv_rw`'s live mapped units so `Message::Precopy`
        // pre-copies all non-in-place committed blocks (`kv_rw` suffix blocks on same-layout,
        // all blocks on cross-layout) ahead of drain (`Minimal-Copy Dual-Arena Partition`).
        let mut unshared_dual_rw = Vec::new();
        for (scheduler, rw_num, _ro_num, groups) in dual_pairs(open, opened) {
            let Ok(rw_idx) = index_of(opened, rw_num) else {
                continue;
            };
            let Some(stated) = open.regions.get(rw_idx) else {
                continue;
            };
            let max_served = stated
                .units
                .min(stated.limit.saturating_sub(stated.reserved));
            if max_served > 0
                && !targets
                    .iter()
                    .any(|&(s, r, _)| s == scheduler && r == rw_num)
            {
                unshared_dual_rw.push((scheduler, rw_num, max_served, stated.part_bytes, groups));
            }
        }
        (targets, unshared_dual_rw)
    };
    for &(scheduler, rw_num, max_served, _, ref groups) in &unshared_dual_rw {
        if let Some((_, rw_units, _, _)) = binding.dual_pool_units(groups, rw_num)? {
            let units = rw_units.min(max_served);
            if units > 0 {
                targets.push((scheduler, rw_num, units));
            }
        }
    }

    let mut resizes = Vec::with_capacity(targets.len());
    for (scheduler, region, units) in targets {
        let inbox = schedulers
            .get(scheduler)
            .ok_or_else(|| stopped(scheduler))?;
        let (reply, replied) = crossbeam_channel::bounded(1);
        inbox
            .send(Message::Resize(region, units, reply))
            .map_err(|_| stopped(scheduler))?;
        resizes.push((scheduler, region, replied));
    }
    reached(resizes)?;

    // For cross-layout targets whose `kv_rw` is private to this epoch, query the Storage Server's
    // exact `Owners` listing (`Message::PrecopyDemand`) and grow `kv_rw` to cover the predecessor's
    // running KV footprint before pre-copy begins. Calling `binding.create_segments` directly lets
    // Storage Server's `AllocateWaiter` trigger `Event::Reclaim` on the predecessor's unpinned
    // `kv_ro` cache instead of aborting pre-copy on Round 0 with only the minimal initial arena.
    if !unshared_dual_rw.is_empty() {
        let mut demand_replies = Vec::new();
        let mut queried = BTreeSet::new();
        for &(scheduler, ..) in &unshared_dual_rw {
            if queried.insert(scheduler) {
                let inbox = schedulers
                    .get(scheduler)
                    .ok_or_else(|| stopped(scheduler))?;
                let (reply, replied) = crossbeam_channel::bounded(1);
                inbox
                    .send(Message::PrecopyDemand(reply))
                    .map_err(|_| stopped(scheduler))?;
                demand_replies.push((scheduler, replied));
            }
        }
        let mut deficits: std::collections::BTreeMap<(usize, u8), u64> =
            std::collections::BTreeMap::new();
        for (scheduler, replied) in demand_replies {
            for (region, bytes) in replied.recv().map_err(|_| stopped(scheduler))? {
                if bytes > 0 {
                    *deficits.entry((scheduler, region)).or_insert(0) += bytes;
                }
            }
        }

        let mut grow_resizes = Vec::new();
        for (scheduler, rw_num, max_served, part_bytes, groups) in unshared_dual_rw {
            let Some(&deficit_bytes) = deficits.get(&(scheduler, rw_num)) else {
                continue;
            };
            let Some(info) = binding.dual_reclaim_info(&groups, rw_num)? else {
                continue;
            };
            let seg_bytes = u64::from(info.seg_units).saturating_mul(part_bytes);
            if info.seg_units == 0 || seg_bytes == 0 {
                continue;
            }
            let max_segs = max_served / info.seg_units;
            let needed_add = u32::try_from(deficit_bytes.div_ceil(seg_bytes)).unwrap_or(u32::MAX);
            let target_owned = info.owned.saturating_add(needed_add).min(max_segs);
            if target_owned <= info.owned {
                continue;
            }
            binding.set_dual_rw_demand(&groups, rw_num, target_owned)?;
            let batch_segs = u32::try_from(PRECOPY_GROW_BATCH_BYTES.div_ceil(seg_bytes))
                .unwrap_or(16)
                .clamp(8, 32);
            let initial_owned = info.owned;
            let mut cur_owned = info.owned;
            let mut cur_mapped = info.mapped;
            tracing::info!(
                region = rw_num,
                deficit_bytes,
                initial_owned,
                target_owned,
                batch_segs,
                "growing unshared cross-layout kv_rw for pre-copy demand"
            );
            while cur_owned < target_owned {
                let next_to = cur_owned.saturating_add(batch_segs).min(target_owned);
                match binding.create_segments(&groups, rw_num, Some(next_to)) {
                    Ok(_) => {
                        if let Some(updated) = binding.dual_reclaim_info(&groups, rw_num)? {
                            if updated.owned <= cur_owned {
                                break;
                            }
                            cur_owned = updated.owned;
                            cur_mapped = updated.mapped;
                        } else {
                            cur_owned = next_to;
                        }
                    }
                    Err(error) => {
                        tracing::info!(
                            region = rw_num,
                            cur_owned,
                            next_to,
                            target_owned,
                            error = %format!("{error:#}"),
                            "stopping pre-copy kv_rw grow after capacity refusal"
                        );
                        // Keep every rank symmetric at `cur_owned` if a subset of ranks created
                        // segments before another GPU's Storage Server returned `Resource`.
                        let _ = binding
                            .release_segments_bounded(&groups, rw_num, cur_owned, cur_mapped);
                        break;
                    }
                }
            }
            if cur_owned > initial_owned {
                if let Some(updated) = binding.dual_reclaim_info(&groups, rw_num)?
                    && updated.parked_owned > 0
                {
                    let _ = binding.map_free_segments(&groups, rw_num, updated.parked_owned)?;
                }
                binding.place_peers(&mut lock(head), Some(&groups))?;
                if let Some((_, rw_units, _, _)) = binding.dual_pool_units(&groups, rw_num)? {
                    let units = rw_units.min(max_served);
                    let inbox = schedulers
                        .get(scheduler)
                        .ok_or_else(|| stopped(scheduler))?;
                    let (reply, replied) = crossbeam_channel::bounded(1);
                    inbox
                        .send(Message::Resize(rw_num, units, reply))
                        .map_err(|_| stopped(scheduler))?;
                    grow_resizes.push((scheduler, rw_num, replied));
                }
            }
        }
        reached(grow_resizes)?;
    }

    let mut replies = Vec::with_capacity(schedulers.len());
    for (index, inbox) in schedulers.iter().enumerate() {
        let (reply, replied) = crossbeam_channel::bounded(1);
        inbox
            .send(Message::Precopy(reply))
            .map_err(|_| stopped(index))?;
        replies.push((index, replied));
    }
    for (index, replied) in replies {
        replied.recv().map_err(|_| stopped(index))?;
    }
    Ok(())
}

/// Opens admission on an engine a drain or its start parked (`docs/architecture.md`, `Promote`).
/// A start that was readied before it parked ([`ready_promotion`], `readied`) has the session's
/// head (`head`, none on a peer, whose regions the scheduler node's head states) send every
/// scheduler its regions' resizes ([`ask_resizes`]) and then `Resume`, so admission opens with no
/// wait on the buffer pool, the Storage Server or a device: each scheduler takes the resize, and
/// the lease of the arena's ledger it takes, before the `Resume` behind it, and the pool answers
/// its queue pair in order. The replies are waited for once admission opened. Any other engine (a
/// standby, or one a drain parked, which a rollback promotes) first has the graph pools it gave
/// back restored at the addresses the graphs hold and what its ranks' processes hold reserved in
/// their GPUs' quotas, and states its regions' growth outstanding before it admits. The regions
/// a drain shrank grow by [`grow`].
///
/// A peer's opening (no `head`) restores and reserves nothing itself: the scheduler node's
/// opening does both on every peer's ranks over their links ([`WeightBinding::restore_graphs`],
/// [`WeightBinding::reserve_serving`]).
///
/// The resize is where the epoch's sizes take effect: the start resizes no region, and a parked
/// engine grows none ([`crate::process::lifecycle::grow`]), so the regions a target of the same
/// layout shares with the serving engine keep the serving epoch's sizes until the target's
/// promotion at the switch resizes them to its own device cache's capacity and host pools, and
/// an update abandoned before its switch leaves them as they were. A rollback's promotion of the
/// engine the target succeeded resizes them to that engine's sizes again, a region of the KV
/// planes to no more than the segments the engine's ranks map ([`grow_regions`]). A shrink that
/// stops short of the pages the arena's ledger still holds leaves the engine's allocator the room
/// it was given before, or the units asked for when more, and none past them: the region shrinks
/// off the units past them in the scheduler as their pages come free.
///
/// Returns what each part took and when `Resume` was sent ([`Opening`]).
///
/// # Errors
///
/// A device or quota that refuses the graph pools or the reservation, or a scheduler that
/// stopped; nothing admits then, unless the scheduler stopped after its `Resume`.
pub(crate) fn promote(
    schedulers: &[Sender<Message>],
    head: Option<&Mutex<StorageClient>>,
    binding: &WeightBinding,
    readied: bool,
) -> Result<Opening> {
    let mut opening = Opening::default();
    let Some(head) = head else {
        resume(schedulers);
        opening.resumed = Some(Instant::now());
        return Ok(opening);
    };

    if !readied {
        let began = Instant::now();
        binding
            .restore_graphs()
            .context("restoring the promoted engine's graph pools")?;
        opening.restore_ms = elapsed_ms(began);

        let began = Instant::now();
        binding
            .reserve_serving()
            .context("reserving what the ranks hold in their devices' quotas")?;
        opening.reserve_ms = elapsed_ms(began);
    }

    let began = Instant::now();
    let (resizing, wait_before_resume) =
        ask_resizes(schedulers, head, binding).context("resizing the promoted engine's regions")?;
    opening.resize_ms = elapsed_ms(began);

    // An engine that was not readied states its growth outstanding before it admits, so the
    // first request it admits finds it; a readied start stated it before it parked.
    if !readied {
        let began = Instant::now();
        state_growth(schedulers, head, binding, false)
            .context("stating the promoted engine's growth outstanding")?;
        opening.growth_ms = elapsed_ms(began);
    }

    // When a shared KV region currently holds active units past what this engine's ranks actually
    // map (`wait_before_resume`), settle the shrink `Resize` (and its `evict_past` +
    // `hold_shrink`) BEFORE opening admission so no lent request or arrival ever adopts or pins an
    // unmapped tail block (`#746` Stage 5).
    if wait_before_resume {
        let began = Instant::now();
        reached(resizing).context("resizing the promoted engine's regions")?;
        opening.resized_ms = elapsed_ms(began);
        resume(schedulers);
        opening.resumed = Some(Instant::now());
    } else {
        resume(schedulers);
        opening.resumed = Some(Instant::now());

        let began = Instant::now();
        reached(resizing).context("resizing the promoted engine's regions")?;
        opening.resized_ms = elapsed_ms(began);
    }
    {
        let head = lock(head);
        crate::scheduler::prefix_seed::register_epoch(
            head.deployment(),
            head.epoch(),
            schedulers.to_vec(),
        );
    }
    Ok(opening)
}

/// The session the head opened: its layout, and the buffer pool's response with each region's
/// segment table as the Storage Server holds it.
///
/// # Errors
///
/// When the head opened no session: a peer's process, or one still starting.
pub(super) fn session(head: &StorageClient) -> Result<(&Open, &Opened)> {
    head.session()
        .context("this process holds no session with the buffer pool")
}

/// The index among the session's regions of the region the buffer pool numbers `number`.
fn index_of(opened: &Opened, number: u8) -> Result<usize> {
    opened
        .regions
        .iter()
        .position(|&(numbered, _)| numbered == number)
        .with_context(|| format!("the session states no region {number}"))
}

/// The regions of the session the ranks' KV planes back, by index: the device
/// regions a class of blocks of a fixed size takes its blocks from. A class sized by each request
/// (a product, a stored trajectory) takes its blocks from memory of the ranks' own processes.
pub(in crate::process) fn kv_regions(open: &Open) -> Vec<usize> {
    let mut regions: Vec<usize> = open
        .groups
        .iter()
        .flat_map(|group| group.regions.iter().zip(&open.classes))
        // A context class's pages lie in the group's arena; a class of units, in its region.
        .filter(|(_, class)| class.context.is_some() || class.units > 0)
        .flat_map(|(regions, _)| regions.iter().map(|&region| usize::from(region)))
        .filter(|&index| {
            open.regions
                .get(index)
                .is_some_and(|region| region.tier == Medium::Device)
        })
        .collect();

    regions.sort_unstable();
    regions.dedup();
    regions
}

/// The units past `reserved` that the segment table `table` of a device region of the KV planes
/// covers, as the session's head keeps it: each entry is `(segment, first unit, units)` counted
/// from the region's first unit, the reserved ones included. The head's table is the segments
/// this engine's ranks map: those the table held at `Open`, which every rank imported, and those
/// its head granted since, less those it withdrew. A region with no table covers none.
fn mapped_units(reserved: u32, table: Option<&Segments>) -> u32 {
    table
        .and_then(|table| {
            table
                .iter()
                .map(|&(_, first, units)| first.saturating_add(units))
                .max()
        })
        .unwrap_or(0)
        .saturating_sub(reserved)
}

/// A device region of the ranks' KV planes: its index in the session's regions, its number, its
/// name and the worker groups whose ranks map it.
type DeviceRegion = (usize, u8, String, Vec<GroupId>);

/// The session's device regions of the ranks' KV planes ([`kv_regions`]).
///
/// # Errors
///
/// When the head opened no session.
fn device_regions(head: &StorageClient) -> Result<Vec<DeviceRegion>> {
    let (open, opened) = session(head)?;
    Ok(kv_regions(open)
        .into_iter()
        .filter_map(|index| {
            let name = open.regions.get(index)?.name.clone();
            let &(number, _) = opened.regions.get(index)?;
            Some((index, number, name, groups_of(open, index)))
        })
        .collect())
}

/// The worker groups whose ranks map the session's region at `index`: those that take a class's
/// blocks from it or keep their slot rows in it.
pub(super) fn groups_of(open: &Open, index: usize) -> Vec<GroupId> {
    open.groups
        .iter()
        .filter(|group| {
            usize::from(group.slots) == index
                || group
                    .regions
                    .iter()
                    .flatten()
                    .any(|&region| usize::from(region) == index)
        })
        .map(|group| group.id)
        .collect()
}

/// Every region a scheduler's queue pair uses, by the scheduler's position in the session's
/// order and the region's number: the slot rows and the regions of every class of the groups the
/// scheduler lists, each once; and the host region of each class's host copies, which every
/// scheduler shares, under the first scheduler only, so that one queue pair resizes it.
pub(super) fn scheduler_regions(open: &Open, opened: &Opened) -> Vec<(usize, u8)> {
    let mut used: Vec<(usize, u8)> = Vec::new();
    if !open.schedulers.is_empty() {
        for (index, _) in open.classes.iter().filter_map(|class| class.host) {
            let Some(&(number, _)) = opened.regions.get(usize::from(index)) else {
                continue;
            };
            if !used.contains(&(0, number)) {
                used.push((0, number));
            }
        }
    }
    for (scheduler, listed) in open.schedulers.iter().enumerate() {
        for group in open
            .groups
            .iter()
            .filter(|group| listed.contains(&group.id))
        {
            let indices =
                std::iter::once(group.slots).chain(group.regions.iter().flatten().copied());
            for index in indices {
                let Some(&(number, _)) = opened.regions.get(usize::from(index)) else {
                    continue;
                };
                if !used.contains(&(scheduler, number)) {
                    used.push((scheduler, number));
                }
            }
        }
    }
    used
}

/// The position, in the session's order of schedulers, of the scheduler whose queue pair uses the
/// region the buffer pool numbers `number`: the one whose `Resize` changes it.
///
/// # Errors
///
/// When no scheduler's queue pair uses the region.
pub(super) fn scheduler_of(open: &Open, opened: &Opened, number: u8) -> Result<usize> {
    scheduler_regions(open, opened)
        .into_iter()
        .find(|&(_, used)| used == number)
        .map(|(scheduler, _)| scheduler)
        .with_context(|| format!("no scheduler's queue pair uses region {number}"))
}

/// Withdraws the segments of the session's region at `index` from position `first` of its
/// segment table on, the last first, so that what is withdrawn is always the table's tail.
/// Returns the position of the lowest segment withdrawn (the table's length when none was), from
/// which the ranks release them, and the first refusal, which leaves that segment and the ones
/// below it in the table: the Storage Server refuses a segment a region holds a unit of.
pub(super) fn withdraw_from(
    head: &mut StorageClient,
    index: usize,
    first: usize,
) -> (usize, Result<()>) {
    withdraw_from_reclaim(head, index, first, true)
}

/// [`withdraw_from`] reconciled against the Storage Server's authoritative segment table so a
/// withdrawal never punches an interior gap when another epoch modified the shared space:
/// - segments at the exact back of the Storage Server table are withdrawn normally;
/// - segments already absent from the Storage Server table are dropped from the local view;
/// - segments sitting below another epoch's tail in the Storage Server table are left in the
///   server table (stopping withdrawal for `retained == true`, or dropping only from the local
///   view for own-epoch `MutableArena` when `retained == false` so the rank still frees its own
///   `column = 3` storage without creating a hole for the other epoch).
pub(super) fn withdraw_from_reclaim(
    head: &mut StorageClient,
    index: usize,
    first: usize,
    retained: bool,
) -> (usize, Result<()>) {
    let (name, table) = match session(head) {
        Ok((open, opened)) => (
            open.regions.get(index).map(|region| region.name.clone()),
            opened.segments.get(index).cloned().unwrap_or_default(),
        ),
        Err(error) => return (0, Err(error)),
    };
    let Some(name) = name else {
        return (table.len(), Ok(()));
    };
    if first >= table.len() {
        return (table.len(), Ok(()));
    }
    let mut server_table = match head.server_segments(&name) {
        Ok(live) => live,
        Err(error) => return (table.len(), Err(error)),
    };

    let mut from = table.len();
    for at in (first..table.len()).rev() {
        let Some(&(segment, _, _)) = table.get(at) else {
            break;
        };
        if server_table
            .last()
            .is_some_and(|&(tail, _, _)| tail == segment)
        {
            if let Err(refusal) = head.withdraw(&name, segment) {
                return (from, Err(refusal));
            }
            server_table.pop();
            from = at;
        } else if !retained || !server_table.iter().any(|&(other, _, _)| other == segment) {
            // Either already absent from the Storage Server table or an own-epoch MutableArena
            // segment sitting below another epoch's tail: drop only from this head's local table
            // so the rank still frees its own column-3 storage without punching a hole in the
            // server table.
            head.remove_local_segment(&name, segment);
            from = at;
        } else {
            break;
        }
    }
    (from, Ok(()))
}

/// Whether a Storage Server grant refusal reports that at least one unit of the run is already
/// in the memory space's free ranges or held by a region (for example when dual-arena `kv_ro`
/// borrowed units from `kv_rw` via `grow_dual_from_peer`, or when a predecessor epoch withdrew
/// segments whose unit range is still held by this epoch's region).
fn is_unit_already_held(error: &anyhow::Error) -> bool {
    format!("{error:#}").contains("is free or in a region")
}

/// Grants the longest contiguous leading prefix of `run` whose units are not already free or held
/// by a region, stopping immediately at the first `"is free or in a region"` refusal so the
/// Storage Server's segment table NEVER acquires an interior hole (`segments_layout` requires
/// segments to lie back to back from unit `0`, `#749`). Returns `(granted_count, hit_held_unit)`.
/// Every other Storage Server refusal is returned unchanged.
fn grant_contiguous_prefix(
    head: &mut StorageClient,
    region: &str,
    run: &[(Segment, u32, u32)],
) -> Result<(usize, bool)> {
    if run.is_empty() {
        return Ok((0, false));
    }
    match head.grant(region, run) {
        Ok(()) => Ok((run.len(), false)),
        Err(error) if is_unit_already_held(&error) => {
            if run.len() == 1 {
                let entry = run[0];
                tracing::debug!(
                    region,
                    segment = %format!("{}/{}", entry.0.epoch, entry.0.ordinal),
                    first = entry.1,
                    units = entry.2,
                    "stopping contiguous segment grant at already-held unit range"
                );
                return Ok((0, true));
            }
            let mid = run.len() / 2;
            let (left, stopped) = grant_contiguous_prefix(head, region, &run[..mid])?;
            if stopped {
                return Ok((left, true));
            }
            let (right, stopped) = grant_contiguous_prefix(head, region, &run[mid..])?;
            Ok((left + right, stopped))
        }
        Err(error) => Err(error),
    }
}

/// Grants the segments every rank of the session's region at `index` holds now beyond those the
/// Storage Server's authoritative segment table currently holds, as `tables` (the region's ranks',
/// none for a rank whose planes are not split) state them: segment `i` holds the units from the
/// sum of the units of the segments before it. Synchronizes the head's local table strictly to the
/// prefix `[0..held)` mapped by this engine's ranks so rollback `mapped_units` never exceeds rank
/// mappings. Returns how many missing segments were granted to the Storage Server.
///
/// # Errors
///
/// The Storage Server's refusal.
#[cfg(test)]
pub(super) fn grant_held(
    head: &mut StorageClient,
    index: usize,
    tables: &[Option<CacheTable>],
) -> Result<usize> {
    let mut blocked = BTreeSet::new();
    grant_held_with_blocked(head, index, tables, &mut blocked)
}

fn grant_held_with_blocked(
    head: &mut StorageClient,
    index: usize,
    tables: &[Option<CacheTable>],
    blocked: &mut BTreeSet<usize>,
) -> Result<usize> {
    // A segment joins the space only once every rank that maps the region holds it.
    let held = tables.iter().flatten().map(|table| table.held).min();
    let (Some(table), Some(held)) = (tables.iter().flatten().next(), held) else {
        return Ok(0);
    };

    let (name, reserved, stated_units) = {
        let (open, _) = session(head)?;
        open.regions
            .get(index)
            .map(|region| (region.name.clone(), region.reserved, region.units))
            .context("the session states no such region")?
    };

    let server_table = head.server_segments(&name)?;
    // Compute the end of the Storage Server table's contiguous prefix starting from unit 0 so we
    // only ever append strictly back-to-back segments from `server_end` and never punch a hole.
    let mut server_end = 0_u32;
    for &(_, s_from, s_units) in &server_table {
        if s_from != server_end {
            break;
        }
        server_end = s_from.saturating_add(s_units);
    }

    let mut first: u32 = 0;
    let mut expected = Vec::with_capacity(held as usize);
    let mut missing = Vec::new();
    let mut next_grant = server_end;
    for segment in table.segments.iter().take(held as usize) {
        let entry = (
            Segment {
                epoch: segment.epoch,
                ordinal: segment.ordinal,
            },
            first,
            segment.units,
        );
        expected.push(entry);
        if first == next_grant {
            missing.push(entry);
            next_grant = next_grant.saturating_add(segment.units);
        }
        first = first.saturating_add(segment.units);
    }
    let mut granted = 0usize;
    let mut granted_end = server_end;
    if !missing.is_empty() && !blocked.contains(&index) {
        let (n, stopped) = grant_contiguous_prefix(head, &name, &missing)?;
        granted = n;
        if stopped {
            blocked.insert(index);
        }
        if granted > 0 {
            granted_end = server_end.saturating_add(
                missing[..granted]
                    .iter()
                    .map(|&(_, _, units)| units)
                    .sum::<u32>(),
            );
            let mapped = granted_end.saturating_sub(reserved);
            if mapped > stated_units {
                head.set_region_units(index, mapped)?;
            }
        }
    }
    // Keep `opened.segments[index]` strictly within the prefix actually granted at the Storage
    // Server (`granted_end`, matching `BufferPool::mapped[(client, region)]`) so `ask_resizes`
    // and `expand_dual_arena` never resize `kv_ro` past `BufferPool::mapped`.
    expected.retain(|&(_, first, units)| first.saturating_add(units) <= granted_end);
    head.set_local_table(&name, expected);
    Ok(granted)
}

/// Resizes the regions each scheduler's queue pair uses to the units the session states each
/// serves, within the numbering the buffer pool holds for it, and returns each region's number
/// with the units it reached. A device region of the KV planes serves the
/// epoch's capacity, from the numbering the epoch's own division stated (`StorageClient::open`),
/// and never past the units of the segments the engine's ranks map ([`mapped_units`]);
/// every other region serves what the epoch's layout asked for, or the fewer a region of a warm
/// media rank's slots kept (`StorageClient::keep_units`). A grow takes what its space's free
/// ranges hold and a shrink frees what its blocks let it; either may stop short, and a scheduler
/// whose shrink stopped short shrinks the region again as the units held past it come free.
/// Every region is asked before any reply is waited for.
///
/// The session asks for no unit of a region whose memory the ranks create once it is open, so
/// this is how a promoted engine's regions ([`promote`]), and a woken engine's, reach the
/// segments the head granted. A region an earlier epoch opened keeps that epoch's numbering and
/// units at `Open`, so this is how the epoch's own statement of its device arena
/// (`kv_cache_config.arena_bytes`) and of its host tier (`kv_cache_config.host_gib`) takes effect
/// on a region of the same layout, a shrink to fewer units and a
/// grow back alike, once the epoch is promoted.
///
/// # Errors
///
/// When the head opened no session, or a scheduler has stopped.
pub(super) fn grow_regions(
    schedulers: &[Sender<Message>],
    head: &Mutex<StorageClient>,
    binding: &WeightBinding,
) -> Result<Vec<(u8, u32)>> {
    reached(ask_resizes(schedulers, head, binding)?.0)
}

/// Indices of epoch-private dual-arena mutable KV regions (`kv_rw`, index 0 of a `[kv_rw, kv_ro]`
/// context class). Their physical `MutableArena` segments (`column = 3`) are per-epoch and never
/// entered into `BufferPool::segments`.
pub(crate) fn dual_mutable_regions(open: &Open) -> BTreeSet<usize> {
    open.groups
        .iter()
        .flat_map(|group| group.regions.iter().zip(&open.classes))
        .filter(|(_, class)| class.context.is_some() || class.units > 0)
        .filter_map(|(regions, _)| {
            if regions.len() >= 2 && regions[0] != regions[1] {
                let rw = usize::from(regions[0]);
                open.regions
                    .get(rw)
                    .is_some_and(|r| r.tier == Medium::Device)
                    .then_some(rw)
            } else {
                None
            }
        })
        .collect()
}

/// Authoritative mapped segment table `(segment, first_unit, units)` for device KV region `index`.
/// Shared segmented regions (`kv` in `Off` mode and `kv_ro` in `Always` mode) read
/// `opened.segments[index]`; epoch-private unsegmented `kv_rw` reads its live mapped segments
/// from `binding.segment_tables` (falling back to `opened.segments[index]` in rankless tests).
pub(crate) fn region_segment_table(
    open: &Open,
    opened: &Opened,
    binding: &WeightBinding,
    index: usize,
    number: u8,
    groups: &[GroupId],
) -> Result<Segments> {
    if !dual_mutable_regions(open).contains(&index) {
        return Ok(opened.segments.get(index).cloned().unwrap_or_default());
    }
    let tables = binding.segment_tables(groups, number)?;
    let held = tables.iter().flatten().map(|table| table.held).min();
    if let (Some(table), Some(held)) = (tables.iter().flatten().next(), held) {
        let mut first = 0u32;
        let mut entries = Vec::with_capacity(held as usize);
        for seg in table.segments.iter().take(held as usize) {
            entries.push((
                Segment {
                    epoch: seg.epoch,
                    ordinal: seg.ordinal,
                },
                first,
                seg.units,
            ));
            first = first.saturating_add(seg.units);
        }
        return Ok(entries);
    }
    Ok(opened.segments.get(index).cloned().unwrap_or_default())
}

/// Dual-arena `(scheduler, rw_number, ro_number, groups)` pairs declared in `open`/`opened`.
type DualPair = (usize, u8, u8, Vec<GroupId>);

fn dual_pairs(open: &Open, opened: &Opened) -> Vec<DualPair> {
    let mut pairs: Vec<DualPair> = Vec::new();
    for group in &open.groups {
        for (class_idx, regions) in group.regions.iter().enumerate() {
            let is_kv = open
                .classes
                .get(class_idx)
                .is_some_and(|c| c.context.is_some() || c.units > 0);
            if !is_kv || regions.len() < 2 {
                continue;
            }
            let (rw_idx, ro_idx) = (usize::from(regions[0]), usize::from(regions[1]));
            let (Some(&(rw_num, _)), Some(&(ro_num, _))) =
                (opened.regions.get(rw_idx), opened.regions.get(ro_idx))
            else {
                continue;
            };
            if pairs
                .iter()
                .any(|&(_, rw, ro, _)| rw == rw_num && ro == ro_num)
            {
                continue;
            }
            let Ok(scheduler) = scheduler_of(open, opened, rw_num) else {
                continue;
            };
            pairs.push((scheduler, rw_num, ro_num, groups_of(open, rw_idx)));
        }
    }
    pairs
}

/// Returns the authoritative open-session counts `(rw_sessions, ro_sessions)` naming the two
/// device regions of a dual-arena pair from the Storage Server buffer pool (`Request::Segments`,
/// protocol v54).
///
/// Unlike GPU-wide `Room::elsewhere > 0` (which stays non-zero whenever any unrelated epoch,
/// cross-layout predecessor/successor, standby, or retained weight occupies the same GPU),
/// per-region `sessions` checks strictly whether another open session shares THIS dual-arena pair
/// (`ExpandSingleSession`).
fn dual_pair_state(
    head: &Mutex<StorageClient>,
    rw_num: u8,
    ro_num: u8,
) -> Result<((u32, u32), (u32, u32))> {
    let head = lock(head);
    let (open, opened) = session(&head)?;
    let rw_name = open
        .regions
        .get(index_of(opened, rw_num)?)
        .context("the session states no dual mutable region")?
        .name
        .clone();
    let ro_name = open
        .regions
        .get(index_of(opened, ro_num)?)
        .context("the session states no dual immutable region")?
        .name
        .clone();
    // Conservatively treat a missing `sessions` count (pre-v54 server) as shared (2) so
    // cross-frontier migration never violates `ExpandSingleSession`.
    let (_, rw_active, rw_sessions) = head.server_region_state(&rw_name)?;
    let (_, ro_active, ro_sessions) = head.server_region_state(&ro_name)?;
    Ok((
        (rw_sessions.unwrap_or(2), ro_sessions.unwrap_or(2)),
        (rw_active.unwrap_or(0), ro_active.unwrap_or(0)),
    ))
}

fn dual_pair_sessions(head: &Mutex<StorageClient>, rw_num: u8, ro_num: u8) -> Result<(u32, u32)> {
    Ok(dual_pair_state(head, rw_num, ro_num)?.0)
}

/// Handles `Output::ExpandArena { target, donor, units }` on the operations thread (completely off
/// the scheduler loop and worker step loop):
/// - Always refreshes `RegionSessions` and live unmapped free-pool capacity (`Message::PoolFree`)
///   so [`hlse_core::buffer_pool::DualExpandPolicy`] never observes phantom `free_units` when the
///   buffer pool caps a shared region below `DualPool`'s mapped extent.
/// - If the dual-arena free pool holds parked handles, batch-maps them into `target` in one
///   coalesced VMM call (`map_free_segments`, 0 `unmap`, 0 `fill_u8`, 0 stream wait), refreshes
///   `Place` on local and peer ranks, and notifies the scheduler via `Message::PoolFree` +
///   `Message::Resize`.
/// - Once the free pool is empty and another live session shares either side of the dual-arena
///   pair, cancels the in-flight expansion locally via `Message::CancelExpand` (zero `BufferPool`
///   round-trip and zero `Request::Lease`, so a peer epoch's concurrent `Promote` never loses its
///   shared `kv_ro` ledger lease).
/// - Otherwise, bounds `donor` via `Message::Bound` (`yields = false`, 150 ms deadline, zero
///   request preemption), shifts whole freed tail segments across the frontier via non-blocking
///   off-worker `migrate_dual_segments` (one coalesced `move_segments_range`, 0 `fill_u8`, 0
///   stream wait), refreshes `Place`, and updates both regions via `Message::Resize`. If pinned
///   pages or the 1-segment floor prevent freeing a whole segment, settles locally via
///   `Message::CancelExpand { donor_pinned: true }` so [`hlse_core::buffer_pool::DualExpandPolicy`]
///   marks the donor pinned cleanly without issuing a no-op `Request::Lease`.
pub(crate) fn expand_arena(
    inbox: &Sender<Message>,
    head: &Mutex<StorageClient>,
    binding: &WeightBinding,
    switch_host: &Mutex<crate::process::updates::operations::reclaim::SwitchHostState>,
    target: u8,
    donor: u8,
    units: u32,
) -> Result<()> {
    let cancel_local = |free_units: u32, donor_pinned: bool| {
        let _ = inbox.send(Message::CancelExpand {
            target,
            free_units,
            donor_pinned,
        });
    };

    let pair = {
        let head = lock(head);
        let (open, opened) = session(&head)?;
        dual_pairs(open, opened)
            .into_iter()
            .find(|&(_, rw, ro, _)| (target == rw && donor == ro) || (target == ro && donor == rw))
            .map(|(_, rw, ro, groups)| {
                let rw_idx = index_of(opened, rw).ok();
                let ro_idx = index_of(opened, ro).ok();
                let rw_res = rw_idx
                    .and_then(|i| open.regions.get(i))
                    .map_or(0, |r| r.reserved);
                let ro_res = ro_idx
                    .and_then(|i| open.regions.get(i))
                    .map_or(0, |r| r.reserved);
                let max_dual = [rw_idx, ro_idx]
                    .into_iter()
                    .flatten()
                    .filter_map(|i| open.regions.get(i))
                    .map(|r| r.units.min(r.limit.saturating_sub(r.reserved)))
                    .min()
                    .unwrap_or(0);
                (rw, ro, ro_idx, rw_res, ro_res, max_dual, groups)
            })
    };
    let Some((rw_num, ro_num, ro_idx, rw_reserved, ro_reserved, max_dual, groups)) = pair else {
        cancel_local(0, false);
        return Ok(());
    };
    let granted_ro_usable = |head: &Mutex<StorageClient>, ro_index: usize| -> Result<u32> {
        let head = lock(head);
        let (open, opened) = session(&head)?;
        let reserved = open.regions.get(ro_index).map_or(0, |r| r.reserved);
        Ok(mapped_units(reserved, opened.segments.get(ro_index)))
    };
    let target_is_ro = target == ro_num;
    // Never expand retained `kv_ro` from `free_slots` or `RwToRo` while switch reclaim is actively
    // shrinking GPU KV arenas, preventing free-pool tug-of-war loops during epoch switches.
    if target_is_ro && lock(switch_host).has_active_reclaim() {
        cancel_local(0, false);
        return Ok(());
    }

    let Some((ro_units, rw_units, free_units, seg_units)) =
        binding.dual_pool_units(&groups, target)?
    else {
        cancel_local(0, false);
        return Ok(());
    };
    if seg_units == 0 {
        cancel_local(0, false);
        return Ok(());
    }

    let cur_donor = if target_is_ro { rw_units } else { ro_units };
    let donor_reserved = if target_is_ro {
        rw_reserved
    } else {
        ro_reserved
    };
    let target_reserved = if target_is_ro {
        ro_reserved
    } else {
        rw_reserved
    };
    let free_segs = free_units / seg_units;
    let want_segs = units.div_ceil(seg_units).max(1);

    let send_resize = |region: u8, new_units: u32| -> Result<u32> {
        let (reply, replied) = crossbeam_channel::bounded(1);
        inbox
            .send(Message::Resize(region, new_units, reply))
            .map_err(|_| anyhow!("scheduler stopped during dual-arena expand"))?;
        replied
            .recv()
            .map_err(|_| anyhow!("scheduler dropped Resize reply during dual-arena expand"))
    };

    let (rw_sessions, ro_sessions) = match dual_pair_sessions(head, rw_num, ro_num) {
        Ok(sessions) => sessions,
        Err(error) => {
            cancel_local(free_units, false);
            return Err(error);
        }
    };
    let _ = inbox.send(Message::RegionSessions(rw_num, rw_sessions));
    let _ = inbox.send(Message::RegionSessions(ro_num, ro_sessions));
    let _ = inbox.send(Message::PoolFree(rw_num, free_units));

    if free_segs > 0 {
        // When `kv_ro` expands from `free_slots`, map only its own `Immutable`-owned parked
        // handles so it never pulls parked `Mutable` handles back into `kv_ro`.
        let map_segs = if target_is_ro {
            let ro_parked = binding
                .dual_reclaim_info(&groups, ro_num)?
                .map_or(free_segs, |info| info.parked_owned);
            want_segs.min(free_segs).min(ro_parked)
        } else {
            want_segs.min(free_segs)
        };
        if map_segs == 0 {
            cancel_local(0, false);
            return Ok(());
        }
        let mapped = match binding.map_free_segments(&groups, target, map_segs) {
            Ok(mapped) => mapped,
            Err(error) => {
                cancel_local(free_units, false);
                return Err(error.into());
            }
        };
        let Some((new_ro, new_rw, new_free, _)) = mapped else {
            cancel_local(free_units, false);
            return Ok(());
        };
        // If `kv_rw` mapped parked `Immutable`-owned handles under `ExpandSingleSession`,
        // withdraw any unmapped `kv_ro` tail from `BufferPool::segments` and rehome them to
        // `Mutable` immediately so `peer_borrowed(Immutable)` returns to `0`.
        if !target_is_ro
            && ro_sessions <= 1
            && let Some(ro_index) = ro_idx
            && let Some(ro_info) = binding.dual_reclaim_info(&groups, ro_num)?
            && ro_info.peer_borrowed > 0
        {
            let _ = send_resize(ro_num, new_ro.saturating_sub(ro_reserved))?;
            let (w_from, w_res) = withdraw_from(&mut lock(head), ro_index, ro_info.mapped as usize);
            if w_res.is_ok() && w_from <= ro_info.mapped as usize {
                let _ = binding.rehome_dual_segments(&groups, rw_num)?;
            }
        }
        binding.place_peers(&mut lock(head), Some(&groups))?;
        // Ensure `BufferPool::segments[kv_ro]` and `BufferPool::mapped[(client, kv_ro)]` cover
        // every mapped `Immutable`-owned segment BEFORE `Message::Resize(kv_ro, ...)`: resizing
        // `kv_ro` above granted segments causes both `"is free or in a region"` grant refusals
        // and `!block_within_client_mapped` `Pin` misses.
        let mut new_target_usable = if target_is_ro {
            new_ro.saturating_sub(target_reserved)
        } else {
            new_rw.saturating_sub(target_reserved)
        };
        if target_is_ro && let Some(ro_index) = ro_idx {
            let tables = binding.segment_tables(&groups, ro_num)?;
            let mut blocked = BTreeSet::new();
            let _ = grant_held_with_blocked(&mut lock(head), ro_index, &tables, &mut blocked)?;
            let ro_granted = granted_ro_usable(head, ro_index)?;
            new_target_usable = new_target_usable.min(ro_granted);
        }
        // Sync actual remaining free-pool units before `Resize` (so `in_flight` clearing on a
        // peer-capped `reached < new_target` never leaves phantom `free_units`) and again after
        // `Resize` (so any grown extent plus remaining `new_free` stays exact).
        let _ = inbox.send(Message::PoolFree(rw_num, new_free));
        let reached = send_resize(target, new_target_usable)?;
        let _ = inbox.send(Message::PoolFree(rw_num, new_free));
        tracing::info!(
            target,
            donor,
            mapped_segs = map_segs,
            reached,
            new_ro,
            new_rw,
            new_free,
            rw_num,
            ro_num,
            "expanded dual arena from free pool"
        );
        return Ok(());
    }

    if rw_sessions > 1 || ro_sessions > 1 {
        // Settle locally without issuing `Message::Resize` (`Request::Lease`), preventing any
        // shared-ledger lease theft from a peer epoch's concurrent `Promote`, while zeroing any
        // phantom `free_units` so `DualExpandPolicy` immediately enforces `SharedSession`.
        cancel_local(0, false);
        tracing::info!(
            target,
            donor,
            rw_sessions,
            ro_sessions,
            "deferred dual-arena frontier migration while another live session shares the \
             dual-arena pair"
        );
        return Ok(());
    }

    // Free pool is empty: shrink `donor` non-preemptively (`yields = false`), migrate whole freed
    // tail segments across the frontier off the worker step thread, refresh `Place`, then resize
    // `target`. Keep the bound deadline tight (150 ms) so pinned tails fail fast and the verified
    // `DualExpandPolicy` marks `donor_pinned` until `DonorFreed` arrives.
    // Keep at least 1 segment mapped in both `ImmutableArena` (segment 0 at `VA_ARENA_BASE + 0`
    // is the padding-gather page read whenever a bucket's padding row gathers `NO_PAGE -> 0`, and
    // is also required to keep publishing blocks) and `MutableArena` (active token writes).
    const MIN_DONOR_SEGS: u32 = 1;
    // Minimum coarse batch size for non-urgent `RwToRo` prefix-cache expansion so a pinned
    // `kv_rw` tail never triggers 1-2 segment VMM migration storms.
    const MIN_RO_MIGRATE_BATCH: u32 = 16;
    let cur_donor_segs = cur_donor / seg_units;
    if cur_donor_segs <= MIN_DONOR_SEGS {
        cancel_local(0, true);
        tracing::debug!(
            target,
            donor,
            cur_donor,
            "dual-arena donor is at minimum 1-segment floor; kept current bounds"
        );
        return Ok(());
    }
    // `BufferPool::pin` enforces `block_within_client_mapped`, which restricts every block in
    // segmented `kv_ro` to `BufferPool::segments[kv_ro]` (real `column = 0` `Immutable`-owned
    // granted segments). Never migrate epoch-private `column = 3` `Mutable`-owned handles into
    // `kv_ro`: doing so cannot be granted into `BufferPool::segments[kv_ro]`, causes every block
    // placed past `ro_granted` to fail `Pin` (`blocks.rs:620`), and poisons subsequent `Grant`s
    // with `"is free or in a region"`.
    //
    // For `RwToRo` when `free_slots` is empty:
    // 1. If `kv_rw` still holds borrowed `Immutable`-owned handles (`ro_info.peer_borrowed > 0`),
    //    reclaim at most `peer_borrowed` of them back to `kv_ro` and re-grant before `Resize`.
    // 2. Otherwise, if the dual-arena pool is still below `max_dual` (post-switch `GrowRoundJob`
    //    still creating real `column = 0` segments), defer without touching `kv_rw` so `Grow`
    //    creates and grants every `kv_ro` segment cleanly.
    // 3. Otherwise (full steady-state pool), bound `kv_rw` non-preemptively, release idle tail
    //    `Mutable` segments to Storage Server, and create/grant real `column = 0` segments for
    //    `kv_ro` in the freed quota.
    let ro_reclaim_info = if target_is_ro {
        binding.dual_reclaim_info(&groups, ro_num)?
    } else {
        None
    };
    let ro_peer_borrowed = ro_reclaim_info.map_or(0, |info| info.peer_borrowed);
    let ro_convert_via_release = target_is_ro && ro_peer_borrowed == 0;
    if ro_convert_via_release
        && ro_units.saturating_add(rw_units).saturating_add(free_units) < max_dual
    {
        cancel_local(0, true);
        tracing::debug!(
            target,
            donor,
            ro_units,
            rw_units,
            free_units,
            max_dual,
            "deferred RwToRo expansion while GrowRoundJob still creates real Immutable segments"
        );
        return Ok(());
    }
    let effective_want_segs = if target_is_ro && ro_peer_borrowed > 0 {
        want_segs.min(ro_peer_borrowed)
    } else {
        want_segs
    };

    let bound_segs = cur_donor_segs
        .saturating_sub(effective_want_segs)
        .max(MIN_DONOR_SEGS);
    let bound_units = bound_segs
        .saturating_mul(seg_units)
        .saturating_sub(donor_reserved);
    let (bound_tx, bound_rx) = crossbeam_channel::bounded(1);
    inbox
        .send(Message::Bound(
            donor,
            bound_units,
            Instant::now() + Duration::from_millis(150),
            false,
            bound_tx,
        ))
        .map_err(|_| anyhow!("scheduler stopped during dual-arena frontier bound"))?;
    let bounded = bound_rx
        .recv()
        .map_err(|_| anyhow!("scheduler dropped Bound reply during dual-arena frontier shift"))?;
    let new_donor_units = match bounded {
        scheduler::Bounded::Reached(u)
        | scheduler::Bounded::Held { units: u, .. }
        | scheduler::Bounded::Ended(u) => u.saturating_add(donor_reserved),
        scheduler::Bounded::Unkept { .. } => cur_donor,
    };

    let keep_donor_segs = new_donor_units.div_ceil(seg_units).max(MIN_DONOR_SEGS);
    let freed_segs = cur_donor_segs.saturating_sub(keep_donor_segs);
    let min_batch = if target_is_ro {
        effective_want_segs.min(MIN_RO_MIGRATE_BATCH)
    } else {
        1
    };
    if freed_segs >= min_batch && ro_convert_via_release {
        // Full-pool `RwToRo` conversion: shrink `kv_rw`, release idle `Mutable` (`column = 3`)
        // tail segments back to GPU quota, then grow/grant/map real `Immutable` (`column = 0`)
        // segments for `kv_ro` so `BufferPool::mapped[(client, kv_ro)]` stays exact.
        let _ = send_resize(
            donor,
            keep_donor_segs
                .saturating_mul(seg_units)
                .saturating_sub(donor_reserved),
        )?;
        if let Some(rw_info) = binding.dual_reclaim_info(&groups, rw_num)? {
            let keep_rw_owned = rw_info.safe_keep_owned(keep_donor_segs, keep_donor_segs);
            if keep_rw_owned < rw_info.owned {
                let _ = binding.release_segments_bounded(
                    &groups,
                    rw_num,
                    keep_rw_owned,
                    keep_donor_segs,
                )?;
                binding.place_peers(&mut lock(head), Some(&groups))?;
            }
        }
        if let Some(tables) = binding.grow_segments(&groups, ro_num, Some(freed_segs))? {
            binding.place_peers(&mut lock(head), Some(&groups))?;
            if let Some(ro_index) = ro_idx {
                let mut blocked = BTreeSet::new();
                let _ = grant_held_with_blocked(&mut lock(head), ro_index, &tables, &mut blocked)?;
            }
        }
        if let Some(after_ro) = binding.dual_reclaim_info(&groups, ro_num)?
            && after_ro.parked_owned > 0
        {
            let _ = binding.map_free_segments(&groups, ro_num, after_ro.parked_owned)?;
            binding.place_peers(&mut lock(head), Some(&groups))?;
            if let Some(ro_index) = ro_idx {
                let tables = binding.segment_tables(&groups, ro_num)?;
                let mut blocked = BTreeSet::new();
                let _ = grant_held_with_blocked(&mut lock(head), ro_index, &tables, &mut blocked)?;
            }
        }
        let (new_ro, new_rw, new_free) = binding
            .dual_pool_units(&groups, target)?
            .map_or((ro_units, rw_units, 0), |(r, w, f, _)| (r, w, f));
        let total_units = new_ro
            .saturating_add(new_rw)
            .saturating_add(new_free)
            .min(max_dual);
        let _ = inbox.send(Message::PoolCapacity(rw_num, total_units));
        let _ = inbox.send(Message::PoolFree(rw_num, new_free));
        let mut ro_usable = new_ro.saturating_sub(target_reserved);
        if let Some(ro_index) = ro_idx {
            ro_usable = ro_usable.min(granted_ro_usable(head, ro_index)?);
        }
        let reached = send_resize(target, ro_usable)?;
        let _ = inbox.send(Message::PoolFree(rw_num, new_free));
        tracing::info!(
            target,
            donor,
            converted_segs = freed_segs,
            reached,
            new_ro,
            new_rw,
            new_free,
            "converted idle Mutable segments into granted Immutable kv_ro segments"
        );
    } else if freed_segs >= min_batch {
        let migrated = match binding.migrate_dual_segments(&groups, target, freed_segs) {
            Ok(migrated) => migrated,
            Err(error) => {
                if new_donor_units != cur_donor {
                    let _ = send_resize(donor, cur_donor.saturating_sub(donor_reserved));
                }
                cancel_local(0, false);
                return Err(error.into());
            }
        };
        let Some((new_ro, new_rw, new_free, _)) = migrated else {
            if new_donor_units != cur_donor {
                let _ = send_resize(donor, cur_donor.saturating_sub(donor_reserved));
            }
            cancel_local(0, false);
            return Ok(());
        };
        binding.place_peers(&mut lock(head), Some(&groups))?;
        let new_donor_exact = if target_is_ro { new_rw } else { new_ro };
        let new_target_exact = if target_is_ro { new_ro } else { new_rw };
        let _ = inbox.send(Message::PoolFree(rw_num, new_free));
        // Always shrink `donor` in `BufferPool` before withdrawing migrated `kv_ro` tail segments
        // so `BufferPool::withdraw_segment` observes zero region units past `new_ro`.
        let _ = send_resize(donor, new_donor_exact.saturating_sub(donor_reserved))?;
        // Eager atomic ownership transfer (`DualPoolInput::Rehome`): on `RoToRw` under
        // `ExpandSingleSession`, withdraw the migrated tail from `BufferPool::segments[kv_ro]` and
        // transfer ownership to `Mutable` so `peer_borrowed(Immutable) == 0` continuously.
        if !target_is_ro && let Some(ro_index) = ro_idx {
            let new_ro_segs = (new_ro / seg_units) as usize;
            let (w_from, w_res) = withdraw_from(&mut lock(head), ro_index, new_ro_segs);
            if w_res.is_ok() && w_from <= new_ro_segs {
                let _ = binding.rehome_dual_segments(&groups, rw_num)?;
                binding.place_peers(&mut lock(head), Some(&groups))?;
            }
        }
        let mut target_usable = new_target_exact.saturating_sub(target_reserved);
        if target_is_ro && let Some(ro_index) = ro_idx {
            let tables = binding.segment_tables(&groups, ro_num)?;
            let mut blocked = BTreeSet::new();
            let _ = grant_held_with_blocked(&mut lock(head), ro_index, &tables, &mut blocked)?;
            target_usable = target_usable.min(granted_ro_usable(head, ro_index)?);
        }
        let reached = send_resize(target, target_usable)?;
        let _ = inbox.send(Message::PoolFree(rw_num, new_free));
        tracing::info!(
            target,
            donor,
            migrated_segs = freed_segs,
            reached,
            new_ro,
            new_rw,
            new_free,
            "migrated physical segments across dual-arena frontier"
        );
    } else {
        // Donor pages pinned (or freed fewer than `MIN_RO_MIGRATE_BATCH` for non-urgent `RwToRo`):
        // restore any partial shrink on `donor` and mark `donor_pinned` until `DonorFreed`.
        if new_donor_units != cur_donor {
            let _ = send_resize(donor, cur_donor.saturating_sub(donor_reserved))?;
        }
        cancel_local(0, true);
        tracing::debug!(
            target,
            donor,
            cur_donor,
            new_donor_units,
            freed_segs,
            min_batch,
            "dual-arena frontier shift deferred on pinned donor tail; kept current bounds"
        );
    }
    Ok(())
}

/// A region's resize a scheduler took ([`ask_resizes`]), by the scheduler's index and the
/// region's number, with the channel its reply, the units the region reached, comes on.
pub(super) type Resizing = Vec<(usize, u8, Receiver<u32>)>;

/// The unshared device KV regions of scheduler `scheduler` and the units each already maps:
/// regions whose segment tables hold segments created solely by `epoch` (never segments of an
/// earlier epoch, so a region shared with a serving predecessor is untouched before promotion).
/// Used to resize a target of another layout's own arenas to their granted segments before
/// pre-copy ([`precopy_beside`]).
pub(super) fn unshared_kv_units(
    open: &Open,
    opened: &Opened,
    scheduler: usize,
    epoch: u64,
) -> Vec<(u8, u32)> {
    let kv = kv_regions(open);
    let mut targets = Vec::new();
    for (used, number) in scheduler_regions(open, opened) {
        if used != scheduler {
            continue;
        }
        let Ok(index) = index_of(opened, number) else {
            continue;
        };
        if !kv.contains(&index) {
            continue;
        }
        let Some(stated) = open.regions.get(index) else {
            continue;
        };
        let Some(segments) = opened.segments.get(index) else {
            continue;
        };
        if segments.is_empty() || segments.iter().any(|(segment, ..)| segment.epoch != epoch) {
            continue;
        }
        let numbered = stated.limit.saturating_sub(stated.reserved);
        let mapped = mapped_units(stated.reserved, Some(segments));
        let units = stated.units.min(numbered).min(mapped);
        if units > 0 {
            targets.push((number, units));
        }
    }
    targets
}

/// Sends every scheduler the resizes of its regions [`grow_regions`] states, and returns the
/// replies owed without waiting for any. A scheduler takes its messages in order: what it is sent
/// after a resize (a `Resume`) finds the resize and the ledger's lease it takes submitted to its
/// queue pair first, whose requests the pool answers in order, so a step admitted after them
/// places its pages in the resized arena as the lessee.
///
/// # Errors
///
/// When the head opened no session, or a scheduler has stopped.
pub(super) fn ask_resizes(
    schedulers: &[Sender<Message>],
    head: &Mutex<StorageClient>,
    binding: &WeightBinding,
) -> Result<(Resizing, bool)> {
    let (mut targets, pairs, mut wait_before_resume) = {
        let head = lock(head);
        let (open, opened) = session(&head)?;
        let kv = kv_regions(open);
        let dual_mutable = dual_mutable_regions(open);
        let pairs = dual_pairs(open, opened);
        let mut wait_before_resume = false;

        let mut targets = Vec::new();
        for (scheduler, number) in scheduler_regions(open, opened) {
            let Ok(index) = index_of(opened, number) else {
                continue;
            };
            let Some(stated) = open.regions.get(index) else {
                continue;
            };
            if stated.tier == Medium::Remote {
                continue;
            }
            // The units the region serves, never past the numbering it shares with the
            // epochs that named it before.
            let numbered = stated.limit.saturating_sub(stated.reserved);
            let max_served = stated.units.min(numbered);
            let mut units = max_served;
            // A segmented region of the KV planes takes no unit past the segments this engine's
            // ranks map: the space's free ranges may hold units of segments only another epoch's
            // ranks created (a target's tail, which its promotion grew the shared region
            // into), and a promotion of this engine at a rollback shrinks the region off
            // them, so its blocks never lie in memory its ranks do not map, and the
            // segments leave the space once their epoch's storage is gone. Epoch-private `kv_rw`
            // is unsegmented and bounded directly below from `dual_pool_units` (or `max_served -
            // ro_units` on Meta device).
            if kv.contains(&index) && !dual_mutable.contains(&index) {
                let mapped = mapped_units(stated.reserved, opened.segments.get(index));
                units = units.min(mapped);
                let active = head
                    .server_region_state(&stated.name)
                    .ok()
                    .and_then(|(_, units, _)| units)
                    .unwrap_or_else(|| opened.regions.get(index).map_or(0, |&(_, u)| u));
                if active > units {
                    wait_before_resume = true;
                }
            }
            targets.push((scheduler, number, units, max_served));
        }
        (targets, pairs, wait_before_resume)
    };

    // For single-pool dual-arena pairs, report active session sharing (`RegionSessions`) and total
    // physical capacity (`ro + rw + free`) via `Message::PoolCapacity` FIRST, then bound `kv_rw`
    // and `kv_ro` `Resize` to actual currently mapped segments so `BufferPool` never places a page
    // into an unmapped VA slot.
    for (scheduler, rw_num, ro_num, groups) in pairs {
        if let Some((ro_units, rw_units, free_units, seg_units)) =
            binding.dual_pool_units(&groups, rw_num)?
        {
            let ((rw_sessions, ro_sessions), (_, ro_active)) =
                dual_pair_state(head, rw_num, ro_num)?;
            let max_dual = targets
                .iter()
                .filter(|&&(sched, number, _, _)| {
                    sched == scheduler && (number == rw_num || number == ro_num)
                })
                .map(|&(_, _, _, max_served)| max_served)
                .min()
                .unwrap_or(0);
            let total_units = ro_units
                .saturating_add(rw_units)
                .saturating_add(free_units)
                .min(max_dual);
            let inbox = schedulers
                .get(scheduler)
                .ok_or_else(|| stopped(scheduler))?;
            inbox
                .send(Message::RegionSessions(rw_num, rw_sessions))
                .map_err(|_| stopped(scheduler))?;
            inbox
                .send(Message::RegionSessions(ro_num, ro_sessions))
                .map_err(|_| stopped(scheduler))?;
            inbox
                .send(Message::PoolCapacity(rw_num, total_units))
                .map_err(|_| stopped(scheduler))?;
            let ro_granted = targets
                .iter()
                .find(|&&(sched, number, _, _)| sched == scheduler && number == ro_num)
                .map_or(0, |&(_, _, units, _)| units);
            let ro_floor = if ro_units > 0 && max_dual > seg_units {
                seg_units
            } else {
                0
            };
            let rw_target = rw_units.min(max_dual.saturating_sub(ro_floor));
            // Never resize segmented `kv_ro` past the segments granted in
            // `BufferPool::segments[kv_ro]` (`ro_granted == self.mapped[(client, kv_ro)]`):
            // resizing `kv_ro` above `ro_granted` via `grow_dual_from_peer` causes every block
            // committed above `ro_granted` to fail `block_within_client_mapped` on `Pin` and
            // blocks subsequent `Grant`s with `"is free or in a region"`.
            let ro_target = ro_units
                .min(ro_granted)
                .min(max_dual.saturating_sub(rw_target));
            if ro_active > ro_target {
                wait_before_resume = true;
            }
            for (sched, number, units, _) in &mut targets {
                if *sched != scheduler {
                    continue;
                }
                if *number == rw_num {
                    *units = rw_target;
                } else if *number == ro_num {
                    *units = ro_target;
                }
            }
            // When `ro` is shrinking relative to its mapped extent (for example, an explicit
            // `arena_bytes` halving promotion), send `ro`'s shrink before `rw`'s resize so
            // `BufferPool::resize`'s dual-pair capacity cap sees the freed `ro` budget first.
            if ro_target < ro_units {
                let rw_pos = targets
                    .iter()
                    .position(|&(sched, number, _, _)| sched == scheduler && number == rw_num);
                let ro_pos = targets
                    .iter()
                    .position(|&(sched, number, _, _)| sched == scheduler && number == ro_num);
                if let (Some(rw_i), Some(ro_i)) = (rw_pos, ro_pos)
                    && rw_i < ro_i
                {
                    targets.swap(rw_i, ro_i);
                }
            }
        } else {
            // Meta/rankless path (no `DualPool`): bound unsegmented `kv_rw` to the remaining
            // physical budget beside `kv_ro` so `units(kv_rw) + units(kv_ro) == max_served`.
            let ro_units = targets
                .iter()
                .find(|&&(sched, number, _, _)| sched == scheduler && number == ro_num)
                .map_or(0, |&(_, _, units, _)| units);
            for (sched, number, units, max_served) in &mut targets {
                if *sched == scheduler && *number == rw_num {
                    *units = max_served.saturating_sub(ro_units);
                }
            }
        }
    }

    let mut replies = Vec::with_capacity(targets.len());
    for (scheduler, number, units, _) in targets {
        let inbox = schedulers
            .get(scheduler)
            .ok_or_else(|| stopped(scheduler))?;
        let (reply, replied) = crossbeam_channel::bounded(1);
        inbox
            .send(Message::Resize(number, units, reply))
            .map_err(|_| stopped(scheduler))?;
        replies.push((scheduler, number, replied));
    }
    Ok((replies, wait_before_resume))
}

/// Waits for every reply of `resizing` ([`ask_resizes`]) and returns each region's number with
/// the units it reached.
///
/// # Errors
///
/// When a scheduler stopped before it replied.
pub(super) fn reached(resizing: Resizing) -> Result<Vec<(u8, u32)>> {
    resizing
        .into_iter()
        .map(|(scheduler, number, replied)| {
            let reached = replied.recv().map_err(|_| stopped(scheduler))?;
            Ok((number, reached))
        })
        .collect()
}

/// The scheduler at `index` of the session's has stopped: its thread ended, on a fault it
/// reported itself (`Output::Failed`) or at its shutdown.
pub(super) fn stopped(index: usize) -> anyhow::Error {
    anyhow!("scheduler {index} has stopped")
}

/// Sends every scheduler the message `message` makes with a reply channel, then waits for every
/// reply, and returns them in the schedulers' order. Every scheduler is asked before any reply is
/// waited for, so they respond at once.
///
/// # Errors
///
/// When a scheduler has stopped before it replied.
pub(super) fn ask<T>(
    schedulers: &[Sender<Message>],
    message: impl Fn(Sender<T>) -> Message,
) -> Result<Vec<T>> {
    let mut replies = Vec::with_capacity(schedulers.len());
    for (index, inbox) in schedulers.iter().enumerate() {
        let (reply, replied) = crossbeam_channel::bounded(1);
        inbox.send(message(reply)).map_err(|_| stopped(index))?;
        replies.push((index, replied));
    }

    replies
        .into_iter()
        .map(|(index, replied)| replied.recv().map_err(|_| stopped(index)))
        .collect()
}

/// The first refusal among the schedulers' replies, naming the scheduler and `what` it refused.
///
/// # Errors
///
/// The first scheduler's refusal.
pub(super) fn every(replies: Vec<Result<(), scheduler::Error>>, what: &str) -> Result<()> {
    for (index, reply) in replies.into_iter().enumerate() {
        reply.map_err(|error| anyhow!("scheduler {index} refused {what}: {error}"))?;
    }
    Ok(())
}

/// Sends `Resume` to every scheduler: each forms batches again from its next step, and one a
/// drain parked admits again. A scheduler that has stopped reported its own end.
pub(super) fn resume(schedulers: &[Sender<Message>]) {
    for inbox in schedulers {
        let _ = inbox.send(Message::Resume);
    }
}

/// Runs `work` at one batch boundary of every scheduler: each
/// is sent `Pause`, the work runs once every one replied that it has no batch in flight, and each
/// is sent `Resume`, whether the work, or a pause, failed or not. The schedulers keep taking
/// their messages while paused, so the work may send them `SetPolicy`, `Flush` or `Resize` and
/// wait for the replies.
///
/// # Errors
///
/// What the work fails with, or a scheduler that stopped before it paused; the work does not
/// run then.
pub(crate) fn at_boundary<T>(
    schedulers: &[Sender<Message>],
    work: impl FnOnce() -> Result<T>,
) -> Result<T> {
    let paused = ask(schedulers, Message::Pause);
    let done = paused.and_then(|_| work());

    resume(schedulers);
    done
}

/// Coordinates a peer process's staged module load with the scheduler node's batch boundary so
/// `cuLibraryLoadData` / `cuKernelGetFunction` never run on a peer while TP/EP collectives are in
/// flight.
///
/// The peer's preparation thread compiles and reads modules off-boundary, then calls
/// [`Self::stage_and_wait`] (when at least one uncached module needs a CUDA driver load) or
/// [`Self::finish_early`] (when nothing needs loading or staging failed). The peer's operations
/// thread handles [`DataOperation::AwaitModules`] and [`DataOperation::LoadModules`] from the
/// scheduler node.
#[derive(Default)]
pub(crate) struct PeerModules {
    state: Mutex<PeerModulesState>,
    changed: Condvar,
}

#[derive(Default)]
struct PeerModulesState {
    closed: bool,
    entries: HashMap<u64, StagedPeer>,
}

enum StagedPeer {
    /// Host staging succeeded; `load` is `Some` when a CUDA driver load is needed at the boundary.
    Ready {
        load: Option<Box<dyn FnOnce() -> Result<()> + Send>>,
        done: Option<Sender<Result<()>>>,
    },
    /// Host staging failed before reaching the boundary.
    Failed(String),
    /// The generation was discarded or cancelled before the boundary ran.
    Cancelled,
}

impl PeerModules {
    /// Records that generation `generation` finished host staging without needing a CUDA driver
    /// load (`Ok(())`) or failed before loading (`Err(reason)`).
    pub(crate) fn finish_early(&self, generation: u64, result: std::result::Result<(), String>) {
        let mut state = lock(&self.state);
        if matches!(state.entries.get(&generation), Some(StagedPeer::Cancelled)) {
            return;
        }
        let entry = match result {
            Ok(()) => StagedPeer::Ready {
                load: None,
                done: None,
            },
            Err(reason) => StagedPeer::Failed(reason),
        };
        state.entries.insert(generation, entry);
        self.changed.notify_all();
    }

    /// Publishes `load` for generation `generation` and waits until the scheduler node executes it
    /// inside a batch boundary (`DataOperation::LoadModules`) or the generation is cancelled.
    pub(crate) fn stage_and_wait(
        &self,
        generation: u64,
        load: Box<dyn FnOnce() -> Result<()> + Send>,
    ) -> Result<()> {
        let (done_tx, done_rx) = crossbeam_channel::bounded(1);
        {
            let mut state = lock(&self.state);
            if state.closed {
                bail!("the peer closed before loading generation {generation}'s modules");
            }
            if matches!(state.entries.get(&generation), Some(StagedPeer::Cancelled)) {
                bail!("generation {generation} was discarded before its modules loaded");
            }
            state.entries.insert(
                generation,
                StagedPeer::Ready {
                    load: Some(load),
                    done: Some(done_tx),
                },
            );
            self.changed.notify_all();
        }
        done_rx.recv().map_err(|_| {
            anyhow!("generation {generation} was cancelled before its modules loaded")
        })?
    }

    /// Waits on the peer's operations thread until host staging for `generation` completes and
    /// returns whether `DataOperation::LoadModules` must run inside the scheduler node's boundary.
    pub(crate) fn await_staged(&self, generation: u64, bound: Duration) -> Result<bool> {
        let deadline = Instant::now() + bound;
        let mut state = lock(&self.state);
        loop {
            if state.closed {
                bail!("the peer closed while waiting for generation {generation}'s modules");
            }
            match state.entries.get(&generation) {
                Some(StagedPeer::Ready { load, .. }) => {
                    let needs_load = load.is_some();
                    if !needs_load {
                        state.entries.remove(&generation);
                    }
                    return Ok(needs_load);
                }
                Some(StagedPeer::Failed(reason)) => {
                    let reason = reason.clone();
                    state.entries.remove(&generation);
                    bail!("staging generation {generation}'s modules failed: {reason}");
                }
                Some(StagedPeer::Cancelled) => {
                    state.entries.remove(&generation);
                    bail!("generation {generation} was cancelled while staging its modules");
                }
                None => {}
            }
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                bail!(
                    "this process did not stage generation {generation}'s modules within {} s",
                    bound.as_secs()
                );
            }
            let (guard, _) = self
                .changed
                .wait_timeout(state, remaining)
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            state = guard;
        }
    }

    /// Executes the staged CUDA module load for `generation` (called while the scheduler node
    /// holds a batch boundary) and delivers the outcome to both the peer's preparation thread and
    /// the scheduler node.
    pub(crate) fn run_load(&self, generation: u64) -> Result<()> {
        let entry = lock(&self.state).entries.remove(&generation);
        let Some(StagedPeer::Ready { load, done }) = entry else {
            return Ok(());
        };
        let result = match load {
            Some(load) => load(),
            None => Ok(()),
        };
        match result {
            Ok(()) => {
                if let Some(done) = done {
                    let _ = done.send(Ok(()));
                }
                Ok(())
            }
            Err(error) => {
                let message = format!("{error:#}");
                if let Some(done) = done {
                    let _ = done.send(Err(anyhow!("{message}")));
                }
                Err(error)
            }
        }
    }

    /// Cancels any pending staged load for `generation`, waking both the preparation thread and
    /// the peer operations thread.
    pub(crate) fn cancel(&self, generation: u64) {
        let mut state = lock(&self.state);
        state.entries.insert(generation, StagedPeer::Cancelled);
        self.changed.notify_all();
    }

    /// Marks the peer closed, waking any waiting thread so shutdown never blocks.
    pub(crate) fn close(&self) {
        let mut state = lock(&self.state);
        state.closed = true;
        state.entries.clear();
        self.changed.notify_all();
    }
}

#[cfg(test)]
mod tests;
