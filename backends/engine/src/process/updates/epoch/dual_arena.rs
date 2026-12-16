//! Dual-arena (`kv_rw` / `kv_ro`) segment pairing, dynamic frontier expansion, parked segment
//! recycling, and single-session tail rehoming.

use std::collections::BTreeSet;
use std::time::Instant;

use anyhow::{Context as _, Result, anyhow};
use crossbeam_channel::Sender;
use storage::Segment;
use storage::runtime::{GroupId, Medium, Open, Opened, Segments};

use super::growth::{grant_held_with_blocked, withdraw_from};
use super::rpc::{
    ask, groups_of, index_of, mapped_units, min_live_segments, receive, scheduler_of, session,
    stopped,
};
use crate::process::topology::binding::{DualPoolSnapshot, Released, Restructuring, WeightBinding};
use crate::scheduler::{self, Message};
use crate::storage::client::StorageClient;
use crate::storage::pool::info::DualLayout;
use platform::Background;

/// Computes the scheduler-observed `kv_rw` demand floor `(rw_num, demand_segs)` for every dual
/// pair matching `filter_groups` (`None` = all pairs), querying `Message::InspectTail` strictly
/// outside `WeightBinding::restructuring_groups` so structural locks are never held across
/// scheduler round-trips.
pub(super) fn query_dual_rw_demand(
    schedulers: &[Sender<Message>],
    head: &StorageClient,
    binding: &WeightBinding,
    filter_groups: Option<&[GroupId]>,
) -> Result<Vec<(u8, Vec<GroupId>, u32)>> {
    let pairs: Vec<(usize, u8, Vec<GroupId>)> = {
        let (open, opened) = session(head)?;
        dual_pairs(&open, &opened)
            .into_iter()
            .filter(|(_, _, _, groups)| {
                filter_groups.is_none_or(|allowed| groups.iter().any(|g| allowed.contains(g)))
            })
            .filter_map(|(sched, rw_num, _ro_num, groups)| {
                let rw_idx = index_of(&opened, rw_num).ok()?;
                open.regions.get(rw_idx)?;
                Some((sched, rw_num, groups))
            })
            .collect()
    };
    let mut demands = Vec::with_capacity(pairs.len());
    for (sched, rw_num, groups) in pairs {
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
        if inbox.send(Message::InspectTail(rw_num, 0, tx)).is_err() {
            continue;
        }
        let Some(tail) = receive(rx)? else {
            continue;
        };
        let used_units = tail.running_reach.max(tail.reach);
        let base_units = used_units.saturating_add(tail.pending_demand);
        let base_segs = base_units.div_ceil(seg_units);
        let demand_segs = if tail.pending_demand > 0 {
            let step_demand_segs = tail.pending_demand.div_ceil(seg_units);
            base_segs.saturating_add(hlse_core::dual_pool::expand::lookahead_watermark_units(
                step_demand_segs,
                1,
            ))
        } else if used_units > 0 {
            // Retain at least one verified writable headroom quantum (`rw_headroom_units`) ahead
            // of active `kv_rw` occupancy so incremental `grow_round` keeps `kv_rw` funded before
            // pouring remaining GPU quota into `kv_ro`.
            base_segs.saturating_add(hlse_core::dual_pool::expand::rw_headroom_units(0, 1))
        } else {
            base_segs
        };
        demands.push((rw_num, groups, demand_segs));
    }
    Ok(demands)
}

/// Applies pre-queried `kv_rw` demand floors ([`query_dual_rw_demand`]) under the caller's
/// per-group structural lock.
pub(super) fn apply_dual_rw_demand(
    binding: &WeightBinding,
    demands: &[(u8, Vec<GroupId>, u32)],
) -> Result<()> {
    for (rw_num, groups, demand_segs) in demands {
        binding.set_dual_rw_demand(groups, *rw_num, *demand_segs)?;
    }
    Ok(())
}

/// Maps any owner-matched handles parked in `DualPool::free_slots` back into their owning
/// subregion after a grow round (`kv_rw` unconditionally; `kv_ro` only under single-session
/// ownership per `ExpandSingleSession`), preventing grow rounds from accumulating unmapped
/// parked handles across rounds when `mapped != owned`. Also re-grants any newly mapped
/// `Immutable`-owned segments to `BufferPool::segments[kv_ro]` so `BufferPool::mapped` stays
/// strictly in lockstep with `ro_mapped` before `grow_regions` resizes `kv_ro`.
///
/// Scoped strictly to `filter_groups` when `Some` so per-group grow rounds touch only the
/// group(s) whose structural lock the caller holds.
pub(super) fn map_parked_owned_after_grow_for_groups(
    background: &Background,
    head: &StorageClient,
    binding: &WeightBinding,
    filter_groups: Option<&[GroupId]>,
    blocked_grants: &mut BTreeSet<usize>,
) -> Result<()> {
    let pairs: Vec<(usize, u8, u8, String, Vec<GroupId>)> = {
        let (open, opened) = session(head)?;
        dual_pairs(&open, &opened)
            .into_iter()
            .filter(|(_, _, _, groups)| {
                filter_groups.is_none_or(|allowed| groups.iter().any(|g| allowed.contains(g)))
            })
            .filter_map(|(_, rw_num, ro_num, groups)| {
                let ro_idx = index_of(&opened, ro_num).ok()?;
                let ro_name = open.regions.get(ro_idx)?.name.clone();
                Some((ro_idx, rw_num, ro_num, ro_name, groups))
            })
            .collect()
    };
    for (ro_idx, rw_num, ro_num, ro_name, groups) in pairs {
        let mut mapped_any = false;
        let mut mapped_ro = false;
        if let Some(rw_info) = binding.dual_layout(&groups, rw_num)?
            && rw_info.parked_owned > 0
        {
            let _ = binding.map_free_segments(background, &groups, rw_num, rw_info.parked_owned)?;
            mapped_any = true;
        }
        if let Some(ro_info) = binding.dual_layout(&groups, ro_num)?
            && ro_info.parked_owned > 0
        {
            let single_session = head
                .server_region_state(&ro_name)
                .ok()
                .and_then(|(_, _, sessions)| sessions)
                .is_some_and(|sessions| sessions <= 1);
            if single_session {
                let _ =
                    binding.map_free_segments(background, &groups, ro_num, ro_info.parked_owned)?;
                mapped_any = true;
                mapped_ro = true;
            }
        }
        if mapped_any {
            binding.place_peers(head, Some(&groups))?;
        }
        if mapped_ro {
            let tables = binding.segment_tables(&groups, ro_num)?;
            let _ = grant_held_with_blocked(head, ro_idx, &tables, blocked_grants)?;
        }
    }
    Ok(())
}

/// Immediately releases all completely unmapped `DualPool::free_slots` handles owned by this
/// engine's dual-arena subregions when `Drain { shrink: true }` begins (`unmap_ms = 0`, zero
/// effect on running requests), returning freed `(devices, bytes)` entries so the daemon can grow
/// the incoming engine immediately instead of waiting until the last draining request finishes.
pub(crate) fn release_parked_dual_segments(
    background: &Background,
    head: &StorageClient,
    binding: &WeightBinding,
) -> Result<Vec<(Released, u64)>> {
    let regions: Vec<(usize, u8, bool, String, u64, Vec<GroupId>)> = {
        let (open, opened) = session(head)?;
        let dual_mut = dual_mutable_regions(&open);
        dual_pairs(&open, &opened)
            .into_iter()
            .flat_map(|(_, rw_num, ro_num, groups)| {
                let mut entries = Vec::with_capacity(2);
                for region in [rw_num, ro_num] {
                    if let Ok(idx) = index_of(&opened, region)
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
    let mut pending_all = crate::process::topology::binding::PendingSegmentReleases::empty();
    for (index, region, unsegmented, name, part_bytes, groups) in regions {
        // Each parked tail is read and host-detached under ONLY its own group lock(s); `cuMemRelease`
        // and Storage Server `Request::Retain` run after releasing the structural lock.
        let held = binding.restructuring_groups(&groups);
        let Some(info) = binding.dual_layout(&groups, region)? else {
            continue;
        };
        if info.parked_owned == 0 || info.seg_units == 0 {
            continue;
        }
        if !unsegmented {
            if info.peer_borrowed > 0 {
                continue;
            }
            let single_session = head
                .server_region_state(&name)
                .ok()
                .and_then(|(_, _, sessions)| sessions)
                .is_some_and(|sessions| sessions <= 1);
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
            let (from, withdrawn) = withdraw_from(head, index, keep_owned as usize);
            if withdrawn.is_err() {
                continue;
            }
            let from_u32 = u32::try_from(from).unwrap_or(u32::MAX);
            info.safe_keep_owned(from_u32, info.mapped)
        };
        if actual_keep >= info.owned {
            continue;
        }
        let (devices, pending) = binding.release_segments_bounded_deferred(
            background,
            &groups,
            region,
            actual_keep,
            info.mapped,
        )?;
        let released_segs = binding
            .dual_layout(&groups, region)?
            .map_or(0, |after| info.owned.saturating_sub(after.owned));
        binding.place_peers(head, Some(&groups))?;
        drop(held);
        pending_all.extend(pending);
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
    pending_all.finish()?;
    Ok(freed)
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

/// Indices of dual-arena immutable published KV regions (`kv_ro`, index 1 of a `[kv_rw, kv_ro]`
/// context class). Every page in `kv_ro` is an immutable published block that can be actively
/// relocated below a shrink bound via `BoundMode::Compact` without preempting running requests.
pub(crate) fn dual_immutable_regions(open: &Open) -> BTreeSet<usize> {
    open.groups
        .iter()
        .flat_map(|group| group.regions.iter().zip(&open.classes))
        .filter(|(_, class)| class.context.is_some() || class.units > 0)
        .filter_map(|(regions, _)| {
            if regions.len() >= 2 && regions[0] != regions[1] {
                let ro = usize::from(regions[1]);
                open.regions
                    .get(ro)
                    .is_some_and(|r| r.tier == Medium::Device)
                    .then_some(ro)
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
    let mapped = tables.iter().flatten().map(|table| table.mapped).min();
    if let (Some(table), Some(mapped)) = (tables.iter().flatten().next(), mapped) {
        let mut first = 0u32;
        let mut entries = Vec::with_capacity(mapped as usize);
        for seg in table.segments.iter().take(mapped as usize) {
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

pub(super) fn dual_pairs(open: &Open, opened: &Opened) -> Vec<DualPair> {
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

/// Authoritative Storage Server session and `kv_ro` active-segment counts for a dual-arena
/// `(rw, ro)` pair, stamped with a monotonic mirror version.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct DualPairState {
    pub(super) rw_sessions: u32,
    pub(super) ro_sessions: u32,
    pub(super) ro_active: u32,
    pub(super) version: u64,
}

/// Returns the authoritative open-session counts and active-segment counts naming the two device
/// regions of a dual-arena pair from the Storage Server buffer pool (`Request::Segments`,
/// protocol v54).
///
/// Unlike GPU-wide `Room::elsewhere > 0` (which stays non-zero whenever any unrelated epoch,
/// cross-layout predecessor/successor, standby, or retained weight occupies the same GPU),
/// per-region `sessions` checks strictly whether another open session shares THIS dual-arena pair
/// (`ExpandSingleSession`).
pub(super) fn dual_pair_state(
    head: &StorageClient,
    rw_num: u8,
    ro_num: u8,
) -> Result<DualPairState> {
    let (open, opened) = session(head)?;
    let rw_name = open
        .regions
        .get(index_of(&opened, rw_num)?)
        .context("the session states no dual mutable region")?
        .name
        .clone();
    let ro_name = open
        .regions
        .get(index_of(&opened, ro_num)?)
        .context("the session states no dual immutable region")?
        .name
        .clone();
    // Conservatively treat a missing `sessions` count (pre-v54 server) as shared (2) so
    // cross-frontier migration never violates `ExpandSingleSession`.
    let states = head.dual_region_states_versioned(&rw_name, &ro_name)?;
    Ok(DualPairState {
        rw_sessions: states.rw_sessions.unwrap_or(2),
        ro_sessions: states.ro_sessions.unwrap_or(2),
        ro_active: states.ro_active.unwrap_or(0),
        version: states.version,
    })
}

pub(in crate::process::updates) fn dual_pair_sessions(
    head: &StorageClient,
    rw_num: u8,
    ro_num: u8,
) -> Result<((u32, u32), u64)> {
    let state = dual_pair_state(head, rw_num, ro_num)?;
    Ok(((state.rw_sessions, state.ro_sessions), state.version))
}

/// The scheduler can shrink its target while the server still holds a unit on behalf
/// of a region. Only the tail beyond the server's last remaining segment can move.
/// A suffix withdrawn before the refusal remains available for the same migration.
pub(super) fn withdraw_for_migration(
    head: &StorageClient,
    index: usize,
    mapped: u32,
    keep: u32,
) -> Result<u32> {
    let (from, result) = withdraw_from(head, index, keep as usize);
    if let Err(error) = result {
        if !matches!(
            error.downcast_ref::<storage::Error>(),
            Some(storage::Error::Server {
                kind: storage::protocol::ErrorKind::Invalid,
                ..
            })
        ) {
            return Err(error);
        }
        tracing::info!(
            mapped,
            keep,
            from,
            error = %format!("{error:#}"),
            "the storage server retained the occupied read-only prefix"
        );
    }
    let retained = u32::try_from(from).context("too many read-only segments")?;
    Ok(mapped.saturating_sub(keep.max(retained)))
}

/// Parameters for a single off-scheduler dual-arena expansion job dispatched from
/// `Output::ExpandArena`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ExpandRequest {
    pub(crate) target: u8,
    pub(crate) donor: u8,
    pub(crate) units: u32,
    pub(crate) flight_id: scheduler::ExpandFlightId,
}

/// Handles `Output::ExpandArena { target, donor, units, flight_id }` on the operations thread
/// (completely off the scheduler loop and worker step loop):
/// - Always refreshes `RegionSessions` and live unmapped free-pool capacity (`Message::PoolFree`)
///   with monotonic mirror versions so [`hlse_core::dual_pool::DualExpandPolicy`] never observes
///   phantom `free_units` or stale out-of-order snapshots.
/// - If the dual-arena free pool holds parked handles, batch-maps them into `target` in one
///   coalesced VMM call (`map_free_segments_versioned`, 0 `unmap`, zeroing mapped segments before
///   exposing them), refreshes `Place` on local and peer ranks, and notifies the scheduler via
///   `Message::PoolFree` + `Message::Resize`.
/// - Once the free pool is empty and another live session shares either side of the dual-arena
///   pair, cancels the in-flight expansion locally via `Message::CancelExpand` carrying the exact
///   `flight_id` (zero `BufferPool` round-trip and zero `Request::Lease`, so a peer epoch's
///   concurrent `Promote` never loses its shared `kv_ro` ledger lease).
/// - Otherwise, inspects `donor` and shrinks any unpinned tail immediately via [`bound_region_tail`]
///   (zero empirical wait or minimum batch constant, driven solely by scheduler replies), shifts
///   whole freed tail segments across the frontier via non-blocking off-worker
///   `migrate_dual_segments_versioned` (one coalesced `move_segments_range` + zeroing newly
///   mapped segments before exposing them), refreshes `Place`, and updates both regions via
///   `Message::Resize`. If pinned
///   pages or the 1-segment floor prevent freeing a whole segment, settles locally via
///   `Message::CancelExpand { flight_id, donor_pinned: true }` so
///   [`hlse_core::dual_pool::DualExpandPolicy`] marks the donor pinned cleanly until `DonorFreed`
///   arrives without issuing a no-op `Request::Lease`.
pub(crate) fn expand_arena(
    background: &Background,
    inbox: &Sender<Message>,
    head: &StorageClient,
    binding: &WeightBinding,
    reclaim_active: bool,
    request: ExpandRequest,
) -> Result<()> {
    expand_arena_with_fence(
        background,
        inbox,
        head,
        binding,
        reclaim_active,
        false,
        None,
        request,
    )
}

/// Same as [`expand_arena`], except `donor_fenced = true` indicates an active handover release
/// plan currently owns `donor`: `target` (`kv_rw`) may still map its own already-parked
/// `Mutable` free-pool segments without touching `donor`, and cancels cleanly before any
/// cross-frontier or donor-table operation if no `Mutable`-owned free segments remain.
///
/// When `is_region_fenced` is provided, re-checks handover plan ownership on `target`/`donor`
/// before mutating segment tables or resizing `target`, preventing an already-in-flight
/// expansion from fighting or aborting a newly arrived handover release plan.
#[allow(clippy::too_many_arguments)]
pub(crate) fn expand_arena_with_fence(
    background: &Background,
    inbox: &Sender<Message>,
    head: &StorageClient,
    binding: &WeightBinding,
    reclaim_active: bool,
    donor_fenced: bool,
    is_region_fenced: Option<&dyn Fn(u8) -> bool>,
    request: ExpandRequest,
) -> Result<()> {
    let ExpandRequest {
        target,
        donor,
        units,
        flight_id,
    } = request;
    let region_fenced = |region: u8| is_region_fenced.is_some_and(|check| check(region));
    let cancel_local = |free_units: Option<(u32, u64)>, donor_pinned: bool| {
        let _ = inbox.send(Message::CancelExpand {
            target,
            flight_id,
            free_units,
            donor_pinned,
        });
    };

    let pair = {
        let (open, opened) = session(head)?;
        dual_pairs(&open, &opened)
            .into_iter()
            .find(|&(_, rw, ro, _)| (target == rw && donor == ro) || (target == ro && donor == rw))
            .map(|(_, rw, ro, groups)| {
                let rw_idx = index_of(&opened, rw).ok();
                let ro_idx = index_of(&opened, ro).ok();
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
        cancel_local(None, false);
        return Ok(());
    };
    let granted_ro_usable = |head: &StorageClient, ro_index: usize| -> Result<u32> {
        let (open, opened) = session(head)?;
        let reserved = open.regions.get(ro_index).map_or(0, |r| r.reserved);
        Ok(mapped_units(reserved, opened.segments.get(ro_index)))
    };
    let target_is_ro = target == ro_num;
    // Never expand retained `kv_ro` from `free_slots` or `RwToRo` while switch reclaim is actively
    // shrinking GPU KV arenas, preventing free-pool tug-of-war loops during epoch switches.
    if target_is_ro && reclaim_active {
        cancel_local(None, false);
        return Ok(());
    }

    // The expansion reads this pair's layouts and moves segments across the frontier under ONLY
    // this pair's group lock(s). A read-only donor shrink (`TailWait::Compact`) drops the lock(s)
    // across scheduler waits and re-validates the layout before migrating.
    let mut held = binding.restructuring_groups(&groups);

    let Some(DualPoolSnapshot {
        ro_units,
        rw_units,
        free_units,
        seg_units,
        version: init_pool_version,
    }) = binding.dual_pool_units_versioned(&groups, target)?
    else {
        cancel_local(None, false);
        return Ok(());
    };
    if seg_units == 0 {
        cancel_local(None, false);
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
        receive(replied)?.context("scheduler dropped Resize reply during dual-arena expand")
    };
    let send_expand_resize = |region: u8, new_units: u32| -> Result<Option<u32>> {
        let (reply, replied) = crossbeam_channel::bounded(1);
        inbox
            .send(Message::ExpandResize(region, new_units, reply))
            .map_err(|_| anyhow!("scheduler stopped during dual-arena expand"))?;
        receive(replied)?.context("scheduler dropped ExpandResize reply during dual-arena expand")
    };

    let ((rw_sessions, ro_sessions), sessions_version) =
        match dual_pair_sessions(head, rw_num, ro_num) {
            Ok(state) => state,
            Err(error) => {
                cancel_local(Some((free_units, init_pool_version)), false);
                return Err(error);
            }
        };
    let _ = inbox.send(Message::RegionSessions(
        rw_num,
        rw_sessions,
        sessions_version,
    ));
    let _ = inbox.send(Message::RegionSessions(
        ro_num,
        ro_sessions,
        sessions_version,
    ));
    let _ = inbox.send(Message::PoolFree(rw_num, free_units, init_pool_version));

    if free_segs > 0 {
        // When `kv_ro` expands from `free_slots`, map only its own `Immutable`-owned parked
        // handles so it never pulls parked `Mutable` handles back into `kv_ro`.
        let map_segs = if target_is_ro {
            let ro_parked = binding
                .dual_layout(&groups, ro_num)?
                .map_or(free_segs, |info| info.parked_owned);
            want_segs.min(free_segs).min(ro_parked)
        } else if donor_fenced {
            // While `kv_ro` is under an active handover release plan, map only `Mutable`-owned
            // parked handles so we never touch `kv_ro`'s segment table or `Immutable` handles.
            let rw_parked = binding
                .dual_layout(&groups, rw_num)?
                .map_or(0, |info| info.parked_owned);
            want_segs.min(free_segs).min(rw_parked)
        } else {
            want_segs.min(free_segs)
        };
        if map_segs == 0 {
            cancel_local(None, donor_fenced);
            return Ok(());
        }
        let mapped =
            match binding.map_free_segments_versioned(background, &groups, target, map_segs) {
                Ok(mapped) => mapped,
                Err(error) => {
                    cancel_local(Some((free_units, init_pool_version)), false);
                    return Err(error.into());
                }
            };
        let Some(DualPoolSnapshot {
            ro_units: new_ro,
            rw_units: new_rw,
            free_units: new_free,
            version: mapped_version,
            ..
        }) = mapped
        else {
            cancel_local(Some((free_units, init_pool_version)), false);
            return Ok(());
        };
        let mut new_ro = new_ro;
        let mut new_rw = new_rw;
        let mut new_free = new_free;
        let mut mapped_version = mapped_version;
        // If `kv_rw` mapped parked `Immutable`-owned handles under `ExpandSingleSession`,
        // withdraw any unmapped `kv_ro` tail from `BufferPool::segments` and rehome them to
        // `Mutable` immediately so `peer_borrowed(Immutable)` returns to `0`.
        if !target_is_ro
            && !donor_fenced
            && !region_fenced(ro_num)
            && ro_sessions <= 1
            && let Some(ro_index) = ro_idx
            && let Some(ro_info) = binding.dual_layout(&groups, ro_num)?
            && ro_info.peer_borrowed > 0
        {
            if held
                .unlocked(|| send_expand_resize(ro_num, new_ro.saturating_sub(ro_reserved)))?
                .is_some()
                && let Some(ro_info_after) = binding.dual_layout(&groups, ro_num)?
                && ro_info_after.peer_borrowed > 0
            {
                let (w_from, w_res) = withdraw_from(head, ro_index, ro_info_after.mapped as usize);
                if w_res.is_ok() && w_from <= ro_info_after.mapped as usize {
                    let _ = binding.rehome_dual_segments(background, &groups, rw_num)?;
                }
            }
            if let Some(refreshed) = binding.dual_pool_units_versioned(&groups, target)? {
                new_ro = refreshed.ro_units;
                new_rw = refreshed.rw_units;
                new_free = refreshed.free_units;
                mapped_version = refreshed.version;
            }
        }
        binding.place_peers(head, Some(&groups))?;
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
            let _ = grant_held_with_blocked(head, ro_index, &tables, &mut blocked)?;
            let ro_granted = granted_ro_usable(head, ro_index)?;
            new_target_usable = new_target_usable.min(ro_granted);
        }
        // Sync actual remaining free-pool units before `Resize` (so `in_flight` clearing on a
        // peer-capped `reached < new_target` never leaves phantom `free_units`) and again after
        // `Resize` (using the same `mapped_version` so any newer VMM mutation arriving during
        // `Resize` supersedes it instead of being overwritten). Drop `held` before awaiting
        // scheduler `Resize` reply.
        let _ = inbox.send(Message::PoolFree(rw_num, new_free, mapped_version));
        drop(held);
        let reached = if region_fenced(target) {
            None
        } else {
            send_expand_resize(target, new_target_usable)?
        };
        let Some(reached) = reached else {
            cancel_local(Some((new_free, mapped_version)), true);
            return Ok(());
        };
        let _ = inbox.send(Message::PoolFree(rw_num, new_free, mapped_version));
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

    if donor_fenced {
        cancel_local(Some((free_units, init_pool_version)), true);
        return Ok(());
    }

    // Whenever `kv_rw` (`column = 3`) is epoch-private (`rw_sessions <= 1`) and unallocated
    // numbering remains below `max_dual`, try allocating new epoch-private `kv_rw` segments
    // directly from GPU quota before attempting cross-frontier `kv_ro -> kv_rw` migration (or
    // deferring under shared `kv_ro`):
    // - Under shared `kv_ro` (`ro_sessions > 1`), cross-frontier migration is forbidden by
    //   `ExpandSingleSession`, so quota allocation (triggering Storage Server reclaim against any
    //   draining predecessor's idle `kv_rw`) is the only safe way to expand `kv_rw`.
    // - Under single-session `kv_ro` (`ro_sessions <= 1`, e.g. a promoted standby after its
    //   predecessor exited and released its private `kv_rw` segments), allocating from unallocated
    //   GPU quota preserves warm `kv_ro` prefix cache and prevents permanent `slots: 0` starvation
    //   when `kv_ro` is already at the 1-segment `MIN_DONOR_SEGS` floor (`ro_owned == 1`,
    //   `rw_owned == 0`, `ro_owned + rw_owned < max_segs`).
    if !target_is_ro && rw_sessions <= 1 && !reclaim_active {
        let rw_segs = rw_units / seg_units;
        let (rw_owned, ro_owned) = match (
            binding.dual_layout(&groups, rw_num),
            binding.dual_layout(&groups, ro_num),
        ) {
            (Ok(rw_layout), Ok(ro_layout)) => (
                rw_layout.map_or(rw_segs, |layout| layout.owned),
                ro_layout.map_or(ro_units / seg_units, |layout| layout.owned),
            ),
            (Err(error), _) | (_, Err(error)) => {
                cancel_local(None, false);
                return Err(error.into());
            }
        };
        let max_segs = max_dual.saturating_add(rw_reserved) / seg_units;
        // Under shared `kv_ro` (`ro_sessions > 1`), `kv_ro` is frozen across coexisting epochs and
        // `DualMapping` reserves an independent `max_segs`-segment VA half for epoch-private
        // `kv_rw`, so `kv_rw` may grow up to `max_segs` (backed by GPU quota and released once the
        // drain completes). Under single-session `kv_ro`, conserve `ro_owned + rw_owned <= max_segs`.
        let max_rw_owned = if ro_sessions > 1 {
            max_segs
        } else {
            max_segs.saturating_sub(ro_owned)
        };
        // Grow by the exact verified `want_segs` demand requested by `DualExpandPolicy` (bisected
        // cleanly by `try_grow_private_rw` if live GPU quota holds fewer) rather than inflating
        // urgent on-demand `ExpandArena` flights into multi-segment VMM bursts that collide with
        // predecessor drain unmaps while background `growth::grow_round` expands GPU quota.
        let target_rw_owned = rw_owned.saturating_add(want_segs).min(max_rw_owned);
        if target_rw_owned > rw_owned {
            let grown = match try_grow_private_rw(
                background,
                head,
                binding,
                &groups,
                rw_num,
                (rw_units, rw_owned, target_rw_owned),
            ) {
                Ok(grown) => grown,
                Err(error) => {
                    cancel_local(None, false);
                    return Err(error);
                }
            };
            if let Some(DualPoolSnapshot {
                ro_units: new_ro,
                rw_units: new_rw,
                free_units: new_free,
                version: grown_version,
                ..
            }) = grown
            {
                let total_units = new_ro.saturating_add(new_rw).saturating_add(new_free);
                let _ = inbox.send(Message::PoolCapacity(rw_num, total_units, grown_version));
                let _ = inbox.send(Message::PoolFree(rw_num, new_free, grown_version));
                drop(held);
                let reached = if region_fenced(rw_num) {
                    None
                } else {
                    match send_expand_resize(rw_num, new_rw.saturating_sub(rw_reserved)) {
                        Ok(reached) => reached,
                        Err(error) => {
                            cancel_local(Some((new_free, grown_version)), false);
                            return Err(error);
                        }
                    }
                };
                let Some(reached) = reached else {
                    cancel_local(Some((new_free, grown_version)), true);
                    return Ok(());
                };
                let _ = inbox.send(Message::PoolFree(rw_num, new_free, grown_version));
                tracing::info!(
                    target,
                    donor,
                    rw_sessions,
                    ro_sessions,
                    grown_segs = (new_rw / seg_units).saturating_sub(rw_segs),
                    reached,
                    new_ro,
                    new_rw,
                    new_free,
                    "grew epoch-private kv_rw segments from unallocated GPU quota"
                );
                return Ok(());
            }
        }
    }

    if rw_sessions > 1 || ro_sessions > 1 {
        // Settle locally without issuing `Message::Resize` (`Request::Lease`), preventing any
        // shared-ledger lease theft from a peer epoch's concurrent `Promote`, while reporting the
        // observed zero `free_units` so `DualExpandPolicy` immediately enforces `SharedSession`.
        cancel_local(Some((free_units, init_pool_version)), false);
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

    // Free pool is empty: shrink `donor` non-preemptively via the unified scheduler-driven tail
    // bound (`TailWait::Immediate` — zero empirical timeout or minimum-batch constant), migrate
    // whole freed tail segments across the frontier off the worker step thread, refresh `Place`,
    // then resize `target`. Keep at least 1 segment mapped in both `ImmutableArena` (segment 0 at
    // `VA_ARENA_BASE + 0` is the padding-gather page read whenever a bucket's padding row gathers
    // `NO_PAGE -> 0`, and is also required to keep publishing blocks) and `MutableArena` (active
    // token writes).
    const MIN_DONOR_SEGS: u32 = 1;
    let cur_donor_segs = cur_donor / seg_units;
    if cur_donor_segs <= MIN_DONOR_SEGS {
        cancel_local(Some((free_units, init_pool_version)), true);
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
    // 2. Otherwise, if the dual-arena pool is still below `max_dual` (post-switch grow rounds
    //    still creating real `column = 0` segments), defer without touching `kv_rw` so `Grow`
    //    creates and grants every `kv_ro` segment cleanly.
    // 3. Otherwise (full steady-state pool), shrink `kv_rw` non-preemptively, release idle tail
    //    `Mutable` segments to Storage Server, and create/grant real `column = 0` segments for
    //    `kv_ro` in the freed quota.
    let ro_reclaim_info = if target_is_ro {
        binding.dual_layout(&groups, ro_num)?
    } else {
        None
    };
    let ro_peer_borrowed = ro_reclaim_info
        .as_ref()
        .map_or(0, |info| info.peer_borrowed);
    let ro_convert_via_release = target_is_ro && ro_peer_borrowed == 0;
    if ro_convert_via_release
        && ro_units.saturating_add(rw_units).saturating_add(free_units) < max_dual
    {
        cancel_local(Some((free_units, init_pool_version)), true);
        tracing::debug!(
            target,
            donor,
            ro_units,
            rw_units,
            free_units,
            max_dual,
            "deferred RwToRo expansion while grow rounds still create real Immutable segments"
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
    let wait_mode = if target_is_ro {
        TailWait::Immediate
    } else {
        TailWait::Compact
    };
    let bounded = {
        let outcome = held.unlocked(|| {
            bound_region_tail(
                inbox,
                0,
                (donor, donor_reserved, seg_units),
                (cur_donor_segs, bound_segs),
                wait_mode,
            )
        })?;
        // Re-validate that no other structural operation changed the dual-arena mappings while the
        // lock was released during the scheduler `Bound` / `Resize` wait.
        let Some(after) = binding.dual_pool_units_versioned(&groups, target)? else {
            cancel_local(None, false);
            return Ok(());
        };
        let ro_borrowed_changed = if target_is_ro {
            binding
                .dual_layout(&groups, ro_num)?
                .map_or(0, |info| info.peer_borrowed)
                != ro_peer_borrowed
        } else {
            false
        };
        if after.ro_units != ro_units || after.rw_units != rw_units || ro_borrowed_changed {
            let after_donor = if target_is_ro {
                after.rw_units
            } else {
                after.ro_units
            };
            drop(held);
            if matches!(outcome, TailBound::Reached { .. }) {
                let _ = send_expand_resize(donor, after_donor.saturating_sub(donor_reserved))?;
            }
            cancel_local(Some((after.free_units, after.version)), false);
            return Ok(());
        }
        outcome
    };
    let ended_by_interrupt = matches!(bounded, TailBound::Ended { .. });
    let (keep_donor_segs, new_donor_units, donor_resized) = match bounded {
        TailBound::Reached { kept_segs, units } => (
            kept_segs.max(MIN_DONOR_SEGS),
            units.saturating_add(donor_reserved),
            true,
        ),
        TailBound::Held {
            kept_segs,
            units,
            resized,
            ..
        } => {
            let mut keep = kept_segs.max(MIN_DONOR_SEGS);
            let mut actual_units = units.saturating_add(donor_reserved);
            let mut actual_resized = resized;
            // A compacting bound may have evacuated part of the tail (at least one whole segment)
            // even though it could not reach `bound_segs`: shrink the donor in the buffer pool to
            // that achieved segment ceiling before withdrawing segments for migration.
            if !resized && keep < cur_donor_segs {
                let partial_target = keep
                    .saturating_mul(seg_units)
                    .saturating_sub(donor_reserved);
                let reached = held.unlocked(|| send_resize(donor, partial_target))?;
                let Some(after) = binding.dual_pool_units_versioned(&groups, target)? else {
                    cancel_local(None, false);
                    return Ok(());
                };
                if after.ro_units != ro_units || after.rw_units != rw_units {
                    let after_donor = if target_is_ro {
                        after.rw_units
                    } else {
                        after.ro_units
                    };
                    drop(held);
                    let _ = send_expand_resize(donor, after_donor.saturating_sub(donor_reserved))?;
                    cancel_local(Some((after.free_units, after.version)), false);
                    return Ok(());
                }
                keep = donor_reserved
                    .saturating_add(reached)
                    .div_ceil(seg_units)
                    .max(keep)
                    .min(cur_donor_segs);
                actual_units = reached.saturating_add(donor_reserved);
                actual_resized = true;
            }
            (keep, actual_units, actual_resized)
        }
        TailBound::Ended { units } => (cur_donor_segs, units.saturating_add(donor_reserved), false),
        TailBound::Unkept { .. } => (cur_donor_segs, cur_donor, false),
    };

    let freed_segs = cur_donor_segs.saturating_sub(keep_donor_segs);
    if freed_segs > 0 && (region_fenced(target) || region_fenced(donor)) {
        drop(held);
        if donor_resized && new_donor_units != cur_donor {
            let _ = send_expand_resize(donor, cur_donor.saturating_sub(donor_reserved))?;
        }
        cancel_local(Some((free_units, init_pool_version)), true);
        return Ok(());
    }
    if freed_segs > 0 && ro_convert_via_release {
        // Full-pool `RwToRo` conversion: shrink `kv_rw`, release idle `Mutable` (`column = 3`)
        // tail segments back to GPU quota, then create/grant/map real `Immutable` (`column = 0`)
        // segments for `kv_ro` directly via `create_segments` (not `grow_segments`, whose
        // `DualShell::table_targets` caps `ro_target` at `total - rw_warm_segments` whenever
        // `rw_warm_segments` covers most of a tight pool) so `BufferPool::mapped[(client, kv_ro)]`
        // grows cleanly and stays exact.
        let donor_target_usable = keep_donor_segs
            .saturating_mul(seg_units)
            .saturating_sub(donor_reserved);
        let _ = held.unlocked(|| send_resize(donor, donor_target_usable))?;
        let Some(after) = binding.dual_pool_units_versioned(&groups, target)? else {
            cancel_local(None, false);
            return Ok(());
        };
        if after.ro_units != ro_units || after.rw_units != rw_units {
            drop(held);
            let _ = send_expand_resize(donor, after.rw_units.saturating_sub(donor_reserved))?;
            cancel_local(Some((after.free_units, after.version)), false);
            return Ok(());
        }
        let ro_before_owned = binding
            .dual_layout(&groups, ro_num)?
            .map_or(ro_units / seg_units, |info| info.owned);
        let mut released_rw_segs = 0u32;
        if let Some(rw_info) = binding.dual_layout(&groups, rw_num)? {
            let keep_rw_owned = rw_info.safe_keep_owned(keep_donor_segs, keep_donor_segs);
            if keep_rw_owned < rw_info.owned {
                let _ = binding.release_segments_bounded(
                    background,
                    &groups,
                    rw_num,
                    keep_rw_owned,
                    keep_donor_segs,
                )?;
                released_rw_segs = rw_info.owned.saturating_sub(keep_rw_owned);
                let _ = binding.set_dual_rw_demand(&groups, rw_num, keep_rw_owned);
                binding.place_peers(head, Some(&groups))?;
            }
        }
        if !region_fenced(ro_num) {
            let target_ro_owned = ro_before_owned.saturating_add(released_rw_segs.max(freed_segs));
            let created_tables =
                match binding.create_segments(background, &groups, ro_num, Some(target_ro_owned)) {
                    Ok(tables) => Some(tables),
                    Err(error)
                        if error.is_quota()
                            && target_ro_owned > ro_before_owned.saturating_add(1) =>
                    {
                        let one = ro_before_owned.saturating_add(1);
                        match binding.create_segments(background, &groups, ro_num, Some(one)) {
                            Ok(tables) => Some(tables),
                            Err(single_err) if single_err.is_quota() => None,
                            Err(single_err) => return Err(single_err.into()),
                        }
                    }
                    Err(error) if error.is_quota() => None,
                    Err(error) => return Err(error.into()),
                };
            if let Some(tables) = created_tables {
                binding.place_peers(head, Some(&groups))?;
                if let Some(ro_index) = ro_idx {
                    let mut blocked = BTreeSet::new();
                    let _ = grant_held_with_blocked(head, ro_index, &tables, &mut blocked)?;
                }
            }
            if let Some(after_ro) = binding.dual_layout(&groups, ro_num)?
                && after_ro.parked_owned > 0
            {
                let _ = binding.map_free_segments(
                    background,
                    &groups,
                    ro_num,
                    after_ro.parked_owned,
                )?;
                binding.place_peers(head, Some(&groups))?;
                if let Some(ro_index) = ro_idx {
                    let tables = binding.segment_tables(&groups, ro_num)?;
                    let mut blocked = BTreeSet::new();
                    let _ = grant_held_with_blocked(head, ro_index, &tables, &mut blocked)?;
                }
            }
        }
        let Some(DualPoolSnapshot {
            ro_units: new_ro,
            rw_units: new_rw,
            free_units: new_free,
            version: converted_version,
            ..
        }) = binding.dual_pool_units_versioned(&groups, target)?
        else {
            cancel_local(None, false);
            return Err(anyhow!(
                "dual-arena pool state vanished after RwToRo conversion on region {target}"
            ));
        };
        let mut ro_usable = new_ro.saturating_sub(target_reserved);
        if let Some(ro_index) = ro_idx {
            ro_usable = ro_usable.min(granted_ro_usable(head, ro_index)?);
        }
        let prev_ro_usable = ro_units.saturating_sub(target_reserved);
        let post_sessions = dual_pair_sessions(head, rw_num, ro_num).ok();
        let peer_joined = post_sessions.is_some_and(|((rw_s, ro_s), _)| rw_s > 1 || ro_s > 1);
        let target_fenced = region_fenced(target);
        if target_fenced || peer_joined || ro_usable <= prev_ro_usable {
            // Never issue a no-op/clamped `Resize(kv_ro)` when quota rollback left `new_ro ==
            // ro_units` (`converted_segs == 0`), when a concurrent peer epoch shares `kv_ro`, or
            // when a handover release plan now owns `kv_ro`. Settle locally via `CancelExpand`
            // (syncing `PoolFree` before `RegionSessions`) so neither a handover `Bound` nor
            // `SharedSession` eviction deferral is disturbed.
            cancel_local(Some((new_free, converted_version)), target_fenced);
            if peer_joined && let Some(((rw_s, ro_s), sess_ver)) = post_sessions {
                let _ = inbox.send(Message::RegionSessions(rw_num, rw_s, sess_ver));
                let _ = inbox.send(Message::RegionSessions(ro_num, ro_s, sess_ver));
            }
            tracing::info!(
                target,
                donor,
                freed_segs,
                converted_segs = (new_ro / seg_units).saturating_sub(ro_units / seg_units),
                reached = prev_ro_usable,
                new_ro,
                new_rw,
                new_free,
                target_fenced,
                peer_joined,
                "converted idle Mutable segments; skipped no-op or fenced kv_ro resize"
            );
        } else {
            // Sync exact `new_free` via `PoolFree` (never unmapped `new_ro` via `PoolCapacity` +
            // same-version `PoolFree`, which `SetPoolCapacity` rejects as `StaleVersion` and leaves
            // phantom `free_units` if `SetTarget` is peer-capped).
            let _ = inbox.send(Message::PoolFree(rw_num, new_free, converted_version));
            drop(held);
            let Some(reached) = send_expand_resize(target, ro_usable)? else {
                cancel_local(Some((new_free, converted_version)), true);
                return Ok(());
            };
            if reached < ro_usable
                && let Ok(((rw_s, ro_s), sess_ver)) = dual_pair_sessions(head, rw_num, ro_num)
            {
                let _ = inbox.send(Message::RegionSessions(rw_num, rw_s, sess_ver));
                let _ = inbox.send(Message::RegionSessions(ro_num, ro_s, sess_ver));
            }
            tracing::info!(
                target,
                donor,
                freed_segs,
                converted_segs = (new_ro / seg_units).saturating_sub(ro_units / seg_units),
                reached,
                new_ro,
                new_rw,
                new_free,
                "converted idle Mutable segments into granted Immutable kv_ro segments"
            );
        }
    } else if freed_segs > 0 {
        // The pool grants and the scheduler's target are different facts. Revoke the
        // immutable tail before BeginRetire shrinks the device extent seen by moves.
        let readonly = if target_is_ro {
            None
        } else {
            Some(ro_idx.context("the read-only donor has no region")?)
        };
        let donor_resize_target = |mapped: u32| -> Result<Option<u32>> {
            let mut usable = mapped.saturating_sub(donor_reserved);
            if let Some(index) = readonly {
                usable = usable.min(granted_ro_usable(head, index)?);
            }
            if new_donor_units.saturating_sub(donor_reserved) != usable {
                Ok(Some(usable))
            } else {
                Ok(None)
            }
        };
        let prepare_restore_donor = || -> Result<Option<u32>> {
            if let Some(index) = readonly {
                // A failed VMM operation need not have retained the original mapping.
                // Only grant the common mapped prefix and advertise what the server accepted.
                let tables = binding.segment_tables(&groups, ro_num)?;
                grant_held_with_blocked(head, index, &tables, &mut BTreeSet::new())?;
            }
            donor_resize_target(cur_donor)
        };
        let migrate = || -> Result<_> {
            let count = match readonly {
                Some(index) => {
                    withdraw_for_migration(head, index, cur_donor_segs, keep_donor_segs)?
                }
                None => freed_segs,
            };
            if count == 0 {
                return Ok(None);
            }
            let pool = binding
                .migrate_dual_segments_versioned(background, &groups, target, count)?
                .context("the dual arena disappeared during segment migration")?;
            Ok(Some((pool, count)))
        };
        let (
            DualPoolSnapshot {
                ro_units: mut new_ro,
                rw_units: mut new_rw,
                free_units: mut new_free,
                version: mut migrated_version,
                ..
            },
            migrated_segs,
        ) = match migrate() {
            Ok(Some(state)) => state,
            Ok(None) => {
                // A blocked donor remains mapped. A later release will wake expansion.
                let restore_target = donor_resize_target(cur_donor)?;
                drop(held);
                if let Some(usable) = restore_target {
                    let _ = send_expand_resize(donor, usable)?;
                }
                cancel_local(Some((free_units, init_pool_version)), true);
                return Ok(());
            }
            Err(error) => {
                if crate::error::has_partial_unmap(&error) {
                    return Err(error);
                }
                let restore_target = prepare_restore_donor()
                    .with_context(|| format!("restoring the donor after {error:#}"))?;
                drop(held);
                if let Some(usable) = restore_target {
                    let _ = send_expand_resize(donor, usable)
                        .with_context(|| format!("restoring the donor after {error:#}"))?;
                }
                cancel_local(None, false);
                return Err(error);
            }
        };
        binding.place_peers(head, Some(&groups))?;
        let new_donor_exact = if target_is_ro { new_rw } else { new_ro };
        if let Some(usable) = donor_resize_target(new_donor_exact)? {
            held.unlocked(|| send_resize(donor, usable))?;
            if let Some(refreshed) = binding.dual_pool_units_versioned(&groups, target)? {
                new_ro = refreshed.ro_units;
                new_rw = refreshed.rw_units;
                new_free = refreshed.free_units;
                migrated_version = refreshed.version;
            }
        }
        let new_target_exact = if target_is_ro { new_ro } else { new_rw };
        if readonly.is_some() {
            binding.rehome_dual_segments(background, &groups, rw_num)?;
            binding.place_peers(head, Some(&groups))?;
        }
        let mut target_usable = new_target_exact.saturating_sub(target_reserved);
        if target_is_ro && let Some(ro_index) = ro_idx {
            let tables = binding.segment_tables(&groups, ro_num)?;
            let mut blocked = BTreeSet::new();
            let _ = grant_held_with_blocked(head, ro_index, &tables, &mut blocked)?;
            target_usable = target_usable.min(granted_ro_usable(head, ro_index)?);
        }
        let prev_ro_usable = ro_units.saturating_sub(target_reserved);
        let post_sessions = if target_is_ro {
            dual_pair_sessions(head, rw_num, ro_num).ok()
        } else {
            None
        };
        let peer_joined = post_sessions.is_some_and(|((rw_s, ro_s), _)| rw_s > 1 || ro_s > 1);
        let target_fenced = region_fenced(target);
        if target_fenced || (target_is_ro && (peer_joined || target_usable <= prev_ro_usable)) {
            cancel_local(Some((new_free, migrated_version)), target_fenced);
            if peer_joined && let Some(((rw_s, ro_s), sess_ver)) = post_sessions {
                let _ = inbox.send(Message::RegionSessions(rw_num, rw_s, sess_ver));
                let _ = inbox.send(Message::RegionSessions(ro_num, ro_s, sess_ver));
            }
            tracing::info!(
                target,
                donor,
                migrated_segs,
                reached = prev_ro_usable,
                new_ro,
                new_rw,
                new_free,
                target_fenced,
                peer_joined,
                "migrated physical segments across dual-arena frontier; skipped no-op or fenced \
                 target resize"
            );
        } else {
            let _ = inbox.send(Message::PoolFree(rw_num, new_free, migrated_version));
            drop(held);
            let Some(reached) = send_expand_resize(target, target_usable)? else {
                cancel_local(Some((new_free, migrated_version)), true);
                return Ok(());
            };
            if target_is_ro
                && reached < target_usable
                && let Ok(((rw_s, ro_s), sess_ver)) = dual_pair_sessions(head, rw_num, ro_num)
            {
                let _ = inbox.send(Message::RegionSessions(rw_num, rw_s, sess_ver));
                let _ = inbox.send(Message::RegionSessions(ro_num, ro_s, sess_ver));
            }
            tracing::info!(
                target,
                donor,
                migrated_segs,
                reached,
                new_ro,
                new_rw,
                new_free,
                "migrated physical segments across dual-arena frontier"
            );
        }
    } else {
        // Donor pages pinned (unless the bound was interrupted by a concurrent resize or drain,
        // in which case `end_bounds` cleared `compact_held` and the donor is not pinned): restore
        // any partial shrink on `donor` and settle the flight. Drop `held` before awaiting the
        // scheduler `Resize` reply.
        drop(held);
        if donor_resized && new_donor_units != cur_donor {
            let _ = send_expand_resize(donor, cur_donor.saturating_sub(donor_reserved))?;
        }
        cancel_local(Some((free_units, init_pool_version)), !ended_by_interrupt);
        tracing::debug!(
            target,
            donor,
            cur_donor,
            new_donor_units,
            freed_segs,
            "dual-arena frontier shift deferred on pinned donor tail; kept current bounds"
        );
    }
    Ok(())
}

/// Callback that submits a `Message::Bound` to a scheduler and awaits its [`scheduler::Bounded`]
/// reply (optionally multiplexed with an event-driven cancellation channel).
pub(in crate::process::updates) type AskBoundFn<'a> =
    &'a dyn Fn(
        &Sender<Message>,
        usize,
        u8,
        u32,
        Option<Instant>,
        bool,
    ) -> Result<Option<scheduler::Bounded>>;

/// How [`bound_region_tail`] negotiates tail shrinkage with the scheduler.
pub(in crate::process::updates) enum TailWait<'a> {
    /// Immediate scheduler-driven shrink with zero empirical wait: inspects live `running_reach`
    /// via `Message::InspectTail` and shrinks only the unpinned tail via `Message::Resize`.
    Immediate,
    /// Non-preempting donor shrink (`BoundMode::Compact`, no deadline): evicts unheld blocks below
    /// the bound and compacts movable held tail pages below it, answering `Held` as soon as
    /// neither eviction nor compaction can progress further.
    Compact,
    /// Caller-governed `Message::Bound` wait (with explicit operator/watchdog deadline and
    /// optional `Message::Demote` / yielding preemption).
    Bound {
        deadline: Option<Instant>,
        yields: bool,
        demote: bool,
        ask_bound: AskBoundFn<'a>,
    },
}

/// Outcome of asking a scheduler to shrink a region's tail to a target segment ceiling.
pub(in crate::process::updates) enum TailBound {
    /// The scheduler shrunk the region down to `kept_segs <= target_segs`.
    Reached { kept_segs: u32, units: u32 },
    /// Live requests or pinned blocks held the region above `target_segs`; `kept_segs` is the
    /// achievable segment ceiling (`kept_segs <= current_segs`). `resized` indicates whether
    /// `Message::Resize` actually ran on the region during this call.
    Held {
        kept_segs: u32,
        units: u32,
        reach: u32,
        requests: usize,
        resized: bool,
    },
    /// A drain, lift, or cancellation ended the bound before completion.
    Ended { units: u32 },
    /// A yielding bound could not offload running requests' pages to the host tier, for the
    /// reason `failure` states.
    Unkept {
        requests: usize,
        failure: scheduler::KeepFailure,
    },
}

/// Shrinks `region`'s tail toward `target_segs` (from `current_segs`, with `seg_units` per
/// segment and `reserved` leading reserved units), driven strictly by the scheduler's replies with
/// zero hardcoded empirical deadlines.
pub(in crate::process::updates) fn bound_region_tail(
    inbox: &Sender<Message>,
    scheduler: usize,
    (region, reserved, seg_units): (u8, u32, u32),
    (current_segs, target_segs): (u32, u32),
    wait: TailWait<'_>,
) -> Result<TailBound> {
    if seg_units == 0 || target_segs >= current_segs {
        let units = current_segs
            .saturating_mul(seg_units)
            .saturating_sub(reserved);
        return Ok(TailBound::Reached {
            kept_segs: current_segs,
            units,
        });
    }
    let target_units = target_segs
        .saturating_mul(seg_units)
        .saturating_sub(reserved);

    match wait {
        TailWait::Immediate => {
            let (inspect_tx, inspect_rx) = crossbeam_channel::bounded(1);
            inbox
                .send(Message::InspectTail(region, target_units, inspect_tx))
                .map_err(|_| stopped(scheduler))?;
            let tail = receive(inspect_rx)?.ok_or_else(|| stopped(scheduler))?;
            let pinned_segs = reserved
                .saturating_add(tail.running_reach)
                .div_ceil(seg_units);
            let achievable_segs = target_segs.max(pinned_segs).min(current_segs);
            if achievable_segs >= current_segs {
                tracing::debug!(
                    region,
                    current_segs,
                    target_segs,
                    reserved,
                    seg_units,
                    ?tail,
                    "a running request's pages reach every segment past a tail bound"
                );
                let current_units = current_segs
                    .saturating_mul(seg_units)
                    .saturating_sub(reserved);
                return Ok(TailBound::Held {
                    kept_segs: current_segs,
                    units: current_units,
                    reach: tail.reach,
                    requests: tail.past_running,
                    resized: false,
                });
            }

            let achievable_units = achievable_segs
                .saturating_mul(seg_units)
                .saturating_sub(reserved);
            let (resize_tx, resize_rx) = crossbeam_channel::bounded(1);
            inbox
                .send(Message::Resize(region, achievable_units, resize_tx))
                .map_err(|_| stopped(scheduler))?;
            let mut reached = receive(resize_rx)?.ok_or_else(|| stopped(scheduler))?;
            let kept_segs = reserved
                .saturating_add(reached)
                .div_ceil(seg_units)
                .max(target_segs)
                .min(current_segs);
            // If a concurrent allocation pushed `reached` past `achievable_units`, the scheduler
            // installed `hold_shrink(achievable_units)`. Align `Resize` back up to `kept_segs` so
            // no dangling `hold_shrink` remains below the actually kept segment boundary.
            if reached > achievable_units {
                let aligned_units = kept_segs.saturating_mul(seg_units).saturating_sub(reserved);
                let (align_tx, align_rx) = crossbeam_channel::bounded(1);
                inbox
                    .send(Message::Resize(region, aligned_units, align_tx))
                    .map_err(|_| stopped(scheduler))?;
                reached = receive(align_rx)?.ok_or_else(|| stopped(scheduler))?;
            }
            if kept_segs <= target_segs {
                Ok(TailBound::Reached {
                    kept_segs,
                    units: reached,
                })
            } else {
                tracing::debug!(
                    region,
                    current_segs,
                    target_segs,
                    achievable_units,
                    reached,
                    kept_segs,
                    ?tail,
                    "the pool kept a region's pages past a tail bound's resize"
                );
                Ok(TailBound::Held {
                    kept_segs,
                    units: reached,
                    reach: tail.reach.max(reached),
                    requests: tail.past_running,
                    resized: true,
                })
            }
        }
        TailWait::Compact => {
            let (bound_tx, bound_rx) = crossbeam_channel::bounded(1);
            inbox
                .send(Message::Bound(
                    region,
                    target_units,
                    None,
                    scheduler::BoundMode::Compact,
                    bound_tx,
                ))
                .map_err(|_| stopped(scheduler))?;
            match receive(bound_rx)?.ok_or_else(|| stopped(scheduler))? {
                scheduler::Bounded::Reached(units) => {
                    let kept_segs = reserved
                        .saturating_add(units)
                        .div_ceil(seg_units)
                        .max(target_segs)
                        .min(current_segs);
                    Ok(TailBound::Reached { kept_segs, units })
                }
                scheduler::Bounded::Held {
                    units,
                    reach,
                    requests,
                    ..
                } => {
                    let kept_segs = reserved
                        .saturating_add(reach)
                        .div_ceil(seg_units)
                        .max(target_segs)
                        .min(current_segs);
                    Ok(TailBound::Held {
                        kept_segs,
                        units,
                        reach,
                        requests,
                        resized: false,
                    })
                }
                scheduler::Bounded::Ended(units) => Ok(TailBound::Ended { units }),
                scheduler::Bounded::Unkept { requests, failure } => {
                    Ok(TailBound::Unkept { requests, failure })
                }
                scheduler::Bounded::Short { needs } => Err(anyhow::anyhow!(
                    "the host reservations of a dual region's tail hold fewer units than its \
                     requests need per class: {needs:?}"
                )),
            }
        }
        TailWait::Bound {
            deadline,
            yields,
            demote,
            ask_bound,
        } => {
            if demote {
                let _ = ask(std::slice::from_ref(inbox), |reply| {
                    Message::Demote(region, target_units, reply)
                })?;
            }
            let outcome = ask_bound(inbox, scheduler, region, target_units, deadline, yields)?;
            match outcome {
                Some(scheduler::Bounded::Reached(units)) => {
                    let kept_segs = reserved
                        .saturating_add(units)
                        .div_ceil(seg_units)
                        .max(target_segs)
                        .min(current_segs);
                    Ok(TailBound::Reached { kept_segs, units })
                }
                None => Ok(TailBound::Reached {
                    kept_segs: target_segs,
                    units: target_units,
                }),
                Some(scheduler::Bounded::Held {
                    units,
                    reach,
                    requests,
                    ..
                }) => {
                    let kept_segs = reserved
                        .saturating_add(reach)
                        .div_ceil(seg_units)
                        .max(target_segs)
                        .min(current_segs);
                    Ok(TailBound::Held {
                        kept_segs,
                        units,
                        reach,
                        requests,
                        resized: false,
                    })
                }
                Some(scheduler::Bounded::Ended(units)) => Ok(TailBound::Ended { units }),
                Some(scheduler::Bounded::Unkept { requests, failure }) => {
                    Ok(TailBound::Unkept { requests, failure })
                }
                Some(scheduler::Bounded::Short { needs }) => Err(anyhow::anyhow!(
                    "the host reservations of a dual region's tail hold fewer units than its \
                     requests need per class: {needs:?}"
                )),
            }
        }
    }
}

/// Target region metadata passed to [`return_peer_borrowed_tail`].
pub(in crate::process::updates) struct PeerReturnTarget<'a> {
    pub(in crate::process::updates) index: usize,
    pub(in crate::process::updates) region: u8,
    pub(in crate::process::updates) reserved: u32,
    pub(in crate::process::updates) unsegmented: bool,
    pub(in crate::process::updates) name: &'a str,
    pub(in crate::process::updates) scheduler: usize,
    pub(in crate::process::updates) part_bytes: u64,
    pub(in crate::process::updates) groups: &'a [GroupId],
    pub(in crate::process::updates) info: DualLayout,
}

/// Caller policy controlling writable-peer protection, partial parking, and cancellation inside
/// [`return_peer_borrowed_tail`].
pub(in crate::process::updates) struct PeerReturnOptions<'a> {
    /// Enforce `NoStarveWriteArena` (never bound writable `kv_rw` below live `running_reach`),
    /// trying `try_rehome_unmapped_ro_tail` on segmented `kv_ro` before reporting `HeldWritable`.
    pub(in crate::process::updates) protect_writable: bool,
    /// When clearing buried `kv_ro` handles beneath writable `kv_rw`'s own handles, immediately
    /// restore the parked `kv_rw`-owned handles via `map_free_segments` so decode keeps headroom.
    pub(in crate::process::updates) restore_writable_headroom: bool,
    /// When the bound ends as `Held` above `target_peer_segs`, park any already-unpinned suffix
    /// above `kept_segs` if safe (`peer_retained || kept_segs <= target_peer_segs`).
    pub(in crate::process::updates) allow_partial_park: bool,
    /// Use three-phase page relocation (`DualPoolInput::Relocate` -> zero-copy repoint ->
    /// `Unaliased`) when returning borrowed handles from a writable peer, keeping every
    /// peer-owned handle and its live pages in place without unmapping from the floor.
    pub(in crate::process::updates) relocate: bool,
    /// Optional cancellation predicate polled around scheduler round-trips.
    pub(in crate::process::updates) is_cancelled: &'a dyn Fn() -> bool,
    /// Scheduler wait strategy ([`TailWait::Immediate`] or [`TailWait::Bound`]).
    pub(in crate::process::updates) wait: TailWait<'a>,
}

/// Outcome of the single shared dual-arena peer-borrowed tail return operation
/// ([`return_peer_borrowed_tail`]).
pub(in crate::process::updates) enum PeerTailReturn {
    /// All peer-borrowed handles have been returned (`layout.peer_borrowed == 0`).
    Ready {
        layout: DualLayout,
        peer_scheduler: usize,
        parked: u32,
        restored_peer_owned: u32,
    },
    /// Under `NoStarveWriteArena`, segmented `kv_ro` withdrew its already-unmapped tail from
    /// `from` and rehomed the borrowed handles to `Mutable` (`layout.peer_borrowed == 0`).
    Rehomed { from: usize, layout: DualLayout },
    /// Writable peer (`kv_rw`) holds borrowed handles at or below `running_reach`; not bounded.
    HeldWritable {
        running_reach: u32,
        target_units: u32,
    },
    /// Peer still holds borrowed handles past `target_peer_segs` (`layout` reflects any partial
    /// parking already completed).
    Held {
        layout: DualLayout,
        peer_scheduler: usize,
        peer_retained: bool,
        parked: u32,
        units: u32,
        reach: u32,
        requests: usize,
    },
    /// A drain, lift, or cancellation ended the peer bound before completion.
    Ended { units: u32 },
    /// A yielding bound could not offload peer requests' pages to the host tier, for the reason
    /// `failure` states.
    Unkept {
        requests: usize,
        failure: scheduler::KeepFailure,
    },
    /// Cancelled via `options.is_cancelled`.
    Cancelled,
}

/// Single shared operation for returning handles owned by `target.region` that are currently
/// borrowed by its opposite dual-arena subregion (`target.info.peer_region`).
///
/// Unifies all dual-arena peer-return paths (`lifecycle::release`, `operations::shrink_for_limits`,
/// and `operations::reclaim::return_peer_borrowed_segments`) behind [`bound_region_tail`].
///
/// The caller holds the structural lock `held` ([`WeightBinding::restructuring`]), under which
/// `target.info` was read. A [`TailWait::Immediate`] shrink runs under it. A [`TailWait::Bound`]
/// wait lasts until the peer's running requests let their pages go, so it runs without the lock;
/// once the lock is taken again the layout is read again, and when another structural operation
/// changed it during the wait, nothing is parked from the stale plan: the return reports `Held`
/// with the current layout, which the caller handles as a borrow still held.
pub(in crate::process::updates) fn return_peer_borrowed_tail(
    background: &Background,
    schedulers: &[Sender<Message>],
    head: &StorageClient,
    binding: &WeightBinding,
    held: &mut Restructuring<'_>,
    target: &PeerReturnTarget<'_>,
    options: PeerReturnOptions<'_>,
) -> Result<PeerTailReturn> {
    if (options.is_cancelled)() {
        return Ok(PeerTailReturn::Cancelled);
    }
    let mut info = target.info.clone();
    if info.peer_borrowed == 0 || info.seg_units == 0 {
        return Ok(PeerTailReturn::Ready {
            layout: info,
            peer_scheduler: target.scheduler,
            parked: 0,
            restored_peer_owned: 0,
        });
    }

    let (peer_scheduler, peer_reserved, peer_min_segs, peer_part_bytes, peer_retained) = {
        let (open, opened) = session(head)?;
        let peer_sched = scheduler_of(&open, &opened, info.peer_region).unwrap_or(target.scheduler);
        let dual_mutable = dual_mutable_regions(&open);
        let peer_idx = opened
            .regions
            .iter()
            .position(|&(num, _)| num == info.peer_region);
        let (peer_res, peer_part) = peer_idx
            .and_then(|idx| open.regions.get(idx))
            .map_or((0, target.part_bytes), |region| {
                (region.reserved, region.part_bytes)
            });
        let peer_min = peer_idx.map_or(0, |idx| min_live_segments(&open, idx));
        let peer_ret = peer_idx.map_or(target.unsegmented, |idx| !dual_mutable.contains(&idx));
        (peer_sched, peer_res, peer_min, peer_part.max(1), peer_ret)
    };
    let peer_inbox = schedulers
        .get(peer_scheduler)
        .ok_or_else(|| stopped(peer_scheduler))?;

    if options.relocate && !peer_retained {
        return relocate_peer_borrowed_slots(
            background,
            peer_inbox,
            peer_scheduler,
            (peer_reserved, peer_part_bytes),
            head,
            binding,
            held,
            target,
            info,
            options.is_cancelled,
        );
    }
    let min_reserved_segs = (if peer_reserved > 0 {
        peer_reserved.div_ceil(info.seg_units.max(1))
    } else {
        0
    })
    .max(u32::try_from(peer_min_segs).unwrap_or(u32::MAX));
    let target_peer_segs = info
        .peer_borrowed_floor
        .max(min_reserved_segs)
        .min(info.peer_mapped);
    let park_count = info.peer_mapped.saturating_sub(target_peer_segs);
    if park_count == 0 {
        return Ok(PeerTailReturn::Ready {
            layout: info,
            peer_scheduler,
            parked: 0,
            restored_peer_owned: 0,
        });
    }
    let target_peer_units = target_peer_segs
        .saturating_mul(info.seg_units)
        .saturating_sub(peer_reserved);

    if (options.is_cancelled)() {
        return Ok(PeerTailReturn::Cancelled);
    }

    if options.protect_writable {
        let peer_tail = ask(std::slice::from_ref(peer_inbox), |reply| {
            Message::InspectTail(info.peer_region, target_peer_units, reply)
        })?
        .into_iter()
        .next();
        if (options.is_cancelled)() {
            return Ok(PeerTailReturn::Cancelled);
        }
        if let Some(ref tail) = peer_tail {
            let peer_running_reach_bytes =
                u64::from(tail.running_reach).saturating_mul(peer_part_bytes);
            let target_peer_bytes = u64::from(target_peer_units).saturating_mul(peer_part_bytes);
            if !hlse_core::buffer_pool::allows_switch_reclaim_bound(
                peer_retained,
                false,
                peer_running_reach_bytes,
                target_peer_bytes,
            ) {
                if !target.unsegmented
                    && let Some((from, updated)) = try_rehome_unmapped_ro_tail(
                        background,
                        head,
                        (binding, held),
                        schedulers.get(target.scheduler),
                        (target.name, target.index, target.region, target.reserved),
                        target.groups,
                        &info,
                    )?
                {
                    info = updated;
                    if info.peer_borrowed == 0 {
                        return Ok(PeerTailReturn::Rehomed { from, layout: info });
                    }
                }
                return Ok(PeerTailReturn::HeldWritable {
                    running_reach: tail.running_reach,
                    target_units: target_peer_units,
                });
            }
        }
    }

    let bound = || {
        bound_region_tail(
            peer_inbox,
            peer_scheduler,
            (info.peer_region, peer_reserved, info.seg_units),
            (info.peer_mapped, target_peer_segs),
            options.wait,
        )
    };
    let outcome = held.unlocked(bound)?;
    if (options.is_cancelled)() {
        return Ok(PeerTailReturn::Cancelled);
    }

    // The plan below (`park_count`, `target_peer_segs`) was made from `info`: after waiting on the
    // scheduler without the lock it holds only while the layout is still `info`.
    if let TailBound::Reached { units, .. } | TailBound::Held { units, .. } = outcome {
        let Some(current) = binding.dual_layout(target.groups, target.region)? else {
            return Ok(PeerTailReturn::Cancelled);
        };
        if current != info {
            let (reach, requests) = match outcome {
                TailBound::Held {
                    reach, requests, ..
                } => (reach, requests),
                _ => (units, 0),
            };
            return Ok(PeerTailReturn::Held {
                layout: current,
                peer_scheduler,
                peer_retained,
                parked: 0,
                units,
                reach,
                requests,
            });
        }
    }

    match outcome {
        TailBound::Reached { .. } => {
            binding.park_dual_segments(background, target.groups, info.peer_region, park_count)?;
            let mut updated = binding
                .dual_layout(target.groups, target.region)?
                .unwrap_or_else(|| info.clone());
            let mut restored_peer_owned = 0_u32;
            if options.restore_writable_headroom && !peer_retained && updated.peer_borrowed == 0 {
                let extra_peer_owned = park_count.saturating_sub(info.peer_borrowed);
                let restore_segs = extra_peer_owned.min(updated.peer_parked_owned);
                if restore_segs > 0
                    && let Some((new_ro, new_rw, _, _)) = binding.map_free_segments(
                        background,
                        target.groups,
                        info.peer_region,
                        restore_segs,
                    )?
                {
                    restored_peer_owned = restore_segs;
                    binding.place_peers(head, Some(target.groups))?;
                    let restored_units = (if target.unsegmented { new_ro } else { new_rw })
                        .saturating_sub(peer_reserved);
                    let _ = held.unlocked(|| {
                        ask(std::slice::from_ref(peer_inbox), |reply| {
                            Message::Resize(info.peer_region, restored_units, reply)
                        })
                    })?;
                    updated = binding
                        .dual_layout(target.groups, target.region)?
                        .unwrap_or(updated);
                }
            }
            if restored_peer_owned == 0 {
                binding.place_peers(head, Some(target.groups))?;
            }
            if updated.peer_borrowed > 0 {
                Ok(PeerTailReturn::Held {
                    layout: updated,
                    peer_scheduler,
                    peer_retained,
                    parked: park_count,
                    units: target_peer_units,
                    reach: target_peer_units,
                    requests: 0,
                })
            } else {
                Ok(PeerTailReturn::Ready {
                    layout: updated,
                    peer_scheduler,
                    parked: park_count,
                    restored_peer_owned,
                })
            }
        }
        TailBound::Held {
            kept_segs,
            units,
            reach,
            requests,
            resized,
        } => {
            let mut parked = 0_u32;
            if options.allow_partial_park
                && kept_segs < info.peer_mapped
                && (peer_retained || kept_segs <= target_peer_segs)
            {
                let partial_kept = kept_segs
                    .saturating_mul(info.seg_units)
                    .saturating_sub(peer_reserved);
                let mut layout_changed = false;
                let actual_units = if !resized && units > partial_kept {
                    let resized_units = held
                        .unlocked(|| {
                            ask(std::slice::from_ref(peer_inbox), |reply| {
                                Message::Resize(info.peer_region, partial_kept, reply)
                            })
                        })?
                        .into_iter()
                        .next()
                        .unwrap_or(units);
                    let Some(current) = binding.dual_layout(target.groups, target.region)? else {
                        return Ok(PeerTailReturn::Cancelled);
                    };
                    if current != info {
                        info = current;
                        layout_changed = true;
                    }
                    resized_units
                } else {
                    units
                };
                if !layout_changed {
                    let actual_segs = peer_reserved
                        .saturating_add(actual_units.max(partial_kept))
                        .div_ceil(info.seg_units)
                        .max(target_peer_segs);
                    let parkable = info.peer_mapped.saturating_sub(actual_segs).min(park_count);
                    if parkable > 0 && !(options.is_cancelled)() {
                        binding.park_dual_segments(
                            background,
                            target.groups,
                            info.peer_region,
                            parkable,
                        )?;
                        binding.place_peers(head, Some(target.groups))?;
                        parked = parkable;
                        if let Some(updated) = binding.dual_layout(target.groups, target.region)? {
                            info = updated;
                            if info.peer_borrowed == 0 {
                                return Ok(PeerTailReturn::Ready {
                                    layout: info,
                                    peer_scheduler,
                                    parked,
                                    restored_peer_owned: 0,
                                });
                            }
                        }
                    }
                }
            }
            Ok(PeerTailReturn::Held {
                layout: info,
                peer_scheduler,
                peer_retained,
                parked,
                units,
                reach,
                requests,
            })
        }
        TailBound::Ended { units } => Ok(PeerTailReturn::Ended { units }),
        TailBound::Unkept { requests, failure } => Ok(PeerTailReturn::Unkept { requests, failure }),
    }
}

/// Three-phase page relocation for returning handles owned by `target.region` that its writable
/// peer (`info.peer_region`) currently borrows, keeping every peer-owned handle and its live pages
/// in place without unmapping the writable half from its floor:
///
/// 1. Phase 1 (`relocate_dual_segments`): park every borrowed handle and VMM-alias each mover
///    handle at or above `L'` into a borrowed hole below `L'`.
/// 2. Phase 2 (`Message::Relocate`): atomically cap allocations at `L'`, adopt every movable page
///    at its alias destination `offset - shift`, lift the hole fence, and wait for every source
///    page past `L'` to repoint (zero-copy) and drain.
/// 3. Phase 3 (`Message::Resize` + `finish_relocate_dual_segments` + `place_peers`): shrink the
///    pool arena to `L'`, shrink the VMM extent and unmap alias sources once pre-repoint GPU
///    launches drain, and publish the updated layout.
#[allow(clippy::too_many_arguments)]
fn relocate_peer_borrowed_slots(
    background: &Background,
    peer_inbox: &Sender<Message>,
    peer_scheduler: usize,
    (peer_reserved, peer_part_bytes): (u32, u64),
    head: &StorageClient,
    binding: &WeightBinding,
    _held: &mut Restructuring<'_>,
    target: &PeerReturnTarget<'_>,
    info: DualLayout,
    is_cancelled: &dyn Fn() -> bool,
) -> Result<PeerTailReturn> {
    if is_cancelled() {
        return Ok(PeerTailReturn::Cancelled);
    }
    let slot_bytes = |slot: u32| -> u64 {
        u64::from(
            slot.saturating_mul(info.seg_units)
                .saturating_sub(peer_reserved),
        )
        .saturating_mul(peer_part_bytes)
    };
    let seg_bytes = u64::from(info.seg_units).saturating_mul(peer_part_bytes);
    let borrowed: Vec<(u64, u64)> = info
        .borrowed_slots()
        .iter()
        .map(|&slot| (slot_bytes(slot), slot_bytes(slot.saturating_add(1))))
        .filter(|&(start, end)| start < end)
        .collect();
    let aliases = info.relocation_aliases();
    let windows: Vec<(u64, u64, u64)> = aliases
        .iter()
        .map(|&(src_slot, dst_slot)| {
            let start = slot_bytes(src_slot);
            let end = slot_bytes(src_slot.saturating_add(1));
            let shift = u64::from(src_slot.saturating_sub(dst_slot)).saturating_mul(seg_bytes);
            (start, end, shift)
        })
        .filter(|&(start, end, _)| start < end)
        .collect();
    let new_peer_slots = info.peer_relocated_slots();
    let new_peer_units = new_peer_slots
        .saturating_mul(info.seg_units)
        .saturating_sub(peer_reserved);

    // Re-verify no blocking page remains in borrowed slots or non-relocatable mover slices.
    let blocking = ask(std::slice::from_ref(peer_inbox), |reply| {
        Message::RelocatePages {
            region: info.peer_region,
            borrowed: borrowed.clone(),
            movers: windows.clone(),
            reply,
        }
    })?
    .into_iter()
    .next()
    .ok_or_else(|| stopped(peer_scheduler))?;
    if !blocking.offsets.is_empty() {
        let reach = blocking
            .offsets
            .first()
            .copied()
            .unwrap_or(0)
            .div_ceil(peer_part_bytes);
        return Ok(PeerTailReturn::Held {
            layout: info,
            peer_scheduler,
            peer_retained: false,
            parked: 0,
            units: new_peer_units,
            reach: u32::try_from(reach).unwrap_or(u32::MAX),
            requests: 0,
        });
    }

    // Phase 1: park every borrowed handle and alias every mover handle into its hole.
    binding.relocate_dual_segments(background, target.groups, info.peer_region)?;

    // Phase 2: atomically cap allocations at `new_peer_units`, adopt all movable pages at their
    // alias destinations, lift the hole fence, and wait for every source page past
    // `new_peer_units` to repoint and drain.
    if !windows.is_empty() {
        let (drained_tx, drained_rx) = crossbeam_channel::bounded(1);
        peer_inbox
            .send(Message::Relocate {
                region: info.peer_region,
                new_units: new_peer_units,
                windows,
                drained: drained_tx,
            })
            .map_err(|_| stopped(peer_scheduler))?;
        drained_rx.recv().map_err(|_| stopped(peer_scheduler))?;
    }

    // Phase 3: shrink the pool arena to `new_peer_units`, shrink the VMM extent and unmap alias
    // sources once pre-repoint GPU launches drain, and publish the updated layout.
    let _ = ask(std::slice::from_ref(peer_inbox), |reply| {
        Message::Resize(info.peer_region, new_peer_units, reply)
    })?;
    if !aliases.is_empty() {
        binding.finish_relocate_dual_segments(background, target.groups, info.peer_region)?;
    }
    binding.place_peers(head, Some(target.groups))?;

    let updated = binding
        .dual_layout(target.groups, target.region)?
        .unwrap_or_else(|| info.clone());
    Ok(PeerTailReturn::Ready {
        layout: updated,
        peer_scheduler,
        parked: info.peer_borrowed,
        restored_peer_owned: aliases.len() as u32,
    })
}

/// Under `ExpandSingleSession` (`sessions <= 1`), shrinks `kv_ro` to `info.mapped`, withdraws the
/// already-unmapped tail past `info.mapped` from Storage Server's segment table, and atomically
/// transfers ownership of the borrowed handles to `Mutable` (`DualPoolInput::Rehome`).
///
/// Returns `Some((withdrawn_from, updated_info))` when the tail withdrawal and rehome ran.
pub(in crate::process::updates) fn try_rehome_unmapped_ro_tail(
    background: &Background,
    head: &StorageClient,
    (binding, held): (
        &WeightBinding,
        &mut crate::process::topology::binding::Restructuring<'_>,
    ),
    ro_inbox: Option<&Sender<Message>>,
    (ro_name, ro_index, ro_region, ro_reserved): (&str, usize, u8, u32),
    groups: &[GroupId],
    info: &crate::storage::pool::info::DualLayout,
) -> Result<Option<(usize, crate::storage::pool::info::DualLayout)>> {
    let single_session = head
        .server_region_state(ro_name)
        .ok()
        .and_then(|(_, _, sessions)| sessions)
        .is_some_and(|sessions| sessions <= 1);
    if !single_session {
        return Ok(None);
    }

    let mut current = info.clone();
    if let Some(inbox) = ro_inbox {
        let mapped_usable = current
            .mapped
            .saturating_mul(current.seg_units)
            .saturating_sub(ro_reserved);
        let _ = held.unlocked(|| {
            ask(std::slice::from_ref(inbox), |reply| {
                Message::Resize(ro_region, mapped_usable, reply)
            })
        })?;
        let Some(refreshed) = binding.dual_layout(groups, ro_region)? else {
            return Ok(None);
        };
        if refreshed.peer_borrowed == 0 {
            return Ok(None);
        }
        current = refreshed;
    }

    let (from, withdrawn) = withdraw_from(head, ro_index, current.mapped as usize);
    if withdrawn.is_err() || from > current.mapped as usize {
        return Ok(None);
    }

    let _ = binding.rehome_dual_segments(background, groups, current.peer_region)?;
    binding.place_peers(head, Some(groups))?;
    let updated = binding.dual_layout(groups, ro_region)?.unwrap_or(current);
    Ok(Some((from, updated)))
}

/// Allocates epoch-private `kv_rw` (`column = 3`) segments up to `target_rw_owned` (measured in
/// `DualPool` `Mutable`-owned segments to match `prepare_restore_subregion`) from unallocated GPU
/// quota without touching sibling `kv_ro` segments (`ExpandSingleSession`).
///
/// Uses `create_segments` directly so Storage Server `Allocate` can reclaim idle `kv_rw` segments
/// Allocates epoch-private `MutableArena` (`kv_rw`) segments directly from unallocated GPU quota
/// (up to `target_rw_owned`), maps newly owned handles into `kv_rw`, and refreshes peer placements.
///
/// Used by `expand_arena` to pull newly freed GPU quota (e.g. from a draining predecessor during
/// `trial` coexistence or post-promote takeover). If a multi-segment batch hits a quota refusal,
/// bisects `(rw_owned, target_rw_owned - 1)` in O(log N) calls to claim every segment that
/// currently fits in one flight instead of collapsing to single-segment trickles. Every exit path
/// (success, zero-growth `Ok(None)`, or `Err`) synchronizes `rw_demand_segments` back to actual
/// `DualPool` `owned` segments so `rw_demand_segments` never leaks inflated.
fn try_grow_private_rw(
    background: &Background,
    head: &StorageClient,
    binding: &WeightBinding,
    groups: &[GroupId],
    rw_num: u8,
    (rw_units, rw_owned, target_rw_owned): (u32, u32, u32),
) -> Result<Option<DualPoolSnapshot>> {
    let sync_demand = |fallback: u32| {
        let actual = binding
            .dual_layout(groups, rw_num)
            .ok()
            .flatten()
            .map_or(fallback, |layout| layout.owned);
        let _ = binding.set_dual_rw_demand(groups, rw_num, actual);
    };

    binding.set_dual_rw_demand(groups, rw_num, target_rw_owned)?;
    let created = match binding.create_segments(background, groups, rw_num, Some(target_rw_owned)) {
        Ok(_) => true,
        Err(error) if error.is_quota() && target_rw_owned > rw_owned.saturating_add(1) => {
            // Bisect `(rw_owned, target_rw_owned - 1)` to claim the maximal fitting prefix in one
            // expansion flight instead of falling straight back to `+1` segment.
            let mut lo = rw_owned;
            let mut hi = target_rw_owned.saturating_sub(1);
            let mut grew_any = false;
            while lo < hi {
                let mid = lo + (hi - lo).div_ceil(2);
                if let Err(err) = binding.set_dual_rw_demand(groups, rw_num, mid) {
                    sync_demand(lo);
                    return Err(err.into());
                }
                match binding.create_segments(background, groups, rw_num, Some(mid)) {
                    Ok(_) => {
                        grew_any = true;
                        lo = mid;
                    }
                    Err(quota_err) if quota_err.is_quota() => {
                        hi = mid.saturating_sub(1);
                    }
                    Err(other_err) => {
                        sync_demand(lo);
                        return Err(other_err.into());
                    }
                }
            }
            if !grew_any {
                sync_demand(rw_owned);
            }
            grew_any
        }
        Err(error) if error.is_quota() => {
            sync_demand(rw_owned);
            false
        }
        Err(error) => {
            sync_demand(rw_owned);
            return Err(error.into());
        }
    };
    if !created {
        return Ok(None);
    }

    let outcome = (|| -> Result<Option<DualPoolSnapshot>> {
        if let Some(after_rw) = binding.dual_layout(groups, rw_num)?
            && after_rw.parked_owned > 0
        {
            let _ = binding.map_free_segments(background, groups, rw_num, after_rw.parked_owned)?;
        }
        binding.place_peers(head, Some(groups))?;
        let Some(snapshot) = binding.dual_pool_units_versioned(groups, rw_num)? else {
            return Ok(None);
        };
        Ok((snapshot.rw_units > rw_units).then_some(snapshot))
    })();
    sync_demand(rw_owned);
    outcome
}

/// Releases any temporary epoch-private `kv_rw` overflow segments allocated beyond the
/// single-session conservation share (`max_segs - ro_owned`) during a shared-`kv_ro` drain or
/// trial coexistence once the epoch has finished draining.
///
/// Resizes each overflowing `kv_rw` region on its scheduler down to `keep_segs = max_segs -
/// ro_owned` first (honoring the `reached` reply), releases the excess segments through
/// [`super::release`], and syncs the updated `DualPool` mirror back to the scheduler. Returns
/// each non-zero `(Released, freed_bytes)` release so the caller can report `Shrunk` to the
/// daemon.
pub(crate) fn release_overflow_dual_rw(
    background: &Background,
    schedulers: &[Sender<Message>],
    head: &StorageClient,
    binding: &WeightBinding,
) -> Result<Vec<(Released, u64)>> {
    let pairs: Vec<(usize, u8, u8, u32, u32, Vec<GroupId>)> = {
        let (open, opened) = session(head)?;
        dual_pairs(&open, &opened)
            .into_iter()
            .filter_map(|(sched, rw_num, ro_num, groups)| {
                let rw_idx = index_of(&opened, rw_num).ok()?;
                let ro_idx = index_of(&opened, ro_num).ok()?;
                let rw_region = open.regions.get(rw_idx)?;
                let ro_region = open.regions.get(ro_idx)?;
                let max_dual = rw_region
                    .units
                    .min(rw_region.limit.saturating_sub(rw_region.reserved))
                    .min(
                        ro_region
                            .units
                            .min(ro_region.limit.saturating_sub(ro_region.reserved)),
                    );
                Some((sched, rw_num, ro_num, rw_region.reserved, max_dual, groups))
            })
            .collect()
    };

    let mut freed = Vec::new();
    for (sched, rw_num, ro_num, rw_reserved, max_dual, groups) in pairs {
        let (Some(rw_layout), Some(ro_layout)) = (
            binding.dual_layout(&groups, rw_num)?,
            binding.dual_layout(&groups, ro_num)?,
        ) else {
            continue;
        };
        if rw_layout.seg_units == 0 {
            continue;
        }
        let max_segs = max_dual.saturating_add(rw_reserved) / rw_layout.seg_units;
        let keep_segs = max_segs.saturating_sub(ro_layout.owned);
        if rw_layout.owned <= keep_segs {
            continue;
        }
        let keep_usable = keep_segs
            .saturating_mul(rw_layout.seg_units)
            .saturating_sub(rw_reserved);
        let Some(inbox) = schedulers.get(sched) else {
            continue;
        };
        let (reply, replied) = crossbeam_channel::bounded(1);
        if inbox
            .send(Message::Resize(rw_num, keep_usable, reply))
            .is_err()
        {
            continue;
        }
        let Some(reached) = receive(replied)? else {
            continue;
        };
        let target_usable = reached.max(keep_usable);
        let (devices, bytes) =
            super::release(background, schedulers, head, binding, rw_num, target_usable)?;
        if let Some(DualPoolSnapshot {
            ro_units,
            rw_units,
            free_units,
            version,
            ..
        }) = binding.dual_pool_units_versioned(&groups, rw_num)?
        {
            let total_units = ro_units.saturating_add(rw_units).saturating_add(free_units);
            let _ = inbox.send(Message::PoolCapacity(rw_num, total_units, version));
            let _ = inbox.send(Message::PoolFree(rw_num, free_units, version));
        }
        if let Some(after_rw) = binding.dual_layout(&groups, rw_num)? {
            let _ = binding.set_dual_rw_demand(&groups, rw_num, after_rw.owned);
        }
        if bytes > 0 {
            tracing::info!(
                rw_num,
                ro_num,
                owned_before = rw_layout.owned,
                keep_segs,
                bytes,
                "released idle overflow epoch-private kv_rw segments on drain completion"
            );
            freed.push((devices, bytes));
        }
    }
    Ok(freed)
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::sync::atomic::{AtomicU32, Ordering};
    use std::sync::{Arc, Mutex};

    use storage::runtime::{self, Class, GroupId, Medium, Open, Region};
    use testkit::LONG;
    use testkit::serving::{DEPLOYMENT, StorageServer};

    use super::{ExpandRequest, expand_arena};
    use crate::executor::messages::{
        DataOperation, FromPeer, MainProcessRequest, MainProcessResponse, MainProcessResponseError,
        OperatedReply, ToPeer,
    };
    use crate::executor::peers::{Liveness, Remote, accept, register};
    use crate::process::topology::binding::{Target, WeightBinding};
    use crate::scheduler::Message;
    use crate::storage::client::StorageClient;
    use crate::storage::pool::info::DualLayout;

    /// Regression: under shared `kv_ro` (`ro_sessions == 2`), `expand_arena` for epoch-private
    /// `kv_rw` must target `DualPool` `owned` count (`rw_owned + want_segs`, NOT `rw_mapped +
    /// want_segs`) when `kv_ro` has borrowed `Mutable` segments (`rw_owned > rw_mapped`), AND
    /// must synchronize `rw_demand_segments` back to actual `owned` on both zero-growth `Ok(None)`
    /// and post-create `Err` paths so `rw_demand_segments` never leaks inflated.
    #[test]
    fn shared_ro_private_rw_grow_targets_owned_count_and_resets_demand_on_no_growth_or_error() {
        platform::background::run(platform::Admission::Immediate, |background| {
            const SEG_UNITS: u32 = 16;
            const UNIT_BYTES: u64 = 4096;
            const MAX_SEGS: u32 = 10;
            const G0: GroupId = GroupId(0);

            let server = StorageServer::start();
            let make_open = |epoch: u64, rw_name: &str| Open {
                oldest: runtime::VERSIONS.oldest(),
                newest: Some(runtime::VERSIONS.newest()),
                epoch,
                trial: false,
                regions: vec![
                    Region {
                        name: rw_name.to_owned(),
                        tier: Medium::Device,
                        space: rw_name.to_owned(),
                        unit_bytes: UNIT_BYTES,
                        part_bytes: UNIT_BYTES,
                        reserved: 1,
                        units: MAX_SEGS * SEG_UNITS - 1,
                        limit: MAX_SEGS * SEG_UNITS,
                        segments: Vec::new(),
                        memory: String::new(),
                    },
                    Region {
                        name: "kv-ro-shared".to_owned(),
                        tier: Medium::Device,
                        space: "kv-ro-shared".to_owned(),
                        unit_bytes: UNIT_BYTES,
                        part_bytes: UNIT_BYTES,
                        reserved: 1,
                        units: MAX_SEGS * SEG_UNITS - 1,
                        limit: MAX_SEGS * SEG_UNITS,
                        segments: Vec::new(),
                        memory: String::new(),
                    },
                    Region {
                        name: "slots".to_owned(),
                        tier: Medium::Device,
                        space: "slots".to_owned(),
                        unit_bytes: 256,
                        part_bytes: 256,
                        reserved: 1,
                        units: 4,
                        limit: 5,
                        segments: Vec::new(),
                        memory: String::new(),
                    },
                ],
                classes: vec![
                    Class {
                        units: 1,
                        host: None,
                        tensors: [0; 32],
                        encoding: [0; 32],
                        context: None,
                        pages: Vec::new(),
                    },
                    Class {
                        units: 0,
                        host: None,
                        tensors: [0; 32],
                        encoding: [0; 32],
                        context: None,
                        pages: Vec::new(),
                    },
                ],
                trajectory: 1,
                groups: vec![runtime::Group {
                    id: G0,
                    memory: "m0".to_owned(),
                    slots: 2,
                    regions: vec![vec![0, 1], Vec::new()],
                    receives: Vec::new(),
                    parts: Vec::new(),
                }],
                schedulers: vec![vec![G0]],
            };

            let head1 = StorageClient::connect_head(
                &server.socket,
                DEPLOYMENT,
                1,
                1,
                server.claim(1),
                crate::storage::client::StorageContext::default(),
            )
            .expect("head 1");
            let _pairs1 = head1.open(make_open(1, "kv-rw-1")).expect("open 1");
            // Second live epoch sharing `kv-ro-shared` so `ro_sessions == 2, rw_sessions == 1`.
            let head2 = StorageClient::connect_head(
                &server.socket,
                DEPLOYMENT,
                2,
                2,
                server.claim(2),
                crate::storage::client::StorageContext::default(),
            )
            .expect("head 2");
            let _pairs2 = head2.open(make_open(2, "kv-rw-2")).expect("open 2");
            let (_, opened) = head1.session().expect("session 1");
            let rw_num = opened.regions[0].0;
            let ro_num = opened.regions[1].0;

            // `kv_rw` has `mapped = 2` but `owned = 4` (2 `Mutable`-owned handles borrowed by `ro`,
            // which has `mapped = 4, owned = 2`).
            let rw_mapped = Arc::new(AtomicU32::new(2));
            let rw_owned = Arc::new(AtomicU32::new(4));
            let ro_mapped = Arc::new(AtomicU32::new(4));
            let ro_owned = Arc::new(AtomicU32::new(2));
            let fail_places = Arc::new(std::sync::atomic::AtomicBool::new(false));
            let grant_on_create = Arc::new(std::sync::atomic::AtomicBool::new(false));
            let create_targets = Arc::new(Mutex::new(Vec::<Option<u32>>::new()));
            let demand_history = Arc::new(Mutex::new(Vec::<u32>::new()));

            let rw_mapped_bg = Arc::clone(&rw_mapped);
            let rw_owned_bg = Arc::clone(&rw_owned);
            let ro_mapped_bg = Arc::clone(&ro_mapped);
            let ro_owned_bg = Arc::clone(&ro_owned);
            let fail_places_bg = Arc::clone(&fail_places);
            let grant_on_create_bg = Arc::clone(&grant_on_create);
            let create_targets_bg = Arc::clone(&create_targets);
            let demand_history_bg = Arc::clone(&demand_history);

            let listener = service::Listener::bind(&"127.0.0.1:0".parse().unwrap()).unwrap();
            let address = listener.endpoint().to_string();
            let peer_thread = std::thread::spawn(move || {
                let mut channel = register(&address, 1, 1, LONG).expect("register peer");
                loop {
                    let Some(ToPeer { id, request }) = channel.recv::<ToPeer>(LONG).unwrap() else {
                        continue;
                    };
                    match request {
                        MainProcessRequest::Data { operation } => {
                            let response = match &operation {
                                DataOperation::DualPoolUnits { .. } => {
                                    MainProcessResponse::Operated {
                                        reply: OperatedReply::DualPool(Some((
                                            ro_mapped_bg.load(Ordering::Acquire) * SEG_UNITS,
                                            rw_mapped_bg.load(Ordering::Acquire) * SEG_UNITS,
                                            0,
                                            SEG_UNITS,
                                        ))),
                                    }
                                }
                                DataOperation::DualLayout { region, .. } => {
                                    let (mapped, peer_mapped, owned, peer_region) =
                                        if *region == rw_num {
                                            (
                                                rw_mapped_bg.load(Ordering::Acquire),
                                                ro_mapped_bg.load(Ordering::Acquire),
                                                rw_owned_bg.load(Ordering::Acquire),
                                                ro_num,
                                            )
                                        } else {
                                            (
                                                ro_mapped_bg.load(Ordering::Acquire),
                                                rw_mapped_bg.load(Ordering::Acquire),
                                                ro_owned_bg.load(Ordering::Acquire),
                                                rw_num,
                                            )
                                        };
                                    MainProcessResponse::Operated {
                                        reply: OperatedReply::DualLayout(Some(DualLayout {
                                            peer_region,
                                            mapped,
                                            peer_mapped,
                                            peer_borrowed: 0,
                                            peer_borrowed_floor: 0,
                                            peer_borrowed_slots: Vec::new(),
                                            peer_relocation_aliases: Vec::new(),
                                            parked_owned: 0,
                                            peer_parked_owned: 0,
                                            borrowed_tail: 0,
                                            owned,
                                            seg_units: SEG_UNITS,
                                        })),
                                    }
                                }
                                DataOperation::SetDualRwDemand {
                                    demand_segments, ..
                                } => {
                                    demand_history_bg.lock().unwrap().push(*demand_segments);
                                    MainProcessResponse::Operated {
                                        reply: OperatedReply::Unit,
                                    }
                                }
                                DataOperation::CreateSegments { to, .. } => {
                                    create_targets_bg.lock().unwrap().push(*to);
                                    if grant_on_create_bg.load(Ordering::Acquire)
                                        && let Some(target) = *to
                                    {
                                        let prev = rw_owned_bg.swap(target, Ordering::AcqRel);
                                        rw_mapped_bg.fetch_add(
                                            target.saturating_sub(prev),
                                            Ordering::AcqRel,
                                        );
                                    }
                                    MainProcessResponse::Operated {
                                        reply: OperatedReply::Tables(vec![None]),
                                    }
                                }
                                DataOperation::Places { .. } => {
                                    if fail_places_bg.load(Ordering::Acquire) {
                                        MainProcessResponse::Error {
                                            error: MainProcessResponseError::non_fatal(
                                                "simulated place_peers failure",
                                            ),
                                            requests: Vec::new(),
                                            ended: 0,
                                        }
                                    } else {
                                        MainProcessResponse::Operated {
                                            reply: OperatedReply::Places(Vec::new()),
                                        }
                                    }
                                }
                                other => panic!("unexpected peer op: {other:?}"),
                            };
                            channel
                                .deliver(&FromPeer { id, response })
                                .expect("deliver reply");
                        }
                        MainProcessRequest::Close => return,
                        other => panic!("unexpected peer req: {other:?}"),
                    }
                }
            });

            let (accepted, channel) = accept(&listener, 1, 1, LONG).unwrap().pop().unwrap();
            let remote = Remote::spawn(accepted, channel, Liveness::new(Arc::new(|| {}))).unwrap();
            let config = testkit::serving::launch().engine_config;
            let binding = WeightBinding::new(
                Vec::new(),
                Target::of(&config, BTreeMap::new()),
                vec![(vec![G0], Arc::clone(&remote))],
            );
            let (tx, rx) = crossbeam_channel::unbounded();

            // Case 1: `CreateSegments` succeeds with zero growth (`grant_on_create == false`).
            // Must pass `target = rw_owned (4) + 1 = 5` (NOT `rw_mapped (2) + 1 = 3 <= rw_owned`),
            // reset `rw_demand_segments` back to `4`, and deliver `CancelExpand`.
            expand_arena(
                background,
                &tx,
                &head1,
                &binding,
                false,
                ExpandRequest {
                    target: rw_num,
                    donor: ro_num,
                    units: SEG_UNITS,
                    flight_id: crate::scheduler::ExpandFlightId::Policy(1),
                },
            )
            .unwrap();
            assert_eq!(*create_targets.lock().unwrap(), vec![Some(5)]);
            assert_eq!(*demand_history.lock().unwrap(), vec![5, 4]);
            let mut saw_cancel = false;
            while let Ok(msg) = rx.try_recv() {
                if matches!(
                    msg,
                    Message::CancelExpand {
                        target,
                        flight_id: crate::scheduler::ExpandFlightId::Policy(1),
                        ..
                    } if target == rw_num
                ) {
                    saw_cancel = true;
                }
            }
            assert!(
                saw_cancel,
                "zero-growth shared-ro attempt must emit CancelExpand"
            );

            // Case 2: Post-create `place_peers` returns `Err`. Must still reset `rw_demand_segments`
            // to actual `owned` (`5`) and deliver `CancelExpand` before returning `Err`.
            create_targets.lock().unwrap().clear();
            demand_history.lock().unwrap().clear();
            grant_on_create.store(true, Ordering::Release);
            fail_places.store(true, Ordering::Release);
            let err = expand_arena(
                background,
                &tx,
                &head1,
                &binding,
                false,
                ExpandRequest {
                    target: rw_num,
                    donor: ro_num,
                    units: SEG_UNITS,
                    flight_id: crate::scheduler::ExpandFlightId::Policy(2),
                },
            );
            assert!(err.is_err());
            assert_eq!(*create_targets.lock().unwrap(), vec![Some(5)]);
            assert_eq!(*demand_history.lock().unwrap(), vec![5, 5]);
            let mut saw_cancel_err = false;
            while let Ok(msg) = rx.try_recv() {
                if matches!(
                    msg,
                    Message::CancelExpand {
                        target,
                        flight_id: crate::scheduler::ExpandFlightId::Policy(2),
                        ..
                    } if target == rw_num
                ) {
                    saw_cancel_err = true;
                }
            }
            assert!(
                saw_cancel_err,
                "post-create error must emit CancelExpand so rw_quota_grow_in_flight never leaks"
            );

            drop(binding);
            remote.close();
            peer_thread.join().unwrap();
            drop(head2);
            drop(head1);
            drop(server);
        })
    }

    /// Regression: under a single live session (`ro_sessions == 1, rw_sessions == 1`), when a
    /// promoted standby has `rw_owned == 0` and `kv_ro` is already at its 1-segment floor
    /// (`ro_owned == 1`) with unallocated capacity below `max_dual`, `expand_arena` must grow
    /// epoch-private `kv_rw` segments directly from GPU quota instead of hitting `MIN_DONOR_SEGS`
    /// and stalling permanently at `slots: 0` with `CancelExpand { donor_pinned: true }`.
    #[test]
    fn single_session_rw_grows_from_unallocated_quota_when_ro_at_one_segment_floor() {
        platform::background::run(platform::Admission::Immediate, |background| {
            const SEG_UNITS: u32 = 16;
            const UNIT_BYTES: u64 = 4096;
            const MAX_SEGS: u32 = 10;
            const G0: GroupId = GroupId(0);

            let server = StorageServer::start();
            let open = Open {
                oldest: runtime::VERSIONS.oldest(),
                newest: Some(runtime::VERSIONS.newest()),
                epoch: 1,
                trial: false,
                regions: vec![
                    Region {
                        name: "kv-rw-solo".to_owned(),
                        tier: Medium::Device,
                        space: "kv-rw-solo".to_owned(),
                        unit_bytes: UNIT_BYTES,
                        part_bytes: UNIT_BYTES,
                        reserved: 1,
                        units: MAX_SEGS * SEG_UNITS - 1,
                        limit: MAX_SEGS * SEG_UNITS,
                        segments: Vec::new(),
                        memory: String::new(),
                    },
                    Region {
                        name: "kv-ro-solo".to_owned(),
                        tier: Medium::Device,
                        space: "kv-ro-solo".to_owned(),
                        unit_bytes: UNIT_BYTES,
                        part_bytes: UNIT_BYTES,
                        reserved: 1,
                        units: MAX_SEGS * SEG_UNITS - 1,
                        limit: MAX_SEGS * SEG_UNITS,
                        segments: Vec::new(),
                        memory: String::new(),
                    },
                    Region {
                        name: "slots".to_owned(),
                        tier: Medium::Device,
                        space: "slots".to_owned(),
                        unit_bytes: 256,
                        part_bytes: 256,
                        reserved: 1,
                        units: 4,
                        limit: 5,
                        segments: Vec::new(),
                        memory: String::new(),
                    },
                ],
                classes: vec![
                    Class {
                        units: 1,
                        host: None,
                        tensors: [0; 32],
                        encoding: [0; 32],
                        context: None,
                        pages: Vec::new(),
                    },
                    Class {
                        units: 0,
                        host: None,
                        tensors: [0; 32],
                        encoding: [0; 32],
                        context: None,
                        pages: Vec::new(),
                    },
                ],
                trajectory: 1,
                groups: vec![runtime::Group {
                    id: G0,
                    memory: "m0".to_owned(),
                    slots: 2,
                    regions: vec![vec![0, 1], Vec::new()],
                    receives: Vec::new(),
                    parts: Vec::new(),
                }],
                schedulers: vec![vec![G0]],
            };

            let head = StorageClient::connect_head(
                &server.socket,
                DEPLOYMENT,
                1,
                1,
                server.claim(1),
                crate::storage::client::StorageContext::default(),
            )
            .expect("head");
            let _pairs = head.open(open).expect("open solo");
            let (_, opened) = head.session().expect("session");
            let rw_num = opened.regions[0].0;
            let ro_num = opened.regions[1].0;

            // `kv_ro` sits at its 1-segment floor and `kv_rw` has 0 segments (`slots: 0`), while
            // `ro_owned + rw_owned == 1 < MAX_SEGS`.
            let rw_mapped = Arc::new(AtomicU32::new(0));
            let rw_owned = Arc::new(AtomicU32::new(0));
            let ro_mapped = Arc::new(AtomicU32::new(1));
            let ro_owned = Arc::new(AtomicU32::new(1));
            let create_targets = Arc::new(Mutex::new(Vec::<Option<u32>>::new()));

            let rw_mapped_bg = Arc::clone(&rw_mapped);
            let rw_owned_bg = Arc::clone(&rw_owned);
            let ro_mapped_bg = Arc::clone(&ro_mapped);
            let ro_owned_bg = Arc::clone(&ro_owned);
            let create_targets_bg = Arc::clone(&create_targets);

            let listener = service::Listener::bind(&"127.0.0.1:0".parse().unwrap()).unwrap();
            let address = listener.endpoint().to_string();
            let peer_thread = std::thread::spawn(move || {
                let mut channel = register(&address, 1, 1, LONG).expect("register peer");
                loop {
                    let Some(ToPeer { id, request }) = channel.recv::<ToPeer>(LONG).unwrap() else {
                        continue;
                    };
                    match request {
                        MainProcessRequest::Data { operation } => {
                            let response = match &operation {
                                DataOperation::DualPoolUnits { .. } => {
                                    MainProcessResponse::Operated {
                                        reply: OperatedReply::DualPool(Some((
                                            ro_mapped_bg.load(Ordering::Acquire) * SEG_UNITS,
                                            rw_mapped_bg.load(Ordering::Acquire) * SEG_UNITS,
                                            0,
                                            SEG_UNITS,
                                        ))),
                                    }
                                }
                                DataOperation::DualLayout { region, .. } => {
                                    let (mapped, peer_mapped, owned, peer_region) =
                                        if *region == rw_num {
                                            (
                                                rw_mapped_bg.load(Ordering::Acquire),
                                                ro_mapped_bg.load(Ordering::Acquire),
                                                rw_owned_bg.load(Ordering::Acquire),
                                                ro_num,
                                            )
                                        } else {
                                            (
                                                ro_mapped_bg.load(Ordering::Acquire),
                                                rw_mapped_bg.load(Ordering::Acquire),
                                                ro_owned_bg.load(Ordering::Acquire),
                                                rw_num,
                                            )
                                        };
                                    MainProcessResponse::Operated {
                                        reply: OperatedReply::DualLayout(Some(DualLayout {
                                            peer_region,
                                            mapped,
                                            peer_mapped,
                                            peer_borrowed: 0,
                                            peer_borrowed_floor: 0,
                                            peer_borrowed_slots: Vec::new(),
                                            peer_relocation_aliases: Vec::new(),
                                            parked_owned: 0,
                                            peer_parked_owned: 0,
                                            borrowed_tail: 0,
                                            owned,
                                            seg_units: SEG_UNITS,
                                        })),
                                    }
                                }
                                DataOperation::SetDualRwDemand { .. } => {
                                    MainProcessResponse::Operated {
                                        reply: OperatedReply::Unit,
                                    }
                                }
                                DataOperation::CreateSegments { to, .. } => {
                                    create_targets_bg.lock().unwrap().push(*to);
                                    if let Some(target) = *to {
                                        let prev = rw_owned_bg.swap(target, Ordering::AcqRel);
                                        rw_mapped_bg.fetch_add(
                                            target.saturating_sub(prev),
                                            Ordering::AcqRel,
                                        );
                                    }
                                    MainProcessResponse::Operated {
                                        reply: OperatedReply::Tables(vec![None]),
                                    }
                                }
                                DataOperation::Places { .. } => MainProcessResponse::Operated {
                                    reply: OperatedReply::Places(Vec::new()),
                                },
                                other => panic!("unexpected peer op: {other:?}"),
                            };
                            channel
                                .deliver(&FromPeer { id, response })
                                .expect("deliver reply");
                        }
                        MainProcessRequest::Close => return,
                        other => panic!("unexpected peer req: {other:?}"),
                    }
                }
            });

            let (accepted, channel) = accept(&listener, 1, 1, LONG).unwrap().pop().unwrap();
            let remote = Remote::spawn(accepted, channel, Liveness::new(Arc::new(|| {}))).unwrap();
            let config = testkit::serving::launch().engine_config;
            let binding = WeightBinding::new(
                Vec::new(),
                Target::of(&config, BTreeMap::new()),
                vec![(vec![G0], Arc::clone(&remote))],
            );
            let (tx, rx) = crossbeam_channel::unbounded();
            let resized = Arc::new(Mutex::new(Vec::<(u8, u32)>::new()));
            let resized_bg = Arc::clone(&resized);
            let scheduler_thread = std::thread::spawn(move || {
                while let Ok(msg) = rx.recv() {
                    match msg {
                        Message::Resize(region, units, reply) => {
                            resized_bg.lock().unwrap().push((region, units));
                            let _ = reply.send(units);
                        }
                        Message::ExpandResize(region, units, reply) => {
                            resized_bg.lock().unwrap().push((region, units));
                            let _ = reply.send(Some(units));
                        }
                        Message::CancelExpand {
                            target,
                            donor_pinned,
                            ..
                        } => panic!(
                            "unexpected CancelExpand(target={target}, donor_pinned={donor_pinned}) \
                             when unallocated GPU quota can grow kv_rw"
                        ),
                        _ => {}
                    }
                }
            });

            expand_arena(
                background,
                &tx,
                &head,
                &binding,
                false,
                ExpandRequest {
                    target: rw_num,
                    donor: ro_num,
                    units: SEG_UNITS,
                    flight_id: crate::scheduler::ExpandFlightId::Policy(1),
                },
            )
            .unwrap();
            drop(tx);
            scheduler_thread.join().unwrap();

            // Single-session `kv_rw` quota growth honors the exact verified `want_segs` demand (1
            // segment) without inflating urgent `ExpandArena` flights.
            assert_eq!(*create_targets.lock().unwrap(), vec![Some(1)]);
            assert_eq!(rw_owned.load(Ordering::Acquire), 1);
            assert_eq!(rw_mapped.load(Ordering::Acquire), 1);
            assert_eq!(*resized.lock().unwrap(), vec![(rw_num, SEG_UNITS - 1)]);

            drop(binding);
            remote.close();
            peer_thread.join().unwrap();
            drop(head);
            drop(server);
        })
    }

    /// Regression: when a multi-segment epoch-private `kv_rw` quota expansion (`want_segs = 8`)
    /// exceeds the currently free GPU quota (`ceiling = 5`), `try_grow_private_rw` must bisect to
    /// the maximal fitting prefix (`5` segments) in one flight instead of collapsing to `+1`.
    #[test]
    fn expand_arena_bisects_partial_quota_into_multi_segment_private_rw_grow() {
        platform::background::run(platform::Admission::Immediate, |background| {
            const SEG_UNITS: u32 = 16;
            const UNIT_BYTES: u64 = 4096;
            const MAX_SEGS: u32 = 12;
            const QUOTA_CEILING: u32 = 5;
            const G0: GroupId = GroupId(0);

            let server = StorageServer::start();
            let open = Open {
                oldest: runtime::VERSIONS.oldest(),
                newest: Some(runtime::VERSIONS.newest()),
                epoch: 1,
                trial: false,
                regions: vec![
                    Region {
                        name: "kv-rw-bisect".to_owned(),
                        tier: Medium::Device,
                        space: "kv-rw-bisect".to_owned(),
                        unit_bytes: UNIT_BYTES,
                        part_bytes: UNIT_BYTES,
                        reserved: 1,
                        units: MAX_SEGS * SEG_UNITS - 1,
                        limit: MAX_SEGS * SEG_UNITS,
                        segments: Vec::new(),
                        memory: String::new(),
                    },
                    Region {
                        name: "kv-ro-bisect".to_owned(),
                        tier: Medium::Device,
                        space: "kv-ro-bisect".to_owned(),
                        unit_bytes: UNIT_BYTES,
                        part_bytes: UNIT_BYTES,
                        reserved: 1,
                        units: MAX_SEGS * SEG_UNITS - 1,
                        limit: MAX_SEGS * SEG_UNITS,
                        segments: Vec::new(),
                        memory: String::new(),
                    },
                    Region {
                        name: "slots".to_owned(),
                        tier: Medium::Device,
                        space: "slots".to_owned(),
                        unit_bytes: 256,
                        part_bytes: 256,
                        reserved: 1,
                        units: 4,
                        limit: 5,
                        segments: Vec::new(),
                        memory: String::new(),
                    },
                ],
                classes: vec![
                    Class {
                        units: 1,
                        host: None,
                        tensors: [0; 32],
                        encoding: [0; 32],
                        context: None,
                        pages: Vec::new(),
                    },
                    Class {
                        units: 0,
                        host: None,
                        tensors: [0; 32],
                        encoding: [0; 32],
                        context: None,
                        pages: Vec::new(),
                    },
                ],
                trajectory: 1,
                groups: vec![runtime::Group {
                    id: G0,
                    memory: "m0".to_owned(),
                    slots: 2,
                    regions: vec![vec![0, 1], Vec::new()],
                    receives: Vec::new(),
                    parts: Vec::new(),
                }],
                schedulers: vec![vec![G0]],
            };
            let head = StorageClient::connect_head(
                &server.socket,
                DEPLOYMENT,
                1,
                1,
                server.claim(1),
                crate::storage::client::StorageContext::default(),
            )
            .expect("head");
            let _pairs = head.open(open).expect("open bisect");
            let (_, opened) = head.session().expect("session");
            let rw_num = opened.regions[0].0;
            let ro_num = opened.regions[1].0;

            let rw_mapped = Arc::new(AtomicU32::new(0));
            let rw_owned = Arc::new(AtomicU32::new(0));
            let ro_mapped = Arc::new(AtomicU32::new(1));
            let ro_owned = Arc::new(AtomicU32::new(1));
            let demand_history = Arc::new(Mutex::new(Vec::<u32>::new()));

            let rw_mapped_bg = Arc::clone(&rw_mapped);
            let rw_owned_bg = Arc::clone(&rw_owned);
            let ro_mapped_bg = Arc::clone(&ro_mapped);
            let ro_owned_bg = Arc::clone(&ro_owned);
            let demand_history_bg = Arc::clone(&demand_history);

            let listener = service::Listener::bind(&"127.0.0.1:0".parse().unwrap()).unwrap();
            let address = listener.endpoint().to_string();
            let peer_thread = std::thread::spawn(move || {
                let mut channel = register(&address, 1, 1, LONG).expect("register peer");
                loop {
                    let Some(ToPeer { id, request }) = channel.recv::<ToPeer>(LONG).unwrap() else {
                        continue;
                    };
                    match request {
                        MainProcessRequest::Data { operation } => {
                            let response = match &operation {
                                DataOperation::DualPoolUnits { .. } => {
                                    MainProcessResponse::Operated {
                                        reply: OperatedReply::DualPool(Some((
                                            ro_mapped_bg.load(Ordering::Acquire) * SEG_UNITS,
                                            rw_mapped_bg.load(Ordering::Acquire) * SEG_UNITS,
                                            0,
                                            SEG_UNITS,
                                        ))),
                                    }
                                }
                                DataOperation::DualLayout { region, .. } => {
                                    let (mapped, peer_mapped, owned, peer_region) =
                                        if *region == rw_num {
                                            (
                                                rw_mapped_bg.load(Ordering::Acquire),
                                                ro_mapped_bg.load(Ordering::Acquire),
                                                rw_owned_bg.load(Ordering::Acquire),
                                                ro_num,
                                            )
                                        } else {
                                            (
                                                ro_mapped_bg.load(Ordering::Acquire),
                                                rw_mapped_bg.load(Ordering::Acquire),
                                                ro_owned_bg.load(Ordering::Acquire),
                                                rw_num,
                                            )
                                        };
                                    MainProcessResponse::Operated {
                                        reply: OperatedReply::DualLayout(Some(DualLayout {
                                            peer_region,
                                            mapped,
                                            peer_mapped,
                                            peer_borrowed: 0,
                                            peer_borrowed_floor: 0,
                                            peer_borrowed_slots: Vec::new(),
                                            peer_relocation_aliases: Vec::new(),
                                            parked_owned: 0,
                                            peer_parked_owned: 0,
                                            borrowed_tail: 0,
                                            owned,
                                            seg_units: SEG_UNITS,
                                        })),
                                    }
                                }
                                DataOperation::SetDualRwDemand {
                                    demand_segments, ..
                                } => {
                                    demand_history_bg.lock().unwrap().push(*demand_segments);
                                    MainProcessResponse::Operated {
                                        reply: OperatedReply::Unit,
                                    }
                                }
                                DataOperation::CreateSegments { to, .. } => {
                                    let target = to.unwrap_or(0);
                                    if target > QUOTA_CEILING {
                                        let mut error = MainProcessResponseError::non_fatal(
                                            format!("GPU quota refuses {target} segments"),
                                        );
                                        error.quota = true;
                                        MainProcessResponse::Error {
                                            error,
                                            requests: Vec::new(),
                                            ended: 0,
                                        }
                                    } else {
                                        let prev = rw_owned_bg.swap(target, Ordering::AcqRel);
                                        rw_mapped_bg.fetch_add(
                                            target.saturating_sub(prev),
                                            Ordering::AcqRel,
                                        );
                                        MainProcessResponse::Operated {
                                            reply: OperatedReply::Tables(vec![None]),
                                        }
                                    }
                                }
                                DataOperation::Places { .. } => MainProcessResponse::Operated {
                                    reply: OperatedReply::Places(Vec::new()),
                                },
                                other => panic!("unexpected peer op: {other:?}"),
                            };
                            channel
                                .deliver(&FromPeer { id, response })
                                .expect("deliver reply");
                        }
                        MainProcessRequest::Close => return,
                        other => panic!("unexpected peer req: {other:?}"),
                    }
                }
            });

            let (accepted, channel) = accept(&listener, 1, 1, LONG).unwrap().pop().unwrap();
            let remote = Remote::spawn(accepted, channel, Liveness::new(Arc::new(|| {}))).unwrap();
            let config = testkit::serving::launch().engine_config;
            let binding = WeightBinding::new(
                Vec::new(),
                Target::of(&config, BTreeMap::new()),
                vec![(vec![G0], Arc::clone(&remote))],
            );
            let (tx, rx) = crossbeam_channel::unbounded();
            let resized = Arc::new(Mutex::new(Vec::<(u8, u32)>::new()));
            let resized_bg = Arc::clone(&resized);
            let scheduler_thread = std::thread::spawn(move || {
                while let Ok(msg) = rx.recv() {
                    match msg {
                        Message::Resize(region, units, reply) => {
                            resized_bg.lock().unwrap().push((region, units));
                            let _ = reply.send(units);
                        }
                        Message::ExpandResize(region, units, reply) => {
                            resized_bg.lock().unwrap().push((region, units));
                            let _ = reply.send(Some(units));
                        }
                        _ => {}
                    }
                }
            });

            expand_arena(
                background,
                &tx,
                &head,
                &binding,
                false,
                ExpandRequest {
                    target: rw_num,
                    donor: ro_num,
                    units: 8 * SEG_UNITS,
                    flight_id: crate::scheduler::ExpandFlightId::Policy(1),
                },
            )
            .unwrap();
            drop(tx);
            scheduler_thread.join().unwrap();

            assert_eq!(
                rw_owned.load(Ordering::Acquire),
                QUOTA_CEILING,
                "partial-quota multi-segment ExpandArena must bisect to full fitting ceiling (5), \
                 not collapse to 1 segment"
            );
            assert_eq!(rw_mapped.load(Ordering::Acquire), QUOTA_CEILING);
            assert_eq!(
                *resized.lock().unwrap(),
                vec![(rw_num, QUOTA_CEILING * SEG_UNITS - 1)]
            );
            assert_eq!(
                demand_history.lock().unwrap().last().copied(),
                Some(QUOTA_CEILING),
                "rw_demand_segments must synchronize to achieved owned count"
            );

            drop(binding);
            remote.close();
            peer_thread.join().unwrap();
            drop(head);
            drop(server);
        })
    }

    /// Regression for `#2156` Item 1: when `MigrateDualSegments` fails with a fatal partial-unmap
    /// divergence (`MainProcessResponseError::fatal`), `expand_arena` MUST NOT restore donor
    /// `BufferPool` capacity over unmapped slots and MUST surface an error carrying
    /// `has_partial_unmap(&err) == true` so `EpochLoop` fails the engine immediately.
    #[test]
    fn expand_arena_partial_unmap_skips_donor_restore_and_surfaces_fatal_error() {
        platform::background::run(platform::Admission::Immediate, |background| {
            use crate::scheduler::TailState;

            const SEG_UNITS: u32 = 8;
            const MAX_SEGS: u32 = 4;
            const UNIT_BYTES: u64 = 1024;
            const G0: GroupId = GroupId(0);

            let server = StorageServer::start();
            let open = Open {
                oldest: runtime::VERSIONS.oldest(),
                newest: Some(runtime::VERSIONS.newest()),
                epoch: 1,
                trial: false,
                regions: vec![
                    Region {
                        name: "kv_rw".to_owned(),
                        tier: Medium::Device,
                        space: "kv_rw".to_owned(),
                        unit_bytes: UNIT_BYTES,
                        part_bytes: UNIT_BYTES,
                        reserved: 1,
                        units: MAX_SEGS * SEG_UNITS - 1,
                        limit: MAX_SEGS * SEG_UNITS,
                        segments: Vec::new(),
                        memory: String::new(),
                    },
                    Region {
                        name: "kv_ro".to_owned(),
                        tier: Medium::Device,
                        space: "kv_ro".to_owned(),
                        unit_bytes: UNIT_BYTES,
                        part_bytes: UNIT_BYTES,
                        reserved: 1,
                        units: MAX_SEGS * SEG_UNITS - 1,
                        limit: MAX_SEGS * SEG_UNITS,
                        segments: Vec::new(),
                        memory: String::new(),
                    },
                    Region {
                        name: "slots".to_owned(),
                        tier: Medium::Device,
                        space: "slots".to_owned(),
                        unit_bytes: 256,
                        part_bytes: 256,
                        reserved: 1,
                        units: 4,
                        limit: 5,
                        segments: Vec::new(),
                        memory: String::new(),
                    },
                ],
                classes: vec![
                    Class {
                        units: 1,
                        host: None,
                        tensors: [0; 32],
                        encoding: [0; 32],
                        context: None,
                        pages: Vec::new(),
                    },
                    Class {
                        units: 0,
                        host: None,
                        tensors: [0; 32],
                        encoding: [0; 32],
                        context: None,
                        pages: Vec::new(),
                    },
                ],
                trajectory: 1,
                groups: vec![runtime::Group {
                    id: G0,
                    memory: "m0".to_owned(),
                    slots: 2,
                    regions: vec![vec![0, 1], Vec::new()],
                    receives: Vec::new(),
                    parts: Vec::new(),
                }],
                schedulers: vec![vec![G0]],
            };

            let head = StorageClient::connect_head(
                &server.socket,
                DEPLOYMENT,
                1,
                1,
                server.claim(1),
                crate::storage::client::StorageContext::default(),
            )
            .expect("head");
            let _pairs = head.open(open).expect("open");
            let (_, opened) = head.session().expect("session");
            let rw_num = opened.regions[0].0;
            let ro_num = opened.regions[1].0;

            // Pool is full (`ro = 3`, `rw = 1`, `ro + rw = MAX_SEGS`), so growing `kv_rw` migrates
            // 1 segment from `kv_ro` via `MigrateDualSegments`.
            let listener = service::Listener::bind(&"127.0.0.1:0".parse().unwrap()).unwrap();
            let address = listener.endpoint().to_string();
            let peer_thread = std::thread::spawn(move || {
                let mut channel = register(&address, 1, 1, LONG).expect("register peer");
                loop {
                    let Some(ToPeer { id, request }) = channel.recv::<ToPeer>(LONG).unwrap() else {
                        continue;
                    };
                    match request {
                        MainProcessRequest::Data { operation } => {
                            let response = match &operation {
                                DataOperation::DualPoolUnits { .. } => {
                                    MainProcessResponse::Operated {
                                        reply: OperatedReply::DualPool(Some((
                                            3 * SEG_UNITS,
                                            SEG_UNITS,
                                            0,
                                            SEG_UNITS,
                                        ))),
                                    }
                                }
                                DataOperation::DualLayout { region, .. } => {
                                    let (mapped, peer_mapped, owned, peer_region) =
                                        if *region == rw_num {
                                            (1, 3, 1, ro_num)
                                        } else {
                                            (3, 1, 3, rw_num)
                                        };
                                    MainProcessResponse::Operated {
                                        reply: OperatedReply::DualLayout(Some(DualLayout {
                                            peer_region,
                                            mapped,
                                            peer_mapped,
                                            peer_borrowed: 0,
                                            peer_borrowed_floor: 0,
                                            peer_borrowed_slots: Vec::new(),
                                            peer_relocation_aliases: Vec::new(),
                                            parked_owned: 0,
                                            peer_parked_owned: 0,
                                            borrowed_tail: 0,
                                            owned,
                                            seg_units: SEG_UNITS,
                                        })),
                                    }
                                }
                                DataOperation::SetDualRwDemand { .. } => {
                                    MainProcessResponse::Operated {
                                        reply: OperatedReply::Unit,
                                    }
                                }
                                DataOperation::MigrateDualSegments { .. } => {
                                    MainProcessResponse::failed_error(
                                        MainProcessResponseError::fatal(
                                            "partial VMM unmap divergence (detached 1, partial 1)",
                                        ),
                                        &[],
                                        0,
                                    )
                                }
                                other => panic!("unexpected peer op: {other:?}"),
                            };
                            channel
                                .deliver(&FromPeer { id, response })
                                .expect("deliver reply");
                        }
                        MainProcessRequest::Close => return,
                        other => panic!("unexpected peer req: {other:?}"),
                    }
                }
            });

            let (accepted, channel) = accept(&listener, 1, 1, LONG).unwrap().pop().unwrap();
            let remote = Remote::spawn(accepted, channel, Liveness::new(Arc::new(|| {}))).unwrap();
            let config = testkit::serving::launch().engine_config;
            let binding = WeightBinding::new(
                Vec::new(),
                Target::of(&config, BTreeMap::new()),
                vec![(vec![G0], Arc::clone(&remote))],
            );
            let (tx, rx) = crossbeam_channel::unbounded();
            let resizes = Arc::new(Mutex::new(Vec::<(u8, u32)>::new()));
            let resizes_bg = Arc::clone(&resizes);
            let cancels = Arc::new(AtomicU32::new(0));
            let cancels_bg = Arc::clone(&cancels);
            let bounds = Arc::new(Mutex::new(Vec::<(u8, u32)>::new()));
            let bounds_bg = Arc::clone(&bounds);
            let scheduler_thread = std::thread::spawn(move || {
                while let Ok(msg) = rx.recv() {
                    match msg {
                        Message::Bound(
                            region,
                            units,
                            None,
                            crate::scheduler::BoundMode::Compact,
                            reply,
                        ) => {
                            bounds_bg.lock().unwrap().push((region, units));
                            let _ = reply.send(crate::scheduler::Bounded::Reached(units));
                        }
                        Message::InspectTail(_region, _target, reply) => {
                            let _ = reply.send(TailState {
                                reach: 3 * SEG_UNITS - 1,
                                running_reach: 0,
                                past_unowned: 1,
                                past_running: 0,
                                pending_demand: 0,
                            });
                        }
                        Message::Resize(region, units, reply) => {
                            resizes_bg.lock().unwrap().push((region, units));
                            let _ = reply.send(units);
                        }
                        Message::ExpandResize(region, units, reply) => {
                            resizes_bg.lock().unwrap().push((region, units));
                            let _ = reply.send(Some(units));
                        }
                        Message::CancelExpand { .. } => {
                            cancels_bg.fetch_add(1, Ordering::AcqRel);
                        }
                        _ => {}
                    }
                }
            });

            let err = expand_arena(
                background,
                &tx,
                &head,
                &binding,
                false,
                ExpandRequest {
                    target: rw_num,
                    donor: ro_num,
                    units: SEG_UNITS,
                    flight_id: crate::scheduler::ExpandFlightId::Policy(1),
                },
            )
            .expect_err("partial unmap during migration must return error");
            drop(tx);
            scheduler_thread.join().unwrap();

            assert!(
                crate::error::has_partial_unmap(&err),
                "peer fatal partial unmap must preserve has_partial_unmap(&err): {err:#}"
            );
            // Donor was shrunk via `TailWait::Compact` (`Bound(2*SEG_UNITS - 1)`) before migration,
            // and NEVER restored via a `Resize(3*SEG_UNITS - 1)` after partial VMM unmap divergence!
            assert_eq!(
                *bounds.lock().unwrap(),
                vec![(ro_num, 2 * SEG_UNITS - 1)],
                "read-only donor must shrink via BoundMode::Compact before migration: {:?}",
                *bounds.lock().unwrap()
            );
            assert!(
                resizes.lock().unwrap().is_empty(),
                "donor must NEVER be restored via Resize after partial VMM unmap divergence: {:?}",
                *resizes.lock().unwrap()
            );
            assert_eq!(
                cancels.load(Ordering::Acquire),
                0,
                "CancelExpand must NOT resume expansion after partial VMM unmap divergence"
            );

            drop(binding);
            remote.close();
            peer_thread.join().unwrap();
            drop(head);
            drop(server);
        })
    }

    #[test]
    fn bound_region_tail_immediate_shrinks_unpinned_tail_without_timeout_and_returns_held_when_pinned()
     {
        use super::{TailBound, TailWait, bound_region_tail};
        use crate::scheduler::TailState;

        let seg_units = 16u32;
        let reserved = 1u32;

        // Case 1: `running_reach` pins the top segment (segment 4, units 64..79) -> must return
        // `TailBound::Held { resized: false }` immediately after `InspectTail` with zero `Resize`
        // or `Bound` messages and zero timer wait.
        let (tx, rx) = crossbeam_channel::unbounded();
        let sched = std::thread::spawn(move || {
            let mut saw_resize_or_bound = false;
            while let Ok(msg) = rx.recv() {
                match msg {
                    Message::InspectTail(region, _target, reply) => {
                        assert_eq!(region, 1);
                        let _ = reply.send(TailState {
                            reach: 70,
                            running_reach: 70,
                            past_unowned: 0,
                            past_running: 1,
                            pending_demand: 0,
                        });
                    }
                    Message::Resize(..) | Message::Bound(..) => {
                        saw_resize_or_bound = true;
                    }
                    _ => {}
                }
            }
            saw_resize_or_bound
        });
        let started = std::time::Instant::now();
        let outcome = bound_region_tail(
            &tx,
            0,
            (1, reserved, seg_units),
            (5, 2),
            TailWait::Immediate,
        )
        .expect("immediate pinned tail bound");
        assert!(started.elapsed() < std::time::Duration::from_millis(50));
        assert!(matches!(
            outcome,
            TailBound::Held {
                kept_segs: 5,
                requests: 1,
                resized: false,
                ..
            }
        ));
        drop(tx);
        assert!(
            !sched.join().unwrap(),
            "fully pinned tail must not send Message::Resize or Message::Bound"
        );

        // Case 2: unpinned tail (`running_reach == 20` -> segment 2) shrinks cleanly via `Resize`
        // down to target 2 segments (`2 * 16 - 1 = 31` usable units) -> `TailBound::Reached`.
        let (tx, rx) = crossbeam_channel::unbounded();
        let sched = std::thread::spawn(move || {
            let mut resizes = Vec::new();
            while let Ok(msg) = rx.recv() {
                match msg {
                    Message::InspectTail(1, _, reply) => {
                        let _ = reply.send(TailState {
                            reach: 70,
                            running_reach: 20,
                            past_unowned: 5,
                            past_running: 0,
                            pending_demand: 0,
                        });
                    }
                    Message::Resize(1, units, reply) => {
                        resizes.push(units);
                        let _ = reply.send(units);
                    }
                    other => panic!("unexpected scheduler message: {other:?}"),
                }
            }
            resizes
        });
        let outcome = bound_region_tail(
            &tx,
            0,
            (1, reserved, seg_units),
            (5, 2),
            TailWait::Immediate,
        )
        .expect("immediate unpinned tail bound");
        assert!(matches!(
            outcome,
            TailBound::Reached {
                kept_segs: 2,
                units: 31
            }
        ));
        drop(tx);
        assert_eq!(sched.join().unwrap(), vec![31]);

        // Case 3: concurrent allocation pushes `Resize` result past `achievable_units` (31 -> 50,
        // segment 4): `bound_region_tail` must send a second aligning `Resize(4 * 16 - 1 = 63)` so
        // no `hold_shrink` stays dangling below segment 4, and report `Held { kept_segs: 4 }`.
        let (tx, rx) = crossbeam_channel::unbounded();
        let sched = std::thread::spawn(move || {
            let mut resizes = Vec::new();
            while let Ok(msg) = rx.recv() {
                match msg {
                    Message::InspectTail(1, _, reply) => {
                        let _ = reply.send(TailState {
                            reach: 70,
                            running_reach: 20,
                            past_unowned: 3,
                            past_running: 0,
                            pending_demand: 0,
                        });
                    }
                    Message::Resize(1, units, reply) => {
                        resizes.push(units);
                        let answered = if resizes.len() == 1 { 50 } else { units };
                        let _ = reply.send(answered);
                    }
                    other => panic!("unexpected scheduler message: {other:?}"),
                }
            }
            resizes
        });
        let outcome = bound_region_tail(
            &tx,
            0,
            (1, reserved, seg_units),
            (5, 2),
            TailWait::Immediate,
        )
        .expect("immediate contested tail bound");
        assert!(matches!(
            outcome,
            TailBound::Held {
                kept_segs: 4,
                units: 63,
                resized: true,
                ..
            }
        ));
        drop(tx);
        assert_eq!(sched.join().unwrap(), vec![31, 63]);
    }

    /// Full-pool `RwToRo` conversion (`ro_convert_via_release`) must shrink idle `kv_rw`, release
    /// its tail `Mutable` segments, sync `rw_demand`, and call `create_segments` directly for
    /// `kv_ro` (bypassing `grow_segments` / `FittingSegments`, whose `DualShell::table_targets`
    /// caps `ro_target` at `total - rw_warm_segments` on tight pools), falling back once to
    /// `ro_before + 1` on a multi-segment `Quota` refusal.
    #[test]
    fn rw_to_ro_conversion_creates_immutable_segments_past_warm_floor_and_falls_back_on_quota() {
        platform::background::run(platform::Admission::Immediate, |background| {
            use crate::scheduler::TailState;
            use crate::storage::exclusive::CacheSegment;
            use crate::storage::pool::info::CacheTable;

            const SEG_UNITS: u32 = 16;
            const UNIT_BYTES: u64 = 4096;
            const MAX_SEGS: u32 = 12;
            const G0: GroupId = GroupId(0);

            let server = StorageServer::start();
            let open = Open {
                oldest: runtime::VERSIONS.oldest(),
                newest: Some(runtime::VERSIONS.newest()),
                epoch: 1,
                trial: false,
                regions: vec![
                    Region {
                        name: "kv-rw-conv".to_owned(),
                        tier: Medium::Device,
                        space: "kv-rw-conv".to_owned(),
                        unit_bytes: UNIT_BYTES,
                        part_bytes: UNIT_BYTES,
                        reserved: 1,
                        units: MAX_SEGS * SEG_UNITS - 1,
                        limit: MAX_SEGS * SEG_UNITS,
                        segments: Vec::new(),
                        memory: String::new(),
                    },
                    Region {
                        name: "kv-ro-conv".to_owned(),
                        tier: Medium::Device,
                        space: "kv-ro-conv".to_owned(),
                        unit_bytes: UNIT_BYTES,
                        part_bytes: UNIT_BYTES,
                        reserved: 1,
                        units: MAX_SEGS * SEG_UNITS - 1,
                        limit: MAX_SEGS * SEG_UNITS,
                        segments: vec![(
                            storage::Segment {
                                epoch: 1,
                                ordinal: 0,
                            },
                            0,
                            SEG_UNITS,
                        )],
                        memory: String::new(),
                    },
                    Region {
                        name: "slots".to_owned(),
                        tier: Medium::Device,
                        space: "slots".to_owned(),
                        unit_bytes: 256,
                        part_bytes: 256,
                        reserved: 1,
                        units: 4,
                        limit: 5,
                        segments: Vec::new(),
                        memory: String::new(),
                    },
                ],
                classes: vec![
                    Class {
                        units: 1,
                        host: None,
                        tensors: [0; 32],
                        encoding: [0; 32],
                        context: None,
                        pages: Vec::new(),
                    },
                    Class {
                        units: 0,
                        host: None,
                        tensors: [0; 32],
                        encoding: [0; 32],
                        context: None,
                        pages: Vec::new(),
                    },
                ],
                trajectory: 1,
                groups: vec![runtime::Group {
                    id: G0,
                    memory: "m0".to_owned(),
                    slots: 2,
                    regions: vec![vec![0, 1], Vec::new()],
                    receives: Vec::new(),
                    parts: Vec::new(),
                }],
                schedulers: vec![vec![G0]],
            };

            let head = StorageClient::connect_head(
                &server.socket,
                DEPLOYMENT,
                1,
                1,
                server.claim(1),
                crate::storage::client::StorageContext::default(),
            )
            .expect("head");
            let _pairs = head.open(open).expect("open conv");
            let (_, opened) = head.session().expect("session");
            let rw_num = opened.regions[0].0;
            let ro_num = opened.regions[1].0;

            // Steady-state full tight pool (`12/12` segments): `kv_ro` starts at 1 segment and
            // `kv_rw` starts at 11 segments (matching `rw_warm_segments = 11`).
            let rw_mapped = Arc::new(AtomicU32::new(11));
            let rw_owned = Arc::new(AtomicU32::new(11));
            let ro_mapped = Arc::new(AtomicU32::new(1));
            let ro_owned = Arc::new(AtomicU32::new(1));
            let fail_ro_target = Arc::new(AtomicU32::new(0));
            let released_targets = Arc::new(Mutex::new(Vec::<(u8, u32)>::new()));
            let rw_demands = Arc::new(Mutex::new(Vec::<u32>::new()));
            let created_ro_targets = Arc::new(Mutex::new(Vec::<Option<u32>>::new()));

            let rw_mapped_bg = Arc::clone(&rw_mapped);
            let rw_owned_bg = Arc::clone(&rw_owned);
            let ro_mapped_bg = Arc::clone(&ro_mapped);
            let ro_owned_bg = Arc::clone(&ro_owned);
            let fail_ro_target_bg = Arc::clone(&fail_ro_target);
            let released_targets_bg = Arc::clone(&released_targets);
            let rw_demands_bg = Arc::clone(&rw_demands);
            let created_ro_targets_bg = Arc::clone(&created_ro_targets);

            let listener = service::Listener::bind(&"127.0.0.1:0".parse().unwrap()).unwrap();
            let address = listener.endpoint().to_string();
            let peer_thread = std::thread::spawn(move || {
                let mut channel = register(&address, 1, 1, LONG).expect("register peer");
                loop {
                    let Some(ToPeer { id, request }) = channel.recv::<ToPeer>(LONG).unwrap() else {
                        continue;
                    };
                    match request {
                        MainProcessRequest::Data { operation } => {
                            let response = match &operation {
                                DataOperation::DualPoolUnits { .. } => {
                                    MainProcessResponse::Operated {
                                        reply: OperatedReply::DualPool(Some((
                                            ro_mapped_bg.load(Ordering::Acquire) * SEG_UNITS,
                                            rw_mapped_bg.load(Ordering::Acquire) * SEG_UNITS,
                                            0,
                                            SEG_UNITS,
                                        ))),
                                    }
                                }
                                DataOperation::DualLayout { region, .. } => {
                                    let (mapped, peer_mapped, owned, peer_region) =
                                        if *region == rw_num {
                                            (
                                                rw_mapped_bg.load(Ordering::Acquire),
                                                ro_mapped_bg.load(Ordering::Acquire),
                                                rw_owned_bg.load(Ordering::Acquire),
                                                ro_num,
                                            )
                                        } else {
                                            (
                                                ro_mapped_bg.load(Ordering::Acquire),
                                                rw_mapped_bg.load(Ordering::Acquire),
                                                ro_owned_bg.load(Ordering::Acquire),
                                                rw_num,
                                            )
                                        };
                                    MainProcessResponse::Operated {
                                        reply: OperatedReply::DualLayout(Some(DualLayout {
                                            peer_region,
                                            mapped,
                                            peer_mapped,
                                            peer_borrowed: 0,
                                            peer_borrowed_floor: 0,
                                            peer_borrowed_slots: Vec::new(),
                                            peer_relocation_aliases: Vec::new(),
                                            parked_owned: 0,
                                            peer_parked_owned: 0,
                                            borrowed_tail: 0,
                                            owned,
                                            seg_units: SEG_UNITS,
                                        })),
                                    }
                                }
                                DataOperation::ReleaseSegments { region, from, .. } => {
                                    released_targets_bg.lock().unwrap().push((*region, *from));
                                    if *region == rw_num {
                                        rw_owned_bg.store(*from, Ordering::Release);
                                        rw_mapped_bg.store(*from, Ordering::Release);
                                    }
                                    MainProcessResponse::Operated {
                                        reply: OperatedReply::Devices(vec![0]),
                                    }
                                }
                                DataOperation::SetDualRwDemand {
                                    demand_segments, ..
                                } => {
                                    rw_demands_bg.lock().unwrap().push(*demand_segments);
                                    MainProcessResponse::Operated {
                                        reply: OperatedReply::Unit,
                                    }
                                }
                                DataOperation::FittingSegments { region, .. } => {
                                    panic!(
                                        "ro_convert_via_release must not depend on FittingSegments \
                                         (region={region}), which caps ro_target at total - rw_warm"
                                    );
                                }
                                DataOperation::CreateSegments { region, to, .. } => {
                                    assert_eq!(*region, ro_num);
                                    created_ro_targets_bg.lock().unwrap().push(*to);
                                    let refuse = fail_ro_target_bg.load(Ordering::Acquire);
                                    if refuse > 0 && *to == Some(refuse) {
                                        MainProcessResponse::Error {
                                            error: MainProcessResponseError::quota(
                                                "Quota exhausted for multi-segment batch",
                                            ),
                                            requests: Vec::new(),
                                            ended: 0,
                                        }
                                    } else {
                                        let next = if let Some(target) = *to {
                                            let room = MAX_SEGS.saturating_sub(
                                                ro_owned_bg.load(Ordering::Acquire)
                                                    + rw_owned_bg.load(Ordering::Acquire),
                                            );
                                            let cur = ro_owned_bg.load(Ordering::Acquire);
                                            let next = target.min(cur + room);
                                            ro_owned_bg.store(next, Ordering::Release);
                                            ro_mapped_bg.store(next, Ordering::Release);
                                            next
                                        } else {
                                            ro_owned_bg.load(Ordering::Acquire)
                                        };
                                        let table = CacheTable {
                                            segments: (0..next)
                                                .map(|ordinal| CacheSegment {
                                                    epoch: 1,
                                                    ordinal,
                                                    units: SEG_UNITS,
                                                })
                                                .collect(),
                                            held: next,
                                            mapped: ro_mapped_bg.load(Ordering::Acquire).min(next),
                                        };
                                        MainProcessResponse::Operated {
                                            reply: OperatedReply::Tables(vec![Some(table)]),
                                        }
                                    }
                                }
                                DataOperation::Places { .. } => MainProcessResponse::Operated {
                                    reply: OperatedReply::Places(Vec::new()),
                                },
                                other => panic!("unexpected peer op: {other:?}"),
                            };
                            channel
                                .deliver(&FromPeer { id, response })
                                .expect("deliver reply");
                        }
                        MainProcessRequest::Close => return,
                        other => panic!("unexpected peer req: {other:?}"),
                    }
                }
            });

            let (accepted, channel) = accept(&listener, 1, 1, LONG).unwrap().pop().unwrap();
            let remote = Remote::spawn(accepted, channel, Liveness::new(Arc::new(|| {}))).unwrap();
            let config = testkit::serving::launch().engine_config;
            let binding = WeightBinding::new(
                Vec::new(),
                Target::of(&config, BTreeMap::new()),
                vec![(vec![G0], Arc::clone(&remote))],
            );
            let (tx, rx) = crossbeam_channel::unbounded();
            let resized = Arc::new(Mutex::new(Vec::<(u8, u32)>::new()));
            let resized_bg = Arc::clone(&resized);
            let scheduler_thread = std::thread::spawn(move || {
                while let Ok(msg) = rx.recv() {
                    match msg {
                        Message::InspectTail(_, _, reply) => {
                            // Donor `kv_rw` is idle (`running_reach == 0`), so any non-preemptive
                            // tail shrink succeeds immediately.
                            let _ = reply.send(TailState {
                                reach: 0,
                                running_reach: 0,
                                past_unowned: 0,
                                past_running: 0,
                                pending_demand: 0,
                            });
                        }
                        Message::Resize(region, units, reply) => {
                            resized_bg.lock().unwrap().push((region, units));
                            let _ = reply.send(units);
                        }
                        Message::ExpandResize(region, units, reply) => {
                            resized_bg.lock().unwrap().push((region, units));
                            let _ = reply.send(Some(units));
                        }
                        Message::CancelExpand {
                            target,
                            donor_pinned,
                            ..
                        } => panic!(
                            "unexpected CancelExpand(target={target}, donor_pinned={donor_pinned})"
                        ),
                        _ => {}
                    }
                }
            });

            // Case 1: convert 2 idle `kv_rw` segments into real `kv_ro` segments (`1 -> 3`, `11 -> 9`).
            let expand = |flight| {
                expand_arena(
                    background,
                    &tx,
                    &head,
                    &binding,
                    false,
                    ExpandRequest {
                        target: ro_num,
                        donor: rw_num,
                        units: 2 * SEG_UNITS,
                        flight_id: crate::scheduler::ExpandFlightId::Policy(flight),
                    },
                )
            };
            expand(1).unwrap();
            assert_eq!(ro_owned.load(Ordering::Acquire), 3);
            assert_eq!(rw_owned.load(Ordering::Acquire), 9);
            assert_eq!(*released_targets.lock().unwrap(), vec![(rw_num, 9)]);
            assert_eq!(*rw_demands.lock().unwrap(), vec![9]);
            assert_eq!(*created_ro_targets.lock().unwrap(), vec![Some(3)]);
            assert!(
                resized
                    .lock()
                    .unwrap()
                    .contains(&(ro_num, 3 * SEG_UNITS - 1)),
                "kv_ro must resize to 3 real segments: {:?}",
                *resized.lock().unwrap()
            );

            // Case 2: multi-segment `CreateSegments(Some(5))` hits `Quota` refusal -> falls back once
            // to `ro_before + 1 = Some(4)` and grows `kv_ro` cleanly to 4 segments.
            fail_ro_target.store(5, Ordering::Release);
            expand(2).unwrap();
            assert_eq!(ro_owned.load(Ordering::Acquire), 4);
            assert_eq!(rw_owned.load(Ordering::Acquire), 7);
            assert_eq!(
                *created_ro_targets.lock().unwrap(),
                vec![Some(3), Some(5), Some(4)]
            );
            assert!(
                resized
                    .lock()
                    .unwrap()
                    .contains(&(ro_num, 4 * SEG_UNITS - 1)),
                "single-segment quota fallback must resize kv_ro to 4 segments: {:?}",
                *resized.lock().unwrap()
            );

            drop(tx);
            scheduler_thread.join().unwrap();
            remote.close();
            peer_thread.join().unwrap();
        })
    }

    /// Regression for shared-`kv_ro` long-request drain (`#440`):
    /// when `ro_owned + rw_owned == MAX_SEGS` (7 + 5 == 12) and `ro_sessions == 2`:
    /// 1. `expand_arena` for epoch-private `kv_rw` grows `rw_owned` past `MAX_SEGS - ro_owned`
    ///    within `kv_rw`'s own `MAX_SEGS` VA half and sends unclamped `PoolCapacity(14 * SEG_UNITS)`
    ///    + `Resize(7 * SEG_UNITS - 1)`.
    /// 2. `release_overflow_dual_rw` on drain completion shrinks `kv_rw` back to `MAX_SEGS -
    ///    ro_owned = 5`, releases the 2 overflow segments, reports non-zero freed bytes, resets
    ///    `rw_demand_segments` to `5`, and syncs `PoolCapacity(12 * SEG_UNITS)`.
    #[test]
    fn shared_ro_private_rw_grows_to_ceiling_and_releases_overflow_on_drain() {
        platform::background::run(platform::Admission::Immediate, |background| {
            const SEG_UNITS: u32 = 16;
            const UNIT_BYTES: u64 = 4096;
            const MAX_SEGS: u32 = 12;
            const G0: GroupId = GroupId(0);

            let server = StorageServer::start();
            let make_open = |epoch: u64, rw_name: &str| Open {
                oldest: runtime::VERSIONS.oldest(),
                newest: Some(runtime::VERSIONS.newest()),
                epoch,
                trial: false,
                regions: vec![
                    Region {
                        name: rw_name.to_owned(),
                        tier: Medium::Device,
                        space: rw_name.to_owned(),
                        unit_bytes: UNIT_BYTES,
                        part_bytes: UNIT_BYTES,
                        reserved: 1,
                        units: MAX_SEGS * SEG_UNITS - 1,
                        limit: MAX_SEGS * SEG_UNITS,
                        segments: Vec::new(),
                        memory: String::new(),
                    },
                    Region {
                        name: "kv-ro-shared-overflow".to_owned(),
                        tier: Medium::Device,
                        space: "kv-ro-shared-overflow".to_owned(),
                        unit_bytes: UNIT_BYTES,
                        part_bytes: UNIT_BYTES,
                        reserved: 1,
                        units: MAX_SEGS * SEG_UNITS - 1,
                        limit: MAX_SEGS * SEG_UNITS,
                        segments: Vec::new(),
                        memory: String::new(),
                    },
                    Region {
                        name: "slots".to_owned(),
                        tier: Medium::Device,
                        space: "slots".to_owned(),
                        unit_bytes: 256,
                        part_bytes: 256,
                        reserved: 1,
                        units: 4,
                        limit: 5,
                        segments: Vec::new(),
                        memory: String::new(),
                    },
                ],
                classes: vec![
                    Class {
                        units: 1,
                        host: None,
                        tensors: [0; 32],
                        encoding: [0; 32],
                        context: None,
                        pages: Vec::new(),
                    },
                    Class {
                        units: 0,
                        host: None,
                        tensors: [0; 32],
                        encoding: [0; 32],
                        context: None,
                        pages: Vec::new(),
                    },
                ],
                trajectory: 1,
                groups: vec![runtime::Group {
                    id: G0,
                    memory: "m0".to_owned(),
                    slots: 2,
                    regions: vec![vec![0, 1], Vec::new()],
                    receives: Vec::new(),
                    parts: Vec::new(),
                }],
                schedulers: vec![vec![G0]],
            };

            let head1 = StorageClient::connect_head(
                &server.socket,
                DEPLOYMENT,
                1,
                1,
                server.claim(1),
                crate::storage::client::StorageContext::default(),
            )
            .expect("head 1");
            let _pairs1 = head1
                .open(make_open(1, "kv-rw-overflow-1"))
                .expect("open 1");
            let head2 = StorageClient::connect_head(
                &server.socket,
                DEPLOYMENT,
                2,
                2,
                server.claim(2),
                crate::storage::client::StorageContext::default(),
            )
            .expect("head 2");
            let _pairs2 = head2
                .open(make_open(2, "kv-rw-overflow-2"))
                .expect("open 2");
            let (_, opened) = head1.session().expect("session 1");
            let rw_num = opened.regions[0].0;
            let ro_num = opened.regions[1].0;

            let rw_owned = Arc::new(AtomicU32::new(5));
            let ro_owned = Arc::new(AtomicU32::new(7));
            let create_targets = Arc::new(Mutex::new(Vec::<Option<u32>>::new()));
            let release_keeps = Arc::new(Mutex::new(Vec::<u32>::new()));
            let demand_history = Arc::new(Mutex::new(Vec::<u32>::new()));

            let rw_owned_bg = Arc::clone(&rw_owned);
            let ro_owned_bg = Arc::clone(&ro_owned);
            let create_targets_bg = Arc::clone(&create_targets);
            let release_keeps_bg = Arc::clone(&release_keeps);
            let demand_history_bg = Arc::clone(&demand_history);

            let listener = service::Listener::bind(&"127.0.0.1:0".parse().unwrap()).unwrap();
            let address = listener.endpoint().to_string();
            let peer_thread = std::thread::spawn(move || {
                let mut channel = register(&address, 1, 1, LONG).expect("register peer");
                loop {
                    let Some(ToPeer { id, request }) = channel.recv::<ToPeer>(LONG).unwrap() else {
                        continue;
                    };
                    match request {
                        MainProcessRequest::Data { operation } => {
                            let response = match &operation {
                                DataOperation::DualPoolUnits { .. } => {
                                    MainProcessResponse::Operated {
                                        reply: OperatedReply::DualPool(Some((
                                            ro_owned_bg.load(Ordering::Acquire) * SEG_UNITS,
                                            rw_owned_bg.load(Ordering::Acquire) * SEG_UNITS,
                                            0,
                                            SEG_UNITS,
                                        ))),
                                    }
                                }
                                DataOperation::DualLayout { region, .. } => {
                                    let (owned, peer_owned, peer_region) = if *region == rw_num {
                                        (
                                            rw_owned_bg.load(Ordering::Acquire),
                                            ro_owned_bg.load(Ordering::Acquire),
                                            ro_num,
                                        )
                                    } else {
                                        (
                                            ro_owned_bg.load(Ordering::Acquire),
                                            rw_owned_bg.load(Ordering::Acquire),
                                            rw_num,
                                        )
                                    };
                                    MainProcessResponse::Operated {
                                        reply: OperatedReply::DualLayout(Some(DualLayout {
                                            peer_region,
                                            mapped: owned,
                                            peer_mapped: peer_owned,
                                            peer_borrowed: 0,
                                            peer_borrowed_floor: 0,
                                            peer_borrowed_slots: Vec::new(),
                                            peer_relocation_aliases: Vec::new(),
                                            parked_owned: 0,
                                            peer_parked_owned: 0,
                                            borrowed_tail: 0,
                                            owned,
                                            seg_units: SEG_UNITS,
                                        })),
                                    }
                                }
                                DataOperation::SegmentTables { region, .. } => {
                                    let held = if *region == rw_num {
                                        rw_owned_bg.load(Ordering::Acquire)
                                    } else {
                                        ro_owned_bg.load(Ordering::Acquire)
                                    };
                                    let segments = (0..held)
                                        .map(|ordinal| crate::storage::exclusive::CacheSegment {
                                            epoch: 1,
                                            ordinal,
                                            units: SEG_UNITS,
                                        })
                                        .collect();
                                    MainProcessResponse::Operated {
                                        reply: OperatedReply::Tables(vec![Some(
                                            crate::storage::pool::info::CacheTable {
                                                segments,
                                                held,
                                                mapped: held,
                                            },
                                        )]),
                                    }
                                }
                                DataOperation::SetDualRwDemand {
                                    demand_segments, ..
                                } => {
                                    demand_history_bg.lock().unwrap().push(*demand_segments);
                                    MainProcessResponse::Operated {
                                        reply: OperatedReply::Unit,
                                    }
                                }
                                DataOperation::CreateSegments { to, .. } => {
                                    create_targets_bg.lock().unwrap().push(*to);
                                    if let Some(target) = *to {
                                        rw_owned_bg.store(target, Ordering::Release);
                                    }
                                    MainProcessResponse::Operated {
                                        reply: OperatedReply::Tables(vec![None]),
                                    }
                                }
                                DataOperation::ReleaseSegments { from, .. } => {
                                    release_keeps_bg.lock().unwrap().push(*from);
                                    rw_owned_bg.store(*from, Ordering::Release);
                                    MainProcessResponse::Operated {
                                        reply: OperatedReply::Devices(vec![0]),
                                    }
                                }
                                DataOperation::Places { .. } => MainProcessResponse::Operated {
                                    reply: OperatedReply::Places(Vec::new()),
                                },
                                other => panic!("unexpected peer op: {other:?}"),
                            };
                            channel
                                .deliver(&FromPeer { id, response })
                                .expect("deliver reply");
                        }
                        MainProcessRequest::Close => return,
                        other => panic!("unexpected peer req: {other:?}"),
                    }
                }
            });

            let (accepted, channel) = accept(&listener, 1, 1, LONG).unwrap().pop().unwrap();
            let remote = Remote::spawn(accepted, channel, Liveness::new(Arc::new(|| {}))).unwrap();
            let config = testkit::serving::launch().engine_config;
            let binding = WeightBinding::new(
                Vec::new(),
                Target::of(&config, BTreeMap::new()),
                vec![(vec![G0], Arc::clone(&remote))],
            );
            let (tx, rx) = crossbeam_channel::unbounded();
            let resized = Arc::new(Mutex::new(Vec::<(u8, u32)>::new()));
            let pool_caps = Arc::new(Mutex::new(Vec::<(u8, u32)>::new()));
            let resized_bg = Arc::clone(&resized);
            let pool_caps_bg = Arc::clone(&pool_caps);
            let sched_thread = std::thread::spawn(move || {
                while let Ok(msg) = rx.recv() {
                    match msg {
                        Message::Resize(region, units, reply) => {
                            resized_bg.lock().unwrap().push((region, units));
                            let _ = reply.send(units);
                        }
                        Message::ExpandResize(region, units, reply) => {
                            resized_bg.lock().unwrap().push((region, units));
                            let _ = reply.send(Some(units));
                        }
                        Message::PoolCapacity(region, total, _) => {
                            pool_caps_bg.lock().unwrap().push((region, total));
                        }
                        _ => {}
                    }
                }
            });

            // 1. Expand `kv_rw` by 2 segments while `ro_owned (7) + rw_owned (5) == MAX_SEGS (12)`.
            expand_arena(
                background,
                &tx,
                &head1,
                &binding,
                false,
                ExpandRequest {
                    target: rw_num,
                    donor: ro_num,
                    units: 2 * SEG_UNITS,
                    flight_id: crate::scheduler::ExpandFlightId::Policy(1),
                },
            )
            .unwrap();
            assert_eq!(*create_targets.lock().unwrap(), vec![Some(7)]);
            assert_eq!(rw_owned.load(Ordering::Acquire), 7);
            assert!(
                pool_caps
                    .lock()
                    .unwrap()
                    .contains(&(rw_num, 14 * SEG_UNITS)),
                "overflow PoolCapacity must not clamp 14 segments down to 12: {:?}",
                *pool_caps.lock().unwrap()
            );
            assert!(
                resized
                    .lock()
                    .unwrap()
                    .contains(&(rw_num, 7 * SEG_UNITS - 1)),
                "expected Resize(rw, 7 segs): {:?}",
                *resized.lock().unwrap()
            );

            // 2. Release overflow on drain completion: trims `rw` back to `MAX_SEGS - ro_owned = 5`.
            let freed = super::release_overflow_dual_rw(
                background,
                std::slice::from_ref(&tx),
                &head1,
                &binding,
            )
            .unwrap();
            assert_eq!(rw_owned.load(Ordering::Acquire), 5);
            assert_eq!(*release_keeps.lock().unwrap(), vec![5]);
            assert_eq!(freed.len(), 1);
            assert_eq!(freed[0].1, 2 * u64::from(SEG_UNITS) * UNIT_BYTES);
            assert_eq!(demand_history.lock().unwrap().last().copied(), Some(5));
            assert_eq!(
                pool_caps.lock().unwrap().last().copied(),
                Some((rw_num, 12 * SEG_UNITS))
            );

            drop(tx);
            sched_thread.join().unwrap();
            drop(binding);
            remote.close();
            peer_thread.join().unwrap();
            drop(head2);
            drop(head1);
            drop(server);
        })
    }

    /// Regression for mid-flight peer-session cap during `RwToRo` conversion (`#789`):
    /// when Epoch 1 starts an `RwToRo` expansion while `ro_sessions == 1`, releases a `kv_rw`
    /// segment, and Epoch 2 opens a shared `kv_ro` session mid-flight before `create_segments(ro)`
    /// grants the new immutable segment:
    /// 1. `granted_ro_usable` stays capped at Epoch 1's pre-flight 1 segment even though `kv_rw`
    ///    cleanly released its segment and `ro_owned` grew to 2;
    /// 2. `expand_arena` must NOT issue a no-op `Resize(ro, prev_ro_usable)` (which would trip
    ///    `DualExpandPolicy::apply_resized_pair` into falsely setting `rw_donor_pinned = true` and
    ///    overriding `SharedSession` eviction deferral) and must NOT advertise unmapped `new_ro`
    ///    in `PoolCapacity` (which would fabricate phantom `free_units > 0`);
    /// 3. Instead it refreshes `RegionSessions(ro, 2)` and settles via `CancelExpand` with
    ///    `donor_pinned = false`, leaving `DualExpandPolicy` with `free_units == 0`,
    ///    `should_defer_ro_eviction == true`, and subsequent `RequestExpand` refused as
    ///    `SharedSession` (not `DonorPinned` and not spawning a phantom `from_free` flight).
    #[test]
    fn rw_to_ro_peer_session_joined_mid_flight_does_not_pin_donor_or_fabricate_free_units() {
        use crate::scheduler::TailState;
        use hlse_core::dual_pool::{DualExpandPolicy, ExpandInput, ExpandOutput, ExpandRule};
        use hlse_core::machine::Machine;

        platform::background::run(platform::Admission::Immediate, |background| {
            const SEG_UNITS: u32 = 16;
            const UNIT_BYTES: u64 = 4096;
            const MAX_SEGS: u32 = 12;
            const G0: GroupId = GroupId(0);

            let server = StorageServer::start();
            let make_open = |epoch: u64, rw_name: &str, ro_segs: runtime::Segments| Open {
                oldest: runtime::VERSIONS.oldest(),
                newest: Some(runtime::VERSIONS.newest()),
                epoch,
                trial: false,
                regions: vec![
                    Region {
                        name: rw_name.to_owned(),
                        tier: Medium::Device,
                        space: rw_name.to_owned(),
                        unit_bytes: UNIT_BYTES,
                        part_bytes: UNIT_BYTES,
                        reserved: 0,
                        units: MAX_SEGS * SEG_UNITS,
                        limit: MAX_SEGS * SEG_UNITS,
                        segments: Vec::new(),
                        memory: String::new(),
                    },
                    Region {
                        name: "kv-ro-midflight-peer".to_owned(),
                        tier: Medium::Device,
                        space: "kv-ro-midflight-peer".to_owned(),
                        unit_bytes: UNIT_BYTES,
                        part_bytes: UNIT_BYTES,
                        reserved: 0,
                        units: MAX_SEGS * SEG_UNITS,
                        limit: MAX_SEGS * SEG_UNITS,
                        segments: ro_segs,
                        memory: String::new(),
                    },
                    Region {
                        name: "slots".to_owned(),
                        tier: Medium::Device,
                        space: "slots".to_owned(),
                        unit_bytes: 256,
                        part_bytes: 256,
                        reserved: 0,
                        units: 4,
                        limit: 4,
                        segments: Vec::new(),
                        memory: String::new(),
                    },
                ],
                classes: vec![
                    Class {
                        units: 1,
                        host: None,
                        tensors: [0; 32],
                        encoding: [0; 32],
                        context: None,
                        pages: Vec::new(),
                    },
                    Class {
                        units: 0,
                        host: None,
                        tensors: [0; 32],
                        encoding: [0; 32],
                        context: None,
                        pages: Vec::new(),
                    },
                ],
                trajectory: 1,
                groups: vec![runtime::Group {
                    id: G0,
                    memory: "m0".to_owned(),
                    slots: 2,
                    regions: vec![vec![0, 1], Vec::new()],
                    receives: Vec::new(),
                    parts: Vec::new(),
                }],
                schedulers: vec![vec![G0]],
            };

            let seg0 = vec![(
                hlse_core::storage::Segment {
                    epoch: 1,
                    ordinal: 0,
                },
                0,
                SEG_UNITS,
            )];
            let head1 = StorageClient::connect_head(
                &server.socket,
                DEPLOYMENT,
                1,
                1,
                server.claim(1),
                crate::storage::client::StorageContext::default(),
            )
            .expect("head 1");
            let _pairs1 = head1
                .open(make_open(1, "kv-rw-midflight-1", seg0.clone()))
                .expect("open 1");
            let (_, opened) = head1.session().expect("session 1");
            let rw_num = opened.regions[0].0;
            let ro_num = opened.regions[1].0;

            let rw_owned = Arc::new(AtomicU32::new(11));
            let ro_owned = Arc::new(AtomicU32::new(1));
            let head2_slot: Arc<Mutex<Option<StorageClient>>> = Arc::new(Mutex::new(None));

            let rw_owned_bg = Arc::clone(&rw_owned);
            let ro_owned_bg = Arc::clone(&ro_owned);
            let head2_bg = Arc::clone(&head2_slot);
            let sock_bg = server.socket.clone();
            let claim2 = server.claim(2);
            let open2 = make_open(2, "kv-rw-midflight-2", seg0);

            let listener = service::Listener::bind(&"127.0.0.1:0".parse().unwrap()).unwrap();
            let address = listener.endpoint().to_string();
            let peer_thread = std::thread::spawn(move || {
                let mut channel = register(&address, 1, 1, LONG).expect("register peer");
                loop {
                    let Some(ToPeer { id, request }) = channel.recv::<ToPeer>(LONG).unwrap() else {
                        continue;
                    };
                    match request {
                        MainProcessRequest::Data { operation } => {
                            let response = match &operation {
                                DataOperation::DualPoolUnits { .. } => {
                                    MainProcessResponse::Operated {
                                        reply: OperatedReply::DualPool(Some((
                                            ro_owned_bg.load(Ordering::Acquire) * SEG_UNITS,
                                            rw_owned_bg.load(Ordering::Acquire) * SEG_UNITS,
                                            0,
                                            SEG_UNITS,
                                        ))),
                                    }
                                }
                                DataOperation::DualLayout { region, .. } => {
                                    let (owned, peer_owned, peer_region) = if *region == rw_num {
                                        (
                                            rw_owned_bg.load(Ordering::Acquire),
                                            ro_owned_bg.load(Ordering::Acquire),
                                            ro_num,
                                        )
                                    } else {
                                        (
                                            ro_owned_bg.load(Ordering::Acquire),
                                            rw_owned_bg.load(Ordering::Acquire),
                                            rw_num,
                                        )
                                    };
                                    MainProcessResponse::Operated {
                                        reply: OperatedReply::DualLayout(Some(DualLayout {
                                            peer_region,
                                            mapped: owned,
                                            peer_mapped: peer_owned,
                                            peer_borrowed: 0,
                                            peer_borrowed_floor: 0,
                                            peer_borrowed_slots: Vec::new(),
                                            peer_relocation_aliases: Vec::new(),
                                            parked_owned: 0,
                                            peer_parked_owned: 0,
                                            borrowed_tail: 0,
                                            owned,
                                            seg_units: SEG_UNITS,
                                        })),
                                    }
                                }
                                DataOperation::SegmentTables { region, .. } => {
                                    let held = if *region == rw_num {
                                        rw_owned_bg.load(Ordering::Acquire)
                                    } else {
                                        ro_owned_bg.load(Ordering::Acquire)
                                    };
                                    let segments = (0..held)
                                        .map(|ordinal| crate::storage::exclusive::CacheSegment {
                                            epoch: 1,
                                            ordinal,
                                            units: SEG_UNITS,
                                        })
                                        .collect();
                                    MainProcessResponse::Operated {
                                        reply: OperatedReply::Tables(vec![Some(
                                            crate::storage::pool::info::CacheTable {
                                                segments,
                                                held,
                                                mapped: held,
                                            },
                                        )]),
                                    }
                                }
                                DataOperation::SetDualRwDemand { .. } => {
                                    MainProcessResponse::Operated {
                                        reply: OperatedReply::Unit,
                                    }
                                }
                                DataOperation::ReleaseSegments { from, .. } => {
                                    rw_owned_bg.store(*from, Ordering::Release);
                                    // Epoch 2 joins shared `kv_ro` right after Epoch 1 releases
                                    // its `kv_rw` segment, mapping only `ordinal 0`.
                                    let h2 = StorageClient::connect_head(
                                        &sock_bg,
                                        DEPLOYMENT,
                                        2,
                                        2,
                                        claim2,
                                        crate::storage::client::StorageContext::default(),
                                    )
                                    .expect("head 2");
                                    let _ = h2.open(open2.clone()).expect("open 2");
                                    *head2_bg.lock().unwrap() = Some(h2);
                                    MainProcessResponse::Operated {
                                        reply: OperatedReply::Devices(vec![0]),
                                    }
                                }
                                DataOperation::CreateSegments { to, .. } => {
                                    let target = to.expect("ro target");
                                    ro_owned_bg.store(target, Ordering::Release);
                                    let segments = (0..target)
                                        .map(|ordinal| crate::storage::exclusive::CacheSegment {
                                            epoch: 1,
                                            ordinal,
                                            units: SEG_UNITS,
                                        })
                                        .collect();
                                    MainProcessResponse::Operated {
                                        reply: OperatedReply::Tables(vec![Some(
                                            crate::storage::pool::info::CacheTable {
                                                segments,
                                                held: target,
                                                mapped: target,
                                            },
                                        )]),
                                    }
                                }
                                DataOperation::Places { .. } => MainProcessResponse::Operated {
                                    reply: OperatedReply::Places(Vec::new()),
                                },
                                other => panic!("unexpected peer op: {other:?}"),
                            };
                            channel
                                .deliver(&FromPeer { id, response })
                                .expect("deliver reply");
                        }
                        MainProcessRequest::Close => return,
                        other => panic!("unexpected peer req: {other:?}"),
                    }
                }
            });

            let (accepted, channel) = accept(&listener, 1, 1, LONG).unwrap().pop().unwrap();
            let remote = Remote::spawn(accepted, channel, Liveness::new(Arc::new(|| {}))).unwrap();
            let config = testkit::serving::launch().engine_config;
            let binding = WeightBinding::new(
                Vec::new(),
                Target::of(&config, BTreeMap::new()),
                vec![(vec![G0], Arc::clone(&remote))],
            );

            // Seed a real Verus-verified `DualExpandPolicy` with an in-flight `RwToRo` expansion.
            let mut policy = DualExpandPolicy::new();
            policy.take(ExpandInput::RegisterPair {
                rw_arena: u32::from(rw_num),
                ro_arena: u32::from(ro_num),
                rw_mapped: 11 * SEG_UNITS,
                ro_mapped: SEG_UNITS,
                pool_units: MAX_SEGS * SEG_UNITS,
                pool_ceiling_units: MAX_SEGS * SEG_UNITS,
                quantum_units: SEG_UNITS,
            });
            assert!(policy.next().is_none());
            policy.take(ExpandInput::RequestExpand {
                target_arena: u32::from(ro_num),
                missing_units: 1,
                rw_held_units: SEG_UNITS,
                rw_reserve_units: SEG_UNITS,
            });
            let flight_id = match policy.next() {
                Some(ExpandOutput::Expand {
                    flight_id,
                    from_free: false,
                    ..
                }) => flight_id,
                other => panic!("expected cross-frontier RwToRo Expand, got {other:?}"),
            };

            let (tx, rx) = crossbeam_channel::unbounded();
            let resized = Arc::new(Mutex::new(Vec::<(u8, u32)>::new()));
            let resized_bg = Arc::clone(&resized);
            let policy_bg = Arc::new(Mutex::new(policy));
            let policy_run = Arc::clone(&policy_bg);
            let sched_thread = std::thread::spawn(move || {
                let mut cur_rw = 11 * SEG_UNITS;
                let mut cur_ro = SEG_UNITS;
                while let Ok(msg) = rx.recv() {
                    let mut pol = policy_run.lock().unwrap();
                    match msg {
                        Message::InspectTail(_, _, reply) => {
                            let _ = reply.send(TailState {
                                reach: SEG_UNITS,
                                running_reach: SEG_UNITS,
                                past_unowned: 0,
                                past_running: 0,
                                pending_demand: 0,
                            });
                        }
                        Message::Resize(region, units, reply) => {
                            resized_bg.lock().unwrap().push((region, units));
                            let given = if region == rw_num { cur_rw } else { cur_ro };
                            if region == rw_num {
                                cur_rw = units;
                            } else {
                                cur_ro = units;
                            }
                            pol.take(ExpandInput::Resized {
                                arena: u32::from(region),
                                units,
                                given_units: given,
                            });
                            while pol.next().is_some() {}
                            let _ = reply.send(units);
                        }
                        Message::ExpandResize(region, units, reply) => {
                            resized_bg.lock().unwrap().push((region, units));
                            let given = if region == rw_num { cur_rw } else { cur_ro };
                            if region == rw_num {
                                cur_rw = units;
                            } else {
                                cur_ro = units;
                            }
                            pol.take(ExpandInput::Resized {
                                arena: u32::from(region),
                                units,
                                given_units: given,
                            });
                            while pol.next().is_some() {}
                            let _ = reply.send(Some(units));
                        }
                        Message::RegionSessions(region, sessions, version) => {
                            pol.take(ExpandInput::SetSessions {
                                arena: u32::from(region),
                                sessions,
                                version,
                            });
                            while pol.next().is_some() {}
                        }
                        Message::PoolCapacity(region, pool_units, version) => {
                            pol.take(ExpandInput::SetPoolCapacity {
                                rw_arena: u32::from(region),
                                pool_units,
                                version,
                            });
                            while pol.next().is_some() {}
                        }
                        Message::PoolFree(region, free_units, version) => {
                            pol.take(ExpandInput::SetPoolCapacity {
                                rw_arena: u32::from(region),
                                pool_units: cur_rw + cur_ro + free_units,
                                version,
                            });
                            while pol.next().is_some() {}
                        }
                        Message::CancelExpand {
                            target,
                            flight_id: crate::scheduler::ExpandFlightId::Policy(id),
                            free_units,
                            donor_pinned,
                        } => {
                            if let Some((free, version)) = free_units {
                                pol.take(ExpandInput::SetPoolCapacity {
                                    rw_arena: u32::from(rw_num),
                                    pool_units: cur_rw + cur_ro + free,
                                    version,
                                });
                                while pol.next().is_some() {}
                            }
                            pol.take(ExpandInput::CancelInFlight {
                                arena: u32::from(target),
                                flight_id: id,
                                donor_pinned,
                            });
                            while pol.next().is_some() {}
                        }
                        _ => {}
                    }
                }
            });

            expand_arena(
                background,
                &tx,
                &head1,
                &binding,
                false,
                ExpandRequest {
                    target: ro_num,
                    donor: rw_num,
                    units: SEG_UNITS,
                    flight_id: crate::scheduler::ExpandFlightId::Policy(flight_id),
                },
            )
            .unwrap();

            drop(tx);
            sched_thread.join().unwrap();

            let resizes = resized.lock().unwrap();
            assert!(
                resizes.contains(&(rw_num, 10 * SEG_UNITS)),
                "kv_rw donor must shrink cleanly to 10 segments: {resizes:?}"
            );
            assert!(
                !resizes.iter().any(|&(r, _)| r == ro_num),
                "peer-capped RwToRo must not issue a no-op Resize(ro): {resizes:?}"
            );

            let mut pol = policy_bg.lock().unwrap();
            assert!(
                pol.active_flight(u32::from(ro_num)).is_none(),
                "RwToRo flight must settle cleanly via CancelExpand"
            );
            assert_eq!(
                pol.free_units(u32::from(rw_num)),
                Some(0),
                "peer-capped RwToRo must not fabricate phantom free_units"
            );
            assert!(
                pol.should_defer_ro_eviction(u32::from(ro_num), SEG_UNITS, SEG_UNITS),
                "SharedSession eviction deferral must stay active (rw_donor_pinned must remain false)"
            );
            pol.take(ExpandInput::RequestExpand {
                target_arena: u32::from(ro_num),
                missing_units: 1,
                rw_held_units: SEG_UNITS,
                rw_reserve_units: SEG_UNITS,
            });
            assert_eq!(
                pol.next(),
                Some(ExpandOutput::Refused {
                    rule: ExpandRule::SharedSession
                }),
                "subsequent ro expand under peer session must refuse with SharedSession"
            );

            drop(pol);
            drop(binding);
            remote.close();
            peer_thread.join().unwrap();
            drop(head2_slot.lock().unwrap().take());
            drop(head1);
            drop(server);
        })
    }

    /// Regression for `#1480` / `#1483` Bug 1a & 1b (`daemon-rank-1.log:2082` `Ended(128)`):
    /// 1. When full-pool `RwToRo` releases idle `kv_rw` segments and `create_segments(kv_ro)`
    ///    hits `Quota` (`converted_segs == 0`, `new_ro == ro_units`, `ro_usable == prev_ro_usable`),
    ///    `expand_arena_with_fence` MUST NOT emit a no-op `Resize`/`ExpandResize(kv_ro, 128)`
    ///    that would destroy a concurrent `handover::release` `Message::Bound`; it must settle
    ///    cleanly via `CancelExpand`.
    /// 2. When `is_region_fenced(kv_ro)` flips `true` mid-flight (a handover release plan started
    ///    while `RwToRo` was releasing `kv_rw`), `expand_arena_with_fence` must skip
    ///    `create_segments(kv_ro)` and settle cleanly via `CancelExpand` with zero `kv_ro` resize.
    #[test]
    fn rw_to_ro_quota_rollback_and_midflight_fence_skip_noop_ro_resize() {
        use std::sync::atomic::AtomicBool;

        use crate::scheduler::TailState;
        use hlse_core::dual_pool::{DualExpandPolicy, ExpandInput, ExpandOutput};
        use hlse_core::machine::Machine;

        const SEG_UNITS: u32 = 16;
        const UNIT_BYTES: u64 = 4096;
        const MAX_SEGS: u32 = 12;
        const G0: GroupId = GroupId(0);

        for midflight_fence in [false, true] {
            platform::background::run(platform::Admission::Immediate, |background| {
                let server = StorageServer::start();
                let seg0 = vec![(
                    hlse_core::storage::Segment {
                        epoch: 1,
                        ordinal: 0,
                    },
                    0,
                    SEG_UNITS,
                )];
                let open = Open {
                    oldest: runtime::VERSIONS.oldest(),
                    newest: Some(runtime::VERSIONS.newest()),
                    epoch: 1,
                    trial: false,
                    regions: vec![
                        Region {
                            name: "kv-rw-rollback".to_owned(),
                            tier: Medium::Device,
                            space: "kv-rw-rollback".to_owned(),
                            unit_bytes: UNIT_BYTES,
                            part_bytes: UNIT_BYTES,
                            reserved: 0,
                            units: MAX_SEGS * SEG_UNITS,
                            limit: MAX_SEGS * SEG_UNITS,
                            segments: Vec::new(),
                            memory: String::new(),
                        },
                        Region {
                            name: "kv-ro-rollback".to_owned(),
                            tier: Medium::Device,
                            space: "kv-ro-rollback".to_owned(),
                            unit_bytes: UNIT_BYTES,
                            part_bytes: UNIT_BYTES,
                            reserved: 0,
                            units: MAX_SEGS * SEG_UNITS,
                            limit: MAX_SEGS * SEG_UNITS,
                            segments: seg0,
                            memory: String::new(),
                        },
                        Region {
                            name: "slots-rollback".to_owned(),
                            tier: Medium::Device,
                            space: "slots-rollback".to_owned(),
                            unit_bytes: 256,
                            part_bytes: 256,
                            reserved: 0,
                            units: 4,
                            limit: 4,
                            segments: Vec::new(),
                            memory: String::new(),
                        },
                    ],
                    classes: vec![
                        Class {
                            units: 1,
                            host: None,
                            tensors: [0; 32],
                            encoding: [0; 32],
                            context: None,
                            pages: Vec::new(),
                        },
                        Class {
                            units: 0,
                            host: None,
                            tensors: [0; 32],
                            encoding: [0; 32],
                            context: None,
                            pages: Vec::new(),
                        },
                    ],
                    trajectory: 1,
                    groups: vec![runtime::Group {
                        id: G0,
                        memory: "m0".to_owned(),
                        slots: 2,
                        regions: vec![vec![0, 1], Vec::new()],
                        receives: Vec::new(),
                        parts: Vec::new(),
                    }],
                    schedulers: vec![vec![G0]],
                };

                let head = StorageClient::connect_head(
                    &server.socket,
                    DEPLOYMENT,
                    1,
                    1,
                    server.claim(1),
                    crate::storage::client::StorageContext::default(),
                )
                .expect("head");
                let _pairs = head.open(open).expect("open");
                let (_, opened) = head.session().expect("session");
                let rw_num = opened.regions[0].0;
                let ro_num = opened.regions[1].0;

                let rw_owned = Arc::new(AtomicU32::new(11));
                let ro_owned = Arc::new(AtomicU32::new(1));
                let ro_fenced = Arc::new(AtomicBool::new(false));
                let create_calls = Arc::new(AtomicU32::new(0));

                let rw_owned_bg = Arc::clone(&rw_owned);
                let ro_owned_bg = Arc::clone(&ro_owned);
                let ro_fenced_bg = Arc::clone(&ro_fenced);
                let create_calls_bg = Arc::clone(&create_calls);

                let listener = service::Listener::bind(&"127.0.0.1:0".parse().unwrap()).unwrap();
                let address = listener.endpoint().to_string();
                let peer_thread = std::thread::spawn(move || {
                    let mut channel = register(&address, 1, 1, LONG).expect("register peer");
                    loop {
                        let Some(ToPeer { id, request }) = channel.recv::<ToPeer>(LONG).unwrap()
                        else {
                            continue;
                        };
                        match request {
                            MainProcessRequest::Data { operation } => {
                                let response = match &operation {
                                    DataOperation::DualPoolUnits { .. } => {
                                        MainProcessResponse::Operated {
                                            reply: OperatedReply::DualPool(Some((
                                                ro_owned_bg.load(Ordering::Acquire) * SEG_UNITS,
                                                rw_owned_bg.load(Ordering::Acquire) * SEG_UNITS,
                                                0,
                                                SEG_UNITS,
                                            ))),
                                        }
                                    }
                                    DataOperation::DualLayout { region, .. } => {
                                        let (owned, peer_owned, peer_region) = if *region == rw_num
                                        {
                                            (
                                                rw_owned_bg.load(Ordering::Acquire),
                                                ro_owned_bg.load(Ordering::Acquire),
                                                ro_num,
                                            )
                                        } else {
                                            (
                                                ro_owned_bg.load(Ordering::Acquire),
                                                rw_owned_bg.load(Ordering::Acquire),
                                                rw_num,
                                            )
                                        };
                                        MainProcessResponse::Operated {
                                            reply: OperatedReply::DualLayout(Some(DualLayout {
                                                peer_region,
                                                mapped: owned,
                                                peer_mapped: peer_owned,
                                                peer_borrowed: 0,
                                                peer_borrowed_floor: 0,
                                                peer_borrowed_slots: Vec::new(),
                                                peer_relocation_aliases: Vec::new(),
                                                parked_owned: 0,
                                                peer_parked_owned: 0,
                                                borrowed_tail: 0,
                                                owned,
                                                seg_units: SEG_UNITS,
                                            })),
                                        }
                                    }
                                    DataOperation::SetDualRwDemand { .. } => {
                                        MainProcessResponse::Operated {
                                            reply: OperatedReply::Unit,
                                        }
                                    }
                                    DataOperation::ReleaseSegments { from, .. } => {
                                        rw_owned_bg.store(*from, Ordering::Release);
                                        if midflight_fence {
                                            ro_fenced_bg.store(true, Ordering::Release);
                                        }
                                        MainProcessResponse::Operated {
                                            reply: OperatedReply::Devices(vec![0]),
                                        }
                                    }
                                    DataOperation::CreateSegments { .. } => {
                                        create_calls_bg.fetch_add(1, Ordering::AcqRel);
                                        let mut error = MainProcessResponseError::non_fatal(
                                            "simulated quota rollback during RwToRo",
                                        );
                                        error.quota = true;
                                        MainProcessResponse::Error {
                                            error,
                                            requests: Vec::new(),
                                            ended: 0,
                                        }
                                    }
                                    DataOperation::Places { .. } => MainProcessResponse::Operated {
                                        reply: OperatedReply::Places(Vec::new()),
                                    },
                                    other => panic!("unexpected peer op: {other:?}"),
                                };
                                channel
                                    .deliver(&FromPeer { id, response })
                                    .expect("deliver reply");
                            }
                            MainProcessRequest::Close => return,
                            other => panic!("unexpected peer req: {other:?}"),
                        }
                    }
                });

                let (accepted, channel) = accept(&listener, 1, 1, LONG).unwrap().pop().unwrap();
                let remote =
                    Remote::spawn(accepted, channel, Liveness::new(Arc::new(|| {}))).unwrap();
                let config = testkit::serving::launch().engine_config;
                let binding = WeightBinding::new(
                    Vec::new(),
                    Target::of(&config, BTreeMap::new()),
                    vec![(vec![G0], Arc::clone(&remote))],
                );

                let mut policy = DualExpandPolicy::new();
                policy.take(ExpandInput::RegisterPair {
                    rw_arena: u32::from(rw_num),
                    ro_arena: u32::from(ro_num),
                    rw_mapped: 11 * SEG_UNITS,
                    ro_mapped: SEG_UNITS,
                    pool_units: MAX_SEGS * SEG_UNITS,
                    pool_ceiling_units: MAX_SEGS * SEG_UNITS,
                    quantum_units: SEG_UNITS,
                });
                assert!(policy.next().is_none());
                policy.take(ExpandInput::RequestExpand {
                    target_arena: u32::from(ro_num),
                    missing_units: 1,
                    rw_held_units: SEG_UNITS,
                    rw_reserve_units: SEG_UNITS,
                });
                let flight_id = match policy.next() {
                    Some(ExpandOutput::Expand {
                        flight_id,
                        from_free: false,
                        ..
                    }) => flight_id,
                    other => panic!("expected cross-frontier RwToRo Expand, got {other:?}"),
                };

                let (tx, rx) = crossbeam_channel::unbounded();
                let resized: Arc<Mutex<Vec<(u8, u32)>>> = Arc::new(Mutex::new(Vec::new()));
                let resized_bg = Arc::clone(&resized);
                let cancelled: Arc<Mutex<Vec<(u8, bool)>>> = Arc::new(Mutex::new(Vec::new()));
                let cancelled_bg = Arc::clone(&cancelled);
                let policy_bg = Arc::new(Mutex::new(policy));
                let policy_run = Arc::clone(&policy_bg);
                let sched_thread = std::thread::spawn(move || {
                    let mut cur_rw = 11 * SEG_UNITS;
                    let cur_ro = SEG_UNITS;
                    while let Ok(msg) = rx.recv() {
                        let mut pol = policy_run.lock().unwrap();
                        match msg {
                            Message::InspectTail(_, _, reply) => {
                                let _ = reply.send(TailState {
                                    reach: SEG_UNITS,
                                    running_reach: SEG_UNITS,
                                    past_unowned: 0,
                                    past_running: 0,
                                    pending_demand: 0,
                                });
                            }
                            Message::Resize(region, units, reply) => {
                                resized_bg.lock().unwrap().push((region, units));
                                let given = if region == rw_num { cur_rw } else { cur_ro };
                                if region == rw_num {
                                    cur_rw = units;
                                }
                                pol.take(ExpandInput::Resized {
                                    arena: u32::from(region),
                                    units,
                                    given_units: given,
                                });
                                while pol.next().is_some() {}
                                let _ = reply.send(units);
                            }
                            Message::ExpandResize(region, units, reply) => {
                                resized_bg.lock().unwrap().push((region, units));
                                let _ = reply.send(Some(units));
                            }
                            Message::CancelExpand {
                                target,
                                flight_id: crate::scheduler::ExpandFlightId::Policy(id),
                                donor_pinned,
                                ..
                            } => {
                                cancelled_bg.lock().unwrap().push((target, donor_pinned));
                                pol.take(ExpandInput::CancelInFlight {
                                    arena: u32::from(target),
                                    flight_id: id,
                                    donor_pinned,
                                });
                                while pol.next().is_some() {}
                            }
                            _ => {}
                        }
                    }
                });

                let fence_check =
                    |region: u8| region == ro_num && ro_fenced.load(Ordering::Acquire);
                super::expand_arena_with_fence(
                    background,
                    &tx,
                    &head,
                    &binding,
                    false,
                    false,
                    Some(&fence_check),
                    ExpandRequest {
                        target: ro_num,
                        donor: rw_num,
                        units: SEG_UNITS,
                        flight_id: crate::scheduler::ExpandFlightId::Policy(flight_id),
                    },
                )
                .unwrap();

                drop(tx);
                sched_thread.join().unwrap();

                let resizes = resized.lock().unwrap();
                assert!(
                    resizes.contains(&(rw_num, 10 * SEG_UNITS)),
                    "kv_rw donor must shrink cleanly to 10 segments (midflight_fence={midflight_fence}): {resizes:?}"
                );
                assert!(
                    !resizes.iter().any(|&(r, _)| r == ro_num),
                    "RwToRo must never emit Resize/ExpandResize(ro) after quota rollback or mid-flight fence \
                     (midflight_fence={midflight_fence}): {resizes:?}"
                );
                assert_eq!(
                    *cancelled.lock().unwrap(),
                    vec![(ro_num, midflight_fence)],
                    "RwToRo must settle via CancelExpand with donor_pinned={midflight_fence}"
                );
                if midflight_fence {
                    assert_eq!(
                        create_calls.load(Ordering::Acquire),
                        0,
                        "mid-flight handover fence on kv_ro must skip create_segments(kv_ro)"
                    );
                } else {
                    assert_eq!(
                        create_calls.load(Ordering::Acquire),
                        1,
                        "quota-rollback case must exercise create_segments(kv_ro) returning Quota"
                    );
                }
                assert!(
                    policy_bg
                        .lock()
                        .unwrap()
                        .active_flight(u32::from(ro_num))
                        .is_none(),
                    "in-flight RwToRo flight must be cleared"
                );

                drop(binding);
                remote.close();
                peer_thread.join().unwrap();
                drop(head);
                drop(server);
            });
        }
    }
}
