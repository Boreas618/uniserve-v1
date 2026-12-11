//! Dual-arena (`kv_rw` / `kv_ro`) segment pairing, dynamic frontier expansion, parked segment
//! recycling, and single-session tail rehoming.

use std::collections::BTreeSet;
use std::time::{Duration, Instant};

use anyhow::{Context as _, Result, anyhow};
use crossbeam_channel::Sender;
use storage::Segment;
use storage::runtime::{GroupId, Medium, Open, Opened, Segments};

use super::growth::{grant_held_with_blocked, withdraw_from};
use super::rpc::{ask, groups_of, index_of, mapped_units, scheduler_of, session};
use crate::process::topology::binding::{Released, WeightBinding};
use crate::scheduler::{self, Message};
use crate::storage::client::StorageClient;

/// Queries each scheduler for exact live `kv_rw` occupancy plus queued import/shortage demand
/// (`TailState::running_reach` + `TailState::pending_demand`) and updates every rank's
/// `DualShell::rw_demand_segments` floor so `epoch::grow_round` allocates directly into `kv_rw`
/// before filling `kv_ro` whenever active requests or handoff imports need writable workspace.
pub(super) fn sync_dual_rw_demand(
    schedulers: &[Sender<Message>],
    head: &StorageClient,
    binding: &WeightBinding,
) -> Result<()> {
    let pairs: Vec<(usize, u8, Vec<GroupId>)> = {
        let (open, opened) = session(head)?;
        dual_pairs(&open, &opened)
            .into_iter()
            .filter_map(|(sched, rw_num, _ro_num, groups)| {
                let rw_idx = index_of(&opened, rw_num).ok()?;
                open.regions.get(rw_idx)?;
                Some((sched, rw_num, groups))
            })
            .collect()
    };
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
        let Ok(tail) = rx.recv() else {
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
        } else {
            base_segs
        };
        binding.set_dual_rw_demand(&groups, rw_num, demand_segs)?;
    }
    Ok(())
}

/// Maps any owner-matched handles parked in `DualPool::free_slots` back into their owning
/// subregion after a grow round (`kv_rw` unconditionally; `kv_ro` only under single-session
/// ownership per `ExpandSingleSession`), preventing grow rounds from accumulating unmapped
/// parked handles across rounds when `mapped != owned`. Also re-grants any newly mapped
/// `Immutable`-owned segments to `BufferPool::segments[kv_ro]` so `BufferPool::mapped` stays
/// strictly in lockstep with `ro_mapped` before `grow_regions` resizes `kv_ro`.
pub(super) fn map_parked_owned_after_grow(
    head: &StorageClient,
    binding: &WeightBinding,
    blocked_grants: &mut BTreeSet<usize>,
) -> Result<()> {
    let pairs: Vec<(usize, u8, u8, String, Vec<GroupId>)> = {
        let (open, opened) = session(head)?;
        dual_pairs(&open, &opened)
            .into_iter()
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
            let _ = binding.map_free_segments(&groups, rw_num, rw_info.parked_owned)?;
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
                let _ = binding.map_free_segments(&groups, ro_num, ro_info.parked_owned)?;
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
    for (index, region, unsegmented, name, part_bytes, groups) in regions {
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
        let devices =
            binding.release_segments_bounded(&groups, region, actual_keep, info.mapped)?;
        let released_segs = binding
            .dual_layout(&groups, region)?
            .map_or(0, |after| info.owned.saturating_sub(after.owned));
        binding.place_peers(head, Some(&groups))?;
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

/// Returns the authoritative open-session counts `(rw_sessions, ro_sessions)` naming the two
/// device regions of a dual-arena pair from the Storage Server buffer pool (`Request::Segments`,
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
) -> Result<((u32, u32), (u32, u32))> {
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
    let (_, rw_active, rw_sessions) = head.server_region_state(&rw_name)?;
    let (_, ro_active, ro_sessions) = head.server_region_state(&ro_name)?;
    Ok((
        (rw_sessions.unwrap_or(2), ro_sessions.unwrap_or(2)),
        (rw_active.unwrap_or(0), ro_active.unwrap_or(0)),
    ))
}

pub(in crate::process::updates) fn dual_pair_sessions(
    head: &StorageClient,
    rw_num: u8,
    ro_num: u8,
) -> Result<(u32, u32)> {
    Ok(dual_pair_state(head, rw_num, ro_num)?.0)
}

/// Handles `Output::ExpandArena { target, donor, units }` on the operations thread (completely off
/// the scheduler loop and worker step loop):
/// - Always refreshes `RegionSessions` and live unmapped free-pool capacity (`Message::PoolFree`)
///   so [`hlse_core::dual_pool::DualExpandPolicy`] never observes phantom `free_units` when the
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
///   `Message::CancelExpand { donor_pinned: true }` so [`hlse_core::dual_pool::DualExpandPolicy`]
///   marks the donor pinned cleanly without issuing a no-op `Request::Lease`.
pub(crate) fn expand_arena(
    inbox: &Sender<Message>,
    head: &StorageClient,
    binding: &WeightBinding,
    reclaim_active: bool,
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
        cancel_local(0, false);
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
                .dual_layout(&groups, ro_num)?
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
            && let Some(ro_info) = binding.dual_layout(&groups, ro_num)?
            && ro_info.peer_borrowed > 0
        {
            let _ = send_resize(ro_num, new_ro.saturating_sub(ro_reserved))?;
            let (w_from, w_res) = withdraw_from(head, ro_index, ro_info.mapped as usize);
            if w_res.is_ok() && w_from <= ro_info.mapped as usize {
                let _ = binding.rehome_dual_segments(&groups, rw_num)?;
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
                cancel_local(0, false);
                return Err(error.into());
            }
        };
        let max_segs = max_dual / seg_units;
        let max_rw_owned = max_segs.saturating_sub(ro_owned);
        let target_rw_owned = rw_owned.saturating_add(want_segs).min(max_rw_owned);
        if target_rw_owned > rw_owned {
            let grown = match try_grow_private_rw(
                head,
                binding,
                &groups,
                rw_num,
                (rw_units, rw_owned, target_rw_owned),
            ) {
                Ok(grown) => grown,
                Err(error) => {
                    cancel_local(0, false);
                    return Err(error);
                }
            };
            if let Some((new_ro, new_rw, new_free)) = grown {
                let total_units = new_ro
                    .saturating_add(new_rw)
                    .saturating_add(new_free)
                    .min(max_dual);
                let _ = inbox.send(Message::PoolCapacity(rw_num, total_units));
                let _ = inbox.send(Message::PoolFree(rw_num, new_free));
                let reached = match send_resize(rw_num, new_rw.saturating_sub(rw_reserved)) {
                    Ok(reached) => reached,
                    Err(error) => {
                        cancel_local(new_free, false);
                        return Err(error);
                    }
                };
                let _ = inbox.send(Message::PoolFree(rw_num, new_free));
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
    // 2. Otherwise, if the dual-arena pool is still below `max_dual` (post-switch grow rounds
    //    still creating real `column = 0` segments), defer without touching `kv_rw` so `Grow`
    //    creates and grants every `kv_ro` segment cleanly.
    // 3. Otherwise (full steady-state pool), bound `kv_rw` non-preemptively, release idle tail
    //    `Mutable` segments to Storage Server, and create/grant real `column = 0` segments for
    //    `kv_ro` in the freed quota.
    let ro_reclaim_info = if target_is_ro {
        binding.dual_layout(&groups, ro_num)?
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
    let bound_units = bound_segs
        .saturating_mul(seg_units)
        .saturating_sub(donor_reserved);
    let (bound_tx, bound_rx) = crossbeam_channel::bounded(1);
    inbox
        .send(Message::Bound(
            donor,
            bound_units,
            Some(Instant::now() + Duration::from_millis(150)),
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
        if let Some(rw_info) = binding.dual_layout(&groups, rw_num)? {
            let keep_rw_owned = rw_info.safe_keep_owned(keep_donor_segs, keep_donor_segs);
            if keep_rw_owned < rw_info.owned {
                let _ = binding.release_segments_bounded(
                    &groups,
                    rw_num,
                    keep_rw_owned,
                    keep_donor_segs,
                )?;
                binding.place_peers(head, Some(&groups))?;
            }
        }
        if let Some(tables) = binding.grow_segments(&groups, ro_num, Some(freed_segs))? {
            binding.place_peers(head, Some(&groups))?;
            if let Some(ro_index) = ro_idx {
                let mut blocked = BTreeSet::new();
                let _ = grant_held_with_blocked(head, ro_index, &tables, &mut blocked)?;
            }
        }
        if let Some(after_ro) = binding.dual_layout(&groups, ro_num)?
            && after_ro.parked_owned > 0
        {
            let _ = binding.map_free_segments(&groups, ro_num, after_ro.parked_owned)?;
            binding.place_peers(head, Some(&groups))?;
            if let Some(ro_index) = ro_idx {
                let tables = binding.segment_tables(&groups, ro_num)?;
                let mut blocked = BTreeSet::new();
                let _ = grant_held_with_blocked(head, ro_index, &tables, &mut blocked)?;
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
                // Partial VMM unmap divergence leaves live mappings shrunk/partial: never restore
                // donor `BufferPool` capacity over unmapped slots or resume expansion retries.
                if error.is_partial_unmap() {
                    return Err(error.into());
                }
                if new_donor_units != cur_donor
                    && let Err(restore_error) =
                        send_resize(donor, cur_donor.saturating_sub(donor_reserved))
                {
                    tracing::error!(
                        donor,
                        cur_donor,
                        restore_error = %format!("{restore_error:#}"),
                        "failed to restore donor resize after migrate_dual_segments error"
                    );
                }
                cancel_local(0, false);
                return Err(error.into());
            }
        };
        let Some((new_ro, new_rw, new_free, _)) = migrated else {
            if new_donor_units != cur_donor {
                send_resize(donor, cur_donor.saturating_sub(donor_reserved))?;
            }
            cancel_local(0, false);
            return Ok(());
        };
        binding.place_peers(head, Some(&groups))?;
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
            let (w_from, w_res) = withdraw_from(head, ro_index, new_ro_segs);
            if let Err(withdraw_error) = &w_res {
                tracing::warn!(
                    ro_num,
                    new_ro_segs,
                    w_from,
                    error = %format!("{withdraw_error:#}"),
                    "withdrawing migrated kv_ro tail before rehome failed"
                );
            }
            if w_res.is_ok() && w_from <= new_ro_segs {
                let _ = binding.rehome_dual_segments(&groups, rw_num)?;
                binding.place_peers(head, Some(&groups))?;
            }
        }
        let mut target_usable = new_target_exact.saturating_sub(target_reserved);
        if target_is_ro && let Some(ro_index) = ro_idx {
            let tables = binding.segment_tables(&groups, ro_num)?;
            let mut blocked = BTreeSet::new();
            let _ = grant_held_with_blocked(head, ro_index, &tables, &mut blocked)?;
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

/// Under `ExpandSingleSession` (`sessions <= 1`), shrinks `kv_ro` to `info.mapped`, withdraws the
/// already-unmapped tail past `info.mapped` from Storage Server's segment table, and atomically
/// transfers ownership of the borrowed handles to `Mutable` (`DualPoolInput::Rehome`).
///
/// Returns `Some((withdrawn_from, updated_info))` when the tail withdrawal and rehome ran.
pub(in crate::process::updates) fn try_rehome_unmapped_ro_tail(
    head: &StorageClient,
    binding: &WeightBinding,
    ro_inbox: Option<&Sender<Message>>,
    ro_name: &str,
    (ro_index, ro_region, ro_reserved): (usize, u8, u32),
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

    if let Some(inbox) = ro_inbox {
        let mapped_usable = info
            .mapped
            .saturating_mul(info.seg_units)
            .saturating_sub(ro_reserved);
        let _ = ask(std::slice::from_ref(inbox), |reply| {
            Message::Resize(ro_region, mapped_usable, reply)
        })?;
    }

    let (from, withdrawn) = withdraw_from(head, ro_index, info.mapped as usize);
    if withdrawn.is_err() || from > info.mapped as usize {
        return Ok(None);
    }

    let _ = binding.rehome_dual_segments(groups, info.peer_region)?;
    binding.place_peers(head, Some(groups))?;
    let updated = binding.dual_layout(groups, ro_region)?.unwrap_or(*info);
    Ok(Some((from, updated)))
}

/// Allocates epoch-private `kv_rw` (`column = 3`) segments up to `target_rw_owned` (measured in
/// `DualPool` `Mutable`-owned segments to match `prepare_restore_subregion`) from unallocated GPU
/// quota without touching sibling `kv_ro` segments (`ExpandSingleSession`).
///
/// Uses `create_segments` directly so Storage Server `Allocate` can reclaim idle `kv_rw` segments
/// from a draining predecessor during `trial` coexistence or replenish `kv_rw` after a promoted
/// standby takes over with `rw_owned == 0`. If a multi-segment batch hits a quota refusal, falls
/// back once to growing a single segment (`rw_owned + 1`) before reporting `None` (quota exhausted,
/// handled without spinning by `ArenaState::rw_quota_grow_exhausted` or falling back to
/// cross-frontier migration when single-session `kv_ro` exceeds `MIN_DONOR_SEGS`). Every exit path
/// (success, zero-growth `Ok(None)`, or `Err`) synchronizes `rw_demand_segments` back to actual
/// `DualPool` `owned` segments so `rw_demand_segments` never leaks inflated.
fn try_grow_private_rw(
    head: &StorageClient,
    binding: &WeightBinding,
    groups: &[GroupId],
    rw_num: u8,
    (rw_units, rw_owned, target_rw_owned): (u32, u32, u32),
) -> Result<Option<(u32, u32, u32)>> {
    let sync_demand = |fallback: u32| {
        let actual = binding
            .dual_layout(groups, rw_num)
            .ok()
            .flatten()
            .map_or(fallback, |layout| layout.owned);
        let _ = binding.set_dual_rw_demand(groups, rw_num, actual);
    };

    binding.set_dual_rw_demand(groups, rw_num, target_rw_owned)?;
    let created = match binding.create_segments(groups, rw_num, Some(target_rw_owned)) {
        Ok(_) => true,
        Err(error) if is_quota_refusal(&error) && target_rw_owned > rw_owned.saturating_add(1) => {
            let one = rw_owned.saturating_add(1);
            if let Err(err) = binding.set_dual_rw_demand(groups, rw_num, one) {
                sync_demand(rw_owned);
                return Err(err.into());
            }
            match binding.create_segments(groups, rw_num, Some(one)) {
                Ok(_) => true,
                Err(single_err) if is_quota_refusal(&single_err) => {
                    sync_demand(rw_owned);
                    false
                }
                Err(single_err) => {
                    sync_demand(rw_owned);
                    return Err(single_err.into());
                }
            }
        }
        Err(error) if is_quota_refusal(&error) => {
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

    let outcome = (|| -> Result<Option<(u32, u32, u32)>> {
        if let Some(after_rw) = binding.dual_layout(groups, rw_num)?
            && after_rw.parked_owned > 0
        {
            let _ = binding.map_free_segments(groups, rw_num, after_rw.parked_owned)?;
        }
        binding.place_peers(head, Some(groups))?;
        let Some((new_ro, new_rw, new_free, _)) = binding.dual_pool_units(groups, rw_num)? else {
            return Ok(None);
        };
        Ok((new_rw > rw_units).then_some((new_ro, new_rw, new_free)))
    })();
    sync_demand(rw_owned);
    outcome
}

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

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::sync::atomic::{AtomicU32, Ordering};
    use std::sync::{Arc, Mutex};

    use storage::runtime::{self, Class, GroupId, Medium, Open, Region};
    use testkit::LONG;
    use testkit::serving::{DEPLOYMENT, StorageServer};

    use super::expand_arena;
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

        let head1 = StorageClient::connect_head(&server.socket, DEPLOYMENT, 1, 1, server.claim(1))
            .expect("head 1");
        let _pairs1 = head1.open(make_open(1, "kv-rw-1")).expect("open 1");
        // Second live epoch sharing `kv-ro-shared` so `ro_sessions == 2, rw_sessions == 1`.
        let head2 = StorageClient::connect_head(&server.socket, DEPLOYMENT, 2, 2, server.claim(2))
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
                            DataOperation::DualPoolUnits { .. } => MainProcessResponse::Operated {
                                reply: OperatedReply::DualPool(Some((
                                    ro_mapped_bg.load(Ordering::Acquire) * SEG_UNITS,
                                    rw_mapped_bg.load(Ordering::Acquire) * SEG_UNITS,
                                    0,
                                    SEG_UNITS,
                                ))),
                            },
                            DataOperation::DualLayout { region, .. } => {
                                let (mapped, peer_mapped, owned, peer_region) = if *region == rw_num
                                {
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
                                    rw_mapped_bg
                                        .fetch_add(target.saturating_sub(prev), Ordering::AcqRel);
                                }
                                MainProcessResponse::Operated {
                                    reply: OperatedReply::Tables(vec![None]),
                                }
                            }
                            DataOperation::Places { .. } => {
                                if fail_places_bg.load(Ordering::Acquire) {
                                    MainProcessResponse::Error {
                                        error: MainProcessResponseError {
                                            message: "simulated place_peers failure".to_owned(),
                                            code: None,
                                            fatal: false,
                                            phase: None,
                                            route: None,
                                        },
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
        expand_arena(&tx, &head1, &binding, false, rw_num, ro_num, SEG_UNITS).unwrap();
        assert_eq!(*create_targets.lock().unwrap(), vec![Some(5)]);
        assert_eq!(*demand_history.lock().unwrap(), vec![5, 4]);
        let mut saw_cancel = false;
        while let Ok(msg) = rx.try_recv() {
            if matches!(msg, Message::CancelExpand { target, .. } if target == rw_num) {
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
        let err = expand_arena(&tx, &head1, &binding, false, rw_num, ro_num, SEG_UNITS);
        assert!(err.is_err());
        assert_eq!(*create_targets.lock().unwrap(), vec![Some(5)]);
        assert_eq!(*demand_history.lock().unwrap(), vec![5, 5]);
        let mut saw_cancel_err = false;
        while let Ok(msg) = rx.try_recv() {
            if matches!(msg, Message::CancelExpand { target, .. } if target == rw_num) {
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
    }

    /// Regression: under a single live session (`ro_sessions == 1, rw_sessions == 1`), when a
    /// promoted standby has `rw_owned == 0` and `kv_ro` is already at its 1-segment floor
    /// (`ro_owned == 1`) with unallocated capacity below `max_dual`, `expand_arena` must grow
    /// epoch-private `kv_rw` segments directly from GPU quota instead of hitting `MIN_DONOR_SEGS`
    /// and stalling permanently at `slots: 0` with `CancelExpand { donor_pinned: true }`.
    #[test]
    fn single_session_rw_grows_from_unallocated_quota_when_ro_at_one_segment_floor() {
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

        let head = StorageClient::connect_head(&server.socket, DEPLOYMENT, 1, 1, server.claim(1))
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
                            DataOperation::DualPoolUnits { .. } => MainProcessResponse::Operated {
                                reply: OperatedReply::DualPool(Some((
                                    ro_mapped_bg.load(Ordering::Acquire) * SEG_UNITS,
                                    rw_mapped_bg.load(Ordering::Acquire) * SEG_UNITS,
                                    0,
                                    SEG_UNITS,
                                ))),
                            },
                            DataOperation::DualLayout { region, .. } => {
                                let (mapped, peer_mapped, owned, peer_region) = if *region == rw_num
                                {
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
                                    rw_mapped_bg
                                        .fetch_add(target.saturating_sub(prev), Ordering::AcqRel);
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

        expand_arena(&tx, &head, &binding, false, rw_num, ro_num, SEG_UNITS).unwrap();
        drop(tx);
        scheduler_thread.join().unwrap();

        assert_eq!(*create_targets.lock().unwrap(), vec![Some(1)]);
        assert_eq!(rw_owned.load(Ordering::Acquire), 1);
        assert_eq!(rw_mapped.load(Ordering::Acquire), 1);
        assert_eq!(*resized.lock().unwrap(), vec![(rw_num, SEG_UNITS - 1)]);

        drop(binding);
        remote.close();
        peer_thread.join().unwrap();
        drop(head);
        drop(server);
    }

    /// Regression for `#2156` Item 1: when `MigrateDualSegments` fails with a fatal partial-unmap
    /// divergence (`MainProcessResponseError::fatal`), `expand_arena` MUST NOT restore donor
    /// `BufferPool` capacity over unmapped slots and MUST surface an error carrying
    /// `has_partial_unmap(&err) == true` so `EpochLoop` fails the engine immediately.
    #[test]
    fn expand_arena_partial_unmap_skips_donor_restore_and_surfaces_fatal_error() {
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

        let head = StorageClient::connect_head(&server.socket, DEPLOYMENT, 1, 1, server.claim(1))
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
                            DataOperation::DualPoolUnits { .. } => MainProcessResponse::Operated {
                                reply: OperatedReply::DualPool(Some((
                                    3 * SEG_UNITS,
                                    SEG_UNITS,
                                    0,
                                    SEG_UNITS,
                                ))),
                            },
                            DataOperation::DualLayout { region, .. } => {
                                let (mapped, peer_mapped, owned, peer_region) = if *region == rw_num
                                {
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
        let bounds = Arc::new(Mutex::new(Vec::<(u8, u32)>::new()));
        let bounds_bg = Arc::clone(&bounds);
        let resizes = Arc::new(Mutex::new(Vec::<(u8, u32)>::new()));
        let resizes_bg = Arc::clone(&resizes);
        let cancels = Arc::new(AtomicU32::new(0));
        let cancels_bg = Arc::clone(&cancels);
        let scheduler_thread = std::thread::spawn(move || {
            while let Ok(msg) = rx.recv() {
                match msg {
                    Message::Bound(region, units, _deadline, _demote, reply) => {
                        bounds_bg.lock().unwrap().push((region, units));
                        let _ = reply.send(crate::scheduler::Bounded::Reached(units));
                    }
                    Message::Resize(region, units, reply) => {
                        resizes_bg.lock().unwrap().push((region, units));
                        let _ = reply.send(units);
                    }
                    Message::CancelExpand { .. } => {
                        cancels_bg.fetch_add(1, Ordering::AcqRel);
                    }
                    _ => {}
                }
            }
        });

        let err = expand_arena(&tx, &head, &binding, false, rw_num, ro_num, SEG_UNITS)
            .expect_err("partial unmap during migration must return error");
        drop(tx);
        scheduler_thread.join().unwrap();

        assert!(
            crate::error::has_partial_unmap(&err),
            "peer fatal partial unmap must preserve has_partial_unmap(&err): {err:#}"
        );
        // Donor was shrunk via `Bound` before migration; NEVER restored via `Resize` after
        // partial VMM unmap divergence!
        assert_eq!(
            *bounds.lock().unwrap(),
            vec![(ro_num, 2 * SEG_UNITS - 1)],
            "donor must be bounded down before migration"
        );
        assert!(
            resizes.lock().unwrap().is_empty(),
            "donor resize must NOT be restored after partial VMM unmap divergence: {:?}",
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
    }
}
