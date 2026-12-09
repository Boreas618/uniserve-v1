//! Dual-arena peer-borrowed segment return, parked-tail reclamation, chunked tail release,
//! and unheld tail host-tier offloading.

use std::collections::BTreeSet;
use std::time::{Duration, Instant};

use anyhow::Result;
use crossbeam_channel::Sender;
use service::lock;

use super::host::ensure_switch_host_attached;
use super::{ReclaimCandidate, ReleaseContext, gpu_reclaim_info, tail_plan};
use crate::process::topology::binding::WeightBinding;
use crate::process::updates::epoch::{self, ask, stopped};
use crate::scheduler::{Bounded, Message};
use crate::storage::pool::info::DualReclaimInfo;

/// Refreshes the scheduler's dual-arena unmapped free-pool units after parking or detaching
/// segments so `DualExpandPolicy` always sees exact live free capacity relative to the buffer
/// pool's reached extents (never phantom `free_units` from a peer-capped region).
pub(super) fn sync_dual_pool_capacity(
    binding: &WeightBinding,
    inbox: &Sender<Message>,
    candidate: &ReclaimCandidate,
    peer_region: u8,
) -> Result<()> {
    if let Some((_, _, free_units, _)) =
        binding.dual_pool_units(&candidate.groups, candidate.number)?
    {
        let rw_region = if candidate.unsegmented {
            candidate.number
        } else {
            peer_region
        };
        let _ = inbox.send(Message::PoolFree(rw_region, free_units));
    }
    Ok(())
}

/// Result of returning peer-borrowed dual-arena handles to `DualPool::free_slots` before detaching
/// a candidate subregion (`NoBorrowedPeerDetach`).
pub(super) enum PeerReturn {
    /// Either not a dual-arena region (`None`), or all peer-borrowed handles have been parked
    /// (`peer_borrowed == 0`).
    Ready(Option<DualReclaimInfo>),
    /// Running requests on a retained borrowing peer (`kv_ro`) still hold borrowed handles past
    /// the wait deadline; callers may defer into Pass 2 (where `kv_ro` compacts via
    /// `evacuate_tail`), but must NOT detach while `peer_borrowed > 0`.
    Held,
    /// Writable peer subregion (`kv_rw`) holds borrowed handles at or below its live
    /// `running_reach`: `NoStarveWriteArena` forbids bounding writable `kv_rw` below
    /// `running_reach` in Pass 1 or Pass 2. Callers report `exhausted = false` promptly without
    /// starving active decode or blocking the serial operations thread.
    HeldWritable,
    /// The active bound was cancelled by a drain or `Event::LiftReclaim`.
    Cancelled,
}

/// Bounds and parks any handles owned by `candidate` that are currently borrowed by its opposite
/// dual-arena subregion (`info.peer_borrowed > 0`), without preempting running requests (`yields =
/// false`) and without starving writable `kv_rw` (`NoStarveWriteArena`).
///
/// Uses `info.peer_borrowed_floor` to clear buried borrowed handles in a single pass, and when
/// writable `kv_rw` had its own handles stacked above buried `kv_ro` handles, immediately restores
/// those `kv_rw`-owned handles from `free_slots` (via owner-first `map_free_segments`) so active
/// decode keeps full writable headroom while the returned `kv_ro` handles remain parked for
/// zero-eviction release.
pub(super) fn return_peer_borrowed_segments(
    ctx: &ReleaseContext<'_>,
    candidate: &mut ReclaimCandidate,
    deadline: Instant,
    fast_wait: Duration,
) -> Result<PeerReturn> {
    if ctx.is_cancelled() {
        return Ok(PeerReturn::Cancelled);
    }
    let Some(mut info) = ctx
        .binding
        .dual_reclaim_info(&candidate.groups, candidate.number)?
    else {
        return Ok(PeerReturn::Ready(None));
    };
    if info.peer_borrowed == 0 || info.seg_units == 0 {
        return Ok(PeerReturn::Ready(Some(info)));
    }

    let (peer_scheduler, peer_reserved, peer_part_bytes, peer_retained) = {
        let (open, opened) = epoch::session(ctx.head)?;
        let peer_sched =
            epoch::scheduler_of(&open, &opened, info.peer_region).unwrap_or(candidate.scheduler);
        let dual_mutable = epoch::dual_mutable_regions(&open);
        let peer_idx = opened
            .regions
            .iter()
            .position(|&(num, _)| num == info.peer_region);
        let (peer_res, peer_part) = peer_idx
            .and_then(|idx| open.regions.get(idx))
            .map_or((0, candidate.part_bytes), |region| {
                (region.reserved, region.part_bytes)
            });
        let peer_ret = peer_idx.map_or(!candidate.retained, |idx| !dual_mutable.contains(&idx));
        (peer_sched, peer_res, peer_part.max(1), peer_ret)
    };
    let peer_inbox = ctx
        .schedulers
        .get(peer_scheduler)
        .ok_or_else(|| stopped(peer_scheduler))?;
    let target_peer_segs = info.peer_borrowed_floor.min(info.peer_mapped);
    let park_count = info.peer_mapped.saturating_sub(target_peer_segs);
    if park_count == 0 {
        return Ok(PeerReturn::Ready(Some(info)));
    }
    let target_peer_units = target_peer_segs
        .saturating_mul(info.seg_units)
        .saturating_sub(peer_reserved);

    if ctx.is_cancelled() {
        return Ok(PeerReturn::Cancelled);
    }

    // Enforce `NoStarveWriteArena` BEFORE issuing `Message::Bound` on a writable peer (`kv_rw`):
    // never cap writable `kv_rw` at or below its active `running_reach` while requests run, or
    // active decode freezes with zero free slots and deadlocks the serial operations thread.
    let peer_tail = ask(std::slice::from_ref(peer_inbox), |reply| {
        Message::InspectTail(info.peer_region, target_peer_units, Vec::new(), reply)
    })?
    .into_iter()
    .next();
    if ctx.is_cancelled() {
        return Ok(PeerReturn::Cancelled);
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
            // `NoStarveWriteArena` forbids bounding writable `kv_rw` below live `running_reach`.
            // When reclaiming segmented `Immutable` (`kv_ro`) under `ExpandSingleSession`,
            // withdraw the already-unmapped tail past `info.mapped` from
            // `BufferPool::segments[kv_ro]` and atomically transfer ownership of the borrowed
            // handles to `Mutable` (`DualPoolInput::Rehome`), driving `peer_borrowed -> 0` so
            // `kv_ro` reclaims its unpinned cache without touching active `kv_rw` mappings.
            if !candidate.unsegmented
                && let Some((from, updated)) = epoch::try_rehome_unmapped_ro_tail(
                    ctx.head,
                    ctx.binding,
                    ctx.schedulers.get(candidate.scheduler),
                    &candidate.name,
                    (candidate.index, candidate.number, candidate.reserved),
                    &candidate.groups,
                    &info,
                )?
            {
                // Keep `candidate.table` aligned with Storage Server's withdrawn table so
                // subsequent `tail_plan` and `release_region_tail` steps target the remaining
                // `Immutable`-owned segments rather than the rehomed tail.
                candidate.table.truncate(from);
                info = updated;
                if info.peer_borrowed == 0 {
                    tracing::info!(
                        gpu = %platform::DeviceUuid(ctx.gpu),
                        region = candidate.number,
                        peer_region = info.peer_region,
                        running_reach = tail.running_reach,
                        "rehomed live borrowed Immutable handles to Mutable instead of starving kv_rw"
                    );
                    return Ok(PeerReturn::Ready(Some(info)));
                }
            }
            tracing::info!(
                gpu = %platform::DeviceUuid(ctx.gpu),
                region = candidate.number,
                peer_region = info.peer_region,
                peer_borrowed = info.peer_borrowed,
                peer_borrowed_floor = target_peer_segs,
                running_reach = tail.running_reach,
                target_peer_units,
                "deferring peer-borrowed return without bounding writable workspace below running_reach"
            );
            return Ok(PeerReturn::HeldWritable);
        }
    }

    let wait_started = Instant::now();
    // Never hold a long Pass 2 bound on writable `kv_rw`: cap to `fast_wait` so even a
    // microsecond race between `InspectTail` and `Bound` settles quickly without starving decode.
    let peer_deadline = if peer_retained {
        deadline
    } else {
        deadline.min(wait_started + fast_wait)
    };
    let outcome = ctx.ask_bound(
        peer_inbox,
        peer_scheduler,
        info.peer_region,
        target_peer_units,
        peer_deadline,
    )?;
    if ctx.is_cancelled() {
        return Ok(PeerReturn::Cancelled);
    }
    let wait_ms = wait_started.elapsed().as_secs_f64() * 1e3;
    let held_status = if peer_retained {
        PeerReturn::Held
    } else {
        PeerReturn::HeldWritable
    };

    match outcome {
        Some(Bounded::Reached(_)) | None => {
            ctx.binding
                .park_dual_segments(&candidate.groups, info.peer_region, park_count)?;
            let mut updated = ctx
                .binding
                .dual_reclaim_info(&candidate.groups, candidate.number)?;
            let mut restored_peer_owned = 0_u32;
            // If writable `kv_rw` had its own handles stacked above buried `kv_ro` handles,
            // immediately re-map those `kv_rw`-owned handles back via owner-first `map_free` so
            // decode keeps full writable headroom while returned `kv_ro` handles stay parked.
            if !peer_retained
                && let Some(u) = updated
                && u.peer_borrowed == 0
            {
                let extra_peer_owned = park_count.saturating_sub(info.peer_borrowed);
                let restore_segs = extra_peer_owned.min(u.peer_parked_owned);
                if restore_segs > 0
                    && let Some((new_ro, new_rw, _, _)) = ctx.binding.map_free_segments(
                        &candidate.groups,
                        info.peer_region,
                        restore_segs,
                    )?
                {
                    restored_peer_owned = restore_segs;
                    ctx.binding.place_peers(ctx.head, Some(&candidate.groups))?;
                    let restored_units = (if candidate.unsegmented {
                        new_ro
                    } else {
                        new_rw
                    })
                    .saturating_sub(peer_reserved);
                    let _ = ask(std::slice::from_ref(peer_inbox), |reply| {
                        Message::Resize(info.peer_region, restored_units, reply)
                    })?;
                    updated = ctx
                        .binding
                        .dual_reclaim_info(&candidate.groups, candidate.number)?;
                }
            }
            if restored_peer_owned == 0 {
                ctx.binding.place_peers(ctx.head, Some(&candidate.groups))?;
            }
            sync_dual_pool_capacity(ctx.binding, peer_inbox, candidate, info.peer_region)?;
            tracing::info!(
                gpu = %platform::DeviceUuid(ctx.gpu),
                region = candidate.number,
                peer_region = info.peer_region,
                parked = park_count,
                peer_borrowed = info.peer_borrowed,
                restored_peer_owned,
                wait_ms,
                "parked peer-borrowed dual-arena handles before switch reclaim detach"
            );
            if updated.is_some_and(|u| u.peer_borrowed > 0) {
                Ok(held_status)
            } else {
                Ok(PeerReturn::Ready(updated))
            }
        }
        Some(Bounded::Held { units, reach, .. }) => {
            // Park any already-drained tail above `reach` when the peer is retained (`kv_ro`) or
            // when `keep_segs <= target_peer_segs` can actually finish clearing `peer_borrowed`.
            // Never shrink writable `kv_rw` down to `reach` with zero free headroom if borrowed
            // handles still sit pinned below `reach`.
            let keep_segs = peer_reserved
                .saturating_add(reach)
                .div_ceil(info.seg_units)
                .max(target_peer_segs);
            if keep_segs < info.peer_mapped && (peer_retained || keep_segs <= target_peer_segs) {
                let partial_kept = keep_segs
                    .saturating_mul(info.seg_units)
                    .saturating_sub(peer_reserved);
                let actual_units = if units > partial_kept {
                    ask(std::slice::from_ref(peer_inbox), |reply| {
                        Message::Resize(info.peer_region, partial_kept, reply)
                    })?
                    .into_iter()
                    .next()
                    .unwrap_or(units)
                } else {
                    units
                };
                let actual_segs = peer_reserved
                    .saturating_add(actual_units.max(partial_kept))
                    .div_ceil(info.seg_units)
                    .max(target_peer_segs);
                let parkable = info.peer_mapped.saturating_sub(actual_segs).min(park_count);
                if parkable > 0 && !ctx.is_cancelled() {
                    ctx.binding.park_dual_segments(
                        &candidate.groups,
                        info.peer_region,
                        parkable,
                    )?;
                    ctx.binding.place_peers(ctx.head, Some(&candidate.groups))?;
                    sync_dual_pool_capacity(ctx.binding, peer_inbox, candidate, info.peer_region)?;
                    let updated = ctx
                        .binding
                        .dual_reclaim_info(&candidate.groups, candidate.number)?;
                    if updated.is_none_or(|u| u.peer_borrowed == 0) {
                        return Ok(PeerReturn::Ready(updated));
                    }
                }
            }
            tracing::info!(
                gpu = %platform::DeviceUuid(ctx.gpu),
                region = candidate.number,
                peer_region = info.peer_region,
                peer_borrowed = info.peer_borrowed,
                reach,
                wait_ms,
                "peer dual-arena subregion still holds borrowed handles; deferring detach"
            );
            Ok(held_status)
        }
        Some(Bounded::Ended(_)) => Ok(PeerReturn::Cancelled),
        Some(Bounded::Unkept { .. }) => Ok(held_status),
    }
}

/// Harvests up to `remaining` bytes from handles owned by `candidate` that are already parked in
/// `DualPool::free_slots` (`peer_borrowed == 0 && parked_owned > 0`), without issuing
/// `Message::Bound`, evicting cached prefix blocks, or unmapping any live VA slot.
pub(super) fn release_parked_owned_tail(
    ctx: &ReleaseContext<'_>,
    inbox: &Sender<Message>,
    candidate: &mut ReclaimCandidate,
    info: DualReclaimInfo,
    region_shared: &BTreeSet<storage::Segment>,
    remaining: u64,
    credited_peers: &mut BTreeSet<[u8; 16]>,
) -> Result<u64> {
    if info.peer_borrowed > 0 || info.parked_owned == 0 || remaining == 0 {
        return Ok(0);
    }
    let Some((first, _)) = tail_plan(
        &candidate.table,
        region_shared,
        candidate.reserved,
        candidate.unit_bytes,
        remaining,
    ) else {
        return Ok(0);
    };
    let parked_floor = candidate
        .table
        .len()
        .saturating_sub(info.parked_owned as usize)
        .max(1);
    let release_from = first.max(parked_floor);
    if release_from >= candidate.table.len() {
        return Ok(0);
    }
    release_region_tail(
        ctx,
        inbox,
        candidate,
        (release_from, info.mapped),
        Some(info.peer_region),
        "parked_tail",
        credited_peers,
    )
}

/// Withdraws and releases tail segments `[release_from..candidate.table.len())` of `candidate`,
/// passing the scheduler-verified `bounded_mapped` extent to `DualPool::detach`
/// (`NoUnboundedDetach`), re-checking live shared segments when `candidate.retained` is true,
/// updating `candidate.table` in place, crediting peer GPUs, and returning the unshared physical
/// bytes freed.
pub(super) fn release_region_tail(
    ctx: &ReleaseContext<'_>,
    inbox: &Sender<Message>,
    candidate: &mut ReclaimCandidate,
    (release_from, bounded_mapped): (usize, u32),
    dual_peer: Option<u8>,
    phase: &'static str,
    credited_peers: &mut BTreeSet<[u8; 16]>,
) -> Result<u64> {
    if ctx.is_cancelled() {
        return Ok(0);
    }
    let release_from = if candidate.retained {
        let live_shared = gpu_reclaim_info(ctx.head, ctx.binding, ctx.gpu)?.shared_cache_segments;
        candidate
            .table
            .iter()
            .rposition(|(seg, _, _)| live_shared.contains(seg))
            .map_or(release_from, |pos| (pos + 1).max(release_from))
    } else {
        release_from
    };
    if release_from >= candidate.table.len() || ctx.is_cancelled() {
        return Ok(0);
    }

    // Snapshot per-GPU generations BEFORE `release_segments_bounded` sends `Request::Retain` so
    // `credit_freed` never subtracts this release from a fresh residual `Event::Reclaim` emitted
    // by the Storage Server after already accounting for the release.
    let pre_release_gens = lock(ctx.switch_host).snapshot_gens(&candidate.touched_gpus);
    let (from, withdrawn) = if candidate.unsegmented {
        (release_from, Ok(()))
    } else {
        epoch::withdraw_from_reclaim(ctx.head, candidate.index, release_from, candidate.retained)
    };
    let mut released_bytes = 0u64;
    if from < candidate.table.len() {
        let from_u32 = u32::try_from(from).unwrap_or(u32::MAX);
        let (start_owned, keep_owned) = if dual_peer.is_some()
            && let Some(info) = ctx
                .binding
                .dual_reclaim_info(&candidate.groups, candidate.number)?
        {
            let safe = info.safe_keep_owned(from_u32, bounded_mapped);
            if safe >= info.owned {
                return Ok(0);
            }
            (info.owned, safe)
        } else {
            (
                u32::try_from(candidate.table.len()).unwrap_or(u32::MAX),
                from_u32,
            )
        };
        let steps = reclaim_release_steps(start_owned, keep_owned, MAX_RECLAIM_RELEASE_CHUNK);
        for chunk_keep in steps.iter().copied() {
            ctx.binding.release_segments_bounded(
                &candidate.groups,
                candidate.number,
                chunk_keep,
                bounded_mapped,
            )?;
        }
        ctx.binding.place_peers(ctx.head, Some(&candidate.groups))?;
        if let Some(peer_region) = dual_peer {
            sync_dual_pool_capacity(ctx.binding, inbox, candidate, peer_region)?;
        }
        let region_shared = if candidate.retained {
            ctx.shared_segments
        } else {
            ctx.empty_shared
        };
        let released_units: u64 = candidate
            .table
            .iter()
            .skip(from)
            .filter(|(seg, _, _)| !region_shared.contains(seg))
            .map(|&(_, _, units)| u64::from(units))
            .sum();
        released_bytes = released_units.saturating_mul(candidate.unit_bytes);
        let cleared = lock(ctx.switch_host).credit_freed(&pre_release_gens, released_bytes);
        for peer_gpu in cleared {
            if peer_gpu != ctx.gpu {
                credited_peers.insert(peer_gpu);
            }
        }
        candidate.table.truncate(from);
        tracing::info!(
            phase,
            gpu = %platform::DeviceUuid(ctx.gpu),
            region = candidate.number,
            from,
            bounded_mapped,
            released_bytes,
            "released reclaimed KV tail segments"
        );
    }
    if let Err(error) = withdrawn {
        tracing::info!(
            phase,
            gpu = %platform::DeviceUuid(ctx.gpu),
            region = candidate.number,
            from,
            %error,
            "a KV segment past the reclaim target remained held during withdrawal"
        );
    }
    Ok(released_bytes)
}

/// Maximum segments detached and released in a single `release_segments_bounded` batch during
/// live switch reclaim (32 segments = ~512 MiB on 16 MiB segments). Keeping each batch small
/// bounds both Engine VMM unmap runs and TransferServer fabric-handle release bursts so live
/// decode stays flat even during 35 GiB cross-layout tail reclaim.
pub(super) const MAX_RECLAIM_RELEASE_CHUNK: u32 = 32;

/// Produces descending `keep_owned` targets stepping from `start_owned` down to `keep_owned` in
/// chunks of at most `max_chunk` segments (always ending at `keep_owned`).
pub(super) fn reclaim_release_steps(start_owned: u32, keep_owned: u32, max_chunk: u32) -> Vec<u32> {
    if keep_owned >= start_owned {
        return Vec::new();
    }
    let step = max_chunk.max(1);
    let mut cursor = start_owned;
    let mut out = Vec::new();
    while cursor > keep_owned {
        cursor = cursor.saturating_sub(step).max(keep_owned);
        out.push(cursor);
    }
    out
}

/// Computes a partial tail-release start segment and its scheduler-verified `bounded_mapped`
/// segment count strictly above `reach.max(kept)` when a non-preempting bound returns
/// `Bounded::Held`, shrinking the BufferPool region first so empty segments in `[reach..units)`
/// withdraw cleanly.
pub(super) fn partial_release_from(
    inbox: &Sender<Message>,
    candidate: &ReclaimCandidate,
    kept: u32,
    units: u32,
    reach: u32,
) -> Result<Option<(usize, u32)>> {
    let end = candidate.reserved.saturating_add(reach.max(kept));
    let Some(pos) = candidate
        .table
        .iter()
        .position(|&(_, start, _)| start.max(candidate.reserved) >= end)
        .filter(|&pos| pos >= 1 && pos < candidate.table.len())
    else {
        return Ok(None);
    };
    let partial_kept = candidate.table[pos].1.saturating_sub(candidate.reserved);
    if units > partial_kept {
        let resized = ask(std::slice::from_ref(inbox), |reply| {
            Message::Resize(candidate.number, partial_kept, reply)
        })?
        .into_iter()
        .next()
        .unwrap_or(units);
        let bounded = epoch::bounded_mapped_segments(&candidate.table, candidate.reserved, resized);
        let actual_end = candidate.reserved.saturating_add(resized.max(partial_kept));
        Ok(candidate
            .table
            .iter()
            .position(|&(_, start, _)| start.max(candidate.reserved) >= actual_end)
            .filter(|&p| p >= 1 && p < candidate.table.len())
            .map(|p| (p.max(bounded as usize), bounded))
            .filter(|&(p, _)| p < candidate.table.len()))
    } else {
        let bounded = epoch::bounded_mapped_segments(&candidate.table, candidate.reserved, units);
        let release_pos = pos.max(bounded as usize);
        Ok((release_pos < candidate.table.len()).then_some((release_pos, bounded)))
    }
}

/// Offloads unheld cached tail blocks past `kept` to the temporary switch host tier when present.
/// Returns `Ok(false)` without attaching host storage or copying when the reclaim has been lifted.
pub(super) fn offload_tail_unheld(
    ctx: &ReleaseContext<'_>,
    inbox: &Sender<Message>,
    region: u8,
    kept: u32,
    tail: &crate::scheduler::TailState,
    unheld_keys: &[storage::Key],
) -> Result<bool> {
    if ctx.is_cancelled() {
        return Ok(false);
    }
    let has_unhosted_tail = tail.tail_by_class.iter().any(|&blocks| blocks > 0);
    let has_hosted_blocks = tail.hosted_by_class.iter().any(|&blocks| blocks > 0);
    if tail.reach <= kept
        || (tail.past_unowned == 0 && unheld_keys.is_empty())
        || (!has_unhosted_tail && !has_hosted_blocks && unheld_keys.is_empty())
    {
        return Ok(true);
    }
    let has_attached_host = lock(ctx.switch_host).has_attached();
    if has_unhosted_tail || has_attached_host {
        ensure_switch_host_attached(
            ctx,
            &tail.tail_by_class,
            &tail.hosted_by_class,
            &tail.resident_by_class,
        )?;
        if ctx.is_cancelled() {
            return Ok(false);
        }
    }

    // Submit the full unheld key list in one `Message::DemoteUnheld`: the scheduler reclaims
    // superseded decode checkpoints and tails directly in place and waves remaining host
    // `Request::Store` copies strictly within `copy_budget` on the low-priority CUDA copy stream
    // without blind wall-clock sleeps.
    let offload_started = Instant::now();
    let demoted = ask(std::slice::from_ref(inbox), |reply| {
        Message::DemoteUnheld(region, unheld_keys.to_vec(), reply)
    })?
    .into_iter()
    .next()
    .unwrap_or_default();
    let total_blocks = demoted.blocks;
    let total_bytes = demoted.bytes;
    if total_blocks > 0 || has_unhosted_tail {
        let offload_ms = offload_started.elapsed().as_secs_f64() * 1e3;
        let lower_bound_ms = ctx
            .host_link_bps
            .filter(|&bps| bps > 0)
            .map(|bps| total_bytes as f64 / bps as f64 * 1e3);
        tracing::info!(
            phase = "offload",
            gpu = %platform::DeviceUuid(ctx.gpu),
            region,
            kept,
            past_unowned = tail.past_unowned,
            blocks = total_blocks,
            bytes = total_bytes,
            offload_ms,
            lower_bound_ms,
            "offloaded unheld cached KV blocks to host tier for switch reclaim"
        );
    }
    Ok(!ctx.is_cancelled())
}
