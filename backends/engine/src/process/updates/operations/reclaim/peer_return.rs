//! Dual-arena peer-borrowed segment return, parked-tail reclamation, tail release, and unheld
//! tail demotion into configured permanent host tiers.

use std::sync::Arc;
use std::time::Instant;

use anyhow::Result;
use crossbeam_channel::Sender;
use service::lock;

use super::host::HostReservations;
use super::{
    ReclaimCandidate, ReleaseContext, ReleaseTally, gpu_reclaim_info, tail_plan,
    unshared_tail_start,
};
use crate::process::topology::binding::WeightBinding;
use crate::process::updates::epoch::{
    self, PeerReturnOptions, PeerReturnTarget, PeerTailReturn, TailWait, ask,
};
use crate::scheduler::{Message, Reservations};
use crate::storage::pool::info::DualLayout;
use platform::Background;

/// Refreshes the scheduler's dual-arena unmapped free-pool units after parking or detaching
/// segments so `DualExpandPolicy` always sees exact live free capacity relative to the buffer
/// pool's reached extents (never phantom `free_units` from a peer-capped region).
pub(super) fn sync_dual_pool_capacity(
    binding: &WeightBinding,
    inbox: &Sender<Message>,
    candidate: &ReclaimCandidate,
    peer_region: u8,
) -> Result<()> {
    if let Some(pool) = binding.dual_pool_units_versioned(&candidate.groups, candidate.number)? {
        let rw_region = if candidate.unsegmented {
            candidate.number
        } else {
            peer_region
        };
        let _ = inbox.send(Message::PoolFree(rw_region, pool.free_units, pool.version));
    }
    Ok(())
}

/// Result of returning peer-borrowed dual-arena handles to `DualPool::free_slots` before detaching
/// a candidate subregion (`NoBorrowedPeerDetach`).
pub(super) enum PeerReturn {
    /// Either not a dual-arena region (`None`), or all peer-borrowed handles have been parked
    /// (`peer_borrowed == 0`).
    Ready(Option<DualLayout>),
    /// Running requests on a retained borrowing peer (`kv_ro`) still hold borrowed handles, and
    /// no release the peer's bound issued can return them; callers may defer into Pass 2 (where `kv_ro` compacts via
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
    background: &Background,
    ctx: &ReleaseContext<'_>,
    candidate: &mut ReclaimCandidate,
) -> Result<PeerReturn> {
    if ctx.is_cancelled() {
        return Ok(PeerReturn::Cancelled);
    }
    // The layout read here and the parks made from it run under this region's group lock(s);
    // the bound on the peer's scheduler runs without them ([`epoch::return_peer_borrowed_tail`]).
    let mut held = ctx.binding.restructuring_groups(&candidate.groups);
    let Some(info) = ctx
        .binding
        .dual_layout(&candidate.groups, candidate.number)?
    else {
        return Ok(PeerReturn::Ready(None));
    };
    if info.peer_borrowed == 0 || info.seg_units == 0 {
        return Ok(PeerReturn::Ready(Some(info)));
    }

    let wait_started = Instant::now();
    let is_cancelled = || ctx.is_cancelled();
    let ask_bound = |peer_inbox: &Sender<Message>,
                     peer_scheduler: usize,
                     peer_region: u8,
                     target_units: u32,
                     _deadline: Option<Instant>,
                     _yields: bool| {
        // A peer's return of its tail stores nothing on the host. Its bound is a reclaim bound,
        // which has no deadline ([`ReleaseContext::ask_bound`]).
        ctx.ask_bound(
            peer_inbox,
            peer_scheduler,
            peer_region,
            target_units,
            Arc::from([]),
            Reservations::default(),
        )
    };
    let target = PeerReturnTarget {
        index: candidate.index,
        region: candidate.number,
        reserved: candidate.reserved,
        unsegmented: candidate.unsegmented,
        name: &candidate.name,
        scheduler: candidate.scheduler,
        part_bytes: candidate.part_bytes,
        groups: &candidate.groups,
        info: info.clone(),
    };
    let options = PeerReturnOptions {
        protect_writable: true,
        restore_writable_headroom: true,
        allow_partial_park: true,
        relocate: false,
        is_cancelled: &is_cancelled,
        wait: TailWait::Bound {
            deadline: None,
            yields: false,
            demote: false,
            ask_bound: &ask_bound,
        },
    };
    let outcome = epoch::return_peer_borrowed_tail(
        background,
        ctx.schedulers,
        ctx.head,
        ctx.binding,
        &mut held,
        &target,
        options,
    )?;
    let wait_ms = wait_started.elapsed().as_secs_f64() * 1e3;

    match outcome {
        PeerTailReturn::Ready {
            layout,
            peer_scheduler,
            parked,
            restored_peer_owned,
        } => {
            if parked > 0 {
                if let Some(peer_inbox) = ctx.schedulers.get(peer_scheduler) {
                    sync_dual_pool_capacity(ctx.binding, peer_inbox, candidate, info.peer_region)?;
                }
                tracing::info!(
                    gpu = %platform::DeviceUuid(ctx.gpu),
                    region = candidate.number,
                    peer_region = info.peer_region,
                    parked,
                    peer_borrowed = info.peer_borrowed,
                    restored_peer_owned,
                    wait_ms,
                    "parked peer-borrowed dual-arena handles before switch reclaim detach"
                );
            }
            Ok(PeerReturn::Ready(Some(layout)))
        }
        PeerTailReturn::Rehomed { from, layout } => {
            // Keep `candidate.table` aligned with Storage Server's withdrawn table so subsequent
            // `tail_plan` and `release_region_tail` steps target the remaining `Immutable`-owned
            // segments rather than the rehomed tail.
            candidate.table.truncate(from);
            tracing::info!(
                gpu = %platform::DeviceUuid(ctx.gpu),
                region = candidate.number,
                peer_region = info.peer_region,
                from,
                "rehomed live borrowed Immutable handles to Mutable instead of starving kv_rw"
            );
            Ok(PeerReturn::Ready(Some(layout)))
        }
        PeerTailReturn::HeldWritable {
            running_reach,
            target_units,
        } => {
            tracing::info!(
                gpu = %platform::DeviceUuid(ctx.gpu),
                region = candidate.number,
                peer_region = info.peer_region,
                peer_borrowed = info.peer_borrowed,
                peer_borrowed_floor = info.peer_borrowed_floor.min(info.peer_mapped),
                running_reach,
                target_peer_units = target_units,
                "deferring peer-borrowed return without bounding writable workspace below running_reach"
            );
            Ok(PeerReturn::HeldWritable)
        }
        PeerTailReturn::Held {
            peer_scheduler,
            peer_retained,
            parked,
            reach,
            ..
        } => {
            if parked > 0
                && let Some(peer_inbox) = ctx.schedulers.get(peer_scheduler)
            {
                sync_dual_pool_capacity(ctx.binding, peer_inbox, candidate, info.peer_region)?;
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
            Ok(if peer_retained {
                PeerReturn::Held
            } else {
                PeerReturn::HeldWritable
            })
        }
        PeerTailReturn::Ended { .. } | PeerTailReturn::Cancelled => Ok(PeerReturn::Cancelled),
        PeerTailReturn::Unkept { .. } => Ok(if candidate.retained {
            PeerReturn::HeldWritable
        } else {
            PeerReturn::Held
        }),
    }
}

/// Harvests up to `remaining` bytes from handles owned by `candidate` that are already parked in
/// `DualPool::free_slots` (`peer_borrowed == 0 && parked_owned > 0`), without issuing
/// `Message::Bound`, evicting cached prefix blocks, or unmapping any live VA slot.
pub(super) fn release_parked_owned_tail(
    background: &Background,
    ctx: &ReleaseContext<'_>,
    inbox: &Sender<Message>,
    candidate: &mut ReclaimCandidate,
    info: DualLayout,
    remaining: u64,
    tally: &mut ReleaseTally,
) -> Result<u64> {
    if info.peer_borrowed > 0 || info.parked_owned == 0 || remaining == 0 {
        return Ok(0);
    }
    let region_shared = if candidate.retained {
        ctx.shared_segments
    } else {
        ctx.empty_shared
    };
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
        background,
        ctx,
        inbox,
        candidate,
        (release_from, info.mapped, Some(info.peer_region)),
        "parked_tail",
        tally,
    )
}

/// Withdraws and releases tail segments `[release_from..candidate.table.len())` of `candidate`,
/// passing the scheduler-verified `bounded_mapped` extent to `DualPool::detach`
/// (`NoUnboundedDetach`), re-checking live shared segments when `candidate.retained` is true,
/// updating `candidate.table` in place, crediting peer GPUs, and returning the unshared physical
/// bytes freed.
///
/// When the dual pool refuses the detach because the peer subregion maps handles of the tail
/// (it borrowed them after this pass read the layout), nothing is unmapped and the tail is not
/// reclaimable now: the refusal is recorded in `tally`, the pass leaves the region alone
/// ([`ReclaimCandidate::leave`]) and goes on with the other regions, and `Ok(0)` is returned.
pub(super) fn release_region_tail(
    background: &Background,
    ctx: &ReleaseContext<'_>,
    inbox: &Sender<Message>,
    candidate: &mut ReclaimCandidate,
    (release_from, bounded_mapped, dual_peer): (usize, u32, Option<u8>),
    phase: &'static str,
    tally: &mut ReleaseTally,
) -> Result<u64> {
    if ctx.is_cancelled() {
        return Ok(0);
    }
    // Check live shared segments outside the structural lock before acquiring this region's
    // per-group lock(s) for the atomic withdrawal + host-side detach.
    let release_from = if candidate.retained {
        let live_shared = gpu_reclaim_info(ctx.head, ctx.binding, ctx.gpu)?.shared_cache_segments;
        unshared_tail_start(&candidate.table, &live_shared).max(release_from)
    } else {
        release_from
    };
    if release_from >= candidate.table.len() || ctx.is_cancelled() {
        return Ok(0);
    }

    // The withdrawal, the layout read, and the host-side detach run under this region's group
    // lock(s); `cuMemUnmap`, `cuMemRelease`, `Request::Retain`, and slab release run strictly
    // after the lock is dropped so concurrent `expand_arena` or sibling GPUs never block on them.
    let (pre_release_gens, from, withdrawn, pending_releases) = {
        let held = ctx.binding.restructuring_groups(&candidate.groups);
        // Snapshot per-GPU generations BEFORE `release_segments_bounded_deferred` releases keys so
        // `credit_freed` never subtracts this release from a fresh residual `Event::Reclaim`
        // emitted by the Storage Server after already accounting for the release.
        let pre_release_gens = lock(ctx.switch_host).snapshot_gens(&candidate.touched_gpus);
        let (from, withdrawn) = if candidate.unsegmented {
            (release_from, Ok(()))
        } else {
            epoch::withdraw_from_reclaim(
                ctx.head,
                candidate.index,
                release_from,
                candidate.retained,
            )
        };
        let pending = if from < candidate.table.len() {
            let from_u32 = u32::try_from(from).unwrap_or(u32::MAX);
            let keep_owned = if dual_peer.is_some()
                && let Some(info) = ctx
                    .binding
                    .dual_layout(&candidate.groups, candidate.number)?
            {
                let safe = info.safe_keep_owned(from_u32, bounded_mapped);
                if safe >= info.owned {
                    return Ok(0);
                }
                safe
            } else {
                from_u32
            };
            let pending = match ctx.binding.release_segments_bounded_deferred(
                background,
                &candidate.groups,
                candidate.number,
                keep_owned,
                bounded_mapped,
            ) {
                Ok((_, pending)) => pending,
                Err(error) if error.is_peer_borrowed() => {
                    tracing::info!(
                        phase,
                        gpu = %platform::DeviceUuid(ctx.gpu),
                        region = candidate.number,
                        from,
                        bounded_mapped,
                        %error,
                        "the peer subregion maps handles of the KV tail: the reclaim leaves the \
                         region for a later pass"
                    );
                    tally.borrowed = true;
                    candidate.leave();
                    return Ok(0);
                }
                Err(error) => return Err(error.into()),
            };
            ctx.binding.place_peers(ctx.head, Some(&candidate.groups))?;
            if let Some(peer_region) = dual_peer {
                sync_dual_pool_capacity(ctx.binding, inbox, candidate, peer_region)?;
            }
            Some(pending)
        } else {
            None
        };
        drop(held);
        (pre_release_gens, from, withdrawn, pending)
    };

    let mut released_bytes = 0u64;
    if let Some(pending_releases) = pending_releases {
        pending_releases.finish()?;
        // Return any physical slabs parked back into `SlabPool`'s free list by releasing pooled
        // `kv_rw` / local segments straight to CUDA so cross-process `TransferServer` never OOMs.
        let _ = ctx
            .binding
            .release_free_slabs_for_gpu(background, ctx.gpu, u64::MAX);
        for &touched_gpu in &candidate.touched_gpus {
            if touched_gpu != ctx.gpu {
                let _ = ctx
                    .binding
                    .release_free_slabs_for_gpu(background, touched_gpu, u64::MAX);
            }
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
                tally.credited_peers.insert(peer_gpu);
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
    let Some(pos) = Some(epoch::segments_covering(
        &candidate.table,
        candidate.reserved,
        reach.max(kept),
        candidate.min_segments,
    ))
    .filter(|&pos| pos >= 1 && pos < candidate.table.len()) else {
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
        let bounded = epoch::bounded_mapped_segments(
            &candidate.table,
            candidate.reserved,
            resized,
            candidate.min_segments,
        );
        Ok(Some(epoch::segments_covering(
            &candidate.table,
            candidate.reserved,
            resized.max(partial_kept),
            candidate.min_segments,
        ))
        .filter(|&p| p >= 1 && p < candidate.table.len())
        .map(|p| (p.max(bounded as usize), bounded))
        .filter(|&(p, _)| p < candidate.table.len()))
    } else {
        let bounded = epoch::bounded_mapped_segments(
            &candidate.table,
            candidate.reserved,
            units,
            candidate.min_segments,
        );
        let release_pos = pos.max(bounded as usize);
        Ok((release_pos < candidate.table.len()).then_some((release_pos, bounded)))
    }
}

/// The plan a bound of a region's tail follows once the host keeps the tail's unheld blocks: the
/// first segment it releases, the units it keeps, the published blocks whose pages lie past
/// those units, which a reclaim bound hands to the scheduler
/// ([`crate::scheduler::BoundMode::Reclaim`]), and the reservations of host units the tail's
/// stores take, which end once it is dropped.
pub(super) struct SavedTail<'a> {
    pub(super) first: usize,
    pub(super) kept: u32,
    pub(super) blocks: Arc<[storage::Key]>,
    pub(super) reservations: HostReservations<'a>,
}

/// A bound may only cover complete segments whose blocks can be preserved.
/// If the whole suffix cannot fit, the last segment is the smallest possible
/// release. Its shortfall is the extra capacity required to make any progress.
pub(super) fn offload_tail_unheld<'a>(
    background: &Background,
    ctx: &ReleaseContext<'a>,
    inbox: &Sender<Message>,
    candidate: &ReclaimCandidate,
    plan: (usize, u32),
    state: Option<&crate::scheduler::TailState>,
    tally: &mut ReleaseTally,
) -> Result<Option<SavedTail<'a>>> {
    let Some(tail) = state else {
        return Ok(Some(SavedTail {
            first: plan.0,
            kept: plan.1,
            blocks: Arc::from([]),
            reservations: HostReservations::none(ctx.head),
        }));
    };
    let mut missing = match save_tail(background, ctx, inbox, candidate, plan.1, tail)? {
        Ok((blocks, reservations)) => {
            if ctx.is_cancelled() {
                return Ok(None);
            }
            return Ok(Some(SavedTail {
                first: plan.0,
                kept: plan.1,
                blocks,
                reservations,
            }));
        }
        Err(missing) => missing,
    };
    if ctx.is_cancelled() {
        return Ok(None);
    }
    let last = candidate.table.len() - 1;
    if plan.0 < last {
        let kept = candidate.table[last].1.saturating_sub(candidate.reserved);
        let tail = super::inspect_candidate_tail(inbox, candidate, kept)?
            .ok_or_else(|| anyhow::anyhow!("the scheduler did not report its last segment"))?;
        match save_tail(background, ctx, inbox, candidate, kept, &tail)? {
            Ok((blocks, reservations)) => {
                if ctx.is_cancelled() {
                    return Ok(None);
                }
                return Ok(Some(SavedTail {
                    first: last,
                    kept,
                    blocks,
                    reservations,
                }));
            }
            Err(last_missing) => missing = last_missing,
        }
        if ctx.is_cancelled() {
            return Ok(None);
        }
    }
    tally.host_shortfall = Some(
        tally
            .host_shortfall
            .map_or(missing, |prior| prior.min(missing)),
    );
    Ok(None)
}

/// What [`save_tail`] answers: the blocks past the bound and the reservations their stores take,
/// or the host bytes the tail lacks.
type KeptTail<'a> = std::result::Result<(Arc<[storage::Key]>, HostReservations<'a>), u64>;

/// Keeps on the host the published blocks whose pages lie past `kept` units of the region:
/// resolves those pages to their blocks by address, has the scheduler count the host copies
/// they need ([`crate::scheduler::Message::TailDemand`]), reserves that many units of switch-time
/// host memory ([`super::host::reserve_switch_host`]) and demotes the unheld blocks under the
/// reservations; the held ones are stored under the same reservations when a yielding bound's
/// holders give way. Nothing is demoted, and no request gives way, before every reservation
/// stands. Returns the blocks past `kept` and the reservations, or the additional host bytes
/// needed, without copying any block, when the host cannot keep them all.
fn save_tail<'a>(
    background: &Background,
    ctx: &ReleaseContext<'a>,
    inbox: &Sender<Message>,
    candidate: &ReclaimCandidate,
    kept: u32,
    tail: &crate::scheduler::TailState,
) -> Result<KeptTail<'a>> {
    let region = candidate.number;
    let none = || Ok(Ok((Arc::from([]), HostReservations::none(ctx.head))));
    if ctx.is_cancelled()
        || tail.reach <= kept
        || (tail.past_unowned == 0 && tail.past_running == 0)
    {
        return none();
    }

    // The scheduler owns physical placement while the pool owns cache
    // identities. Join them here so the scheduler never blocks on RPC.
    let pages = ask(std::slice::from_ref(inbox), |reply| {
        Message::TailPages(region, kept, reply)
    })?
    .remove(0);
    if pages.offsets.is_empty() {
        return none();
    }
    let blocks: Arc<[storage::protocol::CachedBlock]> =
        ctx.head.cached_blocks(&candidate.name, pages)?.into();
    let keys: Arc<[storage::Key]> = blocks.iter().map(|block| block.key).collect();
    let demand = ask(std::slice::from_ref(inbox), |reply| {
        Message::TailDemand(Arc::clone(&blocks), true, reply)
    })?
    .remove(0);
    let mut reservations = match super::host::reserve_switch_host(background, ctx, &demand)? {
        Ok(reservations) => reservations,
        Err(missing) => return Ok(Err(missing)),
    };
    if !ctx.is_cancelled()
        && !blocks.is_empty()
        && let Err(missing) = demote_tail(
            (background, ctx),
            inbox,
            (candidate, kept, tail),
            &blocks,
            &mut reservations,
        )?
    {
        return Ok(Err(missing));
    }
    Ok(Ok((keys, reservations)))
}

/// Stores on the host the published blocks past `kept` units of the candidate's region that no
/// running request holds, a drain's lent requests' blocks included, and evicts them from the
/// device; renews reservations if concurrent host-cache drift reports a `shortfall`, returning
/// `Ok(Err(missing))` when the host lacks bytes for that renewal and failing when the host could
/// not keep a block.
fn demote_tail<'a>(
    (background, ctx): (&Background, &ReleaseContext<'a>),
    inbox: &Sender<Message>,
    (candidate, kept, tail): (&ReclaimCandidate, u32, &crate::scheduler::TailState),
    blocks: &Arc<[storage::protocol::CachedBlock]>,
    reservations: &mut HostReservations<'a>,
) -> Result<std::result::Result<(), u64>> {
    let region = candidate.number;
    let offload_started = Instant::now();
    let mut total_blocks = 0u32;
    let mut total_bytes = 0u64;
    loop {
        let reserved = reservations.reservations();
        let demoted = ask(std::slice::from_ref(inbox), |reply| {
            Message::DemoteUnheld(region, Arc::clone(blocks), reserved.clone(), reply)
        })?
        .into_iter()
        .next()
        .unwrap_or_default();
        if let Some(failure) = &demoted.unkept
            && !ctx.is_cancelled()
        {
            anyhow::bail!(
                "the host could not keep the cached blocks beyond unit {kept} of region {region}: \
                 {failure}"
            );
        }
        total_blocks = total_blocks.saturating_add(demoted.blocks);
        total_bytes = total_bytes.saturating_add(demoted.bytes);
        if ctx.is_cancelled() || reserved.pairs().is_empty() {
            break;
        }
        let needs: Vec<(u8, u32)> = (0u8..)
            .zip(demoted.shortfall)
            .filter(|&(_, units)| units > 0)
            .collect();
        if needs.is_empty() {
            break;
        }
        if let Err(missing) = super::host::renew_switch_host(background, ctx, reservations, &needs)?
        {
            return Ok(Err(missing));
        }
    }
    if total_blocks > 0 {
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
            "demoted unheld cached KV blocks for switch reclaim"
        );
    }
    Ok(Ok(()))
}
