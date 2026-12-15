//! Incremental KV storage growth, segment fitting, warm settling, and quota grants/withdrawals.

use std::collections::{BTreeSet, HashMap};

use anyhow::{Context as _, Result, bail};
use crossbeam_channel::Sender;
use storage::Segment;
use storage::runtime::GroupId;

use super::dual_arena::{
    apply_dual_rw_demand, dual_mutable_regions, dual_pairs, map_parked_owned_after_grow_for_groups,
    query_dual_rw_demand,
};
use super::rpc::{
    ask_resizes, ask_resizes_for, device_regions, groups_of, index_of, kv_regions, mapped_units,
    min_live_segments, reached, scheduler_of, session, stopped,
};
use crate::process::topology::binding::WeightBinding;
use crate::scheduler::Message;
use crate::storage::client::StorageClient;
use crate::storage::pool::info::CacheTable;
use platform::Background;

/// Maximum segments per region created in one live grow round: [`SplitRestore::run`] creates
/// segments off worker threads in `<= 8`-segment serialized slices with `4 * dt` closed-loop
/// quiet windows, so 16-segment rounds (2 slices/rank) keep each `Lane::Serial` occupancy brief
/// while regrowing tens of GiB cleanly at <= 20% GPU/RM duty cycle.
pub(crate) const MAX_GROW_ROUND: u32 = 16;

/// Executes one incremental grow round of at most `round` segments per secondary (`kv_ro`) region
/// and up to [`MAX_GROW_ROUND`] segments per primary (`kv_rw`) region (bounded by live demand):
/// pre-maps fitting step pages, then iterates each independent worker-group bucket under ONLY
/// its per-group [`WeightBinding::restructuring_groups`] lock — growing and resizing `kv_rw`
/// first and releasing the group lock before growing `kv_ro` so concurrent `ExpandArena` flights
/// on any group never stall behind whole-epoch `kv_ro` creation. Returns `(created, reached)`.
///
/// All region growth triggers (`Command::Grow`, `Promote { grow }`, `Event::LiftReclaim`, and
/// `ResizeCache { Grow }`) are driven round-by-round through the single control-thread `Growth`
/// state machine so rounds yield between `Lane::Serial` operations and never interleave.
pub(crate) fn grow_round(
    background: &Background,
    schedulers: &[Sender<Message>],
    head: &StorageClient,
    binding: &WeightBinding,
    round: u32,
    blocked_grants: &mut BTreeSet<usize>,
) -> Result<(usize, Vec<(u8, u32)>)> {
    // Re-evaluate contiguous segment grants fresh on each round so a transient `"is free or in a
    // region"` overlap while another session drains or shrinks never freezes `BufferPool::mapped`
    // for the rest of the engine's lifetime.
    blocked_grants.clear();
    // Pre-map at most `round` unmapped leading step-page chunks per rank that fit in live GPU room
    // strictly off worker threads BEFORE `grow_regions` resizes `group.slots` up to the leading
    // slots they back (`StepChunks::leading_slots`), and before the KV planes take that room:
    // bounding by `round` (`1 -> 2 -> 4 -> ...`) maps the immediately needed handoff chunk first
    // (<3ms) and avoids flooding the driver/stream with all remaining unused step-page chunks
    // during the live post-promotion switch window.
    let step_mapped =
        binding.grow_step_pages_bounded(background, Some(round.max(1) as usize))? as usize;

    let mut group_buckets: Vec<Vec<GroupId>> = device_regions(head)?
        .into_iter()
        .map(|(_, _, _, groups)| groups)
        .collect();
    group_buckets.sort();
    group_buckets.dedup();

    if group_buckets.is_empty() {
        let (resizing, _) = {
            let _held = binding.restructuring();
            ask_resizes(background, schedulers, head, binding)?
        };
        let reached = reached(resizing)?;
        return Ok((step_mapped, reached));
    }

    let mut total_created = 0usize;
    let mut all_reached = Vec::new();
    for groups in group_buckets {
        // Query scheduler `InspectTail` strictly outside the per-group structural lock.
        let demands = query_dual_rw_demand(schedulers, head, binding, Some(&groups))?;

        // Phase A: restore any missing reserved leading segments (`[0, reserved)`, such as
        // `ImmutableArena` segment 0 at `VA_ARENA_BASE + 0`) BEFORE funding writable `kv_rw`
        // growth so `kv_rw` can never starve a region's padding-gather page, then grow primary
        // (`kv_rw`) regions up to `MAX_GROW_ROUND` (capped by live `rw_demand_segments`), map
        // newly parked handles, and enqueue this group's resizes under the lock before releasing
        // `restructuring_groups` and awaiting scheduler replies.
        let (rw_created, reserved_shortfall, rw_resizing) = {
            let _held = binding.restructuring_groups(&groups);
            let (reserved_created, reserved_shortfall) = restore_reserved_segments(
                background,
                head,
                binding,
                Some(&groups),
                blocked_grants,
                false,
            )?;
            let rw_only_created = if reserved_shortfall {
                0
            } else {
                apply_dual_rw_demand(binding, &demands)?;
                create_fitting_scoped(
                    background,
                    head,
                    binding,
                    None,
                    Some(MAX_GROW_ROUND),
                    blocked_grants,
                    Some(&groups),
                    Some(true),
                )?
            };
            let created = reserved_created + rw_only_created;
            let resizing = if created > 0 {
                map_parked_owned_after_grow_for_groups(
                    background,
                    head,
                    binding,
                    Some(&groups),
                    blocked_grants,
                )?;
                Some(ask_resizes_for(background, schedulers, head, binding, Some(&groups))?.0)
            } else {
                None
            };
            (created, reserved_shortfall, resizing)
        };
        if let Some(resizing) = rw_resizing {
            all_reached.extend(reached(resizing)?);
        }

        // Phase B: re-acquire ONLY this group's structural lock (allowing any waiting
        // `ExpandArena` for `groups` to preempt `kv_ro` growth) and grow secondary (`kv_ro`)
        // regions up to `round` segments unless `kv_rw` still lags its live demand or reserved
        // restoration already hit a quota shortfall.
        let (ro_created, ro_resizing) = {
            let _held = binding.restructuring_groups(&groups);
            let skip_ro = reserved_shortfall
                || (rw_created > 0 && primary_lags_demand(head, binding, &groups)?);
            let created = if skip_ro {
                0
            } else {
                create_fitting_scoped(
                    background,
                    head,
                    binding,
                    None,
                    Some(round),
                    blocked_grants,
                    Some(&groups),
                    Some(false),
                )?
            };
            if created > 0 {
                map_parked_owned_after_grow_for_groups(
                    background,
                    head,
                    binding,
                    Some(&groups),
                    blocked_grants,
                )?;
            }
            let resizing = if created > 0 || rw_created == 0 {
                Some(ask_resizes_for(background, schedulers, head, binding, Some(&groups))?.0)
            } else {
                None
            };
            (created, resizing)
        };
        if let Some(resizing) = ro_resizing {
            all_reached.extend(reached(resizing)?);
        }

        total_created += rw_created + ro_created;
    }

    Ok((total_created + step_mapped, all_reached))
}

/// Number of leading segments of `segments` intersecting the reserved unit prefix `[0, reserved)`.
pub(super) fn reserved_leading_segments(
    segments: &[crate::storage::pool::info::CacheSegment],
    reserved: u32,
) -> u32 {
    if reserved == 0 {
        return 0;
    }
    let mut start = 0_u32;
    for (idx, seg) in segments.iter().enumerate() {
        if start >= reserved {
            return u32::try_from(idx).unwrap_or(u32::MAX);
        }
        start = start.saturating_add(seg.units);
    }
    u32::try_from(segments.len()).unwrap_or(u32::MAX)
}

/// Ensures every device KV region with `reserved > 0` or a required leading segment (`VA_ARENA_BASE
/// + 0`, the padding-gather page read by captured CUDA graphs) in `filter_groups` (or all groups
/// when `None`) maps its leading prefix.
///
/// When `require_mapped` is `true` (`epoch::promote`), after attempting zero-allocation free-pool
/// mapping, any remaining unmapped leading prefix is allocated directly via
/// [`WeightBinding::create_segments`] so tight-quota promotion enters Storage Server reclaim
/// against a retiring predecessor instead of bailing on `fitting_segments` (`fits = 0`), returning
/// an error on hard refusal rather than opening `Serving` with `VA_ARENA_BASE + 0` unmapped. When
/// `require_mapped` is `false` (`grow_round`), allocation stays opportunistic via
/// [`WeightBinding::grow_segments`] (no reclaim), and quota deferral is reported via the returned
/// `shortfall` flag so writable (`kv_rw`) growth does not steal quota ahead of an unmapped
/// reserved prefix.
pub(super) fn restore_reserved_segments(
    background: &Background,
    head: &StorageClient,
    binding: &WeightBinding,
    filter_groups: Option<&[GroupId]>,
    blocked_grants: &mut BTreeSet<usize>,
    require_mapped: bool,
) -> Result<(usize, bool)> {
    let regions = device_regions(head)?;
    let (open, opened) = session(head)?;
    let dual_mutable = dual_mutable_regions(&open);
    let pairs = dual_pairs(&open, &opened);

    let mut progress = 0usize;
    let mut shortfall = false;
    for (index, number, name, groups) in regions {
        if filter_groups.is_some_and(|allowed| groups.as_slice() != allowed) {
            continue;
        }
        let reserved = open.regions.get(index).map_or(0, |r| r.reserved);
        let min_segments = u32::try_from(min_live_segments(&open, index)).unwrap_or(u32::MAX);
        if reserved == 0 && min_segments == 0 {
            continue;
        }
        let unsegmented = dual_mutable.contains(&index);
        let is_dual = pairs
            .iter()
            .any(|&(_, rw, ro, _)| number == rw || number == ro);

        // Fast path during `promote`: when a region's Storage Server segment table already covers
        // both `min_segments` and `[0, reserved)` (and for dual arenas `DualPool` also maps at
        // least those leading segments in `ImmutableArena`), skip extra peer `SegmentTables` RPCs.
        if require_mapped {
            let granted_segs = opened
                .segments
                .get(index)
                .map_or(0, |segs| u32::try_from(segs.len()).unwrap_or(u32::MAX));
            let granted_units: u32 = opened
                .segments
                .get(index)
                .map_or(0, |segs| segs.iter().map(|&(_, _, u)| u).sum());
            let dual_ok = if is_dual {
                binding.dual_pool_units(&groups, number)?.is_none_or(
                    |(ro_units, _, _, seg_units)| {
                        ro_units >= reserved
                            && (min_segments == 0
                                || (seg_units > 0 && ro_units / seg_units >= min_segments))
                    },
                )
            } else {
                true
            };
            if (unsegmented || (granted_segs >= min_segments && granted_units >= reserved))
                && dual_ok
            {
                continue;
            }
        }

        let mut tables = binding.segment_tables(&groups, number)?;
        let Some(needed) = tables
            .iter()
            .flatten()
            .map(|table| {
                let cap = u32::try_from(table.segments.len()).unwrap_or(u32::MAX);
                reserved_leading_segments(&table.segments, reserved).max(min_segments.min(cap))
            })
            .max()
        else {
            continue;
        };
        if needed == 0 {
            continue;
        }
        let mapped_of = |tables: &[Option<CacheTable>]| -> u32 {
            tables
                .iter()
                .flatten()
                .map(|table| table.mapped)
                .min()
                .unwrap_or(needed)
        };
        let mut mapped = mapped_of(&tables);
        if mapped >= needed {
            continue;
        }

        let mut changed = false;
        // 1. Prefer mapping already-parked handles directly from `DualPool::free_slots` into this
        // reserved region (zero new GPU allocation).
        if is_dual
            && let Some((_, _, free, _)) = binding.dual_pool_units(&groups, number)?
            && free > 0
            && binding
                .map_free_segments(background, &groups, number, needed - mapped)?
                .is_some()
        {
            tables = binding.segment_tables(&groups, number)?;
            let now = mapped_of(&tables);
            if now > mapped {
                changed = true;
                mapped = now;
            }
        }

        // 2. If reserved segments remain unmapped, allocate only the missing leading prefix.
        //
        // When `require_mapped` is true (`epoch::promote`), call `create_segments` directly rather
        // than gating on `fitting_segments` (`grow_segments`), which checks only local unallocated
        // quota and returns `Ok(None)` (`fits = 0`) whenever a retiring predecessor still occupies
        // reclaimable GPU quota `elsewhere`. Calling `create_segments` enters Storage Server's
        // normal reclaim path (with atomic cross-host rollback on hard refusal). When
        // `require_mapped` is false (`grow_round`), stay opportunistic via `grow_segments` so
        // background growth never stalls inside reclaim.
        if mapped < needed {
            let outcome = if require_mapped {
                let target_to = tables
                    .iter()
                    .flatten()
                    .map(|table| {
                        let cap = u32::try_from(table.segments.len()).unwrap_or(u32::MAX);
                        table
                            .held
                            .saturating_add(needed.saturating_sub(table.mapped))
                            .min(cap)
                    })
                    .max()
                    .unwrap_or(needed);
                binding
                    .create_segments(background, &groups, number, Some(target_to))
                    .map(Some)
            } else {
                let missing = needed - mapped;
                binding.grow_segments(background, &groups, number, Some(missing))
            };
            match outcome {
                Ok(Some(grown)) => {
                    tables = grown;
                    changed = true;
                    // Newly restored segments may park into `free_slots` when `DualPool` holds
                    // foreign handles or wrapped `part_index`es: map them directly into this
                    // reserved region before publishing placements and grants.
                    if is_dual
                        && let Some((_, _, free, _)) = binding.dual_pool_units(&groups, number)?
                        && free > 0
                    {
                        let still = needed.saturating_sub(mapped_of(&tables));
                        if still > 0 {
                            let _ =
                                binding.map_free_segments(background, &groups, number, still)?;
                            tables = binding.segment_tables(&groups, number)?;
                        }
                    }
                    mapped = mapped_of(&tables);
                }
                Ok(None) => {}
                Err(error) if !require_mapped && error.is_quota() => {
                    tracing::info!(
                        region = %name,
                        %error,
                        "reserved segment restoration deferred by device quota"
                    );
                }
                Err(error) if require_mapped => {
                    return Err(anyhow::Error::new(error).context(format!(
                        "region {name} lacks its reserved leading segments ({mapped} of {needed} \
                         mapped for reserved={reserved}); refusing to resume serving with \
                         reserved padding-gather pages unmapped"
                    )));
                }
                Err(error) => return Err(error.into()),
            }
        }

        if changed {
            binding.place_peers(head, Some(&groups))?;
            let granted = if unsegmented {
                0
            } else {
                grant_held_with_blocked(head, index, &tables, blocked_grants)?
            };
            progress += granted.max(1);
            tracing::info!(
                region = %name,
                mapped,
                needed,
                granted,
                "restored reserved leading segments before serving or writable growth"
            );
        }

        if mapped < needed {
            if require_mapped {
                bail!(
                    "region {name} lacks its reserved leading segments ({mapped} of {needed} \
                     mapped for reserved={reserved}); refusing to resume serving with \
                     reserved padding-gather pages unmapped"
                );
            }
            shortfall = true;
        }
    }
    Ok((progress, shortfall))
}

/// Returns whether any primary (`kv_rw`) region of `groups` still holds fewer segments than its
/// declared segment budget (used to defer `kv_ro` until a lagging `kv_rw` catches up).
fn primary_lags_demand(
    head: &StorageClient,
    binding: &WeightBinding,
    groups: &[GroupId],
) -> Result<bool> {
    let regions = device_regions(head)?;
    let (open, _) = session(head)?;
    let primary_regions: BTreeSet<usize> = open
        .groups
        .iter()
        .flat_map(|group| group.regions.iter())
        .filter_map(|regions| regions.first().map(|&region| usize::from(region)))
        .collect();
    for (index, number, _, region_groups) in regions {
        if region_groups != groups || !primary_regions.contains(&index) {
            continue;
        }
        let tables = binding.segment_tables(groups, number)?;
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
        if held < budget {
            return Ok(true);
        }
    }
    Ok(false)
}

pub(crate) fn state_growth(
    schedulers: &[Sender<Message>],
    head: &StorageClient,
    binding: &WeightBinding,
    growing: bool,
) -> Result<()> {
    let regions: Vec<(usize, u8, u32, u32, Vec<GroupId>, bool)> = {
        let (open, opened) = session(head)?;
        let pairs = dual_pairs(&open, &opened);
        kv_regions(&open)
            .into_iter()
            .filter_map(|index| {
                let stated = open.regions.get(index)?;
                let &(number, _) = opened.regions.get(index)?;
                let scheduler = scheduler_of(&open, &opened, number).ok()?;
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
                        let peer_held = index_of(&opened, peer_num).ok().map_or(0, |peer_idx| {
                            let peer_reserved = open
                                .regions
                                .get(peer_idx)
                                .map_or(0, |region| region.reserved);
                            mapped_units(peer_reserved, opened.segments.get(peer_idx))
                        });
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
                    groups_of(&open, index),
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
    background: &Background,
    head: &StorageClient,
    binding: &WeightBinding,
    arena: Option<u64>,
    limit: Option<u32>,
) -> Result<usize> {
    let mut blocked_grants = BTreeSet::new();
    create_fitting_scoped(
        background,
        head,
        binding,
        arena,
        limit,
        &mut blocked_grants,
        None,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
fn create_fitting_scoped(
    background: &Background,
    head: &StorageClient,
    binding: &WeightBinding,
    arena: Option<u64>,
    limit: Option<u32>,
    blocked_grants: &mut BTreeSet<usize>,
    filter_groups: Option<&[GroupId]>,
    primary_only: Option<bool>,
) -> Result<usize> {
    let grow_region = |groups: &[GroupId],
                       number: u8,
                       name: &str,
                       batch_limit: Option<u32>|
     -> Result<Option<Vec<Option<crate::storage::pool::info::CacheTable>>>> {
        match binding.grow_segments(background, groups, number, batch_limit) {
            Ok(tables) => Ok(tables),
            Err(error) if arena.is_none() && error.is_quota() => {
                // The measured prefix still does not fit. A reclaim lift or a
                // new grow command supplies the next opportunity to allocate it.
                tracing::info!(region = %name, %error, "KV growth deferred by device quota");
                Ok(None)
            }
            Err(error) => Err(error.into()),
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
    let (open, _) = session(head)?;
    let dual_mutable = dual_mutable_regions(&open);
    let primary_regions: BTreeSet<usize> = open
        .groups
        .iter()
        .flat_map(|group| group.regions.iter())
        .filter_map(|regions| regions.first().map(|&region| usize::from(region)))
        .collect();
    let mut ranked: Vec<GrowCandidate> = Vec::with_capacity(regions.len());
    let mut min_unfilled_primary: HashMap<Vec<GroupId>, u32> = HashMap::new();
    for (index, number, name, groups) in regions {
        if filter_groups.is_some_and(|allowed| groups.as_slice() != allowed) {
            continue;
        }
        let is_primary = primary_regions.contains(&index);
        if primary_only.is_some_and(|want_primary| is_primary != want_primary) {
            continue;
        }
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
    // Fund primary (`kv_rw`) arenas before `kv_ro` whenever they still have uncreated budget so
    // active decodes, pre-copy, and switch-instant imports never starve behind `kv_ro`.
    ranked.sort_by_key(|c| (!c.is_primary, c.held));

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
        // During startup settle (`limit.is_none()`), do not lock remaining free GPU quota into
        // a shared read-only dual arena (`kv_ro` with `sessions > 1` coexisting with a live
        // serving predecessor): `ExpandSingleSession` forbids migrating those segments back to
        // `kv_rw` while `sessions > 1`, which would starve the immediately following
        // `ready_promotion` / `Precopy` `kv_rw` growth. Once the target promotes and the
        // predecessor retires (`sessions == 1`), incremental `epoch::grow` expands `kv_ro` into
        // all remaining GPU room.
        if limit.is_none()
            && !unsegmented
            && !is_primary
            && head
                .server_region_state(&name)
                .ok()
                .and_then(|(_, _, sessions)| sessions)
                .is_some_and(|sessions| sessions > 1)
        {
            continue;
        }
        // On an unsplit batch (`limit.is_none()`, i.e. startup settle or wake), prime one segment
        // first so every local and peer `TransferServer` retains its CUDA context and settles
        // exact `Item::TransferContext` before `fitting_segments` sizes the remaining segments.
        if limit.is_none()
            && let Some(mut tables) = grow_region(&groups, number, &name, Some(1))?
        {
            if let Some((_, _, free, _)) = binding.dual_pool_units(&groups, number)?
                && free > 0
                && binding
                    .premap_dual_buffers(background, &groups, number)?
                    .is_some()
            {
                tables = binding.segment_tables(&groups, number)?;
            }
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
        let tables = grow_region(&groups, number, &name, limit)?;
        let Some(mut tables) = tables else {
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
        // Pre-map newly parked dual-arena free-pool segments into `Mutable` (up to its warm
        // target) and `Immutable` (the remainder) BEFORE publishing placements and granting
        // `kv_ro` segments to `BufferPool::segments`, so handles routed into `Mutable` (`rw_slots`)
        // or left parked in `free_slots` are never granted into `kv_ro`'s segment table.
        if let Some((_, _, free, _)) = binding.dual_pool_units(&groups, number)?
            && free > 0
            && binding
                .premap_dual_buffers(background, &groups, number)?
                .is_some()
        {
            tables = binding.segment_tables(&groups, number)?;
        }
        // Where the peers' ranks keep the created units is stated before they are granted.
        binding.place_peers(head, Some(&groups))?;
        let granted = if unsegmented {
            0
        } else {
            grant_held_with_blocked(head, index, &tables, blocked_grants)?
        };
        grew_groups.insert(groups.clone());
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
pub(crate) fn sync_mapped_tables(
    background: &Background,
    head: &StorageClient,
    binding: &WeightBinding,
) -> Result<()> {
    let regions = device_regions(head)?;
    let dual_mutable = dual_mutable_regions(&session(head)?.0);
    for (index, number, name, groups) in regions {
        let tables = binding.segment_tables(&groups, number)?;
        let Some(min_mapped) = tables.iter().flatten().map(|table| table.mapped).min() else {
            continue;
        };
        let max_mapped = tables
            .iter()
            .flatten()
            .map(|table| table.mapped)
            .max()
            .unwrap_or(min_mapped);
        if min_mapped < max_mapped {
            binding.release_segments(background, &groups, number, min_mapped)?;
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
            if local.len() <= min_mapped as usize {
                None
            } else {
                Some(local[..min_mapped as usize].to_vec())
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
    background: &Background,
    head: &StorageClient,
    binding: &WeightBinding,
    arena: Option<u64>,
) -> Result<()> {
    binding
        .instantiate_graphs(background)
        .context("instantiating the warm-up's graphs")?;
    binding
        .reserve_serving(background)
        .context("reserving the warm processes in their GPUs' quotas")?;
    import_shared_segments(background, head, binding)
        .context("importing deferred shared predecessor KV segments")?;
    sync_mapped_tables(background, head, binding)?;
    create_fitting(background, head, binding, arena, None)?;
    // Pre-map the unmapped step-page chunks that fit in live GPU room off worker threads
    // (`ask_resizes` then bounds `group.slots` to the leading slots they back).
    binding
        .grow_step_pages(background)
        .context("pre-mapping chunked VMM step pages for warm serving")?;
    if arena.is_none() {
        raise_stated_units_to_mapped(head, binding)?;
    }
    Ok(())
}

/// When no explicit `kv_cache_config.arena_bytes` cap was stated, ensures each device KV region's
/// local `stated.units` covers every segment this engine's ranks actually map (for example, on
/// same-epoch rollback where startup `divide` saw the epoch's own existing shared `kv_ro`
/// segments deducted from `alone` and under-split `stated.units`).
fn raise_stated_units_to_mapped(head: &StorageClient, binding: &WeightBinding) -> Result<()> {
    let updates: Vec<(usize, u32)> = {
        let (open, opened) = session(head)?;
        let dual_mutable = dual_mutable_regions(&open);
        let mut out = Vec::new();
        for index in kv_regions(&open) {
            let (Some(stated), Some(&(number, _))) =
                (open.regions.get(index), opened.regions.get(index))
            else {
                continue;
            };
            let mapped = if dual_mutable.contains(&index) {
                let groups = groups_of(&open, index);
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

/// Computes the highest contiguous prefix of predecessor-owned shared segments still live on the
/// Storage Server that ranks currently mapped through `mapped` can zero-copy import during
/// `settle_warm`.
///
/// Matches against the full `Open`-time `planned` segment table (`opened.segments[index]`) rather
/// than `DualShell::table_segments_for(Immutable)`, because `table_targets()` caps `ro_target` at
/// `total - rw_warm_segments` while `ro_owned == 1` under `defer_shared_prefix` and would
/// otherwise hide live predecessor segments `1..existing_ro` from import; physical pool
/// conservation is enforced naturally by `Arena::prepare_restore_subregion`'s `room` bound
/// (`total_held <= capacity`).
fn shared_import_target(
    epoch: u64,
    mapped: u32,
    planned: &[(Segment, u32, u32)],
    server_table: &[(Segment, u32, u32)],
) -> usize {
    let mut import_to = mapped as usize;
    while import_to < server_table.len() && import_to < planned.len() {
        let expected = planned[import_to].0;
        if expected.epoch == epoch {
            break;
        }
        if server_table[import_to].0 != expected {
            break;
        }
        import_to += 1;
    }
    import_to
}

/// Zero-copy imports any predecessor-owned retained KV segments whose mapping was deferred past
/// `Arena::open` so the predecessor could reclaim unshared tail segments while `step_pages`,
/// `Slots`, warm-up, graph instantiation, and process reservation settled.
fn import_shared_segments(
    background: &Background,
    head: &StorageClient,
    binding: &WeightBinding,
) -> Result<()> {
    let (epoch, dual_mutable, opened_tables) = {
        let (open, opened) = session(head)?;
        (
            open.epoch,
            dual_mutable_regions(&open),
            opened.segments.clone(),
        )
    };
    let regions = device_regions(head)?;
    for (index, number, name, groups) in regions {
        if dual_mutable.contains(&index) {
            continue;
        }
        let tables = binding.segment_tables(&groups, number)?;
        let Some(mapped) = tables.iter().flatten().map(|table| table.mapped).min() else {
            continue;
        };
        let planned = opened_tables.get(index).map(Vec::as_slice).unwrap_or(&[]);
        let server_table = head.server_segments(&name)?;
        let import_to = shared_import_target(epoch, mapped, planned, &server_table);
        if import_to > mapped as usize {
            binding.import_segments(
                background,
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

/// Withdraws the segments of the session's region at `index` from position `first` of its
/// segment table on, the last first, so that what is withdrawn is always the table's tail.
/// Returns the position of the lowest segment withdrawn (the table's length when none was), from
/// which the ranks release them, and the first refusal, which leaves that segment and the ones
/// below it in the table: the Storage Server refuses a segment a region holds a unit of.
pub(in crate::process::updates) fn withdraw_from(
    head: &StorageClient,
    index: usize,
    first: usize,
) -> (usize, Result<()>) {
    withdraw_from_reclaim(head, index, first, true)
}

pub(in crate::process::updates) fn withdraw_from_reclaim(
    head: &StorageClient,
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
pub(in crate::process::updates) fn is_unit_already_held(error: &anyhow::Error) -> bool {
    format!("{error:#}").contains("is free or in a region")
}

/// Grants the longest contiguous leading prefix of `run` whose units are not already free or held
/// by a region, stopping immediately at the first `"is free or in a region"` refusal so the
/// Storage Server's segment table NEVER acquires an interior hole (`segments_layout` requires
/// segments to lie back to back from unit `0`, `#749`). Returns `(granted_count, hit_held_unit)`.
/// Every other Storage Server refusal is returned unchanged.
fn grant_contiguous_prefix(
    head: &StorageClient,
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
pub(in crate::process::updates) fn grant_held(
    head: &StorageClient,
    index: usize,
    tables: &[Option<CacheTable>],
) -> Result<usize> {
    let mut blocked = BTreeSet::new();
    grant_held_with_blocked(head, index, tables, &mut blocked)
}

pub(in crate::process::updates) fn grant_held_with_blocked(
    head: &StorageClient,
    index: usize,
    tables: &[Option<CacheTable>],
    blocked: &mut BTreeSet<usize>,
) -> Result<usize> {
    // A segment joins the space only once every rank that maps the region actually maps it in
    // its VMM VA (`0..mapped`). Parked `free_slots` and `rw_slots`-borrowed handles sit past
    // `mapped` and must never enter `BufferPool::segments`.
    let mapped = tables.iter().flatten().map(|table| table.mapped).min();
    let (Some(table), Some(mapped)) = (tables.iter().flatten().next(), mapped) else {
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
    let mut expected = Vec::with_capacity(mapped as usize);
    let mut missing = Vec::new();
    let mut next_grant = server_end;
    for segment in table.segments.iter().take(mapped as usize) {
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
#[cfg(test)]
pub(in crate::process::updates) fn grow_regions(
    background: &Background,
    schedulers: &[Sender<Message>],
    head: &StorageClient,
    binding: &WeightBinding,
) -> Result<Vec<(u8, u32)>> {
    reached(ask_resizes(background, schedulers, head, binding)?.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn seg_entry(epoch: u64, ordinal: u32) -> (Segment, u32, u32) {
        (Segment { epoch, ordinal }, ordinal, 1)
    }

    #[test]
    fn shared_import_target_plans_full_live_predecessor_prefix_and_stops_at_divergence() {
        let planned = vec![
            seg_entry(1, 0),
            seg_entry(1, 1),
            seg_entry(1, 2),
            seg_entry(1, 3),
            seg_entry(1, 4),
        ];

        // Full predecessor `kv_ro` still live on Storage Server: imports every deferred segment
        // `1..5` (never truncated by `DualShell::table_targets` while `ro_owned == 1`).
        assert_eq!(shared_import_target(2, 1, &planned, &planned), 5);

        // Predecessor reclaimed tail segment 4 while successor warmed up: stops cleanly at 4.
        assert_eq!(shared_import_target(2, 1, &planned, &planned[..4]), 4);

        // Tail segment 3 was reclaimed and re-created with a newer segment identity: stops at 3.
        let mut diverged = planned.clone();
        diverged[3] = seg_entry(1, 9);
        assert_eq!(shared_import_target(2, 1, &planned, &diverged), 3);

        // Own-epoch segments are never imported as predecessor segments.
        let mut own_tail = planned.clone();
        own_tail[4] = seg_entry(2, 4);
        assert_eq!(shared_import_target(2, 1, &own_tail, &own_tail), 4);

        // Already mapped through the full planned prefix: clean no-op.
        assert_eq!(shared_import_target(2, 5, &planned, &planned), 5);
    }
}
