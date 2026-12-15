//! The answer to a scheduler's demand for device memory while its epoch takes requests over from
//! a leaving epoch (`Output::Demand`).
//!
//! Every byte the taking epoch lacks during an update is held by the leaving epoch. The head
//! creates the next segments of the demanding region that cover the bytes asked: the Storage
//! Server queues the segments' allocation as a demand on the leaving epoch and answers it from
//! that epoch's release plan, by releasing objects nobody holds, by having a request handed over
//! first, or by refusing with its exact shortfall. The head then grants what the ranks hold, has
//! every scheduler resize its regions to it, and answers the demanding scheduler
//! (`Message::Answered`) after those resizes, so the scheduler judges its imports and steps again
//! against the room the region holds now.
//!
//! When a dual arena's read-only half (`kv_ro`) is unshared, the scheduler asks for writable
//! bytes on `kv_ro` and dual expansion shifts them across the frontier once `kv_ro` holds them.
//! When `kv_ro` is shared across epochs (`region_sessions(ro) > 1`), `DualExpandPolicy` forbids
//! `RoToRw` migration across the shared partner, so the scheduler asks directly on epoch-private
//! `kv_rw` and the head grows `DualPool(Mutable)` segments via `set_dual_rw_demand` +
//! `create_segments` + `map_free_segments`.

use std::collections::BTreeSet;

use anyhow::{Context as _, Result};
use crossbeam_channel::Sender;
use storage::runtime::GroupId;

use super::dual_arena::dual_mutable_regions;
use super::growth::grant_held_with_blocked;
use super::rpc::{ask_resizes_for, groups_of, index_of, mapped_units, reached, session};
use crate::process::topology::binding::WeightBinding;
use crate::scheduler::{Message, Refusal};
use crate::storage::client::StorageClient;

/// Ensures device region `region` (by number) reaches `baseline + bytes`, which a scheduler
/// demanded (`Output::Demand`), and states the answer: `None` once the region's scheduler reached
/// that target capacity, or the refusal with the bytes the region still lacks.
///
/// Runs on the operations thread's serial lane under the binding's structural lock, off every
/// step loop: concurrent growth that already raised backed capacity before this job acquired the
/// lock credits toward `baseline + bytes` so the head never demands redundant segments past a full
/// GPU quota. A quota refusal of the Storage Server is an answer, not an error.
///
/// # Errors
///
/// When the head opened no session or states no such region, a rank or peer fails to create,
/// map or place the segments other than for want of quota, or a scheduler stopped.
pub(crate) fn answer_demand(
    background: &platform::Background,
    schedulers: &[Sender<Message>],
    head: &StorageClient,
    binding: &WeightBinding,
    region: u8,
    bytes: u64,
    baseline: u64,
) -> Result<Option<Refusal>> {
    let (index, groups, part_bytes, is_dual_mutable) = {
        let (open, opened) = session(head)?;
        let index = index_of(&opened, region)?;
        let stated = open
            .regions
            .get(index)
            .with_context(|| format!("the session states no region {region}"))?;
        let is_dual_mutable = dual_mutable_regions(&open).contains(&index);
        (
            index,
            groups_of(&open, index),
            stated.part_bytes,
            is_dual_mutable,
        )
    };
    let mut held = binding.restructuring_groups(&groups);
    if part_bytes == 0 {
        return Ok(Some(Refusal {
            shortfall: bytes,
            cause: format!("region {region} states no bytes per unit"),
        }));
    }

    let bytes_before = backed_bytes(
        head,
        binding,
        &groups,
        region,
        index,
        part_bytes,
        is_dual_mutable,
    )?;
    let (anchor, target, needed) = demand_target(baseline, bytes_before, bytes);

    let refused = if needed == 0 {
        None
    } else {
        let Some(to) = covering_segments(binding, &groups, region, part_bytes, needed)? else {
            return Ok(Some(Refusal {
                shortfall: needed,
                cause: format!("region {region} is not split into segments the head can create"),
            }));
        };
        if is_dual_mutable {
            // Epoch-private `kv_rw` (`DualPool(Mutable)`) is unsegmented in the Storage Server:
            // raise `rw_demand_segments` before `create_segments`, map any newly created or
            // parked `Mutable` handles, and always synchronize `rw_demand_segments` back to actual
            // `DualPool` `owned` segments on every exit path (matching `try_grow_private_rw`).
            let owned_before = binding
                .dual_layout(&groups, region)?
                .map_or(0, |layout| layout.owned);
            let sync_rw_demand = || {
                let actual = binding
                    .dual_layout(&groups, region)
                    .ok()
                    .flatten()
                    .map_or(owned_before, |layout| layout.owned);
                let _ = binding.set_dual_rw_demand(&groups, region, actual);
            };
            binding.set_dual_rw_demand(&groups, region, to)?;
            let outcome: Result<Option<String>> =
                match binding.create_segments(background, &groups, region, Some(to)) {
                    Ok(_) => {
                        if let Some(layout) = binding.dual_layout(&groups, region)?
                            && layout.parked_owned > 0
                        {
                            let _ = binding.map_free_segments(
                                background,
                                &groups,
                                region,
                                layout.parked_owned,
                            )?;
                        }
                        binding.place_peers(head, Some(&groups))?;
                        Ok(None)
                    }
                    Err(error) if error.is_quota() => Ok(Some(format!("{error:#}"))),
                    Err(error) => Err(error.into()),
                };
            sync_rw_demand();
            outcome?
        } else {
            match binding.create_segments(background, &groups, region, Some(to)) {
                Ok(tables) => {
                    binding.place_peers(head, Some(&groups))?;
                    grant_held_with_blocked(head, index, &tables, &mut BTreeSet::new())?;
                    // A read-only half's restored segments may be parked in the pair's free pool:
                    // they join the half once mapped into it.
                    if let Some(layout) = binding.dual_layout(&groups, region)?
                        && layout.parked_owned > 0
                    {
                        let _ = binding.map_free_segments(
                            background,
                            &groups,
                            region,
                            layout.parked_owned,
                        )?;
                        binding.place_peers(head, Some(&groups))?;
                        let tables = binding.segment_tables(&groups, region)?;
                        grant_held_with_blocked(head, index, &tables, &mut BTreeSet::new())?;
                    }
                    None
                }
                Err(error) if error.is_quota() => Some(format!("{error:#}")),
                Err(error) => return Err(error.into()),
            }
        }
    };

    // Every scheduler of `groups` resizes its regions to what the head granted before the
    // demanding one is answered. Enqueue under `held`, then drop the structural lock while
    // awaiting scheduler replies so concurrent `ExpandArena` / `Bound` never stalls behind it.
    // Growth is measured against `anchor` (the scheduler's baseline capped at current capacity),
    // so concurrent growth that already satisfied `target` settles cleanly once the scheduler has
    // received its resize.
    let (resizing, _) = ask_resizes_for(background, schedulers, head, binding, Some(&groups))?;
    held.unlocked(|| reached(resizing))?;
    let bytes_after = backed_bytes(
        head,
        binding,
        &groups,
        region,
        index,
        part_bytes,
        is_dual_mutable,
    )?;
    let grown = bytes_after.saturating_sub(anchor);
    if grown >= bytes {
        return Ok(None);
    }
    let shortfall = bytes - grown;
    let cause = refused.unwrap_or_else(|| {
        format!(
            "region {region} grew by {grown} of the {bytes} bytes demanded: backed capacity \
             {bytes_after} did not reach target {target}"
        )
    });
    Ok(Some(Refusal { shortfall, cause }))
}

/// Computes `(anchor, target, needed)` from the scheduler's emission-time `baseline`, the
/// region's current backed capacity `current`, and the demanded `bytes`.
///
/// Concurrent growth (`current > baseline`) credits toward `baseline + bytes`; a concurrent shrink
/// (`current < baseline`) lowers `anchor` to `current` so `needed == bytes` without underflow.
fn demand_target(baseline: u64, current: u64, bytes: u64) -> (u64, u64, u64) {
    let anchor = baseline.min(current);
    let target = anchor.saturating_add(bytes);
    let needed = target.saturating_sub(current);
    (anchor, target, needed)
}

/// Current backed bytes of `region` in the exact units exposed to schedulers via `Message::Resize`:
/// for a dual arena's epoch-private writable half (`is_dual_mutable == true`), `rw_units`; for its
/// read-only partner (`is_dual_mutable == false`), the combined mapped units `ro_units + rw_units`;
/// otherwise the granted units of the segmented region.
fn backed_bytes(
    head: &StorageClient,
    binding: &WeightBinding,
    groups: &[GroupId],
    region: u8,
    index: usize,
    part_bytes: u64,
    is_dual_mutable: bool,
) -> Result<u64> {
    let units = if let Some((ro_units, rw_units, _, _)) = binding.dual_pool_units(groups, region)? {
        if is_dual_mutable {
            rw_units
        } else {
            ro_units.saturating_add(rw_units)
        }
    } else {
        granted_units(head, index)?
    };
    Ok(u64::from(units).saturating_mul(part_bytes))
}

/// The units of the session's region at `index` that the segments the Storage Server granted
/// cover, past the region's reserved units.
fn granted_units(head: &StorageClient, index: usize) -> Result<u32> {
    let (open, opened) = session(head)?;
    let reserved = open.regions.get(index).map_or(0, |region| region.reserved);
    Ok(mapped_units(reserved, opened.segments.get(index)))
}

/// The count of segments of region `region` that covers `bytes` past the segments its ranks hold
/// now, the target of a `create_segments`: the read-only half of a dual arena counts the
/// segments it owns, each of the pair's segment units; any other segmented region counts its
/// segment table from the first segment no rank holds, each segment its own units. The count
/// stops at the table's end when the bytes reach past it. `None` for a region no rank splits
/// into segments.
///
/// # Errors
///
/// When a rank or peer cannot state its layout or segment table.
/// Target owned segment count for a dual-arena half to cover `bytes` of new mapped demand,
/// crediting `parked_owned` segments already owned in the pair's free pool so `create_segments`
/// allocates only the exact shortfall beyond already-parked handles.
fn dual_covering_target(
    owned: u32,
    parked_owned: u32,
    seg_units: u32,
    part_bytes: u64,
    bytes: u64,
) -> Option<u32> {
    let segment_bytes = u64::from(seg_units).saturating_mul(part_bytes);
    if segment_bytes == 0 {
        return None;
    }
    let needed_segs = u32::try_from(bytes.div_ceil(segment_bytes)).unwrap_or(u32::MAX);
    let more = needed_segs.saturating_sub(parked_owned);
    Some(owned.saturating_add(more))
}

fn covering_segments(
    binding: &WeightBinding,
    groups: &[GroupId],
    region: u8,
    part_bytes: u64,
    bytes: u64,
) -> Result<Option<u32>> {
    if let Some(layout) = binding.dual_layout(groups, region)? {
        return Ok(dual_covering_target(
            layout.owned,
            layout.parked_owned,
            layout.seg_units,
            part_bytes,
            bytes,
        ));
    }

    let tables = binding.segment_tables(groups, region)?;
    // A segment joins the region only once every rank that maps the region holds it.
    let Some(held) = tables.iter().flatten().map(|table| table.held).min() else {
        return Ok(None);
    };
    let Some(table) = tables.iter().flatten().next() else {
        return Ok(None);
    };
    let mut to = held;
    let mut covered = 0_u64;
    for segment in table.segments.iter().skip(held as usize) {
        if covered >= bytes {
            break;
        }
        covered = covered.saturating_add(u64::from(segment.units).saturating_mul(part_bytes));
        to = to.saturating_add(1);
    }
    Ok(Some(to))
}

#[cfg(test)]
mod tests {
    use super::{demand_target, dual_covering_target};

    #[test]
    fn demand_target_credits_concurrent_growth_and_guards_concurrent_shrink() {
        const SEG: u64 = 256 << 20;

        // No concurrent change: must request the full demanded bytes past baseline.
        assert_eq!(
            demand_target(68 * SEG, 68 * SEG, 303_726_592),
            (68 * SEG, 68 * SEG + 303_726_592, 303_726_592)
        );

        // Concurrent growth already covered the full demand (W1 01_to_dp4 case: region 8 grew
        // +132 segments while answer_demand waited for restructuring_groups): needed drops to 0.
        assert_eq!(
            demand_target(68 * SEG, 200 * SEG, 303_726_592),
            (68 * SEG, 68 * SEG + 303_726_592, 0)
        );

        // Partial concurrent growth (+1 segment = 256 MiB toward 303.7 MiB): requests only the
        // exact remaining deficit instead of re-requesting the full demand.
        assert_eq!(
            demand_target(68 * SEG, 69 * SEG, 303_726_592),
            (68 * SEG, 68 * SEG + 303_726_592, 303_726_592 - SEG)
        );

        // Concurrent shrink before acquiring the lock: lowers anchor to current capacity so the
        // demand never underflows and asks for the full demanded bytes from current capacity.
        assert_eq!(
            demand_target(68 * SEG, 60 * SEG, 303_726_592),
            (60 * SEG, 60 * SEG + 303_726_592, 303_726_592)
        );
    }

    #[test]
    fn dual_covering_target_credits_parked_owned_segments_without_over_allocating() {
        const PART: u64 = 64 << 20;
        const SEG_UNITS: u32 = 4; // 256 MiB per segment
        const SEG_BYTES: u64 = 256 << 20;

        // Zero parked handles: allocates ceil(bytes / seg_bytes) new owned segments.
        assert_eq!(
            dual_covering_target(17, 0, SEG_UNITS, PART, 117_624_832),
            Some(18)
        );
        assert_eq!(
            dual_covering_target(17, 0, SEG_UNITS, PART, SEG_BYTES + 1),
            Some(19)
        );

        // Parked owned handles already cover the demand: keeps `owned` unchanged so only
        // `map_free_segments` runs without allocating surplus segments.
        assert_eq!(
            dual_covering_target(17, 2, SEG_UNITS, PART, SEG_BYTES + 1),
            Some(17)
        );

        // Partial parked handles: allocates only the remaining shortfall beyond `parked_owned`.
        assert_eq!(
            dual_covering_target(17, 1, SEG_UNITS, PART, 2 * SEG_BYTES + 1),
            Some(19)
        );

        // Degenerate zero segment size returns None cleanly.
        assert_eq!(dual_covering_target(17, 0, 0, PART, SEG_BYTES), None);
        assert_eq!(dual_covering_target(17, 0, SEG_UNITS, 0, SEG_BYTES), None);
    }
}
