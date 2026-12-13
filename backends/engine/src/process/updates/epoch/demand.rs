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
//! The writable half of a dual arena is not split into segments of its own: the scheduler asks
//! for its bytes on the read-only half, and the dual expansion shifts them across the frontier
//! once the read-only half holds them.

use std::collections::BTreeSet;

use anyhow::{Context as _, Result};
use crossbeam_channel::Sender;
use storage::runtime::GroupId;

use super::growth::{grant_held_with_blocked, grow_regions_for_groups};
use super::rpc::{groups_of, index_of, mapped_units, session};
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
    let (index, groups, part_bytes) = {
        let (open, opened) = session(head)?;
        let index = index_of(&opened, region)?;
        let stated = open
            .regions
            .get(index)
            .with_context(|| format!("the session states no region {region}"))?;
        (index, groups_of(&open, index), stated.part_bytes)
    };
    let _held = binding.restructuring_groups(&groups);
    if part_bytes == 0 {
        return Ok(Some(Refusal {
            shortfall: bytes,
            cause: format!("region {region} states no bytes per unit"),
        }));
    }

    let bytes_before = backed_bytes(head, binding, &groups, region, index, part_bytes)?;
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
        match binding.create_segments(background, &groups, region, Some(to)) {
            Ok(tables) => {
                binding.place_peers(head, Some(&groups))?;
                grant_held_with_blocked(head, index, &tables, &mut BTreeSet::new())?;
                // A read-only half's restored segments may be parked in the pair's free pool: they
                // join the half once mapped into it.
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
    };

    // Every scheduler of `groups` resizes its regions to what the head granted before the
    // demanding one is answered. Growth is measured against `anchor` (the scheduler's baseline
    // capped at current capacity), so concurrent growth that already satisfied `target` settles
    // cleanly once the scheduler has received its resize.
    grow_regions_for_groups(background, schedulers, head, binding, &groups)?;
    let bytes_after = backed_bytes(head, binding, &groups, region, index, part_bytes)?;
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

/// Current backed bytes of `region` (or, for a dual arena, the combined mapped bytes of its
/// read-only and writable halves) in the exact units exposed to schedulers via `Message::Resize`.
fn backed_bytes(
    head: &StorageClient,
    binding: &WeightBinding,
    groups: &[GroupId],
    region: u8,
    index: usize,
    part_bytes: u64,
) -> Result<u64> {
    let units = if let Some((ro_units, rw_units, _, _)) = binding.dual_pool_units(groups, region)? {
        ro_units.saturating_add(rw_units)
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
fn covering_segments(
    binding: &WeightBinding,
    groups: &[GroupId],
    region: u8,
    part_bytes: u64,
    bytes: u64,
) -> Result<Option<u32>> {
    if let Some(layout) = binding.dual_layout(groups, region)? {
        let segment_bytes = u64::from(layout.seg_units).saturating_mul(part_bytes);
        if segment_bytes == 0 {
            return Ok(None);
        }
        let more = u32::try_from(bytes.div_ceil(segment_bytes)).unwrap_or(u32::MAX);
        return Ok(Some(layout.owned.saturating_add(more)));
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
    use super::demand_target;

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
}
