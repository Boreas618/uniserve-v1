//! Scheduler RPC, quiescent batch boundaries, session topology queries, and resize tracking.

use anyhow::{Context as _, Result, anyhow};
use crossbeam_channel::{Receiver, Sender};
use storage::runtime::{GroupId, Medium, Open, Opened, Segments};

use super::dual_arena::{dual_mutable_regions, dual_pair_state, dual_pairs};
use crate::process::control::host::current_cancel;
use crate::process::topology::binding::WeightBinding;
use crate::scheduler::{self, Message};
use crate::storage::client::StorageClient;
use platform::Background;

/// The session the head opened: its layout, and the buffer pool's response with each region's
/// segment table as the Storage Server holds it.
///
/// # Errors
///
/// When the head opened no session: a peer's process, or one still starting.
pub(in crate::process::updates) fn session(head: &StorageClient) -> Result<(Open, Opened)> {
    head.session()
        .context("this process holds no session with the buffer pool")
}

/// The index among the session's regions of the region the buffer pool numbers `number`.
pub(super) fn index_of(opened: &Opened, number: u8) -> Result<usize> {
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
pub(super) fn mapped_units(reserved: u32, table: Option<&Segments>) -> u32 {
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
pub(super) type DeviceRegion = (usize, u8, String, Vec<GroupId>);

/// The session's device regions of the ranks' KV planes ([`kv_regions`]).
///
/// # Errors
///
/// When the head opened no session.
pub(super) fn device_regions(head: &StorageClient) -> Result<Vec<DeviceRegion>> {
    let (open, opened) = session(head)?;
    Ok(kv_regions(&open)
        .into_iter()
        .filter_map(|index| {
            let name = open.regions.get(index)?.name.clone();
            let &(number, _) = opened.regions.get(index)?;
            Some((index, number, name, groups_of(&open, index)))
        })
        .collect())
}

/// The worker groups whose ranks map the session's region at `index`: those that take a class's
/// blocks from it or keep their slot rows in it.
pub(in crate::process::updates) fn groups_of(open: &Open, index: usize) -> Vec<GroupId> {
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
pub(in crate::process::updates) fn scheduler_regions(
    open: &Open,
    opened: &Opened,
) -> Vec<(usize, u8)> {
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
pub(in crate::process::updates) fn scheduler_of(
    open: &Open,
    opened: &Opened,
    number: u8,
) -> Result<usize> {
    scheduler_regions(open, opened)
        .into_iter()
        .find(|&(_, used)| used == number)
        .map(|(scheduler, _)| scheduler)
        .with_context(|| format!("no scheduler's queue pair uses region {number}"))
}

/// A region's resize a scheduler took ([`ask_resizes`]), by the scheduler's index and the
/// region's number, with the channel its reply, the units the region reached, comes on.
pub(in crate::process) type Resizing = Vec<(usize, u8, Receiver<u32>)>;

/// The unshared device KV regions of scheduler `scheduler` and the units each already maps:
/// regions whose segment tables hold segments created solely by `epoch` (never segments of an
/// earlier epoch, so a region shared with a serving predecessor is untouched before promotion).
/// Used to resize a target of another layout's own arenas to their granted segments before
/// pre-copy ([`precopy_beside`]).
pub(in crate::process::updates) fn unshared_kv_units(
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
pub(in crate::process::updates) fn ask_resizes(
    background: &Background,
    schedulers: &[Sender<Message>],
    head: &StorageClient,
    binding: &WeightBinding,
) -> Result<(Resizing, bool)> {
    ask_resizes_for(background, schedulers, head, binding, None)
}

/// Like [`ask_resizes`], restricted to regions and dual-arena pairs belonging to `filter_groups`
/// when `Some` (so a per-group operation holding only `binding.restructuring_groups(groups)` never
/// reads or mutates unrelated worker groups' dual layouts).
pub(in crate::process) fn ask_resizes_for(
    background: &Background,
    schedulers: &[Sender<Message>],
    head: &StorageClient,
    binding: &WeightBinding,
    filter_groups: Option<&[GroupId]>,
) -> Result<(Resizing, bool)> {
    let matches_filter = |groups: &[GroupId]| {
        filter_groups.is_none_or(|allowed| groups.iter().any(|group| allowed.contains(group)))
    };
    let (mut targets, pairs, slot_regions, mut wait_before_resume) = {
        let (open, opened) = session(head)?;
        let kv = kv_regions(&open);
        let dual_mutable = dual_mutable_regions(&open);
        let pairs: Vec<_> = dual_pairs(&open, &opened)
            .into_iter()
            .filter(|(_, _, _, groups)| matches_filter(groups))
            .collect();
        let mut wait_before_resume = false;
        let mut slot_regions = Vec::new();

        let mut targets = Vec::new();
        for (scheduler, number) in scheduler_regions(&open, &opened) {
            let Ok(index) = index_of(&opened, number) else {
                continue;
            };
            let region_groups = groups_of(&open, index);
            if !matches_filter(&region_groups) {
                continue;
            }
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
            } else if open
                .groups
                .iter()
                .any(|group| usize::from(group.slots) == index)
            {
                slot_regions.push((scheduler, number, groups_of(&open, index)));
            }
            targets.push((scheduler, number, units, max_served));
        }
        (targets, pairs, slot_regions, wait_before_resume)
    };

    // Bound every group's `slots` region to the leading request slots whose `column = 1` step
    // pages every local and peer rank maps (`StepChunks::leading_slots`, `u32::MAX` for a group
    // of no step pages), so the buffer pool never places a new owner on a row whose step pages
    // are unmapped. When some group's first chunk is unmapped (the epoch gave it back to an
    // update's other side, or found no room for it), the lowest chunks that fit in the live room
    // are mapped first, off the hot path, and whatever then is mapped is the bound.
    let mut chunks_by_region = Vec::with_capacity(slot_regions.len());
    for (_, _, groups) in &slot_regions {
        chunks_by_region.push(binding.step_chunks(groups)?);
    }
    if chunks_by_region
        .iter()
        .any(|chunks| chunks.leading_slots() == 0)
    {
        binding
            .grow_step_pages(background)
            .context("pre-mapping step pages before slot resize")?;
        for (chunks, (_, _, groups)) in chunks_by_region.iter_mut().zip(&slot_regions) {
            *chunks = binding.step_chunks(groups)?;
        }
    }
    // `slots` is epoch-private (never shares cached blocks across epochs): `Message::StepChunks`
    // and `Message::Resize(slots, mapped_slots)` are queued on the scheduler's FIFO inbox strictly
    // ahead of `Message::Resume`, so `Request::SetTarget` executes on the FIFO queue pair ahead of
    // any post-`Resume` `Request::Attach`, and pre-existing pre-copy holders on rows past
    // `mapped_slots` are gated by `StepChunks` until their chunk maps. Never set
    // `wait_before_resume` for `slots`, which would stall admission behind in-flight streaming
    // pre-copy delta imports (`#1223`).
    for ((scheduler, number, groups), chunks) in slot_regions.into_iter().zip(chunks_by_region) {
        let mapped_slots = chunks.leading_slots();
        for (sched, region_num, units, _) in &mut targets {
            if *sched == scheduler && *region_num == number {
                *units = (*units).min(mapped_slots);
            }
        }
        // The bound above is the leading run of rows a new owner may take; the chunks the ranks
        // map past it back the rows of owners attached earlier (an update's pre-copy holders),
        // which the scheduler batches once their chunk is mapped.
        let inbox = schedulers
            .get(scheduler)
            .ok_or_else(|| stopped(scheduler))?;
        for &group in &groups {
            inbox
                .send(Message::StepChunks(group, chunks.clone()))
                .map_err(|_| stopped(scheduler))?;
        }
    }

    // For single-pool dual-arena pairs, report active session sharing (`RegionSessions`) and total
    // physical capacity (`ro + rw + free`) via `Message::PoolCapacity` FIRST, then bound `kv_rw`
    // and `kv_ro` `Resize` to actual currently mapped segments so `BufferPool` never places a page
    // into an unmapped VA slot.
    for (scheduler, rw_num, ro_num, groups) in pairs {
        if let Some(pool) = binding.dual_pool_units_versioned(&groups, rw_num)? {
            let pair = dual_pair_state(head, rw_num, ro_num)?;
            let ro_units = pool.ro_units;
            let rw_units = pool.rw_units;
            let free_units = pool.free_units;
            let seg_units = pool.seg_units;
            let pool_version = pool.version;
            let rw_sessions = pair.rw_sessions;
            let ro_sessions = pair.ro_sessions;
            let ro_active = pair.ro_active;
            let sessions_version = pair.version;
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
                .send(Message::RegionSessions(
                    rw_num,
                    rw_sessions,
                    sessions_version,
                ))
                .map_err(|_| stopped(scheduler))?;
            inbox
                .send(Message::RegionSessions(
                    ro_num,
                    ro_sessions,
                    sessions_version,
                ))
                .map_err(|_| stopped(scheduler))?;
            inbox
                .send(Message::PoolCapacity(rw_num, total_units, pool_version))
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

/// A scheduler reply already in the channel takes precedence over cancellation.
/// A closed channel leaves the caller to handle a stopped scheduler according to
/// whether its reply was required or only an observation of the current demand.
pub(in crate::process::updates) fn receive<T>(reply: Receiver<T>) -> Result<Option<T>> {
    let Some(signal) = current_cancel() else {
        return Ok(reply.recv().ok());
    };
    let cancelled = signal.channel();
    crossbeam_channel::select_biased! {
        recv(reply) -> result => Ok(result.ok()),
        recv(cancelled) -> _ => Err(anyhow!("epoch cancelled while waiting for a scheduler reply")),
    }
}

/// Waits for every reply of `resizing` ([`ask_resizes`]) and returns each region's number with
/// the units it reached.
///
/// # Errors
///
/// The epoch was cancelled or a scheduler stopped before it replied.
pub(in crate::process) fn reached(resizing: Resizing) -> Result<Vec<(u8, u32)>> {
    resizing
        .into_iter()
        .map(|(scheduler, number, replied)| {
            let reached = receive(replied)?.ok_or_else(|| stopped(scheduler))?;
            Ok((number, reached))
        })
        .collect()
}

/// The scheduler at `index` of the session's has stopped: its thread ended, on a fault it
/// reported itself (`Output::Failed`) or at its shutdown.
pub(in crate::process::updates) fn stopped(index: usize) -> anyhow::Error {
    anyhow!("scheduler {index} has stopped")
}

/// Sends every scheduler the message `message` makes with a reply channel, then waits for every
/// reply, and returns them in the schedulers' order. Every scheduler is asked before any reply is
/// waited for, so they respond at once.
///
/// # Errors
///
/// The epoch was cancelled or a scheduler stopped before it replied.
pub(in crate::process::updates) fn ask<T>(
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
        .map(|(index, replied)| receive(replied)?.ok_or_else(|| stopped(index)))
        .collect()
}

/// The first refusal among the schedulers' replies, naming the scheduler and `what` it refused.
///
/// # Errors
///
/// The first scheduler's refusal.
pub(in crate::process::updates) fn every(
    replies: Vec<Result<(), scheduler::Error>>,
    what: &str,
) -> Result<()> {
    for (index, reply) in replies.into_iter().enumerate() {
        reply.map_err(|error| anyhow!("scheduler {index} refused {what}: {error}"))?;
    }
    Ok(())
}

/// Sends `Resume` to every scheduler: each forms batches again from its next step, and one a
/// drain parked admits again. A scheduler that has stopped reported its own end.
pub(in crate::process::updates) fn resume(schedulers: &[Sender<Message>]) {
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
/// Returns the work's error. If cancellation or scheduler shutdown interrupts
/// the pause, the schedulers resume without running the work.
pub(crate) fn at_boundary<T>(
    schedulers: &[Sender<Message>],
    work: impl FnOnce() -> Result<T>,
) -> Result<T> {
    let paused = ask(schedulers, Message::Pause);
    let done = paused.and_then(|_| work());

    resume(schedulers);
    done
}

/// Runs `work` at one batch boundary of every scheduler at which the schedulers submit nothing
/// at all: as [`at_boundary`], with each scheduler sent `Halt`, so that from its reply to its
/// `Resume` it submits no batch, the one that carries out pending moves included. What changes
/// the functions the ranks serve runs here: the ranks and the limits the schedulers form their
/// batches within change between the same two batches of every group, and no batch is formed
/// within the ones while the ranks serve the others. The work must wait for no move.
///
/// # Errors
///
/// As [`at_boundary`].
pub(crate) fn at_halt<T>(
    schedulers: &[Sender<Message>],
    work: impl FnOnce() -> Result<T>,
) -> Result<T> {
    let halted = ask(schedulers, Message::Halt);
    let done = halted.and_then(|_| work());

    resume(schedulers);
    done
}

/// Minimum number of leading segments that must remain mapped for device region `index` while its
/// epoch is live.
///
/// Every segmented base-VA device KV region (`tier == Medium::Device`, referenced by a KV class,
/// and NOT an epoch-private `unsegmented` `kv_rw` region) maps `VA_ARENA_BASE + 0` at segment 0.
/// Captured CUDA graphs and KV kernels read page 0 (`VA_ARENA_BASE + 0`) whenever a padding or
/// idle row evaluates `NO_PAGE -> 0`, even though `topology/ranks/layout.rs` numbers usable KV
/// pages from unit 0 (`region.reserved == 0`). Keeping segment 0 mapped (`min_live_segments == 1`)
/// preserves `VA_ARENA_BASE + 0` across shrink, reclaim, handover, rollback, and promotion, while
/// epoch-private `kv_rw` (located past the guard page at `mut_va_start`) and `Medium::Host`
/// regions return `0` and release all segments cleanly when `reserved == 0 && units == 0`.
pub(in crate::process::updates) fn min_live_segments(open: &Open, index: usize) -> usize {
    let base_va_kv = kv_regions(open).contains(&index)
        && !super::dual_arena::dual_mutable_regions(open).contains(&index);
    usize::from(base_va_kv)
}

/// Returns the index of the first segment in `table` that lies strictly past both the half-open
/// unit interval `[0, reserved + units)` and the structural live-segment floor `min_segments`
/// (from [`min_live_segments`]).
///
/// Using exact `start >= reserved + units` (never `start.max(reserved) >= reserved + units`)
/// combined with `.max(min_segments.min(table.len()))` retains every segment intersecting
/// `[0, reserved)` and segment 0 of every base-VA device KV region (`VA_ARENA_BASE + 0`, even when
/// `reserved == 0`), while still returning `0` when `reserved == 0 && min_segments == 0 && units == 0`
/// (such as epoch-private `kv_rw`).
pub(in crate::process::updates) fn segments_covering(
    table: &[(storage::Segment, u32, u32)],
    reserved: u32,
    units: u32,
    min_segments: usize,
) -> usize {
    let end = reserved.saturating_add(units);
    let covered = table
        .iter()
        .position(|&(_, start, _)| start >= end)
        .unwrap_or(table.len());
    covered.max(min_segments.min(table.len()))
}

/// Returns the number of leading segments required to cover `[0, reserved + units)` and satisfy
/// the live-segment floor `min_segments` (from [`min_live_segments`]), enforcing the
/// `NoUnboundedDetach` lower bound for `DualPool::detach`.
pub(in crate::process::updates) fn bounded_mapped_segments(
    table: &[(storage::Segment, u32, u32)],
    reserved: u32,
    units: u32,
    min_segments: usize,
) -> u32 {
    let end = reserved.saturating_add(units);
    let table_end = table
        .last()
        .map_or(0, |&(_, start, seg_units)| start.saturating_add(seg_units));
    let min_u32 = u32::try_from(min_segments).unwrap_or(u32::MAX);
    if end <= table_end {
        u32::try_from(segments_covering(table, reserved, units, min_segments))
            .unwrap_or(u32::MAX)
            .max(min_u32)
    } else {
        let tail_units = table
            .last()
            .map_or(1, |&(_, _, seg_units)| seg_units.max(1));
        let extra = (end - table_end).div_ceil(tail_units);
        u32::try_from(table.len())
            .unwrap_or(u32::MAX)
            .saturating_add(extra)
            .max(min_u32)
    }
}
