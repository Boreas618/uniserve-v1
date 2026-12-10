//! Epoch transition lifecycle: drain, segment release, transfer sessions, pre-copy beside a
//! serving predecessor, and promotion opening.

use std::collections::BTreeSet;
use std::time::{Duration, Instant};

use anyhow::{Context as _, Result};
use crossbeam_channel::{Receiver, Sender};
use proto::config::ParallelConfig;
use proto::request::MigrationCause;

use super::dual_arena::{
    dual_mutable_regions, dual_pairs, region_segment_table, try_rehome_unmapped_ro_tail,
};
use super::growth::{state_growth, withdraw_from};
use super::rpc::{
    ask_resizes, bounded_mapped_segments, groups_of, index_of, kv_regions, reached, resume,
    scheduler_of, session, stopped, unshared_kv_units,
};
use crate::process::topology::binding::{Released, WeightBinding};
use crate::scheduler::{self, Message};
use crate::storage::client::StorageClient;

/// Target byte batch per rank when [`precopy_beside`] grows an unshared cross-layout target arena
/// to cover exact `Completion::Owners` demand before pre-copy begins.
const PRECOPY_GROW_BATCH_BYTES: u64 = 512 << 20;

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
    head: &StorageClient,
    binding: &WeightBinding,
    region: u8,
    units: u32,
) -> Result<(Released, u64)> {
    let (index, unsegmented, reserved, part_bytes, groups, mut table) = {
        let (open, opened) = session(head)?;
        let index = index_of(&opened, region)?;
        let stated = open
            .regions
            .get(index)
            .context("the session states no such region")?;
        let unsegmented = dual_mutable_regions(&open).contains(&index);
        let groups = groups_of(&open, index);
        let table = region_segment_table(&open, &opened, binding, index, region, &groups)?;
        (
            index,
            unsegmented,
            stated.reserved,
            stated.part_bytes,
            groups,
            table,
        )
    };

    let bounded_mapped = bounded_mapped_segments(&table, reserved, units);

    let mut dual_info: Option<crate::storage::pool::info::DualLayout> = None;
    let mut owned_before_dual: Option<(u32, u32)> = None;
    if let Some(mut info) = binding.dual_layout(&groups, region)? {
        if info.peer_borrowed > 0 && info.seg_units > 0 {
            if !unsegmented {
                // Segmented `Immutable` (`kv_ro`): under `ExpandSingleSession`, withdraw already-
                // unmapped tail segments past `info.mapped` and atomically transfer ownership to
                // `Mutable` (`Rehome`) so `kv_ro` releases without starving `kv_rw`.
                let (ro_name, ro_sched) = {
                    let (open, opened) = session(head)?;
                    let name = open
                        .regions
                        .get(index)
                        .map(|r| r.name.clone())
                        .unwrap_or_default();
                    (name, scheduler_of(&open, &opened, region).ok())
                };
                if let Some((_, updated)) = try_rehome_unmapped_ro_tail(
                    head,
                    binding,
                    ro_sched.and_then(|s| schedulers.get(s)),
                    &ro_name,
                    (index, region, reserved),
                    &groups,
                    &info,
                )? {
                    info = updated;
                    let (open, opened) = session(head)?;
                    table = region_segment_table(&open, &opened, binding, index, region, &groups)?;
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
                    let (open, opened) = session(head)?;
                    let sched = scheduler_of(&open, &opened, info.peer_region).ok();
                    let res = index_of(&opened, info.peer_region)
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
                            Some(Instant::now() + Duration::from_millis(50)),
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
                            binding.place_peers(head, Some(&groups))?;
                            if let Some(updated) = binding.dual_layout(&groups, region)? {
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
                binding.place_peers(head, Some(&groups))?;
                if !unsegmented && (bounded_mapped as usize) >= table.len() {
                    return Ok((Vec::new(), 0));
                }
                if let Some(updated) = binding.dual_layout(&groups, region)? {
                    info = updated;
                }
            }
        }
        dual_info = Some(info);
    }

    let (from, mut released) = {
        let end = reserved.saturating_add(units);
        let first = table
            .iter()
            .position(|&(_, start, _)| start.max(reserved) >= end)
            .unwrap_or(table.len());

        let (from, withdrawn) = if unsegmented {
            (first, Ok(()))
        } else {
            withdraw_from(head, index, first)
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
        && let Some(after) = binding.dual_layout(&groups, region)?
    {
        released = u64::from(owned_before.saturating_sub(after.owned))
            .saturating_mul(u64::from(seg_units));
    }
    binding.place_peers(head, Some(&groups))?;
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
    head: &StorageClient,
    binding: &WeightBinding,
    transfers: Transfers,
) -> Result<bool> {
    if binding.holds_storage_of(transfers.predecessor)? {
        return Ok(false);
    }
    head.close_transfers(transfers.session)?;
    tracing::info!(
        predecessor = transfers.predecessor,
        session = transfers.session,
        "the target closed its transfer session: its predecessor's storage is retired"
    );
    Ok(true)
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
    head: &StorageClient,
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
    let (deployment, has_unshared_kv) = {
        let (open, opened) = session(head)?;
        let dual_mutable = dual_mutable_regions(&open);
        let mut ro_kv = kv_regions(&open)
            .into_iter()
            .filter(|index| !dual_mutable.contains(index))
            .peekable();
        // Seed whenever at least one read-only/unsplit device KV region holds no segments from a
        // predecessor epoch (covers both full cross-layout switches like `TP4 <-> TP2`/`EP4`/`TP8`
        // and DP scale-outs where newly added replicas open fresh arenas beside shared ones; pure
        // same-layout epochs inherit every `ro_kv` region and skip seeding immediately).
        let unshared = ro_kv.peek().is_some()
            && ro_kv.any(|index| {
                !opened
                    .segments
                    .get(index)
                    .is_some_and(|segs| segs.iter().any(|(seg, ..)| seg.epoch != epoch))
            });
        (head.deployment().to_owned(), unshared)
    };
    if has_unshared_kv {
        let predecessors = crate::process::control::host::compatible_predecessor_schedulers();
        let seeded = crate::scheduler::prefix_seed::seed_from_predecessors(
            &deployment,
            epoch,
            &predecessors,
            schedulers,
        );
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
    head: &StorageClient,
    binding: &WeightBinding,
    epoch: u64,
) -> Result<()> {
    let (mut targets, unshared_dual_rw) = {
        let (open, opened) = session(head)?;
        let targets: Vec<(usize, u8, u32)> = (0..schedulers.len())
            .flat_map(|scheduler| {
                unshared_kv_units(&open, &opened, scheduler, epoch)
                    .into_iter()
                    .map(move |(region, units)| (scheduler, region, units))
            })
            .collect();
        let mut unshared_dual_rw = Vec::new();
        for (scheduler, rw_num, _ro_num, groups) in dual_pairs(&open, &opened) {
            let Ok(rw_idx) = index_of(&opened, rw_num) else {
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
            let Some(info) = binding.dual_layout(&groups, rw_num)? else {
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
                        if let Some(updated) = binding.dual_layout(&groups, rw_num)? {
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
                        if let Err(rollback_error) =
                            binding.release_segments_bounded(&groups, rw_num, cur_owned, cur_mapped)
                        {
                            tracing::error!(
                                region = rw_num,
                                cur_owned,
                                cur_mapped,
                                rollback_error = %format!("{rollback_error:#}"),
                                "pre-copy kv_rw rollback failed after capacity refusal; \
                                 rank segment tables may be asymmetric"
                            );
                            return Err(rollback_error.into());
                        }
                        break;
                    }
                }
            }
            if cur_owned > initial_owned {
                if let Some(updated) = binding.dual_layout(&groups, rw_num)?
                    && updated.parked_owned > 0
                {
                    let _ = binding.map_free_segments(&groups, rw_num, updated.parked_owned)?;
                }
                binding.place_peers(head, Some(&groups))?;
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
    head: Option<&StorageClient>,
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
    crate::process::control::host::publish_serving_schedulers(schedulers);
    Ok(opening)
}
