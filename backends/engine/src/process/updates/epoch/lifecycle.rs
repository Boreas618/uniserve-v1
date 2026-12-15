//! Epoch transition lifecycle: drain, segment release, transfer sessions, pre-copy beside a
//! serving predecessor, and promotion opening.

use std::collections::{BTreeMap, BTreeSet};
use std::time::Instant;

use anyhow::{Context as _, Result};
use crossbeam_channel::{Receiver, Sender};
use proto::config::ParallelConfig;
use proto::request::MigrationCause;
use storage::runtime::GroupId;

use super::dual_arena::{
    PeerReturnOptions, PeerReturnTarget, PeerTailReturn, TailWait, dual_mutable_regions,
    dual_pair_state, dual_pairs, region_segment_table, return_peer_borrowed_tail,
    try_rehome_unmapped_ro_tail,
};
use super::growth::{restore_reserved_segments, state_growth, withdraw_from};
use super::rpc::{
    ask, ask_resizes, bounded_mapped_segments, groups_of, index_of, kv_regions, mapped_units,
    min_live_segments, reached, receive, resume, scheduler_of, segments_covering, session, stopped,
    unshared_kv_units,
};
use crate::process::topology::binding::{Released, WeightBinding};
use crate::scheduler::Message;
use crate::scheduler::prefix_seed::PinnedSharedPrefix;
use crate::storage::client::StorageClient;
use platform::Background;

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
    background: &Background,
    schedulers: &[Sender<Message>],
    head: &StorageClient,
    binding: &WeightBinding,
    region: u8,
    units: u32,
) -> Result<(Released, u64)> {
    let (index, unsegmented, reserved, min_segments, part_bytes, groups) = {
        let (open, opened) = session(head)?;
        let index = index_of(&opened, region)?;
        let stated = open
            .regions
            .get(index)
            .context("the session states no such region")?;
        let unsegmented = dual_mutable_regions(&open).contains(&index);
        let min_segments = min_live_segments(&open, index);
        let groups = groups_of(&open, index);
        (
            index,
            unsegmented,
            stated.reserved,
            min_segments,
            stated.part_bytes,
            groups,
        )
    };
    // The release reads the region's table and dual layout and performs the host-side detach under
    // ONLY this region's group lock(s); `cuMemUnmap`, `cuMemRelease`, and Storage Server
    // `Request::Retain` run after `held` is dropped.
    let mut held = binding.restructuring_groups(&groups);
    let mut table = {
        let (open, opened) = session(head)?;
        region_segment_table(&open, &opened, binding, index, region, &groups)?
    };

    let bounded_mapped = bounded_mapped_segments(&table, reserved, units, min_segments);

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
                    background,
                    head,
                    (binding, &mut held),
                    ro_sched.and_then(|s| schedulers.get(s)),
                    (&ro_name, index, region, reserved),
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
                // Unsegmented `Mutable` (`kv_rw`): non-preemptively park any unheld borrowed
                // `Mutable` tail from retained `kv_ro` (`info.peer_region`) into `free_slots` via
                // the unified scheduler-driven peer-return operation (zero empirical timeout),
                // then proceed into `DualPool::detach(Mutable)`.
                let (name, fallback_scheduler) = {
                    let (open, opened) = session(head)?;
                    let name = open
                        .regions
                        .get(index)
                        .map(|r| r.name.clone())
                        .unwrap_or_default();
                    let sched = scheduler_of(&open, &opened, region).unwrap_or(0);
                    (name, sched)
                };
                if schedulers.get(fallback_scheduler).is_some() {
                    let target = PeerReturnTarget {
                        index,
                        region,
                        reserved,
                        unsegmented: true,
                        name: &name,
                        scheduler: fallback_scheduler,
                        part_bytes,
                        groups: &groups,
                        info: info.clone(),
                    };
                    let options = PeerReturnOptions {
                        protect_writable: false,
                        restore_writable_headroom: false,
                        allow_partial_park: true,
                        relocate: false,
                        is_cancelled: &|| false,
                        wait: TailWait::Immediate,
                    };
                    match return_peer_borrowed_tail(
                        background, schedulers, head, binding, &mut held, &target, options,
                    )? {
                        PeerTailReturn::Ready { layout, .. }
                        | PeerTailReturn::Held { layout, .. }
                        | PeerTailReturn::Rehomed { layout, .. } => {
                            info = layout;
                        }
                        PeerTailReturn::HeldWritable { .. }
                        | PeerTailReturn::Ended { .. }
                        | PeerTailReturn::Unkept { .. }
                        | PeerTailReturn::Cancelled => {}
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
                binding.park_dual_segments(background, &groups, region, parkable)?;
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
        let first = segments_covering(&table, reserved, units, min_segments);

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
    let keep_owned = dual_info.as_ref().map_or(from_u32, |info| {
        info.safe_keep_owned(from_u32, bounded_mapped)
    });
    let dual_has_releasable = dual_info
        .as_ref()
        .is_some_and(|info| keep_owned < info.owned);
    if dual_info.is_some() && !dual_has_releasable {
        return Ok((Vec::new(), 0));
    }
    if released == 0 && !dual_has_releasable {
        return Ok((Vec::new(), 0));
    }

    let (devices, pending_releases) = binding.release_segments_bounded_deferred(
        background,
        &groups,
        region,
        keep_owned,
        bounded_mapped,
    )?;
    if let Some((owned_before, seg_units)) = owned_before_dual
        && let Some(after) = binding.dual_layout(&groups, region)?
    {
        released = u64::from(owned_before.saturating_sub(after.owned))
            .saturating_mul(u64::from(seg_units));
    }
    binding.place_peers(head, Some(&groups))?;
    drop(held);
    pending_releases.finish()?;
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
#[derive(Clone, Debug, Default)]
pub(crate) struct Opening {
    /// Sources whose committed positions had landed before this target parked.
    pub(crate) precopied: Vec<proto::request::wire::PrecopySource>,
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
    background: &Background,
    schedulers: &[Sender<Message>],
    head: &StorageClient,
    binding: &WeightBinding,
    epoch: u64,
    predecessor_active_rows: u32,
) -> Result<Opening> {
    let mut opening = Opening::default();

    let began = Instant::now();
    {
        // Reserve serving quotas and state outstanding growth under the structural lock, then drop
        // it before multi-second shared-prefix seeding and pre-copy so independent per-group
        // operations never stall for seconds behind whole-epoch `binding.restructuring()`.
        let _held = binding.restructuring();
        binding
            .reserve_serving(background)
            .context("reserving what the ranks hold in their devices' quotas")?;
        opening.reserve_ms = elapsed_ms(began);

        let began = Instant::now();
        state_growth(schedulers, head, binding, false)
            .context("stating the parked engine's growth outstanding")?;
        opening.growth_ms = elapsed_ms(began);
    }

    let began = Instant::now();
    // Phase 1: resize all unshared KV regions to their already-granted initial segments so target
    // schedulers know their initial capacity before shared-prefix seeding or pre-copy begins.
    let (unshared_dual_rw, deployment, has_unshared_kv) =
        resize_unshared_initial(schedulers, head, binding, epoch)
            .context("sizing unshared KV regions before pre-copy")?;

    // Phase 2: seed deduplicated shared prefixes BEFORE pre-copy. Pinning first reveals the exact
    // deduplicated shared-prefix byte footprint (~1-2 GiB instead of N * 1.5 GiB across all
    // running requests) so we grow `kv_rw` only for unique shared blocks, never evict the
    // predecessor's live shared prefix, and let `PrecopyDemand` + `Precopy` skip / zero-copy
    // `Request::Pin` every seeded prefix block.
    let mut seeded_bytes: BTreeMap<(usize, u8), u64> = BTreeMap::new();
    if has_unshared_kv {
        let predecessors = crate::process::control::host::compatible_predecessor_schedulers();
        if let Some((pred_epoch, pinned, _unpin)) =
            crate::scheduler::prefix_seed::pin_from_predecessors(&predecessors)
        {
            let pinned_bytes = pinned_bytes_by_region(head, &pinned, &unshared_dual_rw)?;
            if !pinned_bytes.is_empty() {
                grow_dual_rw_regions(
                    background,
                    schedulers,
                    head,
                    binding,
                    &unshared_dual_rw,
                    &pinned_bytes,
                    "prefix_seed",
                )
                .context("growing unshared cross-layout kv_rw for shared prefix seeding")?;
            }
            let seeded = crate::scheduler::prefix_seed::seed_into_targets(
                &deployment,
                epoch,
                pred_epoch,
                &pinned,
                schedulers,
            );
            if seeded.committed_blocks > 0 {
                seeded_bytes = pinned_bytes;
                tracing::info!(
                    deployment = %deployment,
                    epoch,
                    prefixes = seeded.prefixes,
                    imported_blocks = seeded.imported_blocks,
                    committed_blocks = seeded.committed_blocks,
                    elapsed_ms = seeded.elapsed_ms,
                    "seeded cross-layout shared prefixes before pre-copy"
                );
            }
        }
    }

    // Determine each target scheduler's expected migrating working set BEFORE pre-copying so
    // multi-host cross-layout switches (e.g. 2-host `DP8 -> TP8`, where local in-process
    // predecessors hold only half of the cluster's active requests) size both `kv_rw` and
    // pre-mapped leading step-page chunks for the full cluster-wide active working set rather than
    // only the scheduler host's local half.
    let local_predecessor_active = predecessor_active_requests();
    let local_schedulers = schedulers.len().max(1);
    let total_target_schedulers = crate::process::control::host::target_epoch_engines()
        .saturating_mul(local_schedulers)
        .max(1);
    let cluster_active_per_scheduler = usize::try_from(predecessor_active_rows)
        .unwrap_or(usize::MAX)
        .div_ceil(local_schedulers);
    let local_active_per_scheduler = local_predecessor_active.div_ceil(total_target_schedulers);
    let expected_active_per_scheduler =
        cluster_active_per_scheduler.max(local_active_per_scheduler);

    // Each scheduler requests its own deficit after accounting for the seeded pages, skipping
    // pre-copy when live in-process predecessors carry incompatible model weights or KV dtypes
    // (e.g. a model-file change whose blocks are numerically invalid for the target epoch).
    if crate::process::control::host::predecessor_kv_compatible() {
        opening.precopied = precopy_beside(
            background,
            schedulers,
            head,
            binding,
            &unshared_dual_rw,
            &seeded_bytes,
            expected_active_per_scheduler,
        )
        .context("pre-copying the predecessor's running requests")?;
    } else {
        tracing::info!(
            deployment = %deployment,
            epoch,
            "skipping running-request pre-copy for weight- or kv-dtype-incompatible predecessor"
        );
    }

    // Phase 4: when live predecessor requests or pre-copied holders will migrate across the
    // switch, non-disruptively pre-map the exact missing leading step-page chunks required to back
    // each target scheduler's share of cluster-wide active requests (re-polling local predecessors
    // in case concurrency rose during pre-copy) and `opening.precopied` rows before parking so
    // `Promote` opens with enough mapped slots immediately. Each group runs concurrently under its
    // own per-group structural lock, checking unreclaimed `cache_room` on every local and peer
    // rank before calling `handle.map` (falling back at most once per host to a voluntary
    // strictly-unheld predecessor tail trim) so pre-mapping never invokes Storage Server reclaim
    // or `Event::Hand` against a live serving predecessor.
    let refreshed_local_active = predecessor_active_requests();
    let predecessor_active = refreshed_local_active
        .div_ceil(total_target_schedulers)
        .max(expected_active_per_scheduler);
    let target_requests = opening
        .precopied
        .len()
        .div_ceil(local_schedulers)
        .max(predecessor_active);
    if target_requests > 0 {
        let plan = premap_step_chunks_plan(head, binding, target_requests)?;
        let mapped = premap_step_chunks_parallel(background, binding, plan)
            .context("pre-mapping handoff step-page chunks after pre-copy")?;
        if mapped > 0 {
            tracing::info!(
                deployment = %deployment,
                epoch,
                target_requests,
                precopied = opening.precopied.len(),
                predecessor_active,
                predecessor_active_rows,
                local_predecessor_active = refreshed_local_active,
                mapped,
                "pre-mapped leading step-page chunks before parking"
            );
        }
    }
    opening.precopy_ms = elapsed_ms(began);
    Ok(opening)
}

/// Runs [`WeightBinding::premap_step_chunks_if_room`] across all planned worker groups
/// concurrently (each under its own per-group structural lock `binding.restructuring_groups`),
/// inheriting the calling epoch's [`EpochContext`] on every scoped thread so multi-DP targets do
/// not serialize across groups.
fn premap_step_chunks_parallel(
    background: &Background,
    binding: &WeightBinding,
    plan: Vec<(GroupId, Vec<u32>)>,
) -> Result<u32> {
    if plan.is_empty() {
        return Ok(0);
    }
    if plan.len() == 1 {
        let (group, missing) = &plan[0];
        let _held = binding.restructuring_groups(std::slice::from_ref(group));
        return binding
            .premap_step_chunks_if_room(
                background,
                std::slice::from_ref(group),
                missing,
                |needed| {
                    crate::process::control::host::trim_latest_predecessor_idle_tail(
                        background, needed,
                    )
                },
            )
            .map_err(Into::into);
    }

    let slot_ctx = crate::process::control::host::EpochContext::current();
    let mut total_mapped = 0u32;
    let mut failure: Option<anyhow::Error> = None;
    std::thread::scope(|scope| {
        let handles: Vec<_> = plan
            .into_iter()
            .map(|(group, missing)| {
                let slot_ctx = slot_ctx.clone();
                background.spawn_in(scope, move |background| -> Result<u32> {
                    let _ctx = slot_ctx.enter();
                    let _held = binding.restructuring_groups(&[group]);
                    binding
                        .premap_step_chunks_if_room(background, &[group], &missing, |needed| {
                            crate::process::control::host::trim_latest_predecessor_idle_tail(
                                background, needed,
                            )
                        })
                        .map_err(Into::into)
                })
            })
            .collect();
        for handle in handles {
            let outcome = handle.join().unwrap_or_else(|_| {
                Err(anyhow::anyhow!(
                    "a step-page pre-mapping group thread panicked"
                ))
            });
            match outcome {
                Ok(mapped) => total_mapped = total_mapped.saturating_add(mapped),
                Err(error) if failure.is_none() => failure = Some(error),
                Err(_) => {}
            }
        }
    });
    if let Some(error) = failure {
        return Err(error);
    }
    Ok(total_mapped)
}

/// Voluntarily releases ONLY strictly-unheld, zero-holder KV tail segments (`past_running == 0`,
/// `past_unowned == 0`, `pending_demand == 0`, `reach <= target`, `running_reach <= target`) or
/// already-parked dual-arena free segments on this live serving epoch to cover GPU room deficits
/// in `needed_by_gpu` (`gpu_uuid -> chunk_bytes_needed`).
///
/// Epoch-private unsegmented `kv_rw` regions are examined first; shared segmented regions
/// (`sessions > 1`) and any region whose tail holds running or cached blocks are skipped without
/// sending `Message::Resize`, `Message::DemoteUnheld`, `BoundMode::Compact`, or `Event::Hand`.
pub(crate) fn trim_unheld_kv_tail(
    background: &Background,
    schedulers: &[Sender<Message>],
    head: &StorageClient,
    binding: &WeightBinding,
    needed_by_gpu: &BTreeMap<[u8; 16], u64>,
) -> Result<crate::process::control::host::IdleTrimResult> {
    use crate::process::control::host::IdleTrimResult;

    if needed_by_gpu.is_empty() {
        return Ok(IdleTrimResult {
            freed_bytes: 0,
            already_satisfied: true,
        });
    }

    struct TrimCandidate {
        unsegmented: bool,
        index: usize,
        region: u8,
        name: String,
        reserved: u32,
        part_bytes: u64,
        scheduler: usize,
        groups: Vec<GroupId>,
    }

    let mut candidates: Vec<TrimCandidate> = {
        let (open, opened) = session(head)?;
        let dual_mut = dual_mutable_regions(&open);
        kv_regions(&open)
            .into_iter()
            .filter_map(|index| {
                let stated = open.regions.get(index)?;
                let &(region, _) = opened.regions.get(index)?;
                let scheduler = scheduler_of(&open, &opened, region).ok()?;
                Some(TrimCandidate {
                    unsegmented: dual_mut.contains(&index),
                    index,
                    region,
                    name: stated.name.clone(),
                    reserved: stated.reserved,
                    part_bytes: stated.part_bytes,
                    scheduler,
                    groups: groups_of(&open, index),
                })
            })
            .collect()
    };
    // Prefer epoch-private `kv_rw` before any segmented region so same-layout shared prefixes stay
    // untouched and only private free tail segments are released.
    candidates.sort_by(|a, b| {
        b.unsegmented
            .cmp(&a.unsegmented)
            .then(a.index.cmp(&b.index))
    });

    let mut unsatisfied = needed_by_gpu.clone();
    let mut saw_live_room: BTreeSet<[u8; 16]> = BTreeSet::new();
    let mut freed_bytes = 0u64;

    for candidate in candidates {
        if unsatisfied.is_empty() {
            break;
        }
        let Some(inbox) = schedulers.get(candidate.scheduler) else {
            continue;
        };
        if !candidate.unsegmented {
            let single_session = head
                .server_region_state(&candidate.name)
                .ok()
                .and_then(|(_, _, sessions)| sessions)
                .is_some_and(|sessions| sessions <= 1);
            if !single_session {
                continue;
            }
        }

        let held = binding.restructuring_groups(&candidate.groups);
        let rooms = binding.device_rooms(&candidate.groups, candidate.region)?;
        let mut overlaps_unsatisfied = false;
        for &(gpu, room, _) in &rooms {
            if let Some(&need) = unsatisfied.get(&gpu) {
                saw_live_room.insert(gpu);
                if room.shortfall(need) == 0 {
                    unsatisfied.remove(&gpu);
                } else {
                    overlaps_unsatisfied = true;
                }
            }
        }
        if !overlaps_unsatisfied {
            continue;
        }

        if let Some(info) = binding.dual_layout(&candidate.groups, candidate.region)? {
            if info.seg_units == 0 || info.owned == 0 {
                continue;
            }
            if !candidate.unsegmented && info.peer_borrowed > 0 {
                continue;
            }
            let mut needed_segs = 0u32;
            for &(gpu, room, unit_bytes) in &rooms {
                let Some(&need) = unsatisfied.get(&gpu) else {
                    continue;
                };
                let shortfall = room.shortfall(need);
                if shortfall == 0 || unit_bytes == 0 {
                    continue;
                }
                let seg_bytes = u64::from(info.seg_units).saturating_mul(unit_bytes);
                if seg_bytes == 0 {
                    continue;
                }
                let segs = u32::try_from(shortfall.div_ceil(seg_bytes)).unwrap_or(u32::MAX);
                needed_segs = needed_segs.max(segs);
            }
            if needed_segs == 0 {
                continue;
            }

            let desired_keep_owned = info.owned.saturating_sub(needed_segs);
            let mut bounded_mapped = info.mapped;
            let mut shrank_mapped = false;

            if info.parked_owned < needed_segs && info.borrowed_tail == 0 && info.mapped > 1 {
                let shrink_needed = needed_segs.saturating_sub(info.parked_owned);
                let target_segs = info.mapped.saturating_sub(shrink_needed).max(1);
                let kept_segs = shrink_strictly_unheld_uniform_tail(
                    inbox,
                    candidate.scheduler,
                    candidate.region,
                    candidate.reserved,
                    info.seg_units,
                    info.mapped,
                    target_segs,
                    |achievable| info.safe_keep_owned(desired_keep_owned, achievable) < info.owned,
                )?;
                if kept_segs < info.mapped {
                    bounded_mapped = kept_segs;
                    shrank_mapped = true;
                }
            }

            let mut keep_owned = info.safe_keep_owned(desired_keep_owned, bounded_mapped);
            if keep_owned >= info.owned {
                if shrank_mapped {
                    restore_region_size(
                        inbox,
                        candidate.scheduler,
                        candidate.region,
                        info.mapped
                            .saturating_mul(info.seg_units)
                            .saturating_sub(candidate.reserved),
                    )?;
                }
                continue;
            }
            if !candidate.unsegmented {
                let (from, withdrawn) = withdraw_from(head, candidate.index, keep_owned as usize);
                if withdrawn.is_err() {
                    if shrank_mapped {
                        restore_region_size(
                            inbox,
                            candidate.scheduler,
                            candidate.region,
                            info.mapped
                                .saturating_mul(info.seg_units)
                                .saturating_sub(candidate.reserved),
                        )?;
                    }
                    continue;
                }
                let from_u32 = u32::try_from(from).unwrap_or(u32::MAX);
                keep_owned = info.safe_keep_owned(from_u32, bounded_mapped);
                if keep_owned >= info.owned {
                    if shrank_mapped {
                        restore_region_size(
                            inbox,
                            candidate.scheduler,
                            candidate.region,
                            info.mapped
                                .saturating_mul(info.seg_units)
                                .saturating_sub(candidate.reserved),
                        )?;
                    }
                    continue;
                }
            }

            let (_devices, pending) = binding.release_segments_bounded_deferred(
                background,
                &candidate.groups,
                candidate.region,
                keep_owned,
                bounded_mapped,
            )?;
            let released_segs = binding
                .dual_layout(&candidate.groups, candidate.region)?
                .map_or(0, |after| info.owned.saturating_sub(after.owned));
            binding.place_peers(head, Some(&candidate.groups))?;
            drop(held);
            pending.finish()?;
            let _ = platform::reclaim::flush(background);

            if released_segs > 0 {
                let released_units =
                    u64::from(released_segs).saturating_mul(u64::from(info.seg_units));
                let region_freed = released_units.saturating_mul(candidate.part_bytes);
                freed_bytes = freed_bytes.saturating_add(region_freed);
                for &(gpu, room, unit_bytes) in &rooms {
                    if let Some(&need) = unsatisfied.get(&gpu)
                        && room.shortfall(need) <= released_units.saturating_mul(unit_bytes)
                    {
                        unsatisfied.remove(&gpu);
                    }
                }
                tracing::info!(
                    region = candidate.region,
                    name = %candidate.name,
                    released_segs,
                    released_bytes = region_freed,
                    "voluntarily trimmed strictly-unheld predecessor KV tail for successor \
                     step-page pre-mapping"
                );
            }
            continue;
        }

        // Non-dual single-arena KV region: inspect and shrink strictly-empty tail segments only.
        let table = {
            let (open, opened) = session(head)?;
            region_segment_table(
                &open,
                &opened,
                binding,
                candidate.index,
                candidate.region,
                &candidate.groups,
            )?
        };
        if table.len() <= 1 {
            continue;
        }
        let mut needed_segs = 0usize;
        for &(gpu, room, unit_bytes) in &rooms {
            let Some(&need) = unsatisfied.get(&gpu) else {
                continue;
            };
            let shortfall = room.shortfall(need);
            if shortfall == 0 || unit_bytes == 0 {
                continue;
            }
            let mut covered = 0u64;
            let mut count = 0usize;
            for &(_, _, units) in table.iter().rev().take(table.len().saturating_sub(1)) {
                covered = covered.saturating_add(u64::from(units).saturating_mul(unit_bytes));
                count += 1;
                if covered >= shortfall {
                    break;
                }
            }
            needed_segs = needed_segs.max(count);
        }
        if needed_segs == 0 {
            continue;
        }

        let current_segs = table.len();
        let target_segs = current_segs.saturating_sub(needed_segs).max(1);
        let units_for = |segs: usize| -> u32 {
            table[segs - 1]
                .1
                .saturating_add(table[segs - 1].2)
                .saturating_sub(candidate.reserved)
        };
        let target_units = units_for(target_segs);
        let tail = inspect_tail_once(inbox, candidate.scheduler, candidate.region, target_units)?;
        if tail.pending_demand > 0 {
            continue;
        }
        let occupied_units = tail.reach.max(tail.running_reach);
        let occupied_segs = (1..=current_segs)
            .find(|&k| units_for(k) >= occupied_units)
            .unwrap_or(current_segs);
        let achievable_segs = target_segs.max(occupied_segs).max(1).min(current_segs);
        if achievable_segs >= current_segs {
            continue;
        }
        let achievable_units = units_for(achievable_segs);
        if achievable_segs == target_segs {
            if tail.past_running > 0
                || tail.past_unowned > 0
                || tail.reach > achievable_units
                || tail.running_reach > achievable_units
            {
                continue;
            }
        } else {
            let confirm = inspect_tail_once(
                inbox,
                candidate.scheduler,
                candidate.region,
                achievable_units,
            )?;
            if confirm.pending_demand > 0
                || confirm.past_running > 0
                || confirm.past_unowned > 0
                || confirm.reach > achievable_units
                || confirm.running_reach > achievable_units
            {
                continue;
            }
        }

        let (resize_tx, resize_rx) = crossbeam_channel::bounded(1);
        inbox
            .send(Message::Resize(
                candidate.region,
                achievable_units,
                resize_tx,
            ))
            .map_err(|_| stopped(candidate.scheduler))?;
        let reached = receive(resize_rx)?.ok_or_else(|| stopped(candidate.scheduler))?;
        let kept_segs = (achievable_segs..=current_segs)
            .find(|&k| units_for(k) >= reached)
            .unwrap_or(current_segs);
        if reached > achievable_units {
            restore_region_size(
                inbox,
                candidate.scheduler,
                candidate.region,
                units_for(kept_segs),
            )?;
        }
        if kept_segs >= current_segs {
            continue;
        }

        let (from, withdrawn) = withdraw_from(head, candidate.index, kept_segs);
        if withdrawn.is_err() || from >= current_segs {
            restore_region_size(
                inbox,
                candidate.scheduler,
                candidate.region,
                units_for(current_segs),
            )?;
            continue;
        }
        let released_units: u64 = table
            .iter()
            .skip(from)
            .map(|&(_, _, units)| u64::from(units))
            .sum();
        if released_units == 0 {
            continue;
        }
        let from_u32 = u32::try_from(from).unwrap_or(u32::MAX);
        let kept_u32 = u32::try_from(kept_segs).unwrap_or(u32::MAX);
        let (_devices, pending) = binding.release_segments_bounded_deferred(
            background,
            &candidate.groups,
            candidate.region,
            from_u32,
            kept_u32,
        )?;
        binding.place_peers(head, Some(&candidate.groups))?;
        drop(held);
        pending.finish()?;
        let _ = platform::reclaim::flush(background);

        let region_freed = released_units.saturating_mul(candidate.part_bytes);
        freed_bytes = freed_bytes.saturating_add(region_freed);
        for &(gpu, room, unit_bytes) in &rooms {
            if let Some(&need) = unsatisfied.get(&gpu)
                && room.shortfall(need) <= released_units.saturating_mul(unit_bytes)
            {
                unsatisfied.remove(&gpu);
            }
        }
        tracing::info!(
            region = candidate.region,
            name = %candidate.name,
            released_segs = current_segs.saturating_sub(from),
            released_bytes = region_freed,
            "voluntarily trimmed strictly-unheld predecessor KV tail for successor step-page \
             pre-mapping"
        );
    }

    let already_satisfied = freed_bytes == 0
        && !saw_live_room.is_empty()
        && saw_live_room
            .iter()
            .all(|gpu| !unsatisfied.contains_key(gpu));
    Ok(IdleTrimResult {
        freed_bytes,
        already_satisfied,
    })
}

/// Sends one `Message::InspectTail` query and awaits the scheduler's reply.
fn inspect_tail_once(
    inbox: &Sender<Message>,
    scheduler: usize,
    region: u8,
    target_units: u32,
) -> Result<crate::scheduler::TailState> {
    let (inspect_tx, inspect_rx) = crossbeam_channel::bounded(1);
    inbox
        .send(Message::InspectTail(region, target_units, inspect_tx))
        .map_err(|_| stopped(scheduler))?;
    receive(inspect_rx)?.ok_or_else(|| stopped(scheduler))
}

/// Sends `Message::Resize(region, units)` and awaits completion so no stale `hold_shrink` remains
/// after a concurrent allocation or refused withdrawal.
fn restore_region_size(
    inbox: &Sender<Message>,
    scheduler: usize,
    region: u8,
    units: u32,
) -> Result<()> {
    let (resize_tx, resize_rx) = crossbeam_channel::bounded(1);
    inbox
        .send(Message::Resize(region, units, resize_tx))
        .map_err(|_| stopped(scheduler))?;
    let _ = receive(resize_rx)?.ok_or_else(|| stopped(scheduler))?;
    Ok(())
}

/// Shrinks a uniform-segment region (`seg_units` per segment) toward `target_segs` ONLY across
/// tail segments proven strictly empty (`pending_demand == 0`, `past_running == 0`,
/// `past_unowned == 0`, `reach <= achievable_units`, `running_reach <= achievable_units`) and
/// eligible for physical release (`can_release(achievable_segs)`). Returns the resulting mapped
/// segment count (`current_segs` when nothing was shrunk).
#[expect(
    clippy::too_many_arguments,
    reason = "internal helper separating uniform-segment tail inspection from dual-arena release"
)]
fn shrink_strictly_unheld_uniform_tail(
    inbox: &Sender<Message>,
    scheduler: usize,
    region: u8,
    reserved: u32,
    seg_units: u32,
    current_segs: u32,
    target_segs: u32,
    can_release: impl Fn(u32) -> bool,
) -> Result<u32> {
    if seg_units == 0 || target_segs >= current_segs {
        return Ok(current_segs);
    }
    let target_units = target_segs
        .saturating_mul(seg_units)
        .saturating_sub(reserved);
    let tail = inspect_tail_once(inbox, scheduler, region, target_units)?;
    if tail.pending_demand > 0 {
        return Ok(current_segs);
    }
    let occupied_segs = reserved
        .saturating_add(tail.reach.max(tail.running_reach))
        .div_ceil(seg_units);
    let achievable_segs = target_segs.max(occupied_segs).max(1).min(current_segs);
    if achievable_segs >= current_segs || !can_release(achievable_segs) {
        return Ok(current_segs);
    }
    let achievable_units = achievable_segs
        .saturating_mul(seg_units)
        .saturating_sub(reserved);
    if achievable_segs == target_segs {
        if tail.past_running > 0
            || tail.past_unowned > 0
            || tail.reach > achievable_units
            || tail.running_reach > achievable_units
        {
            return Ok(current_segs);
        }
    } else {
        let confirm = inspect_tail_once(inbox, scheduler, region, achievable_units)?;
        if confirm.pending_demand > 0
            || confirm.past_running > 0
            || confirm.past_unowned > 0
            || confirm.reach > achievable_units
            || confirm.running_reach > achievable_units
        {
            return Ok(current_segs);
        }
    }

    let (resize_tx, resize_rx) = crossbeam_channel::bounded(1);
    inbox
        .send(Message::Resize(region, achievable_units, resize_tx))
        .map_err(|_| stopped(scheduler))?;
    let reached = receive(resize_rx)?.ok_or_else(|| stopped(scheduler))?;
    let kept_segs = reserved
        .saturating_add(reached)
        .div_ceil(seg_units)
        .max(achievable_segs)
        .min(current_segs);
    if reached > achievable_units {
        restore_region_size(
            inbox,
            scheduler,
            region,
            kept_segs.saturating_mul(seg_units).saturating_sub(reserved),
        )?;
    }
    Ok(kept_segs)
}

/// Queries live in-process predecessor schedulers of the newest serving predecessor epoch for
/// their total active (running + waiting) request count.
fn predecessor_active_requests() -> usize {
    let predecessors = crate::process::control::host::latest_predecessor_schedulers();
    let mut replies = Vec::with_capacity(predecessors.len());
    for inbox in predecessors {
        let (tx, rx) = crossbeam_channel::bounded(1);
        if inbox.send(Message::ActiveRequests(tx)).is_ok() {
            replies.push(rx);
        }
    }
    replies
        .into_iter()
        .filter_map(|rx| rx.recv().ok())
        .fold(0usize, usize::saturating_add)
}

/// Computes, for each worker group whose leading mapped step-page slots fall short of
/// `target_requests`, the ascending list of unmapped leading chunk indices needed to back
/// `target_requests` slots (skipping groups that already back them or use unchunked step pages).
fn premap_step_chunks_plan(
    head: &StorageClient,
    binding: &WeightBinding,
    target_requests: usize,
) -> Result<Vec<(GroupId, Vec<u32>)>> {
    let needed_slots = u32::try_from(target_requests).unwrap_or(u32::MAX);
    let (open, _) = session(head)?;
    let mut plan = Vec::new();
    for group in &open.groups {
        let chunks = binding.step_chunks(&[group.id])?;
        if chunks.slots_per_chunk == 0 {
            continue;
        }
        if chunks.leading_slots() >= needed_slots {
            continue;
        }
        let target_chunks = needed_slots
            .div_ceil(chunks.slots_per_chunk)
            .min(chunks.total);
        let missing: Vec<u32> = (0..target_chunks)
            .filter(|chunk| !chunks.mapped.contains(chunk))
            .collect();
        if !missing.is_empty() {
            plan.push((group.id, missing));
        }
    }
    Ok(plan)
}

/// Unshared target `kv_rw` dual-arena descriptor collected during [`resize_unshared_initial`].
struct UnsharedDualRw {
    scheduler: usize,
    rw_num: u8,
    reserved: u32,
    max_served: u32,
    part_bytes: u64,
    groups: Vec<GroupId>,
}

/// Resizes each unshared device KV region owned solely by `epoch` to its already-granted initial
/// segments (leaving any region shared with the serving predecessor untouched until promotion) and
/// returns `(unshared_dual_rw, deployment, has_unshared_kv)`.
fn resize_unshared_initial(
    schedulers: &[Sender<Message>],
    head: &StorageClient,
    binding: &WeightBinding,
    epoch: u64,
) -> Result<(Vec<UnsharedDualRw>, String, bool)> {
    let (mut targets, unshared_dual_rw, unshared_dual_ro, deployment, has_unshared_kv) = {
        let (open, opened) = session(head)?;
        let targets: Vec<(usize, u8, u32)> = (0..schedulers.len())
            .flat_map(|scheduler| {
                unshared_kv_units(&open, &opened, scheduler, epoch)
                    .into_iter()
                    .map(move |(region, units)| (scheduler, region, units))
            })
            .collect();
        let mut unshared_dual_rw = Vec::new();
        let mut unshared_dual_ro = Vec::new();
        for (scheduler, rw_num, ro_num, groups) in dual_pairs(&open, &opened) {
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
                unshared_dual_rw.push(UnsharedDualRw {
                    scheduler,
                    rw_num,
                    reserved: stated.reserved,
                    max_served,
                    part_bytes: stated.part_bytes,
                    groups: groups.clone(),
                });
            }
            if let Ok(ro_idx) = index_of(&opened, ro_num)
                && let Some(ro_stated) = open.regions.get(ro_idx)
            {
                let ro_numbered = ro_stated.limit.saturating_sub(ro_stated.reserved);
                let ro_max = ro_stated.units.min(ro_numbered);
                let ro_granted = ro_max.min(mapped_units(
                    ro_stated.reserved,
                    opened.segments.get(ro_idx),
                ));
                let max_dual = max_served.min(ro_max);
                unshared_dual_ro.push((scheduler, rw_num, ro_num, ro_granted, max_dual, groups));
            }
        }
        let dual_mutable = dual_mutable_regions(&open);
        let mut ro_kv = kv_regions(&open)
            .into_iter()
            .filter(|index| !dual_mutable.contains(index))
            .peekable();
        // Seed whenever at least one read-only/unsplit device KV region holds no segments from a
        // predecessor epoch (covers both full cross-layout switches like `TP4 <-> TP2`/`EP4`/`TP8`
        // and DP scale-outs where newly added replicas open fresh arenas beside shared ones; pure
        // same-layout epochs inherit every `ro_kv` region and skip seeding immediately).
        let has_unshared_kv = ro_kv.peek().is_some()
            && ro_kv.any(|index| {
                !opened
                    .segments
                    .get(index)
                    .is_some_and(|segs| segs.iter().any(|(seg, ..)| seg.epoch != epoch))
            });
        (
            targets,
            unshared_dual_rw,
            unshared_dual_ro,
            head.deployment().to_owned(),
            has_unshared_kv,
        )
    };
    let held = binding.restructuring();
    for region in &unshared_dual_rw {
        if let Some((_, rw_units, _, _)) = binding.dual_pool_units(&region.groups, region.rw_num)? {
            let units = rw_units.min(region.max_served);
            if units > 0 {
                targets.push((region.scheduler, region.rw_num, units));
            }
        }
    }
    for (scheduler, rw_num, ro_num, ro_granted, max_dual, groups) in unshared_dual_ro {
        let Ok(pair) = dual_pair_state(head, rw_num, ro_num) else {
            continue;
        };
        if pair.ro_sessions != 1 {
            continue;
        }
        if let Some(pool) = binding.dual_pool_units_versioned(&groups, rw_num)? {
            let ro_floor = if pool.ro_units > 0 && max_dual > pool.seg_units {
                pool.seg_units
            } else {
                0
            };
            let rw_target = pool.rw_units.min(max_dual.saturating_sub(ro_floor));
            let ro_target = pool
                .ro_units
                .min(ro_granted)
                .min(max_dual.saturating_sub(rw_target));
            if pair.ro_active > ro_target {
                if let Some(existing) = targets
                    .iter_mut()
                    .find(|(s, r, _)| *s == scheduler && *r == ro_num)
                {
                    existing.2 = existing.2.min(ro_target);
                } else {
                    targets.push((scheduler, ro_num, ro_target));
                }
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
    drop(held);
    reached(resizes)?;
    Ok((unshared_dual_rw, deployment, has_unshared_kv))
}

/// Computes the exact deduplicated byte footprint of `pinned` shared prefixes per unshared target
/// `(scheduler, rw_num)` region from the target session's class block layouts.
fn pinned_bytes_by_region(
    head: &StorageClient,
    pinned: &[PinnedSharedPrefix],
    unshared_dual_rw: &[UnsharedDualRw],
) -> Result<BTreeMap<(usize, u8), u64>> {
    let mut totals = BTreeMap::new();
    if pinned.is_empty() || unshared_dual_rw.is_empty() {
        return Ok(totals);
    }
    let (open, opened) = session(head)?;
    let unshared_set: BTreeSet<(usize, u8)> = unshared_dual_rw
        .iter()
        .map(|r| (r.scheduler, r.rw_num))
        .collect();
    let class_bytes: Vec<u64> = open
        .classes
        .iter()
        .map(|c| {
            c.pages
                .iter()
                .map(|&(bytes, _)| bytes)
                .fold(0u64, u64::saturating_add)
        })
        .collect();

    for group in &open.groups {
        for prefix in pinned {
            for &(class, _, count) in &prefix.tables {
                let bytes = u64::from(count)
                    .saturating_mul(class_bytes.get(usize::from(class)).copied().unwrap_or(0));
                if bytes == 0 {
                    continue;
                }
                let Some(region_idx) = group
                    .regions
                    .get(usize::from(class))
                    .and_then(|r| r.first())
                    .copied()
                else {
                    continue;
                };
                let Some(&(rw_num, _)) = opened.regions.get(usize::from(region_idx)) else {
                    continue;
                };
                let Ok(scheduler) = scheduler_of(&open, &opened, rw_num) else {
                    continue;
                };
                if unshared_set.contains(&(scheduler, rw_num)) {
                    let entry = totals.entry((scheduler, rw_num)).or_insert(0u64);
                    *entry = entry.saturating_add(bytes);
                }
            }
        }
    }
    Ok(totals)
}

/// Grows one region from `initial_owned` toward `target_owned`: sets demand to `target_owned`,
/// attempts `target_owned` directly in one call, and only bisects `(cur_owned, failed_to - 1)` on
/// capacity refusal while rolling back any asymmetric partial rank allocation cleanly before each
/// retry (zero hardcoded batch constants). Always resets demand back to the actual achieved
/// `cur_owned` if the full `target_owned` was not reached (capacity ceiling, `should_stop()` early
/// exit, or rollback failure).
fn grow_region_to_target(
    initial_owned: u32,
    initial_mapped: u32,
    target_owned: u32,
    should_stop: impl Fn() -> bool,
    mut set_demand: impl FnMut(u32) -> Result<()>,
    mut try_create: impl FnMut(u32) -> Result<Option<(u32, u32)>>,
    mut rollback: impl FnMut(u32, u32) -> Result<()>,
) -> Result<u32> {
    let mut cur_owned = initial_owned;
    let mut cur_mapped = initial_mapped;
    if target_owned <= cur_owned || should_stop() {
        return Ok(cur_owned);
    }

    set_demand(target_owned)?;
    let outcome: Result<u32> = (|| {
        match try_create(target_owned) {
            Ok(updated) => {
                if let Some((owned, _)) = updated {
                    cur_owned = owned.max(cur_owned);
                    return Ok(cur_owned);
                }
                cur_owned = target_owned;
                return Ok(cur_owned);
            }
            Err(_) => {
                rollback(cur_owned, cur_mapped)?;
            }
        }

        let mut lo = cur_owned;
        let mut hi = target_owned.saturating_sub(1);
        while lo < hi && !should_stop() {
            let mid = lo + (hi - lo).div_ceil(2);
            match try_create(mid) {
                Ok(updated) => {
                    let (next_owned, next_mapped) = updated.unwrap_or((mid, cur_mapped));
                    if next_owned <= cur_owned {
                        break;
                    }
                    cur_owned = next_owned;
                    cur_mapped = next_mapped;
                    lo = cur_owned;
                }
                Err(_) => {
                    rollback(cur_owned, cur_mapped)?;
                    hi = mid.saturating_sub(1);
                }
            }
        }
        Ok(cur_owned)
    })();

    match outcome {
        Ok(final_owned) => {
            if final_owned < target_owned {
                set_demand(final_owned)?;
            }
            Ok(final_owned)
        }
        Err(error) => {
            let _ = set_demand(cur_owned);
            Err(error)
        }
    }
}

/// Concurrently grows every unshared `kv_rw` region in `unshared_dual_rw` whose current owned
/// capacity falls below `required_bytes[(scheduler, rw_num)]`, then runs `place_peers` and sends
/// `Message::Resize` to each grown scheduler.
fn grow_dual_rw_regions(
    background: &Background,
    schedulers: &[Sender<Message>],
    head: &StorageClient,
    binding: &WeightBinding,
    unshared_dual_rw: &[UnsharedDualRw],
    required_bytes: &BTreeMap<(usize, u8), u64>,
    purpose: &'static str,
) -> Result<()> {
    struct GrowPlan<'a> {
        region: &'a UnsharedDualRw,
        required: u64,
    }

    let mut plans = Vec::new();
    for region in unshared_dual_rw {
        let Some(&required) = required_bytes.get(&(region.scheduler, region.rw_num)) else {
            continue;
        };
        if required == 0 || region.part_bytes == 0 {
            continue;
        }
        plans.push(GrowPlan { region, required });
    }
    if plans.is_empty() || crate::process::control::host::epoch_shutting_down() {
        return Ok(());
    }

    // Grow each independent worker-group's unshared `kv_rw` under only its own per-group
    // structural lock (`restructuring_groups`), releasing the lock before waiting on scheduler
    // `Resize` replies.
    let slot_ctx = crate::process::control::host::EpochContext::current();
    let outcomes: Vec<Result<Option<(&UnsharedDualRw, u32)>>> = std::thread::scope(|scope| {
        let handles: Vec<_> = plans
            .into_iter()
            .map(|plan| {
                let slot_ctx = slot_ctx.clone();
                background.spawn_in(
                    scope,
                    move |background| -> Result<Option<(&UnsharedDualRw, u32)>> {
                        let _ctx = slot_ctx.enter();
                        let region = plan.region;
                        let rw_num = region.rw_num;
                        let groups = &region.groups;
                        let _held = binding.restructuring_groups(groups);

                        let Some(info) = binding.dual_layout(groups, rw_num)? else {
                            return Ok(None);
                        };
                        let seg_bytes = u64::from(info.seg_units).saturating_mul(region.part_bytes);
                        if info.seg_units == 0 || seg_bytes == 0 {
                            return Ok(None);
                        }
                        let cur_usable_units = info
                            .owned
                            .saturating_mul(info.seg_units)
                            .saturating_sub(region.reserved);
                        let cur_capacity =
                            u64::from(cur_usable_units).saturating_mul(region.part_bytes);
                        let deficit_bytes = plan.required.saturating_sub(cur_capacity);
                        if deficit_bytes == 0 {
                            return Ok(None);
                        }
                        let max_segs =
                            region.max_served.saturating_add(region.reserved) / info.seg_units;
                        let needed_units = u32::try_from(plan.required.div_ceil(region.part_bytes))
                            .unwrap_or(u32::MAX);
                        let needed_total = needed_units
                            .saturating_add(region.reserved)
                            .div_ceil(info.seg_units);
                        // For pre-promote `precopy` sizing, reserve the verified `DualExpandPolicy`
                        // writable high-water cushion (`rw_headroom_units(0, 1) + 2` VMM quanta
                        // from `spec_rw_high_units`) above the exact pre-copied footprint so active
                        // continuing decode requests and immediate post-promote handoffs do not hit
                        // `shortage` before post-switch `grow_round` reclaims the predecessor's GPU
                        // quota (`grow_region_to_target` bisects cleanly when coexistence quota is
                        // tighter).
                        let headroom_segs = if purpose == "precopy" {
                            hlse_core::dual_pool::expand::rw_headroom_units(0, 1).saturating_add(2)
                        } else {
                            0
                        };
                        let target_owned = needed_total.saturating_add(headroom_segs).min(max_segs);
                        if target_owned <= info.owned {
                            return Ok(None);
                        }
                        tracing::info!(
                            purpose,
                            region = rw_num,
                            required_bytes = plan.required,
                            deficit_bytes,
                            initial_owned = info.owned,
                            target_owned,
                            "growing unshared cross-layout kv_rw"
                        );

                        let final_owned = grow_region_to_target(
                            info.owned,
                            info.mapped,
                            target_owned,
                            crate::process::control::host::epoch_shutting_down,
                            |demand| {
                                binding
                                    .set_dual_rw_demand(groups, rw_num, demand)
                                    .map_err(anyhow::Error::from)
                            },
                            |next_to| {
                                binding.create_segments(
                                    background,
                                    groups,
                                    rw_num,
                                    Some(next_to),
                                )?;
                                Ok(binding
                                    .dual_layout(groups, rw_num)?
                                    .map(|updated| (updated.owned, updated.mapped)))
                            },
                            |cur_owned, cur_mapped| {
                                tracing::info!(
                                    purpose,
                                    region = rw_num,
                                    cur_owned,
                                    target_owned,
                                    deficit_bytes,
                                    "rolling back partial kv_rw grow after capacity refusal before \
                                     bisecting"
                                );
                                binding
                                    .release_segments_bounded(
                                        background, groups, rw_num, cur_owned, cur_mapped,
                                    )
                                    .map(|_| ())
                                    .map_err(|rollback_error| {
                                        tracing::error!(
                                            purpose,
                                            region = rw_num,
                                            cur_owned,
                                            cur_mapped,
                                            rollback_error = %format!("{rollback_error:#}"),
                                            "kv_rw rollback failed after capacity refusal; \
                                             rank segment tables may be asymmetric"
                                        );
                                        anyhow::Error::from(rollback_error)
                                    })
                            },
                        )?;
                        if final_owned > info.owned {
                            if let Some(updated) = binding.dual_layout(groups, rw_num)?
                                && updated.parked_owned > 0
                            {
                                let _ = binding.map_free_segments(
                                    background,
                                    groups,
                                    rw_num,
                                    updated.parked_owned,
                                )?;
                            }
                            binding.place_peers(head, Some(groups))?;
                            let units = binding
                                .dual_pool_units(groups, rw_num)?
                                .map(|(_, rw_units, _, _)| rw_units.min(region.max_served));
                            return Ok(units.map(|u| (region, u)));
                        }
                        Ok(None)
                    },
                )
            })
            .collect();
        handles
            .into_iter()
            .map(|h| {
                h.join()
                    .map_err(|_| anyhow::anyhow!("concurrent kv_rw grow thread panicked"))?
            })
            .collect()
    });

    let mut grow_resizes = Vec::new();
    for outcome in outcomes {
        let Some((region, units)) = outcome? else {
            continue;
        };
        let inbox = schedulers
            .get(region.scheduler)
            .ok_or_else(|| stopped(region.scheduler))?;
        let (reply, replied) = crossbeam_channel::bounded(1);
        inbox
            .send(Message::Resize(region.rw_num, units, reply))
            .map_err(|_| stopped(region.scheduler))?;
        grow_resizes.push((region.scheduler, region.rw_num, replied));
    }
    reached(grow_resizes)?;
    Ok(())
}

/// Scales observed per-owner unseeded KV demand (`unseeded_bytes` across `observed_owners` local
/// precopied owners) proportionally to `expected_requests` when remote-host predecessor replicas
/// will also hand off active requests to this scheduler at cutover (e.g. 2-host `DP8 -> TP8`),
/// while keeping deduplicated shared-prefix bytes (`seeded_bytes`) counted once.
fn scale_precopy_demand(
    seeded_bytes: u64,
    unseeded_bytes: u64,
    observed_owners: usize,
    expected_requests: usize,
) -> u64 {
    let scaled_unseeded = if observed_owners > 0 && expected_requests > observed_owners {
        u64::try_from(
            u128::from(unseeded_bytes)
                .saturating_mul(u128::from(expected_requests as u64))
                .div_ceil(u128::from(observed_owners as u64)),
        )
        .unwrap_or(u64::MAX)
    } else {
        unseeded_bytes
    };
    seeded_bytes.saturating_add(scaled_unseeded)
}

/// Grows unshared target arenas to cover the assigned sources (proportionally scaled to
/// `expected_active_per_scheduler` when cluster-wide predecessor concurrency exceeds local
/// pre-copy sources) and returns the subset held after all local schedulers finish pre-copying.
fn precopy_beside(
    background: &Background,
    schedulers: &[Sender<Message>],
    head: &StorageClient,
    binding: &WeightBinding,
    unshared_dual_rw: &[UnsharedDualRw],
    seeded_bytes: &BTreeMap<(usize, u8), u64>,
    expected_active_per_scheduler: usize,
) -> Result<Vec<proto::request::wire::PrecopySource>> {
    if !unshared_dual_rw.is_empty() {
        let mut demand_replies = Vec::new();
        let mut queried = BTreeSet::new();
        for region in unshared_dual_rw {
            if queried.insert(region.scheduler) {
                let inbox = schedulers
                    .get(region.scheduler)
                    .ok_or_else(|| stopped(region.scheduler))?;
                let (reply, replied) = crossbeam_channel::bounded(1);
                inbox
                    .send(Message::PrecopyDemand(reply))
                    .map_err(|_| stopped(region.scheduler))?;
                demand_replies.push((region.scheduler, replied));
            }
        }
        let mut required = BTreeMap::new();
        for (scheduler, replied) in demand_replies {
            let demand = receive(replied)?.ok_or_else(|| stopped(scheduler))?;
            for (region, bytes) in demand.regions {
                if bytes > 0 {
                    let key = (scheduler, region);
                    let held = seeded_bytes.get(&key).copied().unwrap_or(0);
                    let scaled = scale_precopy_demand(
                        held,
                        bytes,
                        demand.owners,
                        expected_active_per_scheduler,
                    );
                    let total = required.entry(key).or_insert(0u64);
                    *total = (*total).max(scaled);
                }
            }
        }
        if !required.is_empty() {
            grow_dual_rw_regions(
                background,
                schedulers,
                head,
                binding,
                unshared_dual_rw,
                &required,
                "precopy",
            )?;
        }
    }

    Ok(ask(schedulers, Message::Precopy)?
        .into_iter()
        .flatten()
        .collect())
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
    background: &Background,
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

    // The resizes and the growth read the dual arenas' agreed state; the structural lock is let go
    // before the wait for the regions to reach their sizes, which lasts until requests free pages.
    let held = binding.restructuring();
    if !readied {
        let began = Instant::now();
        binding
            .restore_graphs()
            .context("restoring the promoted engine's graph pools")?;
        opening.restore_ms = elapsed_ms(began);

        let began = Instant::now();
        binding
            .reserve_serving(background)
            .context("reserving what the ranks hold in their devices' quotas")?;
        opening.reserve_ms = elapsed_ms(began);

        // Ensure every base-VA device KV region (`VA_ARENA_BASE + 0`, including production
        // `kv_ro` / single-arena `kv` with `reserved == 0`) and any `reserved > 0` region maps
        // its leading segment(s) BEFORE `grow_step_pages` can consume remaining GPU quota.
        let mut blocked_grants = BTreeSet::new();
        restore_reserved_segments(background, head, binding, None, &mut blocked_grants, true)
            .context("restoring the promoted engine's reserved leading segments")?;

        binding
            .grow_step_pages(background)
            .context("pre-mapping the promoted engine's step pages")?;
    } else {
        let mut blocked_grants = BTreeSet::new();
        restore_reserved_segments(background, head, binding, None, &mut blocked_grants, true)
            .context("restoring the promoted engine's reserved leading segments")?;
    }

    let began = Instant::now();
    let (resizing, wait_before_resume) = ask_resizes(background, schedulers, head, binding)
        .context("resizing the promoted engine's regions")?;
    opening.resize_ms = elapsed_ms(began);

    // An engine that was not readied states its growth outstanding before it admits, so the
    // first request it admits finds it; a readied start stated it before it parked.
    if !readied {
        let began = Instant::now();
        state_growth(schedulers, head, binding, false)
            .context("stating the promoted engine's growth outstanding")?;
        opening.growth_ms = elapsed_ms(began);
    }
    drop(held);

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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grow_region_to_target_uses_single_shot_when_fitting_and_bisects_cleanly_on_refusal() {
        // Case 1: full target fits in a single `create_segments` call (0 rollbacks, demand stays at 20).
        let mut attempts = Vec::new();
        let mut demands = Vec::new();
        let mut rollbacks = 0usize;
        let final_owned = grow_region_to_target(
            6,
            6,
            20,
            || false,
            |d| {
                demands.push(d);
                Ok(())
            },
            |to| {
                attempts.push(to);
                Ok(Some((to, to)))
            },
            |_, _| {
                rollbacks += 1;
                Ok(())
            },
        )
        .expect("single-shot grow");
        assert_eq!(final_owned, 20);
        assert_eq!(attempts, vec![20]);
        assert_eq!(demands, vec![20]);
        assert_eq!(rollbacks, 0);

        // Case 2: hard capacity ceiling at 13 segments (initial=6, target=30):
        // tries 30 (refused -> rollback), then bisects to exact ceiling 13 with O(log N) calls
        // and resets `rw_demand_segments` back from 30 to actual achieved 13.
        let mut bisect_attempts = Vec::new();
        let mut bisect_demands = Vec::new();
        let mut rollback_targets = Vec::new();
        let ceiling = 13_u32;
        let final_owned = grow_region_to_target(
            6,
            6,
            30,
            || false,
            |d| {
                bisect_demands.push(d);
                Ok(())
            },
            |to| {
                bisect_attempts.push(to);
                if to <= ceiling {
                    Ok(Some((to, to)))
                } else {
                    Err(anyhow::anyhow!("capacity refused at {to}"))
                }
            },
            |cur_owned, cur_mapped| {
                rollback_targets.push((cur_owned, cur_mapped));
                Ok(())
            },
        )
        .expect("bisect grow");
        assert_eq!(final_owned, ceiling);
        assert_eq!(
            bisect_demands,
            vec![30, ceiling],
            "unmet target demand must reset to achieved owned ceiling"
        );
        assert!(
            bisect_attempts.len() <= 7,
            "bisection must converge in O(log N) attempts, got {bisect_attempts:?}"
        );
        assert!(
            rollback_targets
                .iter()
                .all(|&(o, m)| o == m && o <= ceiling),
            "every refusal must roll back symmetrically to last committed owned/mapped"
        );

        // Case 3: `should_stop()` exits cleanly without issuing further growth retries AND resets
        // `rw_demand_segments` back to `initial_owned = 6`.
        let mut stop_calls = 0usize;
        let mut stop_demands = Vec::new();
        let stopped = std::cell::Cell::new(false);
        let final_owned = grow_region_to_target(
            6,
            6,
            30,
            || stopped.get(),
            |d| {
                stop_demands.push(d);
                Ok(())
            },
            |_| {
                stop_calls += 1;
                stopped.set(true);
                Err(anyhow::anyhow!("refused before abort"))
            },
            |_, _| Ok(()),
        )
        .expect("stopped cleanly");
        assert_eq!(final_owned, 6);
        assert_eq!(stop_calls, 1, "must not bisect once should_stop() is true");
        assert_eq!(
            stop_demands,
            vec![30, 6],
            "early shutdown abort must reset rw_demand_segments to actual owned"
        );
    }

    #[test]
    fn scale_precopy_demand_scales_unseeded_per_owner_bytes_without_multiplying_seeded_prefix() {
        let gib = 1u64 << 30;
        // 2-host DP8 -> TP8: 31 local precopied owners report 3.1 GiB unseeded delta beside
        // 1 GiB deduplicated shared prefix; cluster-wide active working set is 64 requests.
        // Shared prefix stays 1 GiB (not multiplied), while per-owner delta scales 64/31.
        let unseeded = 3_100_000_000u64;
        let scaled = scale_precopy_demand(gib, unseeded, 31, 64);
        assert_eq!(scaled, gib + 6_400_000_000);

        // Single-host switch where local precopy already sees all 64 owners: no scaling.
        assert_eq!(scale_precopy_demand(gib, unseeded, 64, 64), gib + unseeded);
        assert_eq!(scale_precopy_demand(gib, unseeded, 64, 32), gib + unseeded);

        // Zero observed owners: never divides by zero or inflates demand.
        assert_eq!(scale_precopy_demand(gib, unseeded, 0, 64), gib + unseeded);
    }
}
