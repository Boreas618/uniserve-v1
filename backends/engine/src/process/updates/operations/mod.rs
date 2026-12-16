//! The operator's operations inside an epoch (`docs/admin.md`): sleep and wake, the room the KV
//! cache makes in its devices' quotas, a cache flush, the commit of an expert redistribution, the
//! operations every rank runs beside the batches (LoRA adapters, the experts' copies:
//! [`on_ranks`]), and the scheduling limits.
//!
//! Each operation is a job: a function of the parts it reads, which returns once the operation
//! ended and touches nothing of the control thread's. One that changes what a batch reads does so
//! at a batch boundary of every scheduler ([`at_boundary`]): every scheduler is paused, the work
//! runs once none has a batch in flight, and every scheduler resumes, whatever the work did.
//! The control thread runs these jobs one at a time on its
//! operations thread, so two boundaries never interleave; the operations beside the batches run
//! on threads of their own.
//!
//! The schedulers are named by their inboxes, in the order of the session's schedulers
//! (`Open::schedulers`); the head is the engine's connection to its host's Storage Server, which
//! states each change of the KV planes' segments (`crate::process::binding`, "The KV planes'
//! memory"). A `Resume` ends a drain as well as a pause, so no job that pauses the schedulers runs
//! while the engine drains.
//!
//! Every operation acts on the ranks of the epoch's peers too, through the weight binding's
//! links (`crate::process::binding`, "Ranks on other hosts"): a peer runs each that reaches it on
//! its own binding ([`operator`]), and the scheduler node's pause orders a boundary operation
//! against the batches of every rank, a peer's included.

pub(crate) mod handover;
mod handover_steps;
pub(crate) mod reclaim;

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::executor::messages::{
    DataOperation, MainProcessResponseError, OperatedReply, RankOperation, RankReports,
};
use crate::executor::upstream::Operate;
use crate::process::topology::binding::WeightsUpdated;
use anyhow::{Context as _, Result, anyhow, bail};
use arc_swap::ArcSwap;
use crossbeam_channel::Sender;
use proto::config::Tuning;

use super::epoch::{self, ask, at_boundary, resume, stopped};
use super::generation::PeerModules;
use crate::process::sanitizer::SanitizerMember;
use crate::process::topology::binding::WeightBinding;
use crate::scheduler::{BoundMode, Bounded, Message};
use crate::storage::capacity::{Bound, Room};
use crate::storage::client::StorageClient;
use crate::worker::Worker;
use platform::Background;

/// Puts the engine to sleep (`asleep = true`, `docs/admin.md`, Operations): every scheduler drains
/// at once with its device memory given back, as a drain to another layout does (token requests
/// leave as migratable and are computed again, video requests at the denoising step boundary their
/// calls in flight end at with their trajectories stored, and one whose steps are all scheduled
/// runs to its end), the head withdraws every segment of the KV planes, and the ranks release them
/// and suspend their graph pools. The drained schedulers form no batch until [`wake`].
///
/// # Errors
///
/// A scheduler that stopped, the Storage Server's refusal of a withdrawal, or a rank's failure;
/// [`wake`] undoes what was done.
pub(crate) fn sleep(
    background: &Background,
    schedulers: &[Sender<Message>],
    head: &StorageClient,
    binding: &WeightBinding,
) -> Result<()> {
    let drained = epoch::drain(schedulers, Some(Instant::now()), true, false)?;
    for (index, replied) in drained.into_iter().enumerate() {
        epoch::receive(replied)?.ok_or_else(|| stopped(index))?;
    }

    // The drain above waits on requests without the structural lock; the withdrawals and the
    // release of every segment run under it.
    let _held = binding.restructuring();

    // Every segment of every device region of the KV planes leaves its
    // space's quota before any rank releases it: a segment the quota still held would be given
    // to a region with no memory behind it.
    let regions = epoch::kv_regions(&epoch::session(head)?.0);
    for index in regions {
        let (_, withdrawn) = epoch::withdraw_from(head, index, 0);
        withdrawn.context("withdrawing the KV cache's segments for the sleep")?;
    }
    binding.sleep(background)?;
    binding.place_peers(head, None)?;
    Ok(())
}

/// Wakes the engine from [`sleep`] (`asleep = false`, `docs/admin.md`, Operations): the ranks
/// restore their graph pools, then create the segments of their KV planes their quotas hold beside
/// what they reserve, their warm processes included, as a grow does ([`epoch::create_fitting`]),
/// the head grants them, every scheduler grows its device regions back into them, and admits again.
/// Returns each device region's number with the units it reached.
///
/// # Errors
///
/// A rank's failure, the Storage Server's refusal of a grant, or a scheduler that stopped.
pub(crate) fn wake(
    background: &Background,
    schedulers: &[Sender<Message>],
    head: &StorageClient,
    binding: &WeightBinding,
) -> Result<Vec<(u8, u32)>> {
    binding
        .restore_graphs()
        .context("restoring the graph pools")?;
    let (resizing, _) = {
        let _held = binding.restructuring();
        epoch::create_fitting(background, head, binding, None, None)?;
        epoch::ask_resizes(background, schedulers, head, binding)?
    };

    // The regions are grown first (awaiting scheduler replies strictly outside `restructuring`),
    // so the first request admitted finds its units.
    let reached = epoch::reached(resizing)?;
    resume(schedulers);
    Ok(reached)
}

/// Gives back this epoch's own KV cache tail until every device `devices` names (by GPU UUID)
/// has room under `bound` for the bytes there: in its quota for what a kernel generation of the
/// epoch maps of its own (its shapes' step pages and regions) before it raises the quota for
/// them, or among the device's free bytes for what the epoch's sanitizer books outside every
/// quota to verify that generation (`Bound::Device`). No other epoch of the deployment holds
/// room for that storage, and the epoch's KV cache fills its quota.
///
/// Each device's shortfall is read from the Storage Server's ledger (its [`Room`]) and given
/// back by the epoch's own pass ([`reclaim::reclaim_own`]) while the schedulers serve: the tail
/// past every running request's pages, its cached blocks that no request holds stored to the
/// host first, and then the tail running requests hold, whose requests give way to the host
/// until the update ends, through the same event-driven wait a Storage Server demand uses. A
/// region spanning several devices gives back on each of them, so a later device may already
/// have its room.
///
/// # Errors
///
/// The exact bytes a device still lacks once the epoch gave back all it could (`missing - freed`);
/// the additional host bytes the smallest releasable tail's blocks need when the host cannot keep
/// them; a failed release.
pub(crate) fn make_own_room(
    background: &Background,
    schedulers: &[Sender<Message>],
    head: &StorageClient,
    binding: &WeightBinding,
    (switch_host, config): (
        &std::sync::Mutex<reclaim::ReclaimState>,
        &proto::config::EngineConfig,
    ),
    devices: &BTreeMap<[u8; 16], u64>,
    bound: Bound,
) -> Result<()> {
    for (&gpu, &needed) in devices {
        let Some(room) = room_on(head, binding, gpu)? else {
            continue;
        };
        let missing = room.shortfall_under(needed, bound);
        if missing == 0 {
            continue;
        }
        let reclaimed = reclaim::reclaim_own(
            background,
            schedulers,
            head,
            binding,
            (switch_host, config),
            (gpu, missing),
        )?;
        let Some(room) = room_on(head, binding, gpu)? else {
            continue;
        };
        let missing = room.shortfall_under(needed, bound);
        if missing > 0 {
            bail!(
                "the epoch's KV cache gave back {} bytes of device {}, which still lacks {missing} \
                 of the {needed} bytes the generation takes there: the requests holding the rest \
                 of its tail did not give way",
                reclaimed.bytes(),
                platform::DeviceUuid(gpu)
            );
        }
    }
    Ok(())
}

/// The room of device `gpu` in this epoch's quota ([`Room`]), read with the KV region that
/// places pages there; `None` for a device no KV region of the epoch places pages on.
fn room_on(head: &StorageClient, binding: &WeightBinding, gpu: [u8; 16]) -> Result<Option<Room>> {
    let (open, opened) = epoch::session(head)?;
    for index in epoch::kv_regions(&open) {
        let Some(&(number, _)) = opened.regions.get(index) else {
            continue;
        };
        let groups = epoch::groups_of(&open, index);
        if let Some((_, room, _)) = binding
            .device_rooms(&groups, number)?
            .into_iter()
            .find(|(uuid, _, _)| *uuid == gpu)
        {
            return Ok(Some(room));
        }
    }
    Ok(None)
}

/// Orders KV regions for [`shrink_for_limits`]: immutable/segmented regions (`kv_ro` and
/// single-arena caches) strictly precede epoch-private writable dual-arena halves (`kv_rw`),
/// preserving `NoReclaimRwBeforeRoReleasable` and `NoStarveWriteArena` so writable decode arenas
/// are never bounded while `kv_ro` alone can cover the requested device headroom.
pub(super) fn order_shrink_regions(
    mut regions: Vec<usize>,
    dual_mutable: &std::collections::BTreeSet<usize>,
) -> Vec<usize> {
    regions.sort_by_key(|index| (dual_mutable.contains(index), *index));
    regions
}

/// Selects the `Message::Bound` mode for one region in [`shrink_for_limits`].
///
/// Immutable dual-arena `kv_ro` holds only published blocks that [`BoundMode::Compact`] actively
/// relocates below `kept` without preempting running requests, avoiding multi-minute passive
/// [`BoundMode::Wait`] stalls while settling `Bounded::Held` immediately when the active working
/// set exceeds `kept` (so wave-splitting callers such as EPLB can halve the wave right away).
pub(super) const fn shrink_bound_mode(demote: bool, dual_immutable: bool) -> BoundMode {
    if demote {
        BoundMode::Yield
    } else if dual_immutable {
        BoundMode::Compact
    } else {
        BoundMode::Wait
    }
}

/// Computes the lowest tail segment index `first` (`1..=table.len()`) to release from one KV
/// region so every device in `rooms` satisfies `room.holds(needed(gpu), already + released)`
/// when possible, or `1` when even releasing every segment past segment 0 leaves a deficit (so
/// its freed bytes still accumulate toward multi-region feasibility across the same GPU).
pub(super) fn plan_region_shrink_first(
    table: &storage::runtime::Segments,
    rooms: &[([u8; 16], Room, u64)],
    freed_by_gpu: &BTreeMap<[u8; 16], u64>,
    needed: &impl Fn(&[u8; 16]) -> u64,
) -> Option<usize> {
    let leaves_room = |first: usize| {
        let units: u64 = table
            .iter()
            .skip(first)
            .map(|&(_, _, units)| u64::from(units))
            .sum();
        rooms.iter().all(|(gpu, room, unit_bytes)| {
            let already = freed_by_gpu.get(gpu).copied().unwrap_or(0);
            let total_freed = already.saturating_add(units.saturating_mul(*unit_bytes));
            room.holds(needed(gpu), total_freed)
        })
    };
    let held = table.len();
    let first = (1..=held.max(1))
        .rev()
        .find(|first| leaves_room(*first))
        .unwrap_or(1);
    (first < held).then_some(first)
}

/// Gives back tail segments of every KV plane whose device needs room for `devices` — each GPU's
/// additional bytes above what it holds now, or bytes its new limit removes — so the cache fits
/// within its quota alongside them. The requests holding the tail run on (`demote` false), or give
/// way at once with their KV kept in the host tier (`demote` true), within `wait` per region;
/// immutable dual-arena `kv_ro` regions are always planned and compacted before writable `kv_rw`
/// regions.
///
/// # Errors
///
/// When even a release of every segment past the first leaves a device too little room, with
/// nothing changed; a region whose pages still reach past what its release keeps once `wait`
/// passed, one whose bound a drain ended, or, with `demote`, one whose requests past the bound
/// the host tier cannot keep; a scheduler that stopped, the Storage Server's refusal, or a rank's
/// failure.
pub(crate) fn shrink_for_limits(
    background: &Background,
    schedulers: &[Sender<Message>],
    head: &StorageClient,
    binding: &WeightBinding,
    devices: &BTreeMap<[u8; 16], u64>,
    demote: bool,
    wait: Duration,
) -> Result<()> {
    let needed = |gpu: &[u8; 16]| devices.get(gpu).copied().unwrap_or(0);
    let mut pending_releases = crate::process::topology::binding::PendingSegmentReleases::empty();
    let release_outcome: Result<()> = (|| {
        // The plan and each release are made from the tables and dual layouts read under the
        // structural lock; the waits for running requests to let the tail go run without it.
        let mut held = binding.restructuring();

        // Per region of the KV planes whose release makes room: its index, its number, the
        // scheduler that resizes it, the first segment released and the units the region keeps,
        // those below that segment's. Multiple KV regions on the same GPU (such as main KV cache
        // plus a smaller speculative drafter cache, or dual-arena `kv_ro` + `kv_rw`) share the
        // device's memory pool, so bytes freed by earlier regions count toward later regions' GPU
        // targets and feasibility is checked across all regions together.
        struct PlannedShrinkRelease {
            index: usize,
            name: String,
            part_bytes: u64,
            number: u8,
            scheduler: usize,
            first: usize,
            kept: u32,
            reserved: u32,
            min_segments: usize,
            table: storage::runtime::Segments,
            groups: Vec<storage::runtime::GroupId>,
            unsegmented: bool,
            dual_immutable: bool,
        }

        let mut releases: Vec<PlannedShrinkRelease> = Vec::new();
        let mut freed_by_gpu: BTreeMap<[u8; 16], u64> = BTreeMap::new();
        let mut gpu_rooms = BTreeMap::new();
        {
            let (open, opened) = epoch::session(head)?;
            let dual_mutable = epoch::dual_mutable_regions(&open);
            let dual_immutable = epoch::dual_immutable_regions(&open);
            let ordered_regions = order_shrink_regions(epoch::kv_regions(&open), &dual_mutable);
            for index in ordered_regions {
                let (Some(stated), Some(&(number, _))) =
                    (open.regions.get(index), opened.regions.get(index))
                else {
                    continue;
                };
                let unsegmented = dual_mutable.contains(&index);
                let is_dual_immutable = dual_immutable.contains(&index);
                let groups = epoch::groups_of(&open, index);
                let table =
                    epoch::region_segment_table(&open, &opened, binding, index, number, &groups)?;
                let rooms = binding.device_rooms(&groups, number)?;
                for (gpu, room, _) in &rooms {
                    gpu_rooms.entry(*gpu).or_insert(*room);
                }

                // Segment 0 holds the unit a pooled table names where a row holds no page: it stays.
                // If this region alone cannot satisfy every device yet, plan releasing all segments
                // past segment 0 so its freed bytes contribute toward the shared GPU target.
                let Some(first) = plan_region_shrink_first(&table, &rooms, &freed_by_gpu, &needed)
                else {
                    continue;
                };
                let Some(&(_, start, _)) = table.get(first) else {
                    continue;
                };

                let released_units: u64 = table
                    .iter()
                    .skip(first)
                    .map(|&(_, _, units)| u64::from(units))
                    .sum();
                for (gpu, _, unit_bytes) in &rooms {
                    let entry = freed_by_gpu.entry(*gpu).or_insert(0);
                    *entry = entry.saturating_add(released_units.saturating_mul(*unit_bytes));
                }

                let scheduler = epoch::scheduler_of(&open, &opened, number)?;
                let min_segments = epoch::min_live_segments(&open, index);
                let kept = start.saturating_sub(stated.reserved);
                releases.push(PlannedShrinkRelease {
                    index,
                    name: stated.name.clone(),
                    part_bytes: stated.part_bytes,
                    number,
                    scheduler,
                    first,
                    kept,
                    reserved: stated.reserved,
                    min_segments,
                    table,
                    groups,
                    unsegmented,
                    dual_immutable: is_dual_immutable,
                });
            }
        }

        for (gpu, room) in &gpu_rooms {
            let freed = freed_by_gpu.get(gpu).copied().unwrap_or(0);
            if !room.holds(needed(gpu), freed) {
                bail!(
                    "a release of every KV cache segment past the first across all regions leaves \
                 a device too little room (by device {devices:?}, freed {freed}): {room:?}"
                );
            }
        }

        for PlannedShrinkRelease {
            index,
            name,
            part_bytes,
            number,
            scheduler,
            first,
            kept,
            reserved,
            min_segments,
            table,
            groups,
            unsegmented,
            dual_immutable,
        } in releases
        {
            // The region gives back its units from the segment's first on; the requests that hold
            // some of them run on, and the scheduler responds once the region reached the units it
            // keeps, which it does as they let them go.
            let inbox = schedulers
                .get(scheduler)
                .ok_or_else(|| stopped(scheduler))?;

            let mut dual_info = binding.dual_layout(&groups, number)?;
            if let Some(info) = dual_info.clone()
                && info.peer_borrowed > 0
                && info.seg_units > 0
            {
                let peer_deadline = Instant::now() + wait;
                let ask_peer_bound = |peer_inbox: &Sender<Message>,
                                      _peer_sched: usize,
                                      peer_region: u8,
                                      target_units: u32,
                                      deadline: Option<Instant>,
                                      yields: bool| {
                    let bounded = ask(std::slice::from_ref(peer_inbox), |reply| {
                        Message::Bound(
                            peer_region,
                            target_units,
                            deadline,
                            if yields {
                                BoundMode::Yield
                            } else {
                                BoundMode::Wait
                            },
                            reply,
                        )
                    })?;
                    Ok(bounded.into_iter().next())
                };
                let target = epoch::PeerReturnTarget {
                    index,
                    region: number,
                    reserved,
                    unsegmented,
                    name: &name,
                    scheduler,
                    part_bytes,
                    groups: &groups,
                    info: info.clone(),
                };
                let options = epoch::PeerReturnOptions {
                    protect_writable: false,
                    restore_writable_headroom: false,
                    allow_partial_park: false,
                    relocate: false,
                    is_cancelled: &|| false,
                    wait: epoch::TailWait::Bound {
                        deadline: Some(peer_deadline),
                        yields: demote,
                        demote,
                        ask_bound: &ask_peer_bound,
                    },
                };
                match epoch::return_peer_borrowed_tail(
                    background, schedulers, head, binding, &mut held, &target, options,
                )? {
                    epoch::PeerTailReturn::Ready { layout, .. }
                    | epoch::PeerTailReturn::Rehomed { layout, .. } => {
                        dual_info = Some(layout);
                    }
                    epoch::PeerTailReturn::Held {
                        units,
                        reach,
                        requests,
                        ..
                    } => bail!(
                        "peer region {} still borrows {} segments from region {number} (holds {units} \
                     units after {} s, pages reach unit {reach}, {requests} running requests)",
                        info.peer_region,
                        info.peer_borrowed,
                        wait.as_secs()
                    ),
                    epoch::PeerTailReturn::HeldWritable {
                        running_reach,
                        target_units,
                    } => bail!(
                        "peer region {} still borrows {} segments from region {number} (running reach \
                     {running_reach} past {target_units})",
                        info.peer_region,
                        info.peer_borrowed
                    ),
                    epoch::PeerTailReturn::Ended { units } => bail!(
                        "peer region {} holds {units} units while returning borrowed segments of \
                     region {number}: a drain or new quota ended its bound",
                        info.peer_region
                    ),
                    epoch::PeerTailReturn::Unkept { requests, failure } => bail!(
                        "{requests} running requests hold peer region {}'s borrowed pages from region \
                     {number}, and the host tier cannot keep their KV while they give way: \
                     {failure}",
                        info.peer_region
                    ),
                    epoch::PeerTailReturn::Cancelled => bail!(
                        "returning peer region {}'s borrowed segments from region {number} was \
                     cancelled",
                        info.peer_region
                    ),
                }
            }

            let needs_mapped_bound = dual_info
                .as_ref()
                .is_none_or(|info| (first as u32) < info.mapped);
            let bounded_mapped = if needs_mapped_bound {
                let bounded = held.unlocked(|| -> Result<Vec<Bounded>> {
                    if demote {
                        let demoted = ask(std::slice::from_ref(inbox), |reply| {
                            Message::Demote(number, kept, reply)
                        })?;
                        tracing::info!(
                            region = number,
                            kept,
                            demoted = demoted.first().copied().unwrap_or(0),
                            "the KV cache demoted the blocks its yield evicts to the host tier"
                        );
                    }
                    let deadline = Instant::now() + wait;
                    ask(std::slice::from_ref(inbox), |reply| {
                        Message::Bound(
                            number,
                            kept,
                            Some(deadline),
                            shrink_bound_mode(demote, dual_immutable),
                            reply,
                        )
                    })
                })?;
                // Other structural operations may have run during the wait: the release below works
                // from the layout as it is now.
                dual_info = binding.dual_layout(&groups, number)?;
                match bounded.first() {
                    Some(Bounded::Reached(reached_units)) => epoch::bounded_mapped_segments(
                        &table,
                        reserved,
                        *reached_units,
                        min_segments,
                    ),
                    None => u32::try_from(first).unwrap_or(u32::MAX),
                    Some(Bounded::Held {
                        units,
                        reach,
                        requests,
                        ..
                    }) => bail!(
                        "region {number} still holds {units} units after {} s, the update's preparation \
                     bound: its pages reach unit {reach}, {} units ({} bytes of each device) past \
                     the {kept} a release of its tail keeps, and {requests} running requests hold \
                     pages there",
                        wait.as_secs(),
                        reach.saturating_sub(kept),
                        u64::from(reach.saturating_sub(kept)).saturating_mul(part_bytes)
                    ),
                    Some(Bounded::Ended(units)) => bail!(
                        "region {number} holds {units} units, past the {kept} a release of its tail \
                     keeps: a drain or a new quota of the region ended its bound before its requests \
                     let the units past it go"
                    ),
                    Some(Bounded::Unkept { requests, failure }) => bail!(
                        "{requests} running requests hold region {number}'s pages past the {kept} units \
                     a release of its tail keeps, and the host tier cannot keep their KV while they \
                     give way: {failure}"
                    ),
                    Some(Bounded::Short { needs }) => bail!(
                        "the host reservations of region {number}'s tail hold fewer units than the \
                     requests past the {kept} units a release keeps need per class: {needs:?}"
                    ),
                }
            } else {
                dual_info
                    .as_ref()
                    .map_or(u32::try_from(first).unwrap_or(u32::MAX), |info| info.mapped)
            };

            // Withdraw and release the whole tail in one batch: `WeightBinding::release_segments_bounded`
            // detaches the segments on each rank's worker in <1 ms and performs the CUDA VMM unmaps
            // and Storage Server retention release off the worker thread, so serving batches keep
            // running without paying per-chunk RPC/unmap overhead.
            let (from, withdrawn) = if unsegmented {
                (first, Ok(()))
            } else {
                epoch::withdraw_from(head, index, first)
            };
            // What the head withdrew is detached under `held`; deferred CUDA VMM unmaps and Storage
            // Server retention releases run after `held` is dropped.
            let (_, pending) = binding.release_segments_bounded_deferred(
                background,
                &groups,
                number,
                u32::try_from(from).unwrap_or(u32::MAX),
                bounded_mapped,
            )?;
            pending_releases.extend(pending);
            binding.place_peers(head, Some(&groups))?;
            if let Some(info) = dual_info
                && let Some(pool) = binding.dual_pool_units_versioned(&groups, number)?
            {
                let rw_region = if unsegmented {
                    number
                } else {
                    info.peer_region
                };
                let _ = inbox.send(Message::PoolFree(rw_region, pool.free_units, pool.version));
            }
            withdrawn.context("withdrawing the KV cache's tail segments")?;
        }
        Ok(())
    })();
    let finish_outcome = pending_releases.finish();
    release_outcome?;
    finish_outcome?;
    Ok(())
}

/// Sets every rank's share of its GPU to `fractions`'s, by the rank's number
/// (`ResizeCache { Fraction }`): each GPU's cache gives back its tail segments until it fits the
/// new limit ([`shrink_for_limits`], whose requests are waited for within `wait`; with `demote`
/// the blocks the shrink evicts are stored to the host tier first and the requests that hold the
/// tail give way), and every rank then reserves under the new share. A share that does not fall
/// gives nothing back.
///
/// # Errors
///
/// As [`shrink_for_limits`], with nothing changed, when the cache cannot give back enough; the
/// quota's refusal of the new limit.
pub(crate) fn set_shares(
    background: &Background,
    schedulers: &[Sender<Message>],
    head: &StorageClient,
    binding: &WeightBinding,
    fractions: &BTreeMap<u32, f64>,
    demote: bool,
    wait: Duration,
) -> Result<()> {
    let lowered = binding.lowered_limits(fractions)?;
    if !lowered.is_empty() {
        shrink_for_limits(
            background, schedulers, head, binding, &lowered, demote, wait,
        )?;
    }
    binding
        .set_fractions(fractions)
        .context("reserving under the shares of the GPUs")
}

/// Flushes the cache (`flush`, `docs/admin.md`, Operations): at one boundary every scheduler
/// evicts every cached block it knows of; the requests it holds keep theirs.
///
/// # Errors
///
/// A scheduler that stopped.
pub(crate) fn flush(schedulers: &[Sender<Message>]) -> Result<()> {
    at_boundary(schedulers, || ask(schedulers, Message::Flush).map(drop))
}

/// Puts the redistribution of the routed experts the weight binding holds ready in place, at one
/// boundary of every scheduler, and returns each rank's report (`docs/admin.md`, "Expert
/// redistribution"). The numerical weights are the same, so nothing is flushed.
///
/// # Errors
///
/// As [`WeightBinding::commit_experts`], or a scheduler that stopped.
pub(crate) fn commit_experts(
    background: &Background,
    schedulers: &[Sender<Message>],
    binding: &WeightBinding,
    order: &BTreeMap<String, Vec<u32>>,
) -> Result<Vec<WeightsUpdated>> {
    at_boundary(schedulers, || {
        binding
            .commit_experts(background, order)
            .context("putting the experts' new order in place")
    })
}

/// Runs `operation`, which the daemon commands on every rank, beside the batches, on this
/// process's ranks and then on every peer's, each of which runs it on its own as this process
/// does ([`operate`]), and returns every rank's reports, this process's first. Nothing here
/// changes what a batch reads: a redistribution copies into new storage, and its change of the
/// served weights is [`commit_experts`].
///
/// # Errors
///
/// The operation's failure on a rank of this process or of a peer.
pub(crate) fn on_ranks(
    background: &Background,
    binding: &Arc<WeightBinding>,
    operation: &RankOperation,
) -> Result<RankReports> {
    // Every process runs the operation at once, the peers' share on a thread of its own while
    // this process's ranks run theirs: an operation that lasts, as an expert redistribution's
    // copies do, takes as long as its slowest process.
    let slot_ctx = crate::process::control::host::EpochContext::current();
    let (here, peers) = std::thread::scope(|scope| {
        let peers = slot_ctx.spawn_scoped(scope, || binding.on_peers(operation));
        (here(background, binding, operation), peers.join())
    });
    let mut reports = here?;
    let peers = peers.map_err(|_| anyhow!("relaying a rank operation to the peers panicked"))??;
    for peer in peers {
        reports.append(peer).map_err(|error| anyhow!(error))?;
    }
    Ok(reports)
}

/// Runs `operation` on this process's own ranks and returns their reports.
///
/// # Errors
///
/// The operation's failure.
fn here(
    background: &Background,
    binding: &Arc<WeightBinding>,
    operation: &RankOperation,
) -> Result<RankReports> {
    Ok(match operation {
        RankOperation::PrepareExperts { orders } => {
            RankReports::ExpertAllocations(binding.prepare_experts(background, orders)?)
        }
        RankOperation::StartExperts => {
            binding.start_experts(background)?;
            RankReports::None
        }
        RankOperation::AbortExperts => {
            binding.abort_experts(background)?;
            RankReports::None
        }
        RankOperation::LoadAdapter { slot, path } => {
            RankReports::Adapters(binding.load_adapter(background, *slot, path)?)
        }
        RankOperation::UnloadAdapter { slot } => {
            RankReports::Adapters(binding.unload_adapter(background, *slot))
        }
        // The step values and host probes are no rank's: each process takes them directly
        // ([`operate`]).
        RankOperation::Tune(_) | RankOperation::ServeProbes { .. } => RankReports::None,
        RankOperation::ReadSpans { since } => RankReports::Spans(vec![read_spans(*since)]),
    })
}

/// The spans this process keeps in its rings (`service::span`) that ended at or after
/// `since` (nanoseconds since the Unix epoch): its control thread's, its schedulers' and its
/// workers'.
fn read_spans(since: u64) -> Vec<service::span::Span> {
    service::span::spans_in(&service::span::records(), since, None)
}

/// What a peer runs each operation of the scheduler node's data plane with
/// (`crate::executor::upstream::Upstream::serve`): [`operate`] on `binding` and non-owning weak
/// references to `workers`, this process's, with `tuning`, the peer's step values, which a
/// relayed `Tune` replaces.
///
/// Holding [`std::sync::Weak`] instead of [`Arc`] preserves [`ExecutionPlane`](crate::process::topology::start::planes::ExecutionPlane)
/// as the single strong owner of peer worker threads during orderly shutdown.
pub(crate) fn operator(
    (binding, workers): (Arc<WeightBinding>, Vec<std::sync::Weak<Worker>>),
    (peer_modules, sanitizer, hosts): (Arc<PeerModules>, Arc<SanitizerMember>, StorageClient),
    tuning: Arc<ArcSwap<Tuning>>,
    (nvtx_ranges, kernel_records, probing): (
        Arc<std::sync::atomic::AtomicBool>,
        Arc<crate::profiling::kernel_records::KernelRecords>,
        Option<Arc<crate::probes::Probing>>,
    ),
) -> Operate {
    Arc::new(move |background, operation| {
        operate(
            background,
            (&binding, &workers),
            (&peer_modules, &sanitizer, &hosts, &*tuning),
            (&nvtx_ranges, &kernel_records, probing.as_deref()),
            operation,
        )
        .map_err(|error| {
            let message = format!("{error:#}");
            if crate::error::has_partial_unmap(&error) {
                MainProcessResponseError::fatal(message)
            } else if crate::error::has_quota(&error) {
                MainProcessResponseError::quota(message)
            } else if crate::error::has_peer_borrowed(&error) {
                MainProcessResponseError::peer_borrowed(message)
            } else {
                MainProcessResponseError::non_fatal(message)
            }
        })
    })
}

/// Runs `operation`, which the scheduler node relayed, on this peer's `binding` and `workers`, and
/// returns its typed [`OperatedReply`].
///
/// # Errors
///
/// What the operation fails with.
fn operate(
    background: &Background,
    (binding, workers): (&Arc<WeightBinding>, &[std::sync::Weak<Worker>]),
    (peer_modules, sanitizer, hosts, tuning): (
        &Arc<PeerModules>,
        &SanitizerMember,
        &StorageClient,
        &ArcSwap<Tuning>,
    ),
    (nvtx_ranges, kernel_records, probing): (
        &std::sync::atomic::AtomicBool,
        &crate::profiling::kernel_records::KernelRecords,
        Option<&crate::probes::Probing>,
    ),
    operation: DataOperation,
) -> Result<OperatedReply> {
    use DataOperation as Operation;

    let operation = match binding.run_data_operation(background, operation)? {
        Ok(reply) => return Ok(reply),
        Err(remaining) => remaining,
    };
    let reply = match operation {
        Operation::AwaitModules { generation } => {
            OperatedReply::Bool(peer_modules.await_staged(generation)?)
        }
        Operation::LoadModules { generation } => {
            peer_modules.run_load(background, generation)?;
            OperatedReply::Unit
        }
        Operation::AwaitRoom { generation } => {
            OperatedReply::Room(peer_modules.await_room(generation)?)
        }
        Operation::RoomMade { generation } => {
            peer_modules.room_made(generation)?;
            OperatedReply::Unit
        }
        Operation::AwaitPrepare { generation } => {
            OperatedReply::Bool(peer_modules.await_prepare(generation)?)
        }
        Operation::PrepareWorkers { generation } => {
            peer_modules.run_prepare(background, generation)?;
            OperatedReply::Unit
        }
        Operation::Reclaim => {
            let live_workers: Vec<Arc<Worker>> = workers
                .iter()
                .map(|worker| {
                    worker
                        .upgrade()
                        .ok_or_else(|| anyhow::anyhow!("peer worker closed before reclaim"))
                })
                .collect::<Result<_>>()?;
            super::generation::reclaim_local(background, &live_workers, binding)?;
            OperatedReply::Unit
        }
        Operation::StartSanitizerMember(start) => {
            sanitizer.start(&start)?;
            OperatedReply::Unit
        }
        Operation::EndSanitizerMember { instance } => {
            sanitizer.end(instance);
            OperatedReply::Unit
        }
        // A peer runs the operation on its own ranks alone: the scheduler node asks every peer.
        // The scheduler node's step values become this peer's snapshot, which its control
        // thread takes at its next turn (`EpochLoop::retune`).
        Operation::Rank(RankOperation::Tune(values)) => {
            nvtx_ranges.store(values.nvtx_ranges, std::sync::atomic::Ordering::Release);
            kernel_records.set(values.kernel_records.as_deref());
            tuning.store(Arc::new(*values));
            OperatedReply::Rank(RankReports::None)
        }
        Operation::Rank(RankOperation::ServeProbes {
            builtins,
            package,
            built,
        }) => {
            crate::modules::installed(&builtins, Some(&built.0))?;
            if let Some(package) = package.as_ref() {
                crate::modules::installed(package, built.1.as_ref())?;
            }
            if let Some(probing) = probing {
                probing.serve(&builtins, package.as_ref());
            }
            OperatedReply::Rank(RankReports::None)
        }
        Operation::AttachHost {
            attachments,
            entries,
            rollback_names,
        } => {
            let mut peer_attached: Vec<String> = Vec::new();
            for attach in &attachments {
                // Peer Storage Server holds a host-only session (`open_hosts`) that preserves
                // the deployment's class table without scheduler groups, so forward class
                // bindings and omit group parts.
                let peer_attach = storage::runtime::HostAttachment {
                    region: attach.region.clone(),
                    bindings: attach.bindings.clone(),
                    parts: Vec::new(),
                };
                // This peer's parts register the units the grow makes active before its Storage
                // Server grows the region.
                let attached = binding
                    .register_host_ahead(
                        background,
                        Some(hosts.deployment()),
                        &attach.region.name,
                        attach.region.units,
                    )
                    .map_err(anyhow::Error::from)
                    .and_then(|_| hosts.attach_host_with_limit(peer_attach).map(drop));
                if let Err(error) = attached {
                    for name in peer_attached {
                        if rollback_names.contains(&name)
                            && let Ok(true) = hosts.detach_host(name.clone())
                        {
                            binding
                                .host_parts()
                                .evict_region(Some(hosts.deployment()), &name);
                        }
                    }
                    return Err(error);
                }
                peer_attached.push(attach.region.name.clone());
            }
            match binding.attach_temporary_host_parts_here(
                background,
                &attachments,
                &entries,
                &rollback_names,
            ) {
                Ok(places) => OperatedReply::Places(places),
                Err(error) => {
                    for name in &rollback_names {
                        if let Ok(true) = hosts.detach_host(name.clone()) {
                            binding
                                .host_parts()
                                .evict_region(Some(hosts.deployment()), name);
                        }
                    }
                    return Err(error.into());
                }
            }
        }
        Operation::DetachHost { names } => {
            binding.detach_temporary_host_parts_here(&names);
            for name in names {
                if let Ok(true) = hosts.detach_host(name.clone()) {
                    binding
                        .host_parts()
                        .evict_region(Some(hosts.deployment()), &name);
                }
            }
            OperatedReply::Unit
        }
        Operation::ReclaimGpuInfo { gpu } => {
            OperatedReply::ReclaimGpuInfo(hosts.reclaim_gpu_info(gpu))
        }
        Operation::ReportReclaimed { gpu, exhausted } => {
            hosts.reclaimed(gpu, exhausted)?;
            OperatedReply::Unit
        }
        Operation::ReportReclaimFailed { gpu, reason } => {
            hosts.reclaim_failed(gpu, &reason)?;
            OperatedReply::Unit
        }
        Operation::ReportReleasePlan {
            gpu,
            steps,
            complete,
            lends,
        } => {
            hosts.release_plan(gpu, steps, complete, lends)?;
            OperatedReply::Unit
        }
        Operation::ReportCommandDone { gpu, command } => {
            hosts.command_done(gpu, command)?;
            OperatedReply::Unit
        }
        Operation::Rank(operation) => OperatedReply::Rank(here(background, binding, &operation)?),
        _ => unreachable!("handled by WeightBinding::run_data_operation"),
    };
    Ok(reply)
}

#[cfg(test)]
pub(in crate::process) mod tests;
