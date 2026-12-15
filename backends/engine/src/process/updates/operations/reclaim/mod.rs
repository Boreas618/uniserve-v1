//! Storage Server GPU-reclaim watcher (`Event::Reclaim` / `Event::LiftReclaim`) and non-preempting
//! KV tail reclamation.
//!
//! The Storage Server emits `Event::Reclaim { gpu, bytes }` on the serving head's connection when a
//! demand that is not an update's hits a whole-GPU or quota limit: another deployment's process on
//! the GPU, a worker or Transfer Server whose driver ran out of memory (`Request::RequestReclaim`),
//! or a head that speaks a protocol older than release plans (`Event::DescribeRelease`). An update's new epoch takes the memory
//! of the epoch that leaves through the request-granular hand over instead
//! ([`super::handover`]). [`ReclaimWatch`] delivers each event to `EpochLoop`, which dispatches
//! [`reclaim_queued_gpu`]:
//!
//! 1. **Harvest of what no running request holds**: releases parked free physical slabs in
//!    `SlabPool` back to CUDA first (zero eviction when parked slabs cover the demand), then
//!    returns peer-borrowed dual-arena handles, releases already parked tail handles, harvests
//!    empty tails above `reach` and unpinned cached tails above `running_reach`, and immediately
//!    shrinks unpinned regions (`past_running == 0`). Unheld cached tail blocks are demoted into
//!    the permanent host tier when `host_tier = true`, or into an on-demand switch-time host
//!    region (`Request::AttachHost` + `Message::AttachHost`) when `host_tier = false`. A tail a
//!    running request holds is left to it: no request gives way for such a demand.
//!
//!    No wait of a pass has a deadline: a bound ends when its region reaches it, when the pool's
//!    shrink stops short with nothing more to free, or when a lift or drain cancels it.
//!
//!    No wait of either pass has a deadline. Every `Message::Bound` the pass sends is a reclaim
//!    bound (`BoundMode::Reclaim`), which the scheduler answers by events alone: the `Resized`
//!    that puts the region within the bound, or, as soon as no release the bound issued (a host
//!    store of the yield or of a block that lost its last holder, the preemption of a request
//!    that gives way, a `Resize` in flight) can move the region further, the units it holds and
//!    the running requests that keep it past the bound ([`Bounded::Held`]). The pass therefore
//!    waits only for releases already under way, and a bound that nothing issued can advance is
//!    answered at once with the exact gap.
//!
//!    A pass ends in one of three ways, which its report keeps apart ([`Reclaimed`]): it freed
//!    bytes, or what remains is held now by running requests or by handles the peer subregion
//!    maps (`Request::Reclaimed { exhausted: false }`); nothing on the GPU can be given back
//!    (`exhausted: true`); or the pass failed, which is an error and is reported as one
//!    ([`report_reclaim_failed`], `Request::ReclaimFailed`), never as an exhausted epoch.
//! 2. **Lift**: on `Event::LiftReclaim { gpu }`, cancels active bounds immediately via
//!    `Message::LiftBound`, awaits unwinding reclaim workers on their condvar, and regrows KV
//!    regions once no other epoch shares `gpu`; the control thread then closes the temporary
//!    switch-time host regions ([`close_switch_hosts`]).

mod host;
mod peer_return;
mod state;
mod watch;

pub(in crate::process::updates::operations) use host::{
    HostContext, HostReservations, reserve_switch_host_for,
};
pub(crate) use host::{close_switch_hosts, detach_switch_hosts};
pub(crate) use state::ReclaimState;
pub(crate) use watch::{ReclaimSignal, ReclaimWatch};

use std::collections::BTreeSet;
use std::sync::Mutex;

use anyhow::Result;
use crossbeam_channel::{Select, Sender};
use proto::config::EngineConfig;
use service::lock;

use self::peer_return::{
    PeerReturn, SavedTail, offload_tail_unheld, partial_release_from, release_parked_owned_tail,
    release_region_tail, return_peer_borrowed_segments,
};
use self::state::{GroupClaim, wait_workers_idle};
use crate::process::topology::binding::WeightBinding;
use crate::process::updates::epoch::{self, ask, stopped};
use crate::scheduler::{BoundMode, Bounded, Message, Reservations};
use crate::storage::client::{ReclaimGpuInfo, StorageClient};
use platform::Background;

/// Runs a coalesced `Event::Reclaim` job dispatched for `gpu` on a detached reclaim worker,
/// coalescing sibling GPUs that share the same TP/TEP KV region(s) into one unified reclaim pass
/// while allowing disjoint GPU/region groups to reclaim in parallel.
pub(crate) fn reclaim_queued_gpu(
    background: &Background,
    schedulers: &[Sender<Message>],
    head: &StorageClient,
    binding: &WeightBinding,
    switch_host: &Mutex<ReclaimState>,
    config: &EngineConfig,
    gpu: [u8; 16],
) -> Result<()> {
    let _worker_guard = lock(switch_host).enter_worker();
    let Some((bytes, start_lift_epoch)) = lock(switch_host).take_queued(gpu) else {
        return Ok(());
    };
    reclaim_gpu_inner(
        background,
        schedulers,
        head,
        binding,
        (switch_host, config),
        (gpu, bytes, start_lift_epoch),
        true,
    )
}

/// Responds to `Event::LiftReclaim { gpu }` on the serial operations thread: awaits any unwinding
/// cancelled reclaim workers, re-issues region resizes, and returns `Ok(true)` once no other
/// epoch shares `gpu`: the control thread then closes the temporary switch-time host regions
/// ([`close_switch_hosts`]) and enters the unified incremental growth state machine. Returns
/// `Ok(false)` when stale, still reclaiming, or still sharing `gpu` with another epoch.
pub(crate) fn lift_reclaim(
    background: &Background,
    schedulers: &[Sender<Message>],
    head: &StorageClient,
    binding: &WeightBinding,
    switch_host: &Mutex<ReclaimState>,
    plans: &Mutex<super::handover::Plans>,
    (gpu, lift_gen): ([u8; 16], u64),
) -> Result<bool> {
    let (should_grow, workers) = {
        let mut state = lock(switch_host);
        (state.confirm_lift(gpu, lift_gen), state.worker_tracker())
    };
    if !should_grow {
        return Ok(false);
    }

    wait_workers_idle(&workers);
    {
        let state = lock(switch_host);
        if !state.is_current_lift(gpu, lift_gen)
            || state.has_active_reclaim()
            || state.has_pending_reclaim()
            || lock(plans).is_active()
        {
            return Ok(false);
        }
    }

    // The reclaim workers waited for above take the structural lock themselves, so the lock is
    // taken only once they are idle, strictly for computing and enqueueing the resizes (never
    // held while awaiting scheduler replies, per `WeightBinding::restructuring`).
    let resizing = {
        let _held = binding.restructuring();
        epoch::ask_resizes(background, schedulers, head, binding)
    };
    let grown = resizing.and_then(|(resizing, _)| epoch::reached(resizing));
    if let Err(error) = grown {
        tracing::warn!(
            gpu = %platform::DeviceUuid(gpu),
            %error,
            "re-issuing region resizes after Event::LiftReclaim failed"
        );
    }

    if gpu_reclaim_info(head, binding, gpu).is_ok_and(|info| info.has_other_epoch) {
        return Ok(false);
    }

    Ok(true)
}

/// What one reclaim pass ended with, as its report to the Storage Server states it. A pass
/// that failed is an `Err` instead, reported by [`report_reclaim_failed`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Reclaimed {
    /// The pass freed `bytes`. When that is less than was asked, down to nothing, what remains
    /// is held now by running requests or by handles the peer subregion maps, and a later pass
    /// can free it.
    Freed { bytes: u64 },
    /// Nothing on the GPU can be given back by this epoch.
    Exhausted,
}

impl Reclaimed {
    /// The bytes the pass freed.
    pub(crate) fn bytes(self) -> u64 {
        match self {
            Self::Freed { bytes } => bytes,
            Self::Exhausted => 0,
        }
    }

    /// Whether the report states the epoch as exhausted on the GPU.
    pub(crate) fn exhausted(self) -> bool {
        self == Self::Exhausted
    }
}

/// What the releases of one reclaim pass add up to beside the bytes they freed.
#[derive(Default)]
pub(super) struct ReleaseTally {
    /// The other GPUs whose queued demand a release of shared segments also covered.
    pub(super) credited_peers: BTreeSet<[u8; 16]>,
    /// Whether a region's tail was left in place because its peer subregion maps handles of it
    /// now: such a tail is in use, so the pass does not end exhausted because of it.
    pub(super) borrowed: bool,
    /// Whether a bound was answered held while no running request owned a page past it: the
    /// pages there are still held by requests that map cached blocks past it, or by an import
    /// that reads them, so the tail is in use and the pass does not end exhausted because of it.
    pub(super) held_past: bool,
    /// Minimum additional host bytes for a single releasable segment.
    pub(super) host_shortfall: Option<u64>,
}

/// Parameters shared by every region-tail withdrawal/release inside one reclaim run.
pub(super) struct ReleaseContext<'a> {
    pub(super) schedulers: &'a [Sender<Message>],
    pub(super) head: &'a StorageClient,
    pub(super) binding: &'a WeightBinding,
    /// How the epoch's ranks lay their caches out, which every rank of the deployment states
    /// alike: what a unit of a switch-time host region holds (`host::build_switch_host_plans`).
    /// `None` when no rank of this process holds a cache.
    pub(super) cache: Option<std::sync::Arc<crate::storage::pool::CacheLayout>>,
    pub(super) switch_host: &'a Mutex<ReclaimState>,
    pub(super) config: &'a EngineConfig,
    pub(super) gpu: [u8; 16],
    pub(super) start_lift_epoch: u64,
    pub(super) active_group: Option<u64>,
    pub(super) host_link_bps: Option<u64>,
    pub(super) shared_segments: &'a BTreeSet<storage::Segment>,
    pub(super) empty_shared: &'a BTreeSet<storage::Segment>,
}

impl ReleaseContext<'_> {
    /// Whether this reclaim (or every coalesced peer in its active group) has been lifted or
    /// cancelled since it began.
    pub(super) fn is_cancelled(&self) -> bool {
        let state = lock(self.switch_host);
        match self.active_group {
            Some(gid) => state.is_group_cancelled(gid),
            None => state.is_reclaim_cancelled(self.gpu, self.start_lift_epoch),
        }
    }

    /// Sends a non-preempting `Message::Bound` to `inbox` and blocks via
    /// `crossbeam_channel::select!` on both the scheduler reply and the event-driven cancellation
    /// channel registered in [`ReclaimState`], sending `Message::LiftBound` immediately if
    /// cancelled. The bound carries no deadline: the scheduler answers it once the region reached
    /// it, or at once with the gap ([`Bounded::Held`]) when no release it has issued can move the
    /// region further. The stores of the blocks that lose their last holder while the bound waits
    /// take their units from `reservations`, the tail's.
    pub(super) fn ask_bound(
        &self,
        inbox: &Sender<Message>,
        scheduler: usize,
        region: u8,
        kept: u32,
        tail: std::sync::Arc<[storage::Key]>,
        reservations: Reservations,
    ) -> Result<Option<Bounded>> {
        ask_bound_event_driven(
            inbox,
            (scheduler, region, kept),
            (self.switch_host, tail, reservations),
            (self.gpu, self.start_lift_epoch, self.active_group),
        )
    }
}

/// Sends a non-preempting `Message::Bound` and aborts immediately via `Message::LiftBound` if
/// `switch_host` cancels `(gpu, start_lift_epoch)` while waiting.
#[cfg(test)]
pub(super) fn ask_bound_with_state(
    inbox: &Sender<Message>,
    (scheduler, region, kept): (usize, u8, u32),
    switch_host: &Mutex<ReclaimState>,
    (gpu, start_lift_epoch): ([u8; 16], u64),
) -> Result<Option<Bounded>> {
    ask_bound_event_driven(
        inbox,
        (scheduler, region, kept),
        (
            switch_host,
            std::sync::Arc::from([]),
            Reservations::default(),
        ),
        (gpu, start_lift_epoch, None),
    )
}

fn ask_bound_event_driven(
    inbox: &Sender<Message>,
    (scheduler, region, kept): (usize, u8, u32),
    (switch_host, tail, reservations): (
        &Mutex<ReclaimState>,
        std::sync::Arc<[storage::Key]>,
        Reservations,
    ),
    (gpu, start_lift_epoch, active_group): ([u8; 16], u64, Option<u64>),
) -> Result<Option<Bounded>> {
    let Some((waiter_id, cancel_rx)) =
        lock(switch_host).register_cancel_waiter(gpu, start_lift_epoch, active_group)
    else {
        return Ok(Some(Bounded::Ended(0)));
    };
    let (reply_tx, reply_rx) = crossbeam_channel::bounded(1);
    if inbox
        .send(Message::Bound(
            region,
            kept,
            None,
            BoundMode::Reclaim {
                tail,
                yields: false,
                await_lends: false,
                reservations,
            },
            reply_tx,
        ))
        .is_err()
    {
        lock(switch_host).unregister_cancel_waiter(waiter_id);
        return Err(stopped(scheduler));
    }
    let result = crossbeam_channel::select! {
        recv(reply_rx) -> outcome => match outcome {
            Ok(bounded) => Ok(Some(bounded)),
            Err(_) => Err(stopped(scheduler)),
        },
        recv(cancel_rx) -> _ => {
            let _ = inbox.send(Message::LiftBound(Some(region)));
            Ok(Some(Bounded::Ended(0)))
        }
    };
    lock(switch_host).unregister_cancel_waiter(waiter_id);
    result
}

/// The KV regions of the session whose cached blocks other sessions may share (`kv_ro`): each
/// context class's second device region, or its only one.
pub(in crate::process::updates::operations) fn retained_regions(
    open: &storage::runtime::Open,
) -> BTreeSet<usize> {
    open.groups
        .iter()
        .flat_map(|group| group.regions.iter().zip(&open.classes))
        .filter(|(_, class)| class.context.is_some() || class.units > 0)
        .filter_map(|(regions, _)| {
            let device_regs: Vec<usize> = regions
                .iter()
                .map(|&r| usize::from(r))
                .filter(|&idx| {
                    open.regions
                        .get(idx)
                        .is_some_and(|r| r.tier == storage::runtime::Medium::Device)
                })
                .collect();
            device_regs.get(1).or_else(|| device_regs.first()).copied()
        })
        .collect()
}

/// Queries `gpu`'s Storage Server reclaim context (`host_link_bytes_per_second`,
/// `shared_cache_segments`, `has_other_epoch`) from the host that owns `gpu`.
pub(crate) fn gpu_reclaim_info(
    head: &StorageClient,
    binding: &WeightBinding,
    gpu: [u8; 16],
) -> Result<ReclaimGpuInfo> {
    if let Some(info) = binding.peer_reclaim_info(gpu)? {
        return Ok(info);
    }
    Ok(head.reclaim_gpu_info(gpu))
}

/// Reports switch reclaim outcome (`Request::Reclaimed`) for `gpu` to the host Storage Server that
/// owns `gpu`.
pub(crate) fn report_reclaimed(
    head: &StorageClient,
    binding: &WeightBinding,
    gpu: [u8; 16],
    exhausted: bool,
) -> Result<()> {
    if binding.report_peer_reclaimed(gpu, exhausted)? {
        return Ok(());
    }
    head.reclaimed(gpu, exhausted)
}

/// Reports that the reclaim pass serving the demand on `gpu` failed with `reason`
/// (`Request::ReclaimFailed`) to the host Storage Server that owns `gpu`, which refuses the
/// requests waiting on this epoch with that reason instead of taking the epoch for exhausted.
pub(crate) fn report_reclaim_failed(
    head: &StorageClient,
    binding: &WeightBinding,
    gpu: [u8; 16],
    reason: &str,
) -> Result<()> {
    if binding.report_peer_reclaim_failed(gpu, reason)? {
        return Ok(());
    }
    head.reclaim_failed(gpu, reason)
}

/// Queries authoritative tail occupancy on the owning scheduler (`Message::InspectTail`).
pub(super) fn inspect_candidate_tail(
    inbox: &Sender<Message>,
    candidate: &ReclaimCandidate,
    kept: u32,
) -> Result<Option<crate::scheduler::TailState>> {
    Ok(ask(std::slice::from_ref(inbox), |reply| {
        Message::InspectTail(candidate.number, kept, reply)
    })?
    .into_iter()
    .next())
}

/// Candidate KV region on `gpu` inspected before reclaiming so empty and unpinned tails are
/// harvested ahead of regions pinned by live requests.
pub(super) struct ReclaimCandidate {
    pub(super) index: usize,
    pub(super) name: String,
    pub(super) number: u8,
    pub(super) retained: bool,
    pub(super) unsegmented: bool,
    pub(super) scheduler: usize,
    pub(super) reserved: u32,
    pub(super) min_segments: usize,
    pub(super) part_bytes: u64,
    pub(super) table: Vec<(storage::Segment, u32, u32)>,
    pub(super) groups: Vec<storage::runtime::GroupId>,
    pub(super) unit_bytes: u64,
    touched_gpus: Vec<[u8; 16]>,
    target_bytes: u64,
    reach_bytes: u64,
    running_reach_bytes: u64,
    immediately_free_bytes: u64,
    unpinned_tail_bytes: u64,
    releasable_bytes: u64,
    /// Whether Stage 1 observed active same-epoch P/D handoff lends holding this region's tail,
    /// requiring Stage 2 to issue a yielding bound so the scheduler waits once under an armed
    /// allocator bound for those in-flight lends to return.
    has_standing_lends: bool,
}

impl ReclaimCandidate {
    /// Leaves the region alone for the rest of the pass: its tail turned out not to be
    /// reclaimable now, so the pass plans no further release from it. A candidate of one
    /// segment has no tail to plan ([`tail_plan`]).
    pub(super) fn leave(&mut self) {
        self.table.truncate(1);
    }

    /// Whether the pass left the region alone ([`Self::leave`]). A candidate enters a pass with
    /// more than one segment.
    pub(super) fn left(&self) -> bool {
        self.table.len() <= 1
    }
}

/// First segment index `>= 1` of the contiguous unshared suffix of `table` that can be withdrawn
/// and released without crossing any segment shared with another live session. Returns
/// `table.len()` when no unshared tail segment exists.
pub(in crate::process::updates::operations) fn unshared_tail_start(
    table: &[(storage::Segment, u32, u32)],
    shared_segments: &BTreeSet<storage::Segment>,
) -> usize {
    if table.len() <= 1 {
        return table.len();
    }
    table
        .iter()
        .rposition(|(seg, _, _)| shared_segments.contains(seg))
        .map_or(1, |pos| (pos + 1).max(1))
}

/// Computes the fewest tail segments (from [`unshared_tail_start`] upward) of `table` needed to
/// free at least `needed_bytes` of unshared physical GPU memory, returning `(first_segment,
/// kept_units)`.
pub(super) fn tail_plan(
    table: &[(storage::Segment, u32, u32)],
    shared_segments: &BTreeSet<storage::Segment>,
    reserved: u32,
    unit_bytes: u64,
    needed_bytes: u64,
) -> Option<(usize, u32)> {
    if table.len() <= 1 || needed_bytes == 0 {
        return None;
    }
    let tail_start = unshared_tail_start(table, shared_segments);
    if tail_start >= table.len() {
        return None;
    }
    let first = (tail_start..table.len())
        .rev()
        .find(|&first| {
            let units: u64 = table[first..]
                .iter()
                .map(|&(_, _, units)| u64::from(units))
                .sum();
            units.saturating_mul(unit_bytes) >= needed_bytes
        })
        .unwrap_or(tail_start);
    let &(_, start, _) = table.get(first)?;
    Some((first, start.saturating_sub(reserved)))
}

/// Runs one reclaim pass for `bytes` on `gpu` directly as a queued `Event::Reclaim` would,
/// without coalescing sibling GPUs.
#[cfg(test)]
pub(crate) fn reclaim_gpu(
    background: &Background,
    schedulers: &[Sender<Message>],
    head: &StorageClient,
    binding: &WeightBinding,
    switch_host: &Mutex<ReclaimState>,
    config: &EngineConfig,
    (gpu, bytes): ([u8; 16], u64),
) -> Result<()> {
    let start_lift_epoch = lock(switch_host).enter_direct_reclaim(gpu);
    reclaim_gpu_inner(
        background,
        schedulers,
        head,
        binding,
        (switch_host, config),
        (gpu, bytes, start_lift_epoch),
        false,
    )
}

fn reclaim_gpu_inner(
    background: &Background,
    schedulers: &[Sender<Message>],
    head: &StorageClient,
    binding: &WeightBinding,
    (switch_host, config): (&Mutex<ReclaimState>, &EngineConfig),
    (gpu, mut bytes, start_lift_epoch): ([u8; 16], u64, u64),
    coalesce_shared_regions: bool,
) -> Result<()> {
    if lock(switch_host).is_reclaim_cancelled(gpu, start_lift_epoch) {
        return Ok(());
    }
    let Some((matching_regions, gpu_free_bytes)) = matching_regions(head, binding, gpu)? else {
        lock(switch_host).clear_foreign_gpu(gpu, start_lift_epoch);
        return Ok(());
    };

    let active_group = if coalesce_shared_regions && !matching_regions.is_empty() {
        let region_numbers: Vec<u8> = matching_regions
            .iter()
            .map(|&(_, number, _, _, _)| number)
            .collect();
        let mut all_touched: Vec<[u8; 16]> = Vec::new();
        for (_, _, _, _, touched_gpus) in &matching_regions {
            for &peer in touched_gpus {
                if !all_touched.contains(&peer) {
                    all_touched.push(peer);
                }
            }
        }
        match lock(switch_host).claim_or_coalesce_group(
            gpu,
            bytes,
            start_lift_epoch,
            &region_numbers,
            &all_touched,
        ) {
            GroupClaim::Owner { gid, demand_bytes } => {
                bytes = demand_bytes;
                Some(gid)
            }
            GroupClaim::Coalesced | GroupClaim::Cancelled => return Ok(()),
        }
    } else {
        None
    };

    let outcome = reclaim_claimed_regions(
        background,
        (schedulers, head, binding),
        (switch_host, config),
        (gpu, bytes, start_lift_epoch, active_group),
        false,
        matching_regions,
        gpu_free_bytes,
    );
    finish_pass(
        head,
        binding,
        switch_host,
        (gpu, bytes, start_lift_epoch, active_group),
        outcome,
    )
}

/// Gives back this epoch's own KV cache tail on `gpu` for `bytes` its own kernel generation is
/// about to map there (`operations::make_own_room`), as a reclaim pass does for a Storage
/// Server demand: parked storage first, then the tails past every running request's pages,
/// whose cached blocks no request holds are stored to the host first (the host tier, or a
/// switch-time host region the epoch attaches) and released with the tail, and then, while the
/// tail still holds too little, the tails running requests hold: their blocks are stored to the
/// host under the pass's host reservation and the requests give way (`BoundMode::Reclaim`)
/// through the same event-driven wait a Storage Server demand uses (no deadline; waiting only on
/// the releases the pass issued). This is the hand over of a request within one epoch: a request
/// that gave way is admitted again from its host copy once the update ends and the KV cache grows
/// back. The pass then lifts the bounds it set, as a lifted Storage Server demand does, and
/// reports nothing to the Storage Server, which asked for nothing. A pass that frees nothing more
/// ends [`Reclaimed::Exhausted`].
///
/// # Errors
///
/// A host that cannot keep the blocks of the smallest releasable tail, with the additional host
/// bytes it needs, or a failed release.
pub(crate) fn reclaim_own(
    background: &Background,
    schedulers: &[Sender<Message>],
    head: &StorageClient,
    binding: &WeightBinding,
    (switch_host, config): (&Mutex<ReclaimState>, &EngineConfig),
    (gpu, bytes): ([u8; 16], u64),
) -> Result<Reclaimed> {
    let _worker_guard = lock(switch_host).enter_worker();
    let start_lift_epoch = lock(switch_host).enter_direct_reclaim(gpu);
    let mut bounded = Vec::new();
    let reclaimed = (|| {
        let Some((regions, gpu_free_bytes)) = matching_regions(head, binding, gpu)? else {
            return Ok(Reclaimed::Exhausted);
        };
        bounded.extend(regions.iter().map(|&(_, number, _, _, _)| number));
        let outcome = reclaim_claimed_regions(
            background,
            (schedulers, head, binding),
            (switch_host, config),
            (gpu, bytes, start_lift_epoch, None),
            true,
            regions,
            gpu_free_bytes,
        )?;
        Ok(outcome.map_or(Reclaimed::Freed { bytes: 0 }, |(reclaimed, _)| reclaimed))
    })();
    // The tail is released: the bounds that held the regions to it end, so the schedulers
    // admit within what is left and the requests that gave way wait for room there.
    for number in bounded {
        for inbox in schedulers {
            let _ = inbox.send(Message::LiftBound(Some(number)));
        }
    }
    lock(switch_host).clear_foreign_gpu(gpu, start_lift_epoch);
    reclaimed
}

/// The KV regions of this epoch's session that place pages on `gpu`, with their numbers, groups,
/// unit bytes on `gpu`, touched GPUs, and the minimum physical free VRAM (`Room::free`) reported
/// on `gpu` (`u64::MAX` when no rank rooms are reported, such as rankless tests); `None` when the
/// epoch serves nothing on `gpu`.
fn matching_regions(
    head: &StorageClient,
    binding: &WeightBinding,
    gpu: [u8; 16],
) -> Result<Option<(Vec<MatchingRegion>, u64)>> {
    let mut touches_gpu = false;
    let mut saw_kv_region = false;
    let mut matching_regions = Vec::new();
    let mut gpu_free_bytes: Option<u64> = None;
    {
        let (open, opened) = epoch::session(head)?;
        for index in epoch::kv_regions(&open) {
            let (Some(stated), Some(&(number, _))) =
                (open.regions.get(index), opened.regions.get(index))
            else {
                continue;
            };
            saw_kv_region = true;
            let groups = epoch::groups_of(&open, index);
            let rooms = binding.device_rooms(&groups, number)?;
            let unit_bytes = if rooms.is_empty() {
                touches_gpu = true;
                stated.part_bytes
            } else {
                let Some(&(_, ref room, ub)) = rooms.iter().find(|(uuid, _, _)| *uuid == gpu)
                else {
                    continue;
                };
                touches_gpu = true;
                gpu_free_bytes = Some(gpu_free_bytes.map_or(room.free, |cur| cur.min(room.free)));
                ub
            };
            let touched_gpus: Vec<[u8; 16]> = rooms.iter().map(|(uuid, _, _)| *uuid).collect();
            matching_regions.push((index, number, groups, unit_bytes, touched_gpus));
        }
    }
    if !saw_kv_region {
        touches_gpu = binding.serves_gpu_or_rankless(gpu);
    }
    Ok(touches_gpu.then_some((matching_regions, gpu_free_bytes.unwrap_or(u64::MAX))))
}

/// Releases region ownership before reporting to storage. The server can issue another
/// demand synchronously with a report, so its next worker must be free to claim the region.
fn finish_pass(
    head: &StorageClient,
    binding: &WeightBinding,
    switch_host: &Mutex<ReclaimState>,
    (gpu, bytes, start_lift_epoch, active_group): ([u8; 16], u64, u64, Option<u64>),
    outcome: Result<Option<ReclaimOutcome>>,
) -> Result<()> {
    let (reported_peers, interrupted) = {
        let mut state = lock(switch_host);
        if let Some(gid) = active_group {
            state.finish_group(gid)
        } else if state.is_reclaim_cancelled(gpu, start_lift_epoch) {
            (Vec::new(), true)
        } else {
            (vec![gpu], false)
        }
    };

    let (reclaimed, credited_peers) = match outcome {
        Ok(Some(ended)) if !interrupted => ended,
        // A resize can end a bound without a storage lift. A new demand
        // can also join after the old worker woke. Release the server's
        // in-flight notification for each live demand in either case.
        Ok(_) => (Reclaimed::Freed { bytes: 0 }, BTreeSet::new()),
        Err(error) => {
            // The pass served the demands of every GPU of its group. The caller reports the
            // failure for `gpu`; the siblings hear of it here, so no request waiting on one of
            // them is left without an answer. A partial unmap fails the engine instead.
            if !crate::error::has_partial_unmap(&error) {
                let reason = format!("{error:#}");
                for peer_gpu in reported_peers.into_iter().filter(|&peer| peer != gpu) {
                    if let Err(report) = report_reclaim_failed(head, binding, peer_gpu, &reason) {
                        tracing::warn!(
                            gpu = %platform::DeviceUuid(peer_gpu),
                            error = %report,
                            "reporting a failed coalesced reclaim for sibling GPU failed"
                        );
                    }
                }
            }
            return Err(error);
        }
    };
    if reported_peers.is_empty() && credited_peers.is_empty() {
        return Ok(());
    }
    let exhausted = reclaimed.exhausted();
    let mut already_reported: BTreeSet<[u8; 16]> = BTreeSet::new();
    for peer_gpu in reported_peers {
        if let Err(error) = report_reclaimed(head, binding, peer_gpu, exhausted) {
            if peer_gpu == gpu {
                return Err(error);
            }
            tracing::warn!(
                gpu = %platform::DeviceUuid(peer_gpu),
                %error,
                "reporting coalesced reclaim outcome for sibling GPU failed"
            );
        }
        already_reported.insert(peer_gpu);
    }
    for peer_gpu in credited_peers {
        if already_reported.contains(&peer_gpu) {
            continue;
        }
        if let Err(error) = report_reclaimed(head, binding, peer_gpu, false) {
            tracing::warn!(
                gpu = %platform::DeviceUuid(peer_gpu),
                %error,
                "reporting shared-release reclaim progress for peer GPU failed"
            );
        }
    }
    tracing::info!(
        gpu = %platform::DeviceUuid(gpu),
        reported_gpus = already_reported.len(),
        requested_bytes = bytes,
        freed_bytes = reclaimed.bytes(),
        exhausted,
        "reported switch reclaim outcome to the Storage Server"
    );
    Ok(())
}

type MatchingRegion = (
    usize,
    u8,
    Vec<storage::runtime::GroupId>,
    u64,
    Vec<[u8; 16]>,
);

/// Reclaim pass outcome: what the pass ended with and the peer GPUs its releases credited.
type ReclaimOutcome = (Reclaimed, BTreeSet<[u8; 16]>);

/// Harvests the tails no running request holds for an already-claimed region group, returning
/// `Some((reclaimed, credited_peers))` to report or `None` when cancelled.
fn reclaim_claimed_regions(
    background: &Background,
    (schedulers, head, binding): (&[Sender<Message>], &StorageClient, &WeightBinding),
    (switch_host, config): (&Mutex<ReclaimState>, &EngineConfig),
    (gpu, bytes, start_lift_epoch, active_group): ([u8; 16], u64, u64, Option<u64>),
    own: bool,
    matching_regions: Vec<MatchingRegion>,
    gpu_free_bytes: u64,
) -> Result<Option<ReclaimOutcome>> {
    let is_cancelled = || {
        let state = lock(switch_host);
        match active_group {
            Some(gid) => state.is_group_cancelled(gid),
            None => state.is_reclaim_cancelled(gpu, start_lift_epoch),
        }
    };
    if is_cancelled() {
        return Ok(None);
    }

    // Step 0: harvest any parked free slabs already sitting in `SlabPool` on `gpu` back to the
    // CUDA VMM driver BEFORE touching active KV cache segments (zero eviction if parked slabs
    // already satisfy the Storage Server's reclaim demand).
    let mut tally = ReleaseTally::default();
    let pre_slab_gens = lock(switch_host).snapshot_gens(&[gpu]);
    let pre_slab_freed = binding.release_free_slabs_for_gpu(background, gpu, bytes);
    if pre_slab_freed > 0 {
        let cleared = lock(switch_host).credit_freed(&pre_slab_gens, pre_slab_freed);
        for peer_gpu in cleared {
            if peer_gpu != gpu {
                tally.credited_peers.insert(peer_gpu);
            }
        }
        if pre_slab_freed >= bytes {
            return Ok((!is_cancelled()).then_some((
                Reclaimed::Freed {
                    bytes: pre_slab_freed,
                },
                tally.credited_peers,
            )));
        }
    }

    let info = gpu_reclaim_info(head, binding, gpu)?;
    let host_link_bps = info.host_link_bytes_per_second;
    let shared_segments = info.shared_cache_segments;
    let empty_shared = BTreeSet::new();

    let mut candidates = Vec::new();
    if !matching_regions.is_empty() {
        // Lock only the worker groups touched by `matching_regions` so reclaim passes on disjoint
        // DP/EP GPUs inspect segment tables concurrently without blocking each other.
        let lock_groups: Vec<storage::runtime::GroupId> = matching_regions
            .iter()
            .flat_map(|(_, _, groups, _, _)| groups.iter().copied())
            .collect();
        let _held = binding.restructuring_groups(&lock_groups);
        let (open, opened) = epoch::session(head)?;
        let retained_regions = retained_regions(&open);
        let dual_mutable = epoch::dual_mutable_regions(&open);
        for (index, number, groups, unit_bytes, touched_gpus) in matching_regions {
            let Some(stated) = open.regions.get(index) else {
                continue;
            };
            let unsegmented = dual_mutable.contains(&index);
            let table =
                epoch::region_segment_table(&open, &opened, binding, index, number, &groups)?;
            if table.len() <= 1 {
                continue;
            }
            let retained = retained_regions.contains(&index);
            let region_shared = if retained {
                &shared_segments
            } else {
                &empty_shared
            };
            let tail_start = unshared_tail_start(&table, region_shared);
            let releasable_units: u64 = table[tail_start..]
                .iter()
                .map(|&(_, _, units)| u64::from(units))
                .sum();
            if releasable_units == 0 {
                continue;
            }
            let scheduler = epoch::scheduler_of(&open, &opened, number)?;
            let min_segments = epoch::min_live_segments(&open, index);
            candidates.push(ReclaimCandidate {
                index,
                name: stated.name.clone(),
                number,
                retained,
                unsegmented,
                scheduler,
                reserved: stated.reserved,
                min_segments,
                part_bytes: stated.part_bytes,
                table,
                groups,
                unit_bytes,
                touched_gpus,
                target_bytes: 0,
                reach_bytes: 0,
                running_reach_bytes: 0,
                immediately_free_bytes: 0,
                unpinned_tail_bytes: 0,
                releasable_bytes: releasable_units.saturating_mul(unit_bytes),
                has_standing_lends: false,
            });
        }
    }

    if candidates.is_empty() {
        // No region of this epoch on the GPU has a tail to give back.
        let reclaimed = if pre_slab_freed == 0 {
            Reclaimed::Exhausted
        } else {
            Reclaimed::Freed {
                bytes: pre_slab_freed,
            }
        };
        return Ok((!is_cancelled()).then_some((reclaimed, tally.credited_peers)));
    }

    for candidate in &mut candidates {
        if is_cancelled() {
            return Ok(None);
        }
        let region_shared = if candidate.retained {
            &shared_segments
        } else {
            &empty_shared
        };
        let Some((_, kept)) = tail_plan(
            &candidate.table,
            region_shared,
            candidate.reserved,
            candidate.unit_bytes,
            bytes,
        ) else {
            continue;
        };
        let inbox = schedulers
            .get(candidate.scheduler)
            .ok_or_else(|| stopped(candidate.scheduler))?;
        if let Some(tail) = inspect_candidate_tail(inbox, candidate, kept)? {
            let part = candidate.part_bytes.max(1);
            candidate.target_bytes = u64::from(kept).saturating_mul(part);
            candidate.reach_bytes = u64::from(tail.reach).saturating_mul(part);
            candidate.running_reach_bytes = u64::from(tail.running_reach).saturating_mul(part);
            let tail_start = unshared_tail_start(&candidate.table, region_shared);
            let free_from = epoch::segments_covering(
                &candidate.table,
                candidate.reserved,
                tail.reach,
                candidate.min_segments,
            )
            .max(tail_start);
            let free_units: u64 = candidate.table[free_from..]
                .iter()
                .map(|&(_, _, units)| u64::from(units))
                .sum();
            candidate.immediately_free_bytes = free_units.saturating_mul(candidate.unit_bytes);
            let unpinned_from = epoch::segments_covering(
                &candidate.table,
                candidate.reserved,
                tail.running_reach,
                candidate.min_segments,
            )
            .max(tail_start);
            let unpinned_units: u64 = candidate.table[unpinned_from..]
                .iter()
                .map(|&(_, _, units)| u64::from(units))
                .sum();
            candidate.unpinned_tail_bytes = unpinned_units.saturating_mul(candidate.unit_bytes);
        }
    }

    let entries: Vec<hlse_core::buffer_pool::TailReclaimEntry> = candidates
        .iter()
        .map(|c| hlse_core::buffer_pool::TailReclaimEntry {
            region: c.number,
            retained: c.retained,
            target_bytes: c.target_bytes,
            reach_bytes: c.reach_bytes,
            running_reach_bytes: c.running_reach_bytes,
            immediately_free_bytes: c.immediately_free_bytes,
            unpinned_tail_bytes: c.unpinned_tail_bytes,
            releasable_bytes: c.releasable_bytes,
        })
        .collect();
    let ordered = hlse_core::buffer_pool::reclaimable_tail_order(&entries);
    let mut sorted_candidates = Vec::with_capacity(candidates.len());
    for entry in ordered {
        if let Some(pos) = candidates.iter().position(|c| c.number == entry.region) {
            sorted_candidates.push(candidates.swap_remove(pos));
        }
    }

    let release_ctx = ReleaseContext {
        schedulers,
        head,
        binding,
        cache: binding.cache_layout(),
        switch_host,
        config,
        gpu,
        start_lift_epoch,
        active_group,
        host_link_bps,
        shared_segments: &shared_segments,
        empty_shared: &empty_shared,
    };

    let mut freed_bytes: u64 = pre_slab_freed;
    // Candidates deferred to Stage 2: running-request holders when `own` is set (`reclaim_own`,
    // making room for this epoch's own generation/sanitizer), plus same-epoch P/D standing-lend
    // holders (`await_lends`, which never preempt running requests) for both `own` and
    // `Event::Reclaim`.
    let mut pinned: Vec<ReclaimCandidate> = Vec::new();
    // Whether a non-retained candidate was deferred only because a retained (`kv_ro`) region still
    // had an unshared releasable tail. Paired with `retained_releasable > 0` at pass end so if
    // Stage 2 later discovers every retained tail is un-waitable, the pass ends `Exhausted`.
    let mut releasable_later = false;
    let mut any_unshared = false;
    let has_unshared_tail = |table: &[(storage::Segment, u32, u32)], retained: bool| -> bool {
        let shared = if retained {
            &shared_segments
        } else {
            &empty_shared
        };
        unshared_tail_start(table, shared) < table.len()
    };
    let mut retained_releasable = sorted_candidates
        .iter()
        .filter(|c| c.retained && has_unshared_tail(&c.table, c.retained))
        .count();
    // Retained (`kv_ro`) candidates that have not yet finished their unpinned harvest. Because
    // `reclaimable_tail_order` places all retained candidates strictly ahead of non-retained
    // (`kv_rw`) candidates, once every retained candidate has either exhausted its unshared tail or
    // left its remaining pinned tail to its running requests, `retained_unpinned_remaining` drops
    // to `0` and the pass harvests idle `kv_rw` tail segments strictly above `running_reach`
    // (preserving both `NoReclaimRwBeforeRoReleasable` for unpinned `kv_ro` and `NoStarveWriteArena`
    // for active `kv_rw` decode). Meanwhile `retained_releasable` keeps tracking any pinned retained
    // tail so `exhausted` reporting stays exact.
    let mut retained_unpinned_remaining = retained_releasable;

    // Harvest every unpinned or empty tail across all candidates; a pinned remainder stays with
    // the running requests that hold it.
    for mut candidate in sorted_candidates {
        if is_cancelled() {
            return Ok(None);
        }
        let remaining = bytes.saturating_sub(freed_bytes);
        if remaining == 0 {
            break;
        }
        let had_retained = candidate.retained && has_unshared_tail(&candidate.table, true);
        let region_shared = if candidate.retained {
            &shared_segments
        } else {
            &empty_shared
        };
        if tail_plan(
            &candidate.table,
            region_shared,
            candidate.reserved,
            candidate.unit_bytes,
            remaining,
        )
        .is_none()
        {
            if had_retained {
                retained_releasable = retained_releasable.saturating_sub(1);
                retained_unpinned_remaining = retained_unpinned_remaining.saturating_sub(1);
            }
            continue;
        }
        any_unshared = true;
        if !candidate.retained && retained_unpinned_remaining > 0 {
            releasable_later = true;
            continue;
        }
        let inbox = schedulers
            .get(candidate.scheduler)
            .ok_or_else(|| stopped(candidate.scheduler))?;

        let dual_info =
            match return_peer_borrowed_segments(background, &release_ctx, &mut candidate)? {
                PeerReturn::Ready(info) => info,
                // For `own` (`reclaim_own`), a retained borrowing peer that still holds borrowed
                // handles defers to Stage 2 so running requests can give way; for `Event::Reclaim`
                // (`!own`), nothing of the tail is releasable without them.
                PeerReturn::Held => {
                    if had_retained {
                        retained_unpinned_remaining = retained_unpinned_remaining.saturating_sub(1);
                        if !own {
                            retained_releasable = retained_releasable.saturating_sub(1);
                        }
                    }
                    if own {
                        pinned.push(candidate);
                    }
                    continue;
                }
                // The writable peer subregion's running requests hold the handles this tail lent it:
                // `NoStarveWriteArena` forbids starving `kv_rw`.
                PeerReturn::HeldWritable => {
                    if had_retained {
                        retained_unpinned_remaining = retained_unpinned_remaining.saturating_sub(1);
                        retained_releasable = retained_releasable.saturating_sub(1);
                    }
                    continue;
                }
                PeerReturn::Cancelled => return Ok(None),
            };
        let dual_peer = dual_info.as_ref().map(|info| info.peer_region);
        if let Some(info) = dual_info {
            let parked_released = release_parked_owned_tail(
                background,
                &release_ctx,
                inbox,
                &mut candidate,
                info,
                remaining,
                &mut tally,
            )?;
            freed_bytes = freed_bytes.saturating_add(parked_released);
            candidate.releasable_bytes = candidate.releasable_bytes.saturating_sub(parked_released);
        }
        let remaining = bytes.saturating_sub(freed_bytes);
        if remaining == 0 {
            break;
        }
        let Some((first, kept)) = tail_plan(
            &candidate.table,
            region_shared,
            candidate.reserved,
            candidate.unit_bytes,
            remaining,
        ) else {
            if had_retained {
                retained_unpinned_remaining = retained_unpinned_remaining.saturating_sub(1);
                if !has_unshared_tail(&candidate.table, true) {
                    retained_releasable = retained_releasable.saturating_sub(1);
                }
            }
            continue;
        };

        let mut tail = inspect_candidate_tail(inbox, &candidate, kept)?;

        // Harvest any already-empty tail strictly above `safe_reclaim_bound`.
        let mut released_empty_tail = false;
        if let Some(ref state) = tail
            && (state.reach > kept
                || (!candidate.retained && state.running_reach > 0 && state.running_reach == kept))
        {
            let part = candidate.part_bytes.max(1);
            let running_reach_bytes = u64::from(state.running_reach).saturating_mul(part);
            let safe_bytes = hlse_core::buffer_pool::safe_reclaim_bound(
                running_reach_bytes,
                u64::from(state.reach).saturating_mul(part),
            );
            let mut safe_units = u32::try_from(safe_bytes.div_ceil(part)).unwrap_or(u32::MAX);
            if !candidate.retained && state.running_reach > 0 && safe_units <= state.running_reach {
                safe_units = state.running_reach.saturating_add(1);
            }
            let partial_pos = Some(epoch::segments_covering(
                &candidate.table,
                candidate.reserved,
                safe_units,
                candidate.min_segments,
            ))
            .filter(|&pos| pos >= 1 && pos < candidate.table.len());
            if let Some(pos) = partial_pos {
                let partial_kept = candidate.table[pos].1.saturating_sub(candidate.reserved);
                let partial_kept_bytes = u64::from(partial_kept).saturating_mul(part);
                if hlse_core::buffer_pool::allows_switch_reclaim_bound(
                    candidate.retained,
                    retained_unpinned_remaining > 0,
                    running_reach_bytes,
                    partial_kept_bytes,
                ) {
                    // The tail past this bound needs no host copy: it holds no published block.
                    let outcome = release_ctx.ask_bound(
                        inbox,
                        candidate.scheduler,
                        candidate.number,
                        partial_kept,
                        std::sync::Arc::from([]),
                        Reservations::default(),
                    )?;
                    match outcome {
                        Some(Bounded::Reached(reached_units)) => {
                            let bounded = epoch::bounded_mapped_segments(
                                &candidate.table,
                                candidate.reserved,
                                reached_units,
                                candidate.min_segments,
                            );
                            let release_from = pos.max(bounded as usize);
                            if release_from < candidate.table.len() {
                                let released = release_region_tail(
                                    background,
                                    &release_ctx,
                                    inbox,
                                    &mut candidate,
                                    (release_from, bounded, dual_peer),
                                    "empty_tail",
                                    &mut tally,
                                )?;
                                freed_bytes = freed_bytes.saturating_add(released);
                                released_empty_tail = released > 0;
                            }
                        }
                        None => {
                            let bounded = u32::try_from(pos).unwrap_or(u32::MAX);
                            let released = release_region_tail(
                                background,
                                &release_ctx,
                                inbox,
                                &mut candidate,
                                (pos, bounded, dual_peer),
                                "empty_tail",
                                &mut tally,
                            )?;
                            freed_bytes = freed_bytes.saturating_add(released);
                            released_empty_tail = released > 0;
                        }
                        Some(Bounded::Ended(_)) => return Ok(None),
                        Some(
                            Bounded::Held { .. } | Bounded::Unkept { .. } | Bounded::Short { .. },
                        ) => {}
                    }
                }
            }
        }

        // A region whose empty tail the peer subregion maps is left as it is: the pass neither
        // offloads nor bounds it further.
        if candidate.left() {
            if had_retained {
                retained_unpinned_remaining = retained_unpinned_remaining.saturating_sub(1);
                retained_releasable = retained_releasable.saturating_sub(1);
            }
            continue;
        }

        let remaining = bytes.saturating_sub(freed_bytes);
        if remaining == 0 {
            break;
        }
        let Some((first, kept)) = (if released_empty_tail {
            tail_plan(
                &candidate.table,
                region_shared,
                candidate.reserved,
                candidate.unit_bytes,
                remaining,
            )
        } else {
            Some((first, kept))
        }) else {
            if had_retained {
                retained_unpinned_remaining = retained_unpinned_remaining.saturating_sub(1);
                if !has_unshared_tail(&candidate.table, true) {
                    retained_releasable = retained_releasable.saturating_sub(1);
                }
            }
            continue;
        };
        if released_empty_tail {
            tail = inspect_candidate_tail(inbox, &candidate, kept)?;
        }

        let past_running = tail.as_ref().map_or(0, |state| state.past_running);
        let running_reach_bytes = tail.as_ref().map_or(0, |state| {
            u64::from(state.running_reach).saturating_mul(candidate.part_bytes.max(1))
        });
        let kept_bytes = u64::from(kept).saturating_mul(candidate.part_bytes.max(1));

        // If running requests pin pages past `kept`, harvest any unpinned tail strictly above
        // `running_reach` (both cached tail on retained `kv_ro` and non-running idle/closing tail
        // strictly above `running_reach` on `kv_rw`), and leave the pinned remainder to its
        // running requests.
        if past_running > 0 {
            if let Some(ref state) = tail {
                let part = candidate.part_bytes.max(1);
                let safe_bytes = hlse_core::buffer_pool::safe_reclaim_bound(
                    u64::from(state.running_reach).saturating_mul(part),
                    u64::from(kept).saturating_mul(part),
                );
                let mut safe_units = u32::try_from(safe_bytes.div_ceil(part)).unwrap_or(u32::MAX);
                if !candidate.retained
                    && state.running_reach > 0
                    && safe_units <= state.running_reach
                {
                    safe_units = state.running_reach.saturating_add(1);
                }
                let unpinned_pos = Some(
                    epoch::segments_covering(
                        &candidate.table,
                        candidate.reserved,
                        safe_units,
                        candidate.min_segments,
                    )
                    .max(first),
                )
                .filter(|&pos| {
                    pos >= unshared_tail_start(&candidate.table, region_shared)
                        && pos < candidate.table.len()
                });
                if let Some(pos) = unpinned_pos {
                    let unpinned_kept = candidate.table[pos].1.saturating_sub(candidate.reserved);
                    let unpinned_kept_bytes = u64::from(unpinned_kept).saturating_mul(part);
                    if hlse_core::buffer_pool::allows_switch_reclaim_bound(
                        candidate.retained,
                        retained_unpinned_remaining > 0,
                        running_reach_bytes,
                        unpinned_kept_bytes,
                    ) {
                        let state = inspect_candidate_tail(inbox, &candidate, unpinned_kept)?;
                        let Some(SavedTail {
                            first: pos,
                            kept: unpinned_kept,
                            blocks,
                            reservations,
                        }) = offload_tail_unheld(
                            background,
                            &release_ctx,
                            inbox,
                            &candidate,
                            (pos, unpinned_kept),
                            state.as_ref(),
                            &mut tally,
                        )?
                        else {
                            if had_retained {
                                retained_unpinned_remaining =
                                    retained_unpinned_remaining.saturating_sub(1);
                                retained_releasable = retained_releasable.saturating_sub(1);
                            }
                            continue;
                        };
                        let outcome = release_ctx.ask_bound(
                            inbox,
                            candidate.scheduler,
                            candidate.number,
                            unpinned_kept,
                            blocks,
                            reservations.reservations(),
                        )?;
                        // The bound replied: its stores ended, and so do the tail's reservations.
                        drop(reservations);
                        match outcome {
                            Some(Bounded::Reached(reached_units)) => {
                                let bounded = epoch::bounded_mapped_segments(
                                    &candidate.table,
                                    candidate.reserved,
                                    reached_units,
                                    candidate.min_segments,
                                );
                                let release_from = pos.max(bounded as usize);
                                if release_from < candidate.table.len() {
                                    let released = release_region_tail(
                                        background,
                                        &release_ctx,
                                        inbox,
                                        &mut candidate,
                                        (release_from, bounded, dual_peer),
                                        "unpinned_tail",
                                        &mut tally,
                                    )?;
                                    freed_bytes = freed_bytes.saturating_add(released);
                                }
                            }
                            None => {
                                let bounded = u32::try_from(pos).unwrap_or(u32::MAX);
                                let released = release_region_tail(
                                    background,
                                    &release_ctx,
                                    inbox,
                                    &mut candidate,
                                    (pos, bounded, dual_peer),
                                    "unpinned_tail",
                                    &mut tally,
                                )?;
                                freed_bytes = freed_bytes.saturating_add(released);
                            }
                            Some(Bounded::Held {
                                units,
                                reach,
                                lends,
                                ..
                            }) => {
                                candidate.has_standing_lends |= lends > 0;
                                if let Some((partial, bounded)) = partial_release_from(
                                    inbox,
                                    &candidate,
                                    unpinned_kept,
                                    units,
                                    reach,
                                )? {
                                    let released = release_region_tail(
                                        background,
                                        &release_ctx,
                                        inbox,
                                        &mut candidate,
                                        (partial, bounded, dual_peer),
                                        "unpinned_tail_partial",
                                        &mut tally,
                                    )?;
                                    freed_bytes = freed_bytes.saturating_add(released);
                                }
                            }
                            Some(Bounded::Ended(_)) => return Ok(None),
                            Some(Bounded::Unkept { .. } | Bounded::Short { .. }) => {}
                        }
                        if freed_bytes >= bytes {
                            break;
                        }
                    }
                }
            }
            if had_retained {
                retained_unpinned_remaining = retained_unpinned_remaining.saturating_sub(1);
                if !has_unshared_tail(&candidate.table, true) {
                    retained_releasable = retained_releasable.saturating_sub(1);
                }
            }
            if own {
                if let Some((_, exact_kept)) = tail_plan(
                    &candidate.table,
                    region_shared,
                    candidate.reserved,
                    candidate.unit_bytes,
                    bytes.saturating_sub(freed_bytes),
                ) {
                    let exact_kept_bytes =
                        u64::from(exact_kept).saturating_mul(candidate.part_bytes.max(1));
                    if hlse_core::buffer_pool::allows_switch_reclaim_bound(
                        candidate.retained,
                        retained_releasable > 0,
                        running_reach_bytes,
                        exact_kept_bytes,
                    ) {
                        pinned.push(candidate);
                    }
                }
            } else if retained_releasable > 0 {
                releasable_later = true;
            }
            continue;
        }

        if !hlse_core::buffer_pool::allows_switch_reclaim_bound(
            candidate.retained,
            retained_unpinned_remaining > 0,
            running_reach_bytes,
            kept_bytes,
        ) {
            if retained_releasable > 0 {
                releasable_later = true;
            }
            continue;
        }

        let Some(SavedTail {
            first,
            kept,
            blocks,
            reservations,
        }) = offload_tail_unheld(
            background,
            &release_ctx,
            inbox,
            &candidate,
            (first, kept),
            tail.as_ref(),
            &mut tally,
        )?
        else {
            if had_retained {
                retained_unpinned_remaining = retained_unpinned_remaining.saturating_sub(1);
                retained_releasable = retained_releasable.saturating_sub(1);
            }
            continue;
        };

        let outcome = release_ctx.ask_bound(
            inbox,
            candidate.scheduler,
            candidate.number,
            kept,
            blocks,
            reservations.reservations(),
        )?;
        // The bound replied: its stores ended, and so do the tail's reservations.
        drop(reservations);
        let release_plan = match outcome {
            Some(Bounded::Reached(reached_units)) => {
                let bounded = epoch::bounded_mapped_segments(
                    &candidate.table,
                    candidate.reserved,
                    reached_units,
                    candidate.min_segments,
                );
                let release_from = first.max(bounded as usize);
                (release_from < candidate.table.len()).then_some((release_from, bounded))
            }
            None => Some((first, u32::try_from(first).unwrap_or(u32::MAX))),
            Some(Bounded::Held {
                units,
                reach,
                requests,
                lends,
            }) => {
                if let Some((pos, bounded)) =
                    partial_release_from(inbox, &candidate, kept, units, reach)?
                {
                    let released = release_region_tail(
                        background,
                        &release_ctx,
                        inbox,
                        &mut candidate,
                        (pos, bounded, dual_peer),
                        "harvest_partial",
                        &mut tally,
                    )?;
                    freed_bytes = freed_bytes.saturating_add(released);
                }
                // Pages still lie past the bound: running requests own them, map cached
                // blocks there, an active same-epoch P/D handoff lend stands on them, or an import
                // still reads them. For `own`, running requests give way in Stage 2; for
                // `Event::Reclaim` (`!own`), running requests keep theirs while same-epoch P/D
                // standing lends on retained (or sole-arena) regions wait once in Stage 2 under an
                // armed allocator bound (without yielding running requests), and non-request
                // holders (e.g. an import reading a lend) let them go by themselves.
                let wait_lends = lends > 0 && (candidate.retained || retained_releasable == 0);
                let has_stage2_holders = if own {
                    requests > 0 || wait_lends
                } else {
                    wait_lends
                };
                let allows_wait = has_stage2_holders
                    && bytes > freed_bytes
                    && !candidate.left()
                    && hlse_core::buffer_pool::allows_switch_reclaim_bound(
                        candidate.retained,
                        retained_releasable > 0,
                        u64::from(reach).saturating_mul(candidate.part_bytes.max(1)),
                        kept_bytes,
                    );
                if had_retained {
                    retained_unpinned_remaining = retained_unpinned_remaining.saturating_sub(1);
                    if !has_unshared_tail(&candidate.table, true) || !allows_wait {
                        retained_releasable = retained_releasable.saturating_sub(1);
                    }
                }
                if allows_wait {
                    candidate.has_standing_lends |= wait_lends;
                    pinned.push(candidate);
                } else if !own {
                    let held_past = reach > kept;
                    if requests > 0 {
                        if retained_releasable > 0 {
                            releasable_later = true;
                        }
                    } else if held_past && lends == 0 {
                        tally.held_past = true;
                    }
                }
                continue;
            }
            Some(Bounded::Ended(_)) => return Ok(None),
            Some(Bounded::Unkept { .. } | Bounded::Short { .. }) => None,
        };
        if let Some((pos, bounded)) = release_plan {
            let released = release_region_tail(
                background,
                &release_ctx,
                inbox,
                &mut candidate,
                (pos, bounded, dual_peer),
                "harvest",
                &mut tally,
            )?;
            freed_bytes = freed_bytes.saturating_add(released);
        }
        if had_retained {
            retained_unpinned_remaining = retained_unpinned_remaining.saturating_sub(1);
            if !has_unshared_tail(&candidate.table, true) {
                retained_releasable = retained_releasable.saturating_sub(1);
            }
        }
    }

    // Stage 2 yields running holders only for the epoch's own generation/sanitizer (`own`, via
    // `reclaim_own`), and awaits same-epoch P/D standing lends (`await_lends`, without yielding
    // running requests) for both `own` and Storage Server `Event::Reclaim` (`!own`).
    if !is_cancelled() && freed_bytes < bytes && !pinned.is_empty() {
        /// A yielding bound under way: its candidate, the first segment and units it keeps, the
        /// peer of a dual region, its reply, the reservations its stores take, which end once the
        /// bound replied or was lifted, the published blocks past it, whether it yields running
        /// holders, and whether it may await same-epoch P/D handoff lends.
        type BoundEntry<'r> = (
            ReclaimCandidate,
            usize,
            u32,
            Option<u8>,
            crossbeam_channel::Receiver<Bounded>,
            host::HostReservations<'r>,
            std::sync::Arc<[storage::Key]>,
            bool,
            bool,
        );

        /// RAII guard lifting `Message::Bound` for every still-waiting candidate on any exit path
        /// (cancellation, error `?`, disconnected reply, or normal exit); the reservations of a
        /// lifted bound end after its lift was sent.
        struct BoundWaiters<'a> {
            schedulers: &'a [Sender<Message>],
            entries: Vec<BoundEntry<'a>>,
        }

        impl Drop for BoundWaiters<'_> {
            fn drop(&mut self) {
                for (c, ..) in &self.entries {
                    if let Some(inbox) = self.schedulers.get(c.scheduler) {
                        let _ = inbox.send(Message::LiftBound(Some(c.number)));
                    }
                }
            }
        }

        /// RAII guard unregistering a Stage-2 `ReclaimState::cancel_waiters` entry on every
        /// exit path, including `?` errors and disconnected scheduler channels.
        struct CancelRegistration<'a> {
            switch_host: &'a Mutex<ReclaimState>,
            waiter_id: u64,
        }

        impl Drop for CancelRegistration<'_> {
            fn drop(&mut self) {
                lock(self.switch_host).unregister_cancel_waiter(self.waiter_id);
            }
        }

        let mut waiting = BoundWaiters {
            schedulers,
            entries: Vec::with_capacity(pinned.len()),
        };
        let mut promised = 0u64;
        for mut candidate in pinned {
            if is_cancelled() {
                return Ok(None);
            }
            let remaining = bytes.saturating_sub(freed_bytes).saturating_sub(promised);
            if remaining == 0 {
                break;
            }
            let region_shared = if candidate.retained {
                &shared_segments
            } else {
                &empty_shared
            };
            let inbox = schedulers
                .get(candidate.scheduler)
                .ok_or_else(|| stopped(candidate.scheduler))?;
            let dual_info =
                match return_peer_borrowed_segments(background, &release_ctx, &mut candidate)? {
                    PeerReturn::Ready(info) => info,
                    PeerReturn::Held | PeerReturn::HeldWritable => continue,
                    PeerReturn::Cancelled => return Ok(None),
                };
            let dual_peer = dual_info.as_ref().map(|info| info.peer_region);
            if let Some(info) = dual_info {
                let parked_released = release_parked_owned_tail(
                    background,
                    &release_ctx,
                    inbox,
                    &mut candidate,
                    info,
                    remaining,
                    &mut tally,
                )?;
                freed_bytes = freed_bytes.saturating_add(parked_released);
            }
            let remaining = bytes.saturating_sub(freed_bytes).saturating_sub(promised);
            if remaining == 0 {
                break;
            }
            let Some((first, kept)) = tail_plan(
                &candidate.table,
                region_shared,
                candidate.reserved,
                candidate.unit_bytes,
                remaining,
            ) else {
                continue;
            };
            let tail = inspect_candidate_tail(inbox, &candidate, kept)?;
            let running_reach_bytes = tail.as_ref().map_or(0, |state| {
                u64::from(state.running_reach).saturating_mul(candidate.part_bytes.max(1))
            });
            let kept_bytes = u64::from(kept).saturating_mul(candidate.part_bytes.max(1));
            if !hlse_core::buffer_pool::allows_switch_reclaim_bound(
                candidate.retained,
                retained_releasable > 0,
                running_reach_bytes,
                kept_bytes,
            ) {
                if !own && retained_releasable > 0 {
                    releasable_later = true;
                }
                continue;
            }
            let Some(SavedTail {
                first,
                kept,
                blocks,
                reservations,
            }) = offload_tail_unheld(
                background,
                &release_ctx,
                inbox,
                &candidate,
                (first, kept),
                tail.as_ref(),
                &mut tally,
            )?
            else {
                continue;
            };
            // The running requests that hold the blocks past the bound give way once the host
            // keeps them, their stores taking the units the tail reserved; the scheduler learns
            // which they are from the blocks themselves (read-only published blocks carry no
            // `OwnerLedger` owner, so `past_running` is 0 even when running requests hold them).
            //
            // Awaiting same-epoch P/D handoff lends (`await_lends`) is authorized only on
            // retained (or sole-arena) regions AND only when either earlier stages already freed
            // device bytes or `gpu_free_bytes` holds at least one tail segment (`segment_bytes`):
            // on a 99.9%-full GPU with zero freed bytes, a cross-host lend's `TransferServer`
            // staging allocation could hit `physical_shortfall > 0` and wait on this reclaim pass,
            // so skipping `waiting_lends` breaks any AB-BA cycle while still allowing local
            // running-request yields (`yields: true`) to free headroom.
            let yields = own
                && (tail.as_ref().is_some_and(|state| state.past_running > 0)
                    || !blocks.is_empty());
            let segment_bytes = candidate
                .table
                .get(first)
                .map_or(candidate.unit_bytes, |&(_, _, units)| {
                    u64::from(units).saturating_mul(candidate.unit_bytes)
                });
            let await_lends = (candidate.retained || retained_releasable == 0)
                && (freed_bytes > 0 || gpu_free_bytes >= segment_bytes);
            if !yields && !(candidate.has_standing_lends && await_lends) {
                if candidate.retained {
                    retained_releasable = retained_releasable.saturating_sub(1);
                }
                continue;
            }
            for &(_, _, units) in &candidate.table[first..] {
                promised =
                    promised.saturating_add(u64::from(units).saturating_mul(candidate.unit_bytes));
            }
            let (reply_tx, reply_rx) = crossbeam_channel::bounded(1);
            inbox
                .send(Message::Bound(
                    candidate.number,
                    kept,
                    None,
                    BoundMode::Reclaim {
                        tail: std::sync::Arc::clone(&blocks),
                        yields,
                        await_lends,
                        reservations: reservations.reservations(),
                    },
                    reply_tx,
                ))
                .map_err(|_| stopped(candidate.scheduler))?;
            waiting.entries.push((
                candidate,
                first,
                kept,
                dual_peer,
                reply_rx,
                reservations,
                blocks,
                yields,
                await_lends,
            ));
        }

        if !waiting.entries.is_empty() && freed_bytes < bytes {
            let Some((waiter_id, cancel_rx)) =
                lock(switch_host).register_cancel_waiter(gpu, start_lift_epoch, active_group)
            else {
                return Ok(None);
            };
            let _cancel_guard = CancelRegistration {
                switch_host,
                waiter_id,
            };
            let mut cancelled = false;
            while !waiting.entries.is_empty() && freed_bytes < bytes {
                let chosen = {
                    let mut select = Select::new();
                    let cancel_idx = select.recv(&cancel_rx);
                    for (_, _, _, _, rx, _, _, _, _) in &waiting.entries {
                        select.recv(rx);
                    }
                    let oper = select.select();
                    let idx = oper.index();
                    if idx == cancel_idx {
                        let _ = oper.recv(&cancel_rx);
                        None
                    } else {
                        let pos = idx - 1;
                        let outcome = oper.recv(&waiting.entries[pos].4).ok();
                        Some((pos, outcome))
                    }
                };
                let Some((pos, outcome)) = chosen else {
                    cancelled = true;
                    break;
                };
                // The bound replied: its stores ended, and its reservations end with this entry,
                // unless it found them short and is bound again with renewed ones.
                let (
                    mut candidate,
                    first,
                    kept,
                    dual_peer,
                    _,
                    mut reservations,
                    blocks,
                    yields,
                    await_lends,
                ) = waiting.entries.remove(pos);
                let inbox = schedulers
                    .get(candidate.scheduler)
                    .ok_or_else(|| stopped(candidate.scheduler))?;
                match outcome {
                    Some(Bounded::Reached(reached_units)) => {
                        let bounded = epoch::bounded_mapped_segments(
                            &candidate.table,
                            candidate.reserved,
                            reached_units,
                            candidate.min_segments,
                        );
                        let release_from = first.max(bounded as usize);
                        if release_from < candidate.table.len() {
                            let released = release_region_tail(
                                background,
                                &release_ctx,
                                inbox,
                                &mut candidate,
                                (release_from, bounded, dual_peer),
                                "wait",
                                &mut tally,
                            )?;
                            freed_bytes = freed_bytes.saturating_add(released);
                        }
                    }
                    None => return Err(stopped(candidate.scheduler)),
                    Some(Bounded::Held {
                        units,
                        reach,
                        requests,
                        lends,
                    }) => {
                        if requests == 0 && lends == 0 && candidate.retained {
                            retained_releasable = retained_releasable.saturating_sub(1);
                        }
                        if let Some((pos, bounded)) =
                            partial_release_from(inbox, &candidate, kept, units, reach)?
                        {
                            let released = release_region_tail(
                                background,
                                &release_ctx,
                                inbox,
                                &mut candidate,
                                (pos, bounded, dual_peer),
                                "wait_partial",
                                &mut tally,
                            )?;
                            freed_bytes = freed_bytes.saturating_add(released);
                        }
                    }
                    Some(Bounded::Ended(_)) => {
                        cancelled = true;
                        break;
                    }
                    Some(Bounded::Unkept { requests, failure }) => {
                        anyhow::bail!(
                            "the host could not preserve the KV of {requests} requests blocking \
                             region {}: {failure}",
                            candidate.number
                        );
                    }
                    Some(Bounded::Short { needs }) => {
                        // The bound preempted nothing and stored nothing: its stores need more
                        // units than the tail's reservations hold. Reserve exactly what they need
                        // and bound again, or leave the tail with the host bytes it lacks.
                        match host::renew_switch_host(
                            background,
                            &release_ctx,
                            &mut reservations,
                            &needs,
                        )? {
                            Ok(()) => {
                                let (reply_tx, reply_rx) = crossbeam_channel::bounded(1);
                                inbox
                                    .send(Message::Bound(
                                        candidate.number,
                                        kept,
                                        None,
                                        BoundMode::Reclaim {
                                            tail: std::sync::Arc::clone(&blocks),
                                            yields,
                                            await_lends,
                                            reservations: reservations.reservations(),
                                        },
                                        reply_tx,
                                    ))
                                    .map_err(|_| stopped(candidate.scheduler))?;
                                waiting.entries.push((
                                    candidate,
                                    first,
                                    kept,
                                    dual_peer,
                                    reply_rx,
                                    reservations,
                                    blocks,
                                    yields,
                                    await_lends,
                                ));
                            }
                            Err(missing) => {
                                tracing::info!(
                                    gpu = %platform::DeviceUuid(release_ctx.gpu),
                                    region = candidate.number,
                                    ?needs,
                                    missing,
                                    "the host cannot hold the units a yielding bound's stores need"
                                );
                                tally.host_shortfall = Some(
                                    tally
                                        .host_shortfall
                                        .map_or(missing, |prior| prior.min(missing)),
                                );
                            }
                        }
                    }
                }
            }
            drop(_cancel_guard);
            drop(waiting);
            if cancelled || is_cancelled() {
                return Ok(None);
            }
        }
    }

    if is_cancelled() {
        return Ok(None);
    }
    // A pass that freed nothing ends exhausted unless a later pass can free something without
    // any request giving way (for `Event::Reclaim`): a retained region still kept an un-exhausted
    // tail, a tail was left because its peer subregion maps it, or a bound was held by pages
    // something other than a running request keeps. For the epoch's own generation (`own`),
    // running requests already gave way in Stage 2 and no later pass is asked, so only a
    // peer-borrowed tail keeps the pass non-exhausted.
    let held_now = if own {
        tally.borrowed
    } else {
        (releasable_later && retained_releasable > 0 && any_unshared)
            || tally.borrowed
            || tally.held_past
    };
    if freed_bytes == 0
        && let Some(missing) = tally.host_shortfall
    {
        anyhow::bail!(
            "preserving the smallest releasable cache tail requires {missing} additional host \
             bytes beyond what the deployment's host KV budget (`kv_cache_config.host_gib`) and \
             the hosts' memory hold"
        );
    }
    let reclaimed = if freed_bytes == 0 && !held_now {
        Reclaimed::Exhausted
    } else {
        Reclaimed::Freed { bytes: freed_bytes }
    };
    Ok(Some((reclaimed, tally.credited_peers)))
}

#[cfg(test)]
mod tests;
