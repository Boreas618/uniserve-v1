//! Storage Server GPU-reclaim watcher (`Event::Reclaim` / `Event::LiftReclaim`) and switch-time
//! host-offload handler.
//!
//! When a peer process or incoming epoch hits a whole-GPU or deployment-quota limit, the Storage
//! Server emits `Event::Reclaim { gpu, bytes }` on the serving head's connection without blocking
//! the server's main loop. [`ReclaimWatch`] polls the head socket asynchronously and delivers each
//! event to `MainProcess`, which runs [`reclaim_gpu`] on the serial operations thread:
//!
//! 1. **Empty tail fast path**: inspects whether any page reaches past the target unit bound
//!    (`Message::InspectTail`); if the tail is already free, skips host attachment and copies.
//! 2. **Lazy temporary host offload**: when unheld cached blocks lie past the bound and the
//!    deployment runs with `host_tier = false`, attaches a temporary canonical host region via
//!    Interface v19 (`AttachHost`, reusing `layout::host_kv` so same-layout successors share it),
//!    maps rank `HostPart`s, and offloads **only** unheld cached blocks (`Message::DemoteUnheld`),
//!    leaving the deployment's `host_tier = false` steady-state configuration unchanged.
//! 3. **Non-preempting wait**: waits for running requests holding pages past the bound via
//!    `Message::Bound(..., yields = false)` without ever preempting running requests.
//! 4. **Tail withdrawal & release**: withdraws and releases all free tail segments (including any
//!    partial tail strictly above `reach` when a wait expires) and replies `Reclaimed { gpu,
//!    exhausted }`.
//! 5. **Lift & detach**: on `Event::LiftReclaim { gpu }`, the control thread immediately cancels
//!    any active bound (`Message::LiftBound`), and the serial operations thread regrows the KV
//!    cache (`epoch::grow`) and detaches temporary switch host regions (`DetachHost`) once no
//!    reclaim remains active.

mod host;
mod peer_return;
mod state;
mod watch;

pub(crate) use host::{adopt_existing_switch_host, detach_switch_host, lift_reclaim};
pub(crate) use state::SwitchHostState;
pub(crate) use watch::{ReclaimSignal, ReclaimWatch};

use std::collections::BTreeSet;
use std::sync::Mutex;
use std::time::{Duration, Instant};

use anyhow::Result;
use crossbeam_channel::Sender;
use proto::config::EngineConfig;
use service::lock;

use self::peer_return::{
    PeerReturn, offload_tail_unheld, partial_release_from, release_parked_owned_tail,
    release_region_tail, return_peer_borrowed_segments,
};
use self::state::GroupClaim;
use crate::process::topology::binding::WeightBinding;
use crate::process::updates::epoch::{self, ask, stopped};
use crate::scheduler::{Bounded, Message};
use crate::storage::client::{ReclaimGpuInfo, StorageClient};

/// Runs a coalesced `Event::Reclaim` job dispatched for `gpu` on a detached reclaim worker,
/// coalescing sibling GPUs that share the same TP/TEP KV region(s) into one unified Pass 1 /
/// Pass 2 pass while allowing disjoint GPU/region groups to reclaim in parallel.
pub(crate) fn reclaim_queued_gpu(
    schedulers: &[Sender<Message>],
    head: &StorageClient,
    binding: &WeightBinding,
    switch_host: &Mutex<SwitchHostState>,
    config: &EngineConfig,
    gpu: [u8; 16],
) -> Result<()> {
    let _worker_guard = lock(switch_host).enter_worker();
    let Some((bytes, start_lift_epoch)) = lock(switch_host).take_queued(gpu) else {
        return Ok(());
    };
    reclaim_gpu_with_budgets_at(
        schedulers,
        head,
        binding,
        switch_host,
        config,
        (gpu, bytes, start_lift_epoch),
        (FAST_RECLAIM_WAIT, RECLAIM_WAIT_BUDGET, true),
    )
}

/// Short settle timeout for empty-tail and unpinned (`past_running == 0`) fast-harvest bounds in
/// Pass 1: normally finishes in one batch + `Resize` round-trip (~5-20 ms) and never blocks
/// sibling regions behind a long running-request wait.
const FAST_RECLAIM_WAIT: Duration = Duration::from_secs(2);

/// Total non-preempting wait budget shared across ALL pinned (`past_running > 0`) candidate
/// regions of a single `Event::Reclaim` in Pass 2 (`yields = false`). Strictly below one-third of
/// the Storage Server's 30 s `DEFAULT_PENDING_DEADLINE` so Pass 2 exits `Message::Bound` in waves,
/// runs `partial_release_from` on newly drained tail pages, and reports `Reclaimed(exhausted =
/// false)` well before the Storage Server expires the pending admission.
const RECLAIM_WAIT_BUDGET: Duration = Duration::from_secs(8);

/// Incremental Pass 2 checkpoint slice within [`RECLAIM_WAIT_BUDGET`]: after each wave slice
/// returns `Bounded::Held`, any newly drained tail segments in `[reach..units)` are immediately
/// withdrawn and released to the Storage Server and newly unheld blocks are offloaded before the
/// next slice resumes, instead of holding partial progress back until the full 8 s budget expires.
const PASS2_WAVE_SLICE: Duration = Duration::from_secs(2);

/// Splits the remaining shared Pass 2 wait budget (`budget_end`) evenly across
/// `remaining_candidates`, returning `None` once the shared budget is exhausted.
fn wait_slice(now: Instant, budget_end: Instant, remaining_candidates: usize) -> Option<Instant> {
    let remaining = budget_end.checked_duration_since(now)?;
    if remaining.is_zero() {
        return None;
    }
    let divisor = u32::try_from(remaining_candidates.max(1)).unwrap_or(u32::MAX);
    Some(now + remaining / divisor)
}

/// Poll cadence while awaiting a scheduler `Message::Bound` reply so a concurrent
/// `Event::LiftReclaim` or `Command::Grow` that raced ahead of `Message::Bound` immediately
/// re-issues `Message::LiftBound` and aborts without waiting for the multi-second Pass 2 deadline.
const BOUND_CANCEL_POLL: Duration = Duration::from_millis(25);

/// RAII guard ensuring an active reclaim group's region claims are always released from
/// [`SwitchHostState`] on early return or error.
struct ActiveGroupGuard<'a> {
    switch_host: &'a Mutex<SwitchHostState>,
    gid: Option<u64>,
}

impl<'a> ActiveGroupGuard<'a> {
    fn new(switch_host: &'a Mutex<SwitchHostState>, gid: Option<u64>) -> Self {
        Self { switch_host, gid }
    }

    fn gid(&self) -> Option<u64> {
        self.gid
    }

    /// Releases the active group and returns all non-cancelled coalesced GPUs (or `[fallback_gpu]`
    /// for direct ungrouped test invocations).
    fn finish(&mut self, fallback_gpu: [u8; 16], fallback_lift_epoch: u64) -> Vec<[u8; 16]> {
        if let Some(gid) = self.gid.take() {
            lock(self.switch_host).finish_group(gid)
        } else if lock(self.switch_host).is_reclaim_cancelled(fallback_gpu, fallback_lift_epoch) {
            Vec::new()
        } else {
            vec![fallback_gpu]
        }
    }
}

impl Drop for ActiveGroupGuard<'_> {
    fn drop(&mut self) {
        if let Some(gid) = self.gid.take() {
            let _ = lock(self.switch_host).finish_group(gid);
        }
    }
}

/// Parameters shared by every region-tail withdrawal/release inside one [`reclaim_gpu`] run.
pub(super) struct ReleaseContext<'a> {
    pub(super) schedulers: &'a [Sender<Message>],
    pub(super) head: &'a StorageClient,
    pub(super) binding: &'a WeightBinding,
    pub(super) switch_host: &'a Mutex<SwitchHostState>,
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

    /// Sends a non-preempting `Message::Bound` to `inbox` and awaits its outcome while polling
    /// [`Self::is_cancelled`] every [`BOUND_CANCEL_POLL`]. If a concurrent `LiftReclaim` or
    /// `Command::Grow` raced ahead of sending `Message::Bound`, sends `Message::LiftBound` and
    /// returns `Ok(Some(Bounded::Ended(0)))` immediately instead of waiting for `deadline`.
    pub(super) fn ask_bound(
        &self,
        inbox: &Sender<Message>,
        scheduler: usize,
        region: u8,
        kept: u32,
        deadline: Instant,
    ) -> Result<Option<Bounded>> {
        ask_bound_until_cancelled(inbox, (scheduler, region, kept, deadline), || {
            self.is_cancelled()
        })
    }
}

/// Sends a non-preempting `Message::Bound` and aborts immediately via `Message::LiftBound` if
/// `switch_host` records cancellation for `(gpu, start_lift_epoch)` while waiting.
#[cfg(test)]
pub(super) fn ask_bound_with_state(
    inbox: &Sender<Message>,
    (scheduler, region, kept, deadline): (usize, u8, u32, Instant),
    switch_host: &Mutex<SwitchHostState>,
    (gpu, start_lift_epoch): ([u8; 16], u64),
) -> Result<Option<Bounded>> {
    ask_bound_until_cancelled(inbox, (scheduler, region, kept, deadline), || {
        lock(switch_host).is_reclaim_cancelled(gpu, start_lift_epoch)
    })
}

fn ask_bound_until_cancelled(
    inbox: &Sender<Message>,
    (scheduler, region, kept, deadline): (usize, u8, u32, Instant),
    is_cancelled: impl Fn() -> bool,
) -> Result<Option<Bounded>> {
    if is_cancelled() {
        return Ok(Some(Bounded::Ended(0)));
    }
    let (reply_tx, reply_rx) = crossbeam_channel::bounded(1);
    inbox
        .send(Message::Bound(region, kept, deadline, false, reply_tx))
        .map_err(|_| stopped(scheduler))?;
    loop {
        match reply_rx.recv_timeout(BOUND_CANCEL_POLL) {
            Ok(outcome) => return Ok(Some(outcome)),
            Err(crossbeam_channel::RecvTimeoutError::Disconnected) => {
                return Err(stopped(scheduler));
            }
            Err(crossbeam_channel::RecvTimeoutError::Timeout) => {
                if is_cancelled() {
                    let _ = inbox.send(Message::LiftBound(Some(region)));
                    return Ok(Some(Bounded::Ended(0)));
                }
            }
        }
    }
}

/// Queries `gpu`'s Storage Server reclaim context (`host_link_bytes_per_second`,
/// `shared_cache_segments`, `has_other_epoch`) from the host that owns `gpu` (local `head` on
/// this host, or the peer's local `hosts` connection over the peer link).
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
/// owns `gpu` (the peer's local `hosts` connection for a peer GPU, or local `head` otherwise).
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

/// Queries authoritative tail occupancy from `BufferPool` (`Request::Tail`) and classifies
/// unheld tail blocks on the owning scheduler (`Message::InspectTail`).
pub(super) fn inspect_candidate_tail(
    head: &StorageClient,
    inbox: &Sender<Message>,
    candidate: &ReclaimCandidate,
    kept: u32,
) -> Result<Option<(crate::scheduler::TailState, Vec<storage::Key>)>> {
    let part = candidate.part_bytes.max(1);
    let bound_bytes = u64::from(kept).saturating_mul(part);
    let (pool_reach_bytes, pool_running_reach_bytes, unheld_keys) =
        head.region_tail(&candidate.name, bound_bytes)?;
    let Some(mut tail) = ask(std::slice::from_ref(inbox), |reply| {
        Message::InspectTail(candidate.number, kept, unheld_keys.clone(), reply)
    })?
    .into_iter()
    .next() else {
        return Ok(None);
    };
    let pool_reach = u32::try_from(pool_reach_bytes.div_ceil(part)).unwrap_or(u32::MAX);
    let pool_running_reach =
        u32::try_from(pool_running_reach_bytes.div_ceil(part)).unwrap_or(u32::MAX);
    tail.reach = tail.reach.max(pool_reach);
    tail.running_reach = tail.running_reach.max(pool_running_reach);
    if pool_running_reach > kept && tail.past_running == 0 {
        tail.past_running = 1;
    }
    if !unheld_keys.is_empty() && tail.past_unowned == 0 {
        tail.past_unowned = unheld_keys.len();
    }
    Ok(Some((tail, unheld_keys)))
}

/// Candidate KV region on `gpu` inspected before reclaiming so regions with an empty tail or
/// zero running requests past the target bound are always reclaimed before regions pinned by live
/// requests (e.g., dual-arena read-only prefix cache `kv_ro` ahead of active read-write `kv_rw`).
pub(super) struct ReclaimCandidate {
    pub(super) index: usize,
    pub(super) name: String,
    pub(super) number: u8,
    pub(super) retained: bool,
    pub(super) unsegmented: bool,
    pub(super) scheduler: usize,
    pub(super) reserved: u32,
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
}

/// Whether a candidate blocked by running requests or `NoStarveWriteArena` should keep
/// `exhausted = false` because non-starving progress remains possible on this GPU.
///
/// Returns `true` when either:
/// - `allows_bound` is `true` (a non-preempting Pass 2 `Message::Bound` is permitted, such as on
///   retained `kv_ro` or single-arena KV), or
/// - `has_retained_releasable` is `true` (another retained `kv_ro` region still holds unshared
///   releasable segments on this GPU).
///
/// Returns `false` once every retained `kv_ro` region has reached its minimum floor (`from = 1`)
/// and `NoStarveWriteArena` forbids bounding the remaining writable `kv_rw` below `running_reach`:
/// after `Step 1a` (`empty_tail`) harvests any free tail above `running_reach`, no further
/// non-starving reclaim is possible, so reporting `exhausted = true` prevents tight
/// `Event::Reclaim` spin loops.
pub(super) const fn running_block_keeps_non_exhausted(
    allows_bound: bool,
    has_retained_releasable: bool,
) -> bool {
    allows_bound || has_retained_releasable
}

/// Computes the fewest tail segments (from segment 1 upward) of `table` needed to free at least
/// `needed_bytes` of unshared physical GPU memory (segments in `shared_segments` are held by
/// another epoch too and free 0 physical bytes when released), returning `(first_segment,
/// kept_units)`.
pub(super) fn tail_plan(
    table: &[(storage::Segment, u32, u32)],
    shared_segments: &std::collections::BTreeSet<storage::Segment>,
    reserved: u32,
    unit_bytes: u64,
    needed_bytes: u64,
) -> Option<(usize, u32)> {
    if table.len() <= 1 || needed_bytes == 0 {
        return None;
    }
    let has_unshared = table
        .iter()
        .skip(1)
        .any(|(seg, _, _)| !shared_segments.contains(seg));
    if !has_unshared {
        return None;
    }
    let first = (1..table.len())
        .rev()
        .find(|&first| {
            let units: u64 = table
                .iter()
                .skip(first)
                .filter(|(seg, _, _)| !shared_segments.contains(seg))
                .map(|&(_, _, units)| u64::from(units))
                .sum();
            units.saturating_mul(unit_bytes) >= needed_bytes
        })
        .unwrap_or(1);
    let &(_, start, _) = table.get(first)?;
    Some((first, start.saturating_sub(reserved)))
}

/// Unpinned-tail headroom target for retained `kv_ro` arenas during Pass 1 switch reclaim.
///
/// Successor startup allocates weights, workspaces, and CUDA graph pools in dozens of small
/// increments (a few MiB to tens of MiB). Freeing only exact `bytes` leaves near-zero headroom
/// and triggers a rapid storm of 1–5 segment reclaim cycles, each paying full `InspectTail` +
/// `Bound` + 4-rank `retain` overhead. When a retained `kv_ro` arena holds abundant unpinned tail
/// strictly above `running_reach`, harvesting up to one 2 GiB quantum in a single Pass 1 shrink
/// amortizes synchronization overhead across subsequent startup allocations without touching
/// pinned running requests or Pass 2 waits.
const SWITCH_RECLAIM_PASS1_HEADROOM: u64 = 2 << 30;

/// Computes the Pass 1 harvest byte target for one candidate region.
///
/// Expands small demands up to `quantum` strictly on retained `kv_ro` arenas with large releasable
/// capacity (`>= 4 * quantum`), capped by both `unpinned_tail_bytes` (never encroaching on
/// `running_reach`) and `releasable_bytes / 4`. Non-retained arenas (`kv_rw`), Pass 2 waits, and
/// small pools always receive exact `required`.
pub(super) fn switch_reclaim_pass1_target(
    required: u64,
    retained: bool,
    unpinned_tail_bytes: u64,
    releasable_bytes: u64,
    quantum: u64,
) -> u64 {
    if !retained || quantum == 0 || releasable_bytes < quantum.saturating_mul(4) {
        return required;
    }
    let headroom = quantum.min(unpinned_tail_bytes).min(releasable_bytes / 4);
    required.max(headroom)
}

/// Responds to `Event::Reclaim { gpu, bytes }` on the serial operations thread without preempting
/// any running request (`yields = false`).
///
/// Executes in two passes so a pinned region (`past_running > 0`) never stalls harvesting free
/// space from sibling regions:
/// 1. **Pass 1 (fast harvest across all candidate regions)**: harvests empty tail segments above
///    `reach`, offloads unheld cached tail blocks, and immediately shrinks every unpinned region
///    (`past_running == 0`) under [`FAST_RECLAIM_WAIT`], deferring pinned regions without waiting.
/// 2. **Pass 2 (shared bounded wait)**: only when Pass 1 freed less than `bytes`, waits across
///    deferred pinned regions under one shared [`RECLAIM_WAIT_BUDGET`] strictly below the Storage
///    Server's 30 s pending reclaim deadline so partial tail releases land in progressive waves.
#[cfg(test)]
pub(crate) fn reclaim_gpu(
    schedulers: &[Sender<Message>],
    head: &StorageClient,
    binding: &WeightBinding,
    switch_host: &Mutex<SwitchHostState>,
    config: &EngineConfig,
    gpu: [u8; 16],
    bytes: u64,
) -> Result<()> {
    reclaim_gpu_with_budgets(
        schedulers,
        head,
        binding,
        switch_host,
        config,
        gpu,
        bytes,
        FAST_RECLAIM_WAIT,
        RECLAIM_WAIT_BUDGET,
    )
}

#[cfg(test)]
#[expect(clippy::too_many_arguments)]
pub(super) fn reclaim_gpu_with_budgets(
    schedulers: &[Sender<Message>],
    head: &StorageClient,
    binding: &WeightBinding,
    switch_host: &Mutex<SwitchHostState>,
    config: &EngineConfig,
    gpu: [u8; 16],
    bytes: u64,
    fast_wait: Duration,
    wait_budget: Duration,
) -> Result<()> {
    let start_lift_epoch = lock(switch_host).enter_direct_reclaim(gpu);
    reclaim_gpu_with_budgets_at(
        schedulers,
        head,
        binding,
        switch_host,
        config,
        (gpu, bytes, start_lift_epoch),
        (fast_wait, wait_budget, false),
    )
}

fn reclaim_gpu_with_budgets_at(
    schedulers: &[Sender<Message>],
    head: &StorageClient,
    binding: &WeightBinding,
    switch_host: &Mutex<SwitchHostState>,
    config: &EngineConfig,
    (gpu, mut bytes, start_lift_epoch): ([u8; 16], u64, u64),
    (fast_wait, wait_budget, coalesce_shared_regions): (Duration, Duration, bool),
) -> Result<()> {
    let reclaim_started = Instant::now();
    if lock(switch_host).is_reclaim_cancelled(gpu, start_lift_epoch) {
        return Ok(());
    }
    // First determine whether this engine actually touches `gpu` (via its KV regions' rank rooms
    // across local and peer ranks, falling back to `serves_gpu_or_rankless` if the session has no
    // KV regions). A sibling replica of the same `(deployment, epoch)` placed exclusively on other
    // GPUs must ignore foreign `Event::Reclaim` signals rather than polluting `active_gpus` or
    // reporting `exhausted = true` on behalf of the entire epoch.
    let mut touches_gpu = false;
    let mut saw_kv_region = false;
    let mut matching_regions = Vec::new();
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
            // If the binding has ranks (real serving), only touch regions that include `gpu`;
            // in rankless CPU tests (`rooms.is_empty()`), use `stated.part_bytes`.
            let unit_bytes = if rooms.is_empty() {
                touches_gpu = true;
                stated.part_bytes
            } else {
                let Some(&(_, _, ub)) = rooms.iter().find(|(uuid, _, _)| *uuid == gpu) else {
                    continue;
                };
                touches_gpu = true;
                ub
            };
            let touched_gpus: Vec<[u8; 16]> = rooms.iter().map(|(uuid, _, _)| *uuid).collect();
            matching_regions.push((index, number, groups, unit_bytes, touched_gpus));
        }
    }
    if !saw_kv_region {
        touches_gpu = binding.serves_gpu_or_rankless(gpu);
    }
    if !touches_gpu {
        lock(switch_host).clear_foreign_gpu(gpu, start_lift_epoch);
        tracing::debug!(
            gpu = %platform::DeviceUuid(gpu),
            requested_bytes = bytes,
            "ignoring Event::Reclaim for GPU not served by this engine"
        );
        return Ok(());
    }

    // Claim all matching KV regions as a single coalesced group so concurrent `Event::Reclaim`s on
    // sibling GPUs sharing the same TP/TEP KV region execute ONE unified Pass 1 / Pass 2 pass and
    // report progress for all coalesced GPUs together, while disjoint GPU/region groups proceed in
    // true parallel.
    let mut group_guard = if coalesce_shared_regions && !matching_regions.is_empty() {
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
                ActiveGroupGuard::new(switch_host, Some(gid))
            }
            GroupClaim::Coalesced | GroupClaim::Cancelled => return Ok(()),
        }
    } else {
        ActiveGroupGuard::new(switch_host, None)
    };
    let active_group = group_guard.gid();
    let is_cancelled = || {
        let state = lock(switch_host);
        match active_group {
            Some(gid) => state.is_group_cancelled(gid),
            None => state.is_reclaim_cancelled(gpu, start_lift_epoch),
        }
    };
    if is_cancelled() {
        return Ok(());
    }

    let info = gpu_reclaim_info(head, binding, gpu)?;
    let host_link_bps = info.host_link_bytes_per_second;
    let shared_segments = info.shared_cache_segments;
    let empty_shared = BTreeSet::new();

    // Collect EVERY KV region touching `gpu` that has unshared releasable segments past segment 0
    // so a region pinned by running requests (such as `kv_rw`) never shadows another region with
    // unpinned or empty tail segments (such as `kv_ro`), and already-shared segments (`epochs.len()
    // > 1`) on retained regions are skipped instead of stripped fruitlessly.
    //
    // In dual-arena `"always"` mode (`[kv_rw, kv_ro]`), ONLY `kv_ro` (`device_regs[1]`) shares
    // its StorageServer segments across epochs; `kv_rw` (`device_regs[0]`, `MutableArena`) is
    // keyed per-epoch (`column = 3`, own `epoch`), so its storages are never shared with another
    // epoch even when `kv_ro` shares `(epoch, ordinal)` indices in `SegmentIndex`.
    let mut candidates = Vec::new();
    {
        let (open, opened) = epoch::session(head)?;
        let retained_regions: BTreeSet<usize> = open
            .groups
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
            .collect();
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
            let releasable_units: u64 = table
                .iter()
                .skip(1)
                .filter(|(seg, _, _)| !region_shared.contains(seg))
                .map(|&(_, _, units)| u64::from(units))
                .sum();
            if releasable_units == 0 {
                continue;
            }
            let scheduler = epoch::scheduler_of(&open, &opened, number)?;
            candidates.push(ReclaimCandidate {
                index,
                name: stated.name.clone(),
                number,
                retained,
                unsegmented,
                scheduler,
                reserved: stated.reserved,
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
            });
        }
    }

    if candidates.is_empty() {
        if is_cancelled() {
            return Ok(());
        }
        let reported_peers = group_guard.finish(gpu, start_lift_epoch);
        for peer_gpu in reported_peers {
            tracing::info!(
                gpu = %platform::DeviceUuid(peer_gpu),
                requested_bytes = bytes,
                "no releasable KV segments past segment 0 remain on GPU; reporting reclaim exhausted"
            );
            report_reclaimed(head, binding, peer_gpu, true)?;
        }
        return Ok(());
    }

    // Inspect every candidate's tail occupancy up front so we reclaim empty or unpinned tails
    // first before ever waiting on a region with running requests past the bound.
    for candidate in &mut candidates {
        if is_cancelled() {
            return Ok(());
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
        if let Some((tail, _)) = inspect_candidate_tail(head, inbox, candidate, kept)? {
            let part = candidate.part_bytes.max(1);
            candidate.target_bytes = u64::from(kept).saturating_mul(part);
            candidate.reach_bytes = u64::from(tail.reach).saturating_mul(part);
            candidate.running_reach_bytes = u64::from(tail.running_reach).saturating_mul(part);
            let free_start = candidate.reserved.saturating_add(tail.reach);
            let free_units: u64 = candidate
                .table
                .iter()
                .skip(1)
                .filter(|(seg, start, _)| {
                    !region_shared.contains(seg) && (*start).max(candidate.reserved) >= free_start
                })
                .map(|&(_, _, units)| u64::from(units))
                .sum();
            candidate.immediately_free_bytes = free_units.saturating_mul(candidate.unit_bytes);
            let unpinned_start = candidate.reserved.saturating_add(tail.running_reach);
            let unpinned_units: u64 = candidate
                .table
                .iter()
                .skip(1)
                .filter(|(seg, start, _)| {
                    !region_shared.contains(seg)
                        && (*start).max(candidate.reserved) >= unpinned_start
                })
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
    let candidates = sorted_candidates;

    let release_ctx = ReleaseContext {
        schedulers,
        head,
        binding,
        switch_host,
        config,
        gpu,
        start_lift_epoch,
        active_group,
        host_link_bps,
        shared_segments: &shared_segments,
        empty_shared: &empty_shared,
    };

    let mut freed_bytes: u64 = 0;
    let mut cancelled = false;
    let mut held_by_running = false;
    let mut any_unshared = false;
    let mut credited_peers: BTreeSet<[u8; 16]> = BTreeSet::new();
    let mut deferred: Vec<ReclaimCandidate> = Vec::new();
    let has_unshared_tail = |table: &[(storage::Segment, u32, u32)], retained: bool| -> bool {
        let shared = if retained {
            &shared_segments
        } else {
            &empty_shared
        };
        table
            .iter()
            .skip(1)
            .any(|(seg, _, _)| !shared.contains(seg))
    };
    // Track how many retained read-only cache candidates (`kv_ro`) still hold unshared releasable
    // segments on this GPU so `allows_switch_reclaim_bound` enforces `NoReclaimRwBeforeRoReleasable`
    // across both Pass 1 and Pass 2 without touching writable `kv_rw`.
    let mut retained_releasable = candidates
        .iter()
        .filter(|c| c.retained && has_unshared_tail(&c.table, c.retained))
        .count();

    // Pass 1: Fast harvest across EVERY candidate region before waiting on ANY pinned region.
    // Harvests already-empty tails above `reach` (even on pinned regions), offloads unheld cached
    // tail blocks, and immediately shrinks unpinned regions (`past_running == 0`) with
    // `fast_wait`. Regions with running requests past `kept` are deferred to Pass 2 without
    // blocking sibling regions.
    for mut candidate in candidates {
        if is_cancelled() {
            cancelled = true;
            break;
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
        let Some((_, _kept)) = tail_plan(
            &candidate.table,
            region_shared,
            candidate.reserved,
            candidate.unit_bytes,
            remaining,
        ) else {
            if had_retained {
                retained_releasable = retained_releasable.saturating_sub(1);
            }
            continue;
        };
        any_unshared = true;
        // Enforce `NoReclaimRwBeforeRoReleasable`: never touch writable `kv_rw` while any retained
        // read-only cache (`kv_ro`) still has releasable segments on this GPU.
        if !candidate.retained && retained_releasable > 0 {
            held_by_running = true;
            continue;
        }
        let inbox = schedulers
            .get(candidate.scheduler)
            .ok_or_else(|| stopped(candidate.scheduler))?;

        // Step 0a/0b (dual-arena `NoBorrowedPeerDetach` + parked-handle fast path): return any
        // handles owned by `candidate` that are currently borrowed by its peer subregion into
        // `DualPool::free_slots`, then immediately release parked owned tail handles without
        // evicting or unmapping any live mapped slot.
        let dual_info = match return_peer_borrowed_segments(
            &release_ctx,
            &mut candidate,
            Instant::now() + fast_wait,
            fast_wait,
        )? {
            PeerReturn::Ready(info) => info,
            PeerReturn::Held => {
                // Defer to Pass 2 so the retained peer can park borrowed handles under the shared
                // wait budget; Pass 2 itself sets `held_by_running` if the peer remains held.
                deferred.push(candidate);
                continue;
            }
            PeerReturn::HeldWritable => {
                held_by_running = true;
                continue;
            }
            PeerReturn::Cancelled => {
                cancelled = true;
                break;
            }
        };
        let dual_peer = dual_info.map(|info| info.peer_region);
        let pass1_target = switch_reclaim_pass1_target(
            remaining,
            candidate.retained,
            candidate.unpinned_tail_bytes,
            candidate.releasable_bytes,
            SWITCH_RECLAIM_PASS1_HEADROOM,
        );
        if let Some(info) = dual_info {
            let parked_released = release_parked_owned_tail(
                &release_ctx,
                inbox,
                &mut candidate,
                info,
                region_shared,
                pass1_target,
                &mut credited_peers,
            )?;
            freed_bytes = freed_bytes.saturating_add(parked_released);
            candidate.releasable_bytes = candidate.releasable_bytes.saturating_sub(parked_released);
        }
        let remaining = bytes.saturating_sub(freed_bytes);
        if remaining == 0 {
            if had_retained && !has_unshared_tail(&candidate.table, true) {
                retained_releasable = retained_releasable.saturating_sub(1);
            }
            break;
        }
        let pass1_target = switch_reclaim_pass1_target(
            remaining,
            candidate.retained,
            candidate.unpinned_tail_bytes,
            candidate.releasable_bytes,
            SWITCH_RECLAIM_PASS1_HEADROOM,
        );
        let Some((_, kept)) = tail_plan(
            &candidate.table,
            region_shared,
            candidate.reserved,
            candidate.unit_bytes,
            pass1_target,
        ) else {
            if had_retained && !has_unshared_tail(&candidate.table, true) {
                retained_releasable = retained_releasable.saturating_sub(1);
            }
            continue;
        };

        let mut tail = inspect_candidate_tail(head, inbox, &candidate, kept)?;

        // Step 1a: Immediately release any already-empty tail segments strictly above the
        // authoritative `safe_reclaim_bound` using `fast_wait` so a pinned region's empty tail is
        // harvested without a long wait. For writable `kv_rw`, `NoStarveWriteArena` requires
        // `partial_kept > running_reach` strictly when `running_reach > 0`, so run Step 1a even
        // when `state.reach == kept == state.running_reach` and round `partial_end` strictly past
        // `running_reach` so empty segments above a boundary-aligned `running_reach` are never
        // skipped.
        let mut released_empty_tail = false;
        if let Some((ref state, _)) = tail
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
            let partial_end = candidate.reserved.saturating_add(safe_units);
            let partial_pos = candidate
                .table
                .iter()
                .position(|&(_, start, _)| start.max(candidate.reserved) >= partial_end)
                .filter(|&pos| pos >= 1 && pos < candidate.table.len());
            if let Some(pos) = partial_pos {
                let partial_kept = candidate.table[pos].1.saturating_sub(candidate.reserved);
                let partial_kept_bytes = u64::from(partial_kept).saturating_mul(part);
                if hlse_core::buffer_pool::allows_switch_reclaim_bound(
                    candidate.retained,
                    retained_releasable > 0,
                    running_reach_bytes,
                    partial_kept_bytes,
                ) {
                    let deadline = Instant::now() + fast_wait;
                    let empty_outcome = release_ctx.ask_bound(
                        inbox,
                        candidate.scheduler,
                        candidate.number,
                        partial_kept,
                        deadline,
                    )?;
                    match empty_outcome {
                        Some(Bounded::Reached(reached_units)) => {
                            let bounded = epoch::bounded_mapped_segments(
                                &candidate.table,
                                candidate.reserved,
                                reached_units,
                            );
                            let release_from = pos.max(bounded as usize);
                            if release_from < candidate.table.len() {
                                let released = release_region_tail(
                                    &release_ctx,
                                    inbox,
                                    &mut candidate,
                                    (release_from, bounded),
                                    dual_peer,
                                    "empty_tail",
                                    &mut credited_peers,
                                )?;
                                freed_bytes = freed_bytes.saturating_add(released);
                                candidate.unpinned_tail_bytes =
                                    candidate.unpinned_tail_bytes.saturating_sub(released);
                                candidate.releasable_bytes =
                                    candidate.releasable_bytes.saturating_sub(released);
                                released_empty_tail = released > 0;
                            }
                        }
                        None => {
                            let bounded = u32::try_from(pos).unwrap_or(u32::MAX);
                            let released = release_region_tail(
                                &release_ctx,
                                inbox,
                                &mut candidate,
                                (pos, bounded),
                                dual_peer,
                                "empty_tail",
                                &mut credited_peers,
                            )?;
                            freed_bytes = freed_bytes.saturating_add(released);
                            candidate.unpinned_tail_bytes =
                                candidate.unpinned_tail_bytes.saturating_sub(released);
                            candidate.releasable_bytes =
                                candidate.releasable_bytes.saturating_sub(released);
                            released_empty_tail = released > 0;
                        }
                        Some(Bounded::Ended(_)) => {
                            cancelled = true;
                            break;
                        }
                        Some(Bounded::Held { .. } | Bounded::Unkept { .. }) => {}
                    }
                }
            }
        }

        let remaining = bytes.saturating_sub(freed_bytes);
        if remaining == 0 {
            if had_retained && !has_unshared_tail(&candidate.table, true) {
                retained_releasable = retained_releasable.saturating_sub(1);
            }
            break;
        }
        let pass1_target = switch_reclaim_pass1_target(
            remaining,
            candidate.retained,
            candidate.unpinned_tail_bytes,
            candidate.releasable_bytes,
            SWITCH_RECLAIM_PASS1_HEADROOM,
        );
        let Some((first, kept)) = tail_plan(
            &candidate.table,
            region_shared,
            candidate.reserved,
            candidate.unit_bytes,
            pass1_target,
        ) else {
            if had_retained && !has_unshared_tail(&candidate.table, true) {
                retained_releasable = retained_releasable.saturating_sub(1);
            }
            continue;
        };
        if released_empty_tail {
            tail = inspect_candidate_tail(head, inbox, &candidate, kept)?;
        }

        // Step 1b: If running requests pin pages past `kept`, first harvest any completely
        // unpinned cached tail strictly past `running_reach` on retained shared cache regions
        // (`kv_ro`) in Pass 1 BEFORE touching writable workspace (`kv_rw`), then defer any
        // remaining pinned shortfall to Pass 2.
        let past_running = tail.as_ref().map_or(0, |(state, _)| state.past_running);
        let running_reach_bytes = tail.as_ref().map_or(0, |(state, _)| {
            u64::from(state.running_reach).saturating_mul(candidate.part_bytes.max(1))
        });
        let kept_bytes = u64::from(kept).saturating_mul(candidate.part_bytes.max(1));
        if past_running > 0 {
            if candidate.retained
                && let Some((ref state, _)) = tail
            {
                let part = candidate.part_bytes.max(1);
                let safe_bytes = hlse_core::buffer_pool::safe_reclaim_bound(
                    u64::from(state.running_reach).saturating_mul(part),
                    u64::from(kept).saturating_mul(part),
                );
                let safe_units = u32::try_from(safe_bytes.div_ceil(part)).unwrap_or(u32::MAX);
                let unpinned_end = candidate.reserved.saturating_add(safe_units);
                let unpinned_pos = candidate
                    .table
                    .iter()
                    .enumerate()
                    .skip(first)
                    .find(|&(_, &(_, start, _))| start.max(candidate.reserved) >= unpinned_end)
                    .map(|(pos, _)| pos)
                    .filter(|&pos| {
                        candidate.table[pos..]
                            .iter()
                            .any(|(seg, _, _)| !region_shared.contains(seg))
                    });
                if let Some(pos) = unpinned_pos {
                    let unpinned_kept = candidate.table[pos].1.saturating_sub(candidate.reserved);
                    if let Some((unpinned_state, unheld_keys)) =
                        inspect_candidate_tail(head, inbox, &candidate, unpinned_kept)?
                        && !offload_tail_unheld(
                            &release_ctx,
                            inbox,
                            candidate.number,
                            unpinned_kept,
                            &unpinned_state,
                            &unheld_keys,
                        )?
                    {
                        cancelled = true;
                        break;
                    }
                    let wait_started = Instant::now();
                    let deadline = wait_started + fast_wait;
                    let outcome = release_ctx.ask_bound(
                        inbox,
                        candidate.scheduler,
                        candidate.number,
                        unpinned_kept,
                        deadline,
                    )?;
                    let wait_ms = wait_started.elapsed().as_secs_f64() * 1e3;
                    tracing::info!(
                        phase = "unpinned_tail",
                        gpu = %platform::DeviceUuid(gpu),
                        region = candidate.number,
                        kept = unpinned_kept,
                        running_reach = state.running_reach,
                        wait_ms,
                        ?outcome,
                        "completed Pass 1 unpinned-tail harvest above running_reach"
                    );
                    match outcome {
                        Some(Bounded::Reached(reached_units)) => {
                            let bounded = epoch::bounded_mapped_segments(
                                &candidate.table,
                                candidate.reserved,
                                reached_units,
                            );
                            let release_from = pos.max(bounded as usize);
                            if release_from < candidate.table.len() {
                                let released = release_region_tail(
                                    &release_ctx,
                                    inbox,
                                    &mut candidate,
                                    (release_from, bounded),
                                    dual_peer,
                                    "unpinned_tail",
                                    &mut credited_peers,
                                )?;
                                freed_bytes = freed_bytes.saturating_add(released);
                            }
                        }
                        None => {
                            let bounded = u32::try_from(pos).unwrap_or(u32::MAX);
                            let released = release_region_tail(
                                &release_ctx,
                                inbox,
                                &mut candidate,
                                (pos, bounded),
                                dual_peer,
                                "unpinned_tail",
                                &mut credited_peers,
                            )?;
                            freed_bytes = freed_bytes.saturating_add(released);
                        }
                        Some(Bounded::Held { units, reach, .. }) => {
                            if let Some((partial, bounded)) = partial_release_from(
                                inbox,
                                &candidate,
                                unpinned_kept,
                                units,
                                reach,
                            )? {
                                let released = release_region_tail(
                                    &release_ctx,
                                    inbox,
                                    &mut candidate,
                                    (partial, bounded),
                                    dual_peer,
                                    "unpinned_tail_partial",
                                    &mut credited_peers,
                                )?;
                                freed_bytes = freed_bytes.saturating_add(released);
                            }
                        }
                        Some(Bounded::Ended(_)) => {
                            cancelled = true;
                            break;
                        }
                        Some(Bounded::Unkept { .. }) => {}
                    }
                    if freed_bytes >= bytes {
                        if had_retained && !has_unshared_tail(&candidate.table, true) {
                            retained_releasable = retained_releasable.saturating_sub(1);
                        }
                        break;
                    }
                }
            }
            if had_retained && !has_unshared_tail(&candidate.table, true) {
                retained_releasable = retained_releasable.saturating_sub(1);
            }
            // Enforce `NoStarveWriteArena`: only defer into Pass 2 (and mark `held_by_running`)
            // when `allows_switch_reclaim_bound` permits a non-preempting bound for the exact
            // residual demand (retained `kv_ro` compacts via `evacuate_tail`; writable `kv_rw`
            // must never be blocked below `running_reach` while requests run) or another retained
            // `kv_ro` still holds releasable segments.
            let mut allows_pass2 = false;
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
                    allows_pass2 = true;
                    deferred.push(candidate);
                }
            }
            if running_block_keeps_non_exhausted(allows_pass2, retained_releasable > 0) {
                held_by_running = true;
            }
            continue;
        }

        if !hlse_core::buffer_pool::allows_switch_reclaim_bound(
            candidate.retained,
            retained_releasable > 0,
            running_reach_bytes,
            kept_bytes,
        ) {
            if running_block_keeps_non_exhausted(false, retained_releasable > 0) {
                held_by_running = true;
            }
            continue;
        }

        // Step 1c: Lazily attach/grow switch host tier and offload unheld cached tail blocks for
        // this unpinned region before issuing its short Pass 1 bound.
        if let Some((ref state, ref unheld_keys)) = tail
            && !offload_tail_unheld(
                &release_ctx,
                inbox,
                candidate.number,
                kept,
                state,
                unheld_keys,
            )?
        {
            cancelled = true;
            break;
        }

        let empty_tail = tail.as_ref().is_some_and(|(state, _)| state.reach <= kept);
        let wait_started = Instant::now();
        let deadline = wait_started + fast_wait;
        let outcome =
            release_ctx.ask_bound(inbox, candidate.scheduler, candidate.number, kept, deadline)?;
        let wait_ms = wait_started.elapsed().as_secs_f64() * 1e3;
        tracing::info!(
            phase = "fast_harvest",
            gpu = %platform::DeviceUuid(gpu),
            region = candidate.number,
            kept,
            empty_tail,
            wait_ms,
            ?outcome,
            "completed Pass 1 fast-harvest phase for switch reclaim"
        );

        let release_plan = match outcome {
            Some(Bounded::Reached(reached_units)) => {
                let bounded = epoch::bounded_mapped_segments(
                    &candidate.table,
                    candidate.reserved,
                    reached_units,
                );
                let release_from = first.max(bounded as usize);
                (release_from < candidate.table.len()).then_some((release_from, bounded))
            }
            None => Some((first, u32::try_from(first).unwrap_or(u32::MAX))),
            Some(Bounded::Held {
                units,
                reach,
                requests,
            }) => {
                let partial = partial_release_from(inbox, &candidate, kept, units, reach)?;
                if let Some((pos, bounded)) = partial {
                    let released = release_region_tail(
                        &release_ctx,
                        inbox,
                        &mut candidate,
                        (pos, bounded),
                        dual_peer,
                        "fast_harvest_partial",
                        &mut credited_peers,
                    )?;
                    freed_bytes = freed_bytes.saturating_add(released);
                }
                if had_retained && !has_unshared_tail(&candidate.table, true) {
                    retained_releasable = retained_releasable.saturating_sub(1);
                }
                let allows_pass2 = requests > 0
                    && bytes > freed_bytes
                    && hlse_core::buffer_pool::allows_switch_reclaim_bound(
                        candidate.retained,
                        retained_releasable > 0,
                        u64::from(reach).saturating_mul(candidate.part_bytes.max(1)),
                        kept_bytes,
                    );
                if allows_pass2 {
                    deferred.push(candidate);
                }
                if requests > 0
                    && running_block_keeps_non_exhausted(allows_pass2, retained_releasable > 0)
                {
                    held_by_running = true;
                }
                continue;
            }
            Some(Bounded::Ended(_)) => {
                cancelled = true;
                break;
            }
            Some(Bounded::Unkept { .. }) => None,
        };
        if let Some((pos, bounded)) = release_plan {
            let released = release_region_tail(
                &release_ctx,
                inbox,
                &mut candidate,
                (pos, bounded),
                dual_peer,
                "fast_harvest",
                &mut credited_peers,
            )?;
            freed_bytes = freed_bytes.saturating_add(released);
        }
        if had_retained && !has_unshared_tail(&candidate.table, true) {
            retained_releasable = retained_releasable.saturating_sub(1);
        }
    }

    // Pass 2: Only if Pass 1 fell short of `bytes`, wait across deferred pinned candidate regions
    // under ONE shared bounded wait budget (`wait_budget`, strictly below Storage Server's 120 s
    // deadline), splitting the remaining budget across remaining deferred candidates.
    if !cancelled && !is_cancelled() && freed_bytes < bytes && !deferred.is_empty() {
        let budget_end = Instant::now() + wait_budget;
        let deferred_len = deferred.len();
        for (idx, mut candidate) in deferred.into_iter().enumerate() {
            if is_cancelled() {
                cancelled = true;
                break;
            }
            let remaining = bytes.saturating_sub(freed_bytes);
            if remaining == 0 {
                break;
            }
            let Some(deadline) = wait_slice(Instant::now(), budget_end, deferred_len - idx) else {
                held_by_running = true;
                break;
            };
            let region_shared = if candidate.retained {
                &shared_segments
            } else {
                &empty_shared
            };
            let inbox = schedulers
                .get(candidate.scheduler)
                .ok_or_else(|| stopped(candidate.scheduler))?;

            let dual_info = match return_peer_borrowed_segments(
                &release_ctx,
                &mut candidate,
                deadline,
                fast_wait,
            )? {
                PeerReturn::Ready(info) => info,
                PeerReturn::Held | PeerReturn::HeldWritable => {
                    held_by_running = true;
                    continue;
                }
                PeerReturn::Cancelled => {
                    cancelled = true;
                    break;
                }
            };
            let dual_peer = dual_info.map(|info| info.peer_region);
            if let Some(info) = dual_info {
                let parked_released = release_parked_owned_tail(
                    &release_ctx,
                    inbox,
                    &mut candidate,
                    info,
                    region_shared,
                    remaining,
                    &mut credited_peers,
                )?;
                freed_bytes = freed_bytes.saturating_add(parked_released);
            }
            let remaining = bytes.saturating_sub(freed_bytes);
            if remaining == 0 {
                break;
            }
            let Some((_, kept)) = tail_plan(
                &candidate.table,
                region_shared,
                candidate.reserved,
                candidate.unit_bytes,
                remaining,
            ) else {
                continue;
            };

            let tail = inspect_candidate_tail(head, inbox, &candidate, kept)?;
            let running_reach_bytes = tail.as_ref().map_or(0, |(state, _)| {
                u64::from(state.running_reach).saturating_mul(candidate.part_bytes.max(1))
            });
            let kept_bytes = u64::from(kept).saturating_mul(candidate.part_bytes.max(1));
            if !hlse_core::buffer_pool::allows_switch_reclaim_bound(
                candidate.retained,
                retained_releasable > 0,
                running_reach_bytes,
                kept_bytes,
            ) {
                if running_block_keeps_non_exhausted(false, retained_releasable > 0) {
                    held_by_running = true;
                }
                continue;
            }
            if let Some((ref state, ref unheld_keys)) = tail
                && !offload_tail_unheld(
                    &release_ctx,
                    inbox,
                    candidate.number,
                    kept,
                    state,
                    unheld_keys,
                )?
            {
                cancelled = true;
                break;
            }

            let mut empty_tail = tail.as_ref().is_some_and(|(state, _)| state.reach <= kept);
            // Release newly drained tail segments in progressive `PASS2_WAVE_SLICE` waves within
            // `deadline` rather than holding partial compaction progress until the full Pass 2
            // budget expires, offloading newly unheld blocks between slices.
            loop {
                if is_cancelled() {
                    cancelled = true;
                    break;
                }
                if let Some(gid) = active_group {
                    bytes = bytes.max(lock(switch_host).group_demand_bytes(gid));
                }
                let remaining = bytes.saturating_sub(freed_bytes);
                if remaining == 0 {
                    break;
                }
                let now = Instant::now();
                let Some(remaining_time) = deadline.checked_duration_since(now) else {
                    held_by_running = true;
                    break;
                };
                if remaining_time.is_zero() {
                    held_by_running = true;
                    break;
                }
                let Some((wave_first, wave_kept)) = tail_plan(
                    &candidate.table,
                    region_shared,
                    candidate.reserved,
                    candidate.unit_bytes,
                    remaining,
                ) else {
                    break;
                };
                let slice_deadline = deadline.min(now + PASS2_WAVE_SLICE);
                let wait_started = Instant::now();
                let outcome = release_ctx.ask_bound(
                    inbox,
                    candidate.scheduler,
                    candidate.number,
                    wave_kept,
                    slice_deadline,
                )?;
                let wait_ms = wait_started.elapsed().as_secs_f64() * 1e3;
                tracing::info!(
                    phase = "wait",
                    gpu = %platform::DeviceUuid(gpu),
                    region = candidate.number,
                    kept = wave_kept,
                    empty_tail,
                    wait_ms,
                    ?outcome,
                    "completed Pass 2 bounded non-preempting wait phase for switch reclaim"
                );

                let mut wave_released = 0u64;
                let mut stop_candidate = false;
                match outcome {
                    Some(Bounded::Reached(reached_units)) => {
                        let bounded = epoch::bounded_mapped_segments(
                            &candidate.table,
                            candidate.reserved,
                            reached_units,
                        );
                        let release_from = wave_first.max(bounded as usize);
                        if release_from < candidate.table.len() {
                            wave_released = release_region_tail(
                                &release_ctx,
                                inbox,
                                &mut candidate,
                                (release_from, bounded),
                                dual_peer,
                                "wait",
                                &mut credited_peers,
                            )?;
                        }
                        stop_candidate = true;
                    }
                    None => {
                        let bounded = u32::try_from(wave_first).unwrap_or(u32::MAX);
                        wave_released = release_region_tail(
                            &release_ctx,
                            inbox,
                            &mut candidate,
                            (wave_first, bounded),
                            dual_peer,
                            "wait",
                            &mut credited_peers,
                        )?;
                        stop_candidate = true;
                    }
                    Some(Bounded::Held {
                        units,
                        reach,
                        requests,
                    }) => {
                        if requests > 0 {
                            held_by_running = true;
                        }
                        if let Some((pos, bounded)) =
                            partial_release_from(inbox, &candidate, wave_kept, units, reach)?
                        {
                            wave_released = release_region_tail(
                                &release_ctx,
                                inbox,
                                &mut candidate,
                                (pos, bounded),
                                dual_peer,
                                "wait_wave",
                                &mut credited_peers,
                            )?;
                        }
                        if slice_deadline >= deadline {
                            stop_candidate = true;
                        } else if let Some((ref state, ref unheld_keys)) =
                            inspect_candidate_tail(head, inbox, &candidate, wave_kept)?
                        {
                            empty_tail = state.reach <= wave_kept;
                            if !offload_tail_unheld(
                                &release_ctx,
                                inbox,
                                candidate.number,
                                wave_kept,
                                state,
                                unheld_keys,
                            )? {
                                cancelled = true;
                                break;
                            }
                        }
                    }
                    Some(Bounded::Ended(_)) => {
                        cancelled = true;
                        break;
                    }
                    Some(Bounded::Unkept { .. }) => {
                        stop_candidate = true;
                    }
                }
                freed_bytes = freed_bytes.saturating_add(wave_released);
                if stop_candidate || freed_bytes >= bytes {
                    break;
                }
            }
        }
    }

    if !cancelled && !is_cancelled() {
        // Release the active region group BEFORE pacing or reporting so any immediate residual
        // `Event::Reclaim` triggered by our `Reclaimed` report starts cleanly without colliding
        // with our retiring group claim.
        let reported_peers = group_guard.finish(gpu, start_lift_epoch);
        if reported_peers.is_empty() {
            return Ok(());
        }
        // Never report permanently exhausted while running requests still hold unshared pages
        // past the non-preempting bound (`yields = false`): those pages free naturally once the
        // requests finish, whereas explicit update cancellation ends the pending admission via
        // `ExpirePending`. When no unshared segments exist on any candidate at all, report
        // `exhausted = true` immediately so the Storage Server does not loop indefinitely.
        let exhausted = freed_bytes == 0 && (!held_by_running || !any_unshared);
        // When every unshared candidate was deferred without waiting (for instance, writable
        // `kv_rw` holding borrowed handles inside `running_reach` under `NoStarveWriteArena`),
        // pace the non-exhausted report briefly so the Storage Server's `renotify_remaining_shortfall`
        // does not spin `Event::Reclaim` in a tight IPC loop while active decode completes.
        if freed_bytes == 0 && !exhausted {
            let pace = fast_wait.min(Duration::from_millis(50));
            if let Some(remaining_pace) = pace.checked_sub(reclaim_started.elapsed())
                && !remaining_pace.is_zero()
            {
                std::thread::sleep(remaining_pace);
            }
        }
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
        // Also report `Reclaimed(peer_gpu, false)` for any remaining peer GPU whose pre-release
        // queued demand was cleared by our shared TP segment release so the Storage Server
        // immediately re-emits any residual shortfall instead of waiting for the pending deadline.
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
            freed_bytes,
            exhausted,
            "reported switch reclaim outcome to the Storage Server"
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests;
