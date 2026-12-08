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

use std::collections::{BTreeMap, BTreeSet};
use std::os::fd::AsRawFd as _;
use std::os::unix::net::UnixStream;
use std::sync::{Arc, Mutex, Weak};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use anyhow::{Context as _, Result};
use crossbeam_channel::Sender;
use proto::config::EngineConfig;
use service::lock;
use storage::protocol::Event;

use crate::process::topology::binding::WeightBinding;
use crate::process::topology::ranks::switch_host_attachments;
use crate::process::updates::epoch::{self, ask, stopped};
use crate::scheduler::{Bounded, Message};
use crate::storage::client::{ReclaimGpuInfo, StorageClient};
use crate::storage::pool::info::DualReclaimInfo;

/// Unsolicited reclaim signals delivered from the Storage Server head connection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ReclaimSignal {
    Reclaim { gpu: [u8; 16], bytes: u64 },
    LiftReclaim { gpu: [u8; 16] },
}

/// Background watcher polling the head's Storage Server socket for `Event::Reclaim`,
/// `Event::LiftReclaim`, and same-PID `Event::LocalCopy` without holding the head mutex while
/// sleeping.
pub(crate) struct ReclaimWatch {
    stop: UnixStream,
    thread: Option<JoinHandle<()>>,
    local_copy_tx: Option<Sender<(u64, Vec<storage::protocol::Span>)>>,
    local_copy_thread: Option<JoinHandle<()>>,
}

/// Maximum in-flight asynchronous `LocalCopy` tickets pipelined between the submitter and
/// completion-waiter stages of `head-local-copy`.
const MAX_INFLIGHT_LOCAL_COPIES: usize = 32;

/// One submitted in-process `LocalCopy` waiting for its asynchronous [`CopyTicket`] to complete
/// while keeping every source/destination buffer mapping pinned via `_plan`.
struct InFlightLocalCopy {
    number: u64,
    ticket: platform::runtime::CopyTicket,
    _plan: crate::storage::pool::local_copy::ResolvedCopyPlan,
    ops: usize,
    bytes: u64,
    started: Instant,
}

enum LocalCopySubmission {
    InFlight(InFlightLocalCopy),
    Immediate { ok: bool, fallback: bool },
}

/// Resolves `spans` against `registry` and asynchronously submits them to `runtime.copy_engine()`
/// at `CopyPriority::Critical`, returning an [`InFlightLocalCopy`] whose `_plan` pins every source
/// and destination mapping until completion.
fn submit_local_copy_with(
    number: u64,
    runtime: Option<&dyn platform::runtime::DeviceRuntime>,
    registry: &crate::storage::pool::local_copy::DeviceBufferRegistry,
    spans: &[storage::protocol::Span],
) -> LocalCopySubmission {
    let Some(runtime) = runtime else {
        return LocalCopySubmission::Immediate {
            ok: false,
            fallback: true,
        };
    };
    let Some(plan) = registry.resolve_spans(spans) else {
        return LocalCopySubmission::Immediate {
            ok: false,
            fallback: true,
        };
    };
    let ops = plan.ops.len();
    let bytes = plan.total_bytes;
    let started = Instant::now();
    // SAFETY: `plan` pins every source and destination backing storage keepalive inside the
    // returned `InFlightLocalCopy` until `ticket.wait()` finishes, and `resolve_spans` verified
    // exact byte bounds.
    match unsafe {
        runtime
            .copy_engine()
            .submit_ops(&plan.ops, platform::runtime::CopyPriority::Critical)
    } {
        Ok(ticket) => LocalCopySubmission::InFlight(InFlightLocalCopy {
            number,
            ticket,
            _plan: plan,
            ops,
            bytes,
            started,
        }),
        Err(error) => {
            drop(plan);
            tracing::warn!(
                number,
                %error,
                ops,
                bytes,
                "in-process LocalCopy submission failed on CopyEngine"
            );
            LocalCopySubmission::Immediate {
                ok: false,
                fallback: false,
            }
        }
    }
}

/// Waits for `entry.ticket` to finish on the device copy stream, drops its buffer keepalives, and
/// emits the completion log.
fn finish_local_copy(entry: InFlightLocalCopy) -> (bool, bool) {
    let InFlightLocalCopy {
        number,
        ticket,
        _plan: plan,
        ops,
        bytes,
        started,
    } = entry;
    let result = ticket.wait();
    drop(plan);
    let elapsed_ms = started.elapsed().as_secs_f64() * 1e3;
    match result {
        Ok(()) => {
            tracing::info!(
                number,
                ops,
                bytes,
                elapsed_ms,
                "completed in-process LocalCopy via CopyEngine"
            );
            (true, false)
        }
        Err(error) => {
            tracing::warn!(
                number,
                %error,
                ops,
                bytes,
                elapsed_ms,
                "in-process LocalCopy failed on CopyEngine"
            );
            (false, false)
        }
    }
}

/// Resolves `spans` against `registry` and executes them through `runtime.copy_engine()` at
/// `CopyPriority::Critical`.
///
/// Returns `(ok, fallback)`:
/// - `(true, false)` when every span resolved locally and finished on the device copy stream;
/// - `(false, true)` when no runtime is active or any span is non-local / unregistered so the
///   Storage Server falls back cleanly to the Transfer Server;
/// - `(false, false)` when the local copy itself failed on the device stream.
pub(crate) fn execute_local_copy_with(
    runtime: Option<&dyn platform::runtime::DeviceRuntime>,
    registry: &crate::storage::pool::local_copy::DeviceBufferRegistry,
    spans: &[storage::protocol::Span],
) -> (bool, bool) {
    match submit_local_copy_with(0, runtime, registry, spans) {
        LocalCopySubmission::InFlight(entry) => finish_local_copy(entry),
        LocalCopySubmission::Immediate { ok, fallback } => (ok, fallback),
    }
}

/// Runs the two-stage asynchronous `LocalCopy` pipeline: the calling thread continuously submits
/// arriving `Event::LocalCopy` requests onto `CopyEngine` without waiting on prior GPU events,
/// while a scoped completion thread blocks on each `CopyTicket` in FIFO stream order, releases its
/// buffer keepalives, and reports completion via `on_done`.
fn run_local_copy_pipeline<R, F>(
    rx: crossbeam_channel::Receiver<(u64, Vec<storage::protocol::Span>)>,
    mut runtime: R,
    registry: &crate::storage::pool::local_copy::DeviceBufferRegistry,
    on_done: F,
) where
    R: FnMut() -> Option<Arc<dyn platform::runtime::DeviceRuntime>>,
    F: Fn(u64, bool, bool) + Sync,
{
    let (wait_tx, wait_rx) =
        crossbeam_channel::bounded::<InFlightLocalCopy>(MAX_INFLIGHT_LOCAL_COPIES);
    let wait_ctx = crate::process::control::host::SlotContext::current();
    let on_done_ref = &on_done;

    std::thread::scope(|scope| {
        let waiter = std::thread::Builder::new()
            .name("head-local-copy-wait".into())
            .spawn_scoped(scope, move || {
                let _ctx = wait_ctx.enter();
                for entry in wait_rx {
                    let number = entry.number;
                    let (ok, fallback) = finish_local_copy(entry);
                    on_done_ref(number, ok, fallback);
                }
            });

        match waiter {
            Ok(_) => {
                for (number, spans) in rx {
                    let rt = runtime();
                    match submit_local_copy_with(number, rt.as_deref(), registry, &spans) {
                        LocalCopySubmission::InFlight(entry) => {
                            if wait_tx.send(entry).is_err() {
                                break;
                            }
                        }
                        LocalCopySubmission::Immediate { ok, fallback } => {
                            on_done_ref(number, ok, fallback);
                        }
                    }
                }
                drop(wait_tx);
            }
            Err(error) => {
                drop(wait_tx);
                tracing::warn!(
                    %error,
                    "failed to spawn head-local-copy-wait thread; running LocalCopy synchronously"
                );
                for (number, spans) in rx {
                    let rt = runtime();
                    let (ok, fallback) = execute_local_copy_with(rt.as_deref(), registry, &spans);
                    on_done_ref(number, ok, fallback);
                }
            }
        }
    });
}

impl ReclaimWatch {
    /// Starts watching `head` for unsolicited reclaim and same-PID `LocalCopy` events, invoking
    /// `deliver` on each reclaim signal and executing `Event::LocalCopy` on a dedicated pipelined
    /// copy worker so reclaim polling never blocks on P2P transfers and concurrent imports overlap
    /// without host-side head-of-line stalls.
    pub(crate) fn start(
        head: &Arc<Mutex<StorageClient>>,
        deliver: impl Fn(ReclaimSignal) + Send + 'static,
    ) -> Result<Self> {
        let fd = lock(head).dup_fd()?;
        let (stop, stopped) =
            UnixStream::pair().context("creating stop socket pair for head reclaim watcher")?;
        let weak: Weak<Mutex<StorageClient>> = Arc::downgrade(head);
        let slot_ctx = crate::process::control::host::SlotContext::current();

        let (local_copy_tx, local_copy_rx) =
            crossbeam_channel::unbounded::<(u64, Vec<storage::protocol::Span>)>();
        let copy_weak = Weak::clone(&weak);
        let copy_ctx = slot_ctx.clone();
        let local_copy_thread = std::thread::Builder::new()
            .name("head-local-copy".into())
            .spawn(move || {
                let _ctx = copy_ctx.enter();
                run_local_copy_pipeline(
                    local_copy_rx,
                    crate::process::control::host::current_runtime,
                    crate::storage::pool::local_copy::host_buffers(),
                    move |number, ok, fallback| {
                        if let Some(head) = copy_weak.upgrade()
                            && let Err(error) = lock(&head).local_copy_done(number, ok, fallback)
                        {
                            tracing::warn!(
                                number,
                                ok,
                                fallback,
                                %error,
                                "reporting LocalCopyDone to Storage Server failed"
                            );
                        }
                    },
                );
            })
            .context("spawning head local-copy executor thread")?;

        let watch_copy_tx = local_copy_tx.clone();
        let thread = std::thread::Builder::new()
            .name("head-reclaim-watch".into())
            .spawn(move || {
                let _ctx = slot_ctx.enter();
                // Poll with a short timeout so any event already read into `Client::events` during
                // a synchronous head RPC (`grant`/`withdraw`) is still noticed promptly.
                const POLL_MS: libc::c_int = 100;
                loop {
                    let mut fds = [
                        libc::pollfd {
                            fd: fd.as_raw_fd(),
                            events: libc::POLLIN,
                            revents: 0,
                        },
                        libc::pollfd {
                            fd: stopped.as_raw_fd(),
                            events: libc::POLLIN,
                            revents: 0,
                        },
                    ];
                    // SAFETY: `fds` is a valid stack-allocated array of two `pollfd` structs.
                    let polled = unsafe { libc::poll(fds.as_mut_ptr(), 2, POLL_MS) };
                    if polled < 0 {
                        if std::io::Error::last_os_error().kind() == std::io::ErrorKind::Interrupted
                        {
                            continue;
                        }
                        return;
                    }
                    if fds[1].revents != 0 {
                        return;
                    }
                    let Some(head) = weak.upgrade() else {
                        return;
                    };
                    let drained = lock(&head).drain_events();
                    drop(head);
                    match drained {
                        Ok(events) => {
                            for event in events {
                                match event {
                                    Event::Reclaim { gpu, bytes } => {
                                        deliver(ReclaimSignal::Reclaim { gpu, bytes });
                                    }
                                    Event::LiftReclaim { gpu } => {
                                        deliver(ReclaimSignal::LiftReclaim { gpu });
                                    }
                                    Event::LocalCopy { number, spans } => {
                                        let _ = watch_copy_tx.send((number, spans));
                                    }
                                    _ => {}
                                }
                            }
                        }
                        Err(error) => {
                            if fds[0].revents & (libc::POLLHUP | libc::POLLERR | libc::POLLNVAL)
                                != 0
                            {
                                return;
                            }
                            tracing::debug!(
                                %error,
                                "head reclaim watcher paused after transient Storage Server pump error"
                            );
                        }
                    }
                }
            })
            .context("spawning head reclaim watcher thread")?;

        Ok(Self {
            stop,
            thread: Some(thread),
            local_copy_tx: Some(local_copy_tx),
            local_copy_thread: Some(local_copy_thread),
        })
    }
}

impl Drop for ReclaimWatch {
    fn drop(&mut self) {
        let _ = self.stop.shutdown(std::net::Shutdown::Both);
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
        drop(self.local_copy_tx.take());
        if let Some(thread) = self.local_copy_thread.take() {
            let _ = thread.join();
        }
    }
}

/// One temporary switch-time host region attached via Interface v19 `AttachHost`.
#[derive(Clone, Debug)]
struct TemporaryHost {
    class: u8,
    name: String,
    region_number: u8,
    limit_units: u32,
    active_units: u32,
    limit_bytes: u64,
}

/// State of active switch-time reclaim and temporary host regions for one engine process.
#[derive(Default)]
pub(crate) struct SwitchHostState {
    /// GPUs currently under an active Storage Server reclaim request.
    active_gpus: BTreeSet<[u8; 16]>,
    /// Latest coalesced reclaim byte demand per GPU awaiting execution on the serial loop.
    pending_reclaim: BTreeMap<[u8; 16], u64>,
    /// GPUs that already have a serial-loop reclaim task queued.
    serial_queued: BTreeSet<[u8; 16]>,
    /// Monotonic per-GPU generation incremented on every `Event::Reclaim` and `Event::LiftReclaim`
    /// so a stale `LiftReclaim` queued before a newer `Event::Reclaim` never triggers `grow` or
    /// detaches temporary host regions.
    gpu_gen: BTreeMap<[u8; 16], u64>,
    /// Temporary switch-time host regions attached because the deployment runs with
    /// `host_tier = false`.
    attached: Vec<TemporaryHost>,
}

impl SwitchHostState {
    /// Records the latest Storage Server reclaim demand for `gpu`, returning `true` when the
    /// caller should enqueue a new serial-loop reclaim job for `gpu`.
    ///
    /// Replaces any queued demand with the server's latest authoritative remaining shortfall so a
    /// smaller post-release residual shortfall (`Event::Reclaim`) supersedes a stale larger
    /// pre-release demand instead of over-shrinking.
    pub(crate) fn enqueue_reclaim(&mut self, gpu: [u8; 16], bytes: u64) -> bool {
        let generation = self.gpu_gen.entry(gpu).or_insert(0);
        *generation = generation.wrapping_add(1);
        self.active_gpus.insert(gpu);
        self.pending_reclaim.insert(gpu, bytes);
        self.serial_queued.insert(gpu)
    }

    /// Cancels any queued-not-yet-started reclaim demand for `gpu`, clears `gpu` from
    /// `active_gpus` and `serial_queued`, and returns the monotonic lift generation so the serial
    /// task can skip stale lifts superseded by a newer `Event::Reclaim`.
    pub(crate) fn clear_pending(&mut self, gpu: [u8; 16]) -> u64 {
        let generation = self.gpu_gen.entry(gpu).or_insert(0);
        *generation = generation.wrapping_add(1);
        self.pending_reclaim.remove(&gpu);
        self.active_gpus.remove(&gpu);
        self.serial_queued.remove(&gpu);
        *generation
    }

    /// Whether any GPU of this engine is currently under an active Storage Server reclaim window.
    pub(crate) fn has_active_reclaim(&self) -> bool {
        !self.active_gpus.is_empty()
    }

    /// Current monotonic signal generation for `gpu` (`0` if never signaled).
    fn current_gen(&self, gpu: [u8; 16]) -> u64 {
        self.gpu_gen.get(&gpu).copied().unwrap_or(0)
    }

    /// Whether `lift_gen` is still the latest signal for `gpu` (no newer `Event::Reclaim` or
    /// `Event::LiftReclaim` superseded it).
    fn is_current_lift(&self, gpu: [u8; 16], lift_gen: u64) -> bool {
        self.current_gen(gpu) == lift_gen
    }

    /// Per attached class: `(active_units, limit_units)` currently pinned in the temporary switch
    /// host regions.
    fn attached_units(&self) -> BTreeMap<u8, (u32, u32)> {
        self.attached
            .iter()
            .map(|entry| (entry.class, (entry.active_units, entry.limit_units)))
            .collect()
    }

    /// Per attached class: Storage Server region number assigned on initial attach/adopt.
    fn attached_region_numbers(&self) -> BTreeMap<u8, u8> {
        self.attached
            .iter()
            .map(|entry| (entry.class, entry.region_number))
            .collect()
    }

    /// Combined sparse `limit` byte footprint of all currently attached temporary switch-time host
    /// regions.
    fn attached_bytes(&self) -> u64 {
        self.attached
            .iter()
            .fold(0u64, |acc, entry| acc.saturating_add(entry.limit_bytes))
    }

    /// Pops the queued reclaim demand for `gpu` when its serial task starts.
    fn take_queued(&mut self, gpu: [u8; 16]) -> Option<u64> {
        self.serial_queued.remove(&gpu);
        self.pending_reclaim.remove(&gpu)
    }

    /// Snapshots each touched GPU's current signal generation before a multi-GPU segment release
    /// starts, so [`Self::credit_freed`] only credits demands that existed *before* the release
    /// and never double-credits a residual `Event::Reclaim` emitted by the Storage Server after
    /// already accounting for that release.
    fn snapshot_gens(&self, gpus: &[[u8; 16]]) -> BTreeMap<[u8; 16], u64> {
        gpus.iter()
            .map(|&gpu| (gpu, self.gpu_gen.get(&gpu).copied().unwrap_or(0)))
            .collect()
    }

    /// Credits `freed_bytes` released across shared multi-GPU segments against pre-release queued
    /// reclaim demands on peer GPUs whose signal generation has not advanced since
    /// `pre_release_gens`, returning every GPU whose queued demand was cleared so the caller still
    /// reports `Reclaimed(peer_gpu, false)` and never drops a residual server shortfall.
    fn credit_freed(
        &mut self,
        pre_release_gens: &BTreeMap<[u8; 16], u64>,
        freed_bytes: u64,
    ) -> Vec<[u8; 16]> {
        let mut cleared = Vec::new();
        if freed_bytes == 0 {
            return cleared;
        }
        for (&gpu, &before_gen) in pre_release_gens {
            let current_gen = self.gpu_gen.get(&gpu).copied().unwrap_or(0);
            if current_gen != before_gen {
                // A newer `Event::Reclaim` arrived during or after `release_segments`; the
                // Storage Server already accounted for our release when computing it.
                continue;
            }
            if let Some(remaining) = self.pending_reclaim.get_mut(&gpu) {
                if *remaining <= freed_bytes {
                    self.pending_reclaim.remove(&gpu);
                    cleared.push(gpu);
                } else {
                    *remaining -= freed_bytes;
                }
            }
        }
        cleared
    }

    /// Whether no GPU reclaim remains active and temporary host regions can be detached.
    pub(crate) fn ready_to_detach(&self) -> bool {
        self.active_gpus.is_empty() && !self.attached.is_empty()
    }
}

/// Runs a coalesced `Event::Reclaim` job queued for `gpu` on the serial operations thread,
/// skipping immediately if `Event::LiftReclaim` or a peer GPU's shared TP segment release already
/// satisfied the demand.
pub(crate) fn reclaim_queued_gpu(
    schedulers: &[Sender<Message>],
    head: &Mutex<StorageClient>,
    binding: &WeightBinding,
    switch_host: &Mutex<SwitchHostState>,
    config: &EngineConfig,
    gpu: [u8; 16],
) -> Result<()> {
    let Some(bytes) = lock(switch_host).take_queued(gpu) else {
        return Ok(());
    };
    reclaim_gpu(schedulers, head, binding, switch_host, config, gpu, bytes)
}

/// Short settle timeout for empty-tail and unpinned (`past_running == 0`) fast-harvest bounds in
/// Pass 1: normally finishes in one batch + `Resize` round-trip (~5-20 ms) and never blocks
/// sibling regions behind a long running-request wait.
const FAST_RECLAIM_WAIT: Duration = Duration::from_secs(2);

/// Total non-preempting wait budget shared across ALL pinned (`past_running > 0`) candidate
/// regions of a single `Event::Reclaim` in Pass 2 (`yields = false`). Strictly below the Storage
/// Server's 120 s reclaim deadline even with segment unmap/retain latency, so a multi-region GPU
/// can never accumulate `N * 60 s >= 120 s` and trigger `ExpirePending`.
const RECLAIM_WAIT_BUDGET: Duration = Duration::from_secs(45);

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

/// Parameters shared by every region-tail withdrawal/release inside one [`reclaim_gpu`] run.
struct ReleaseContext<'a> {
    head: &'a Mutex<StorageClient>,
    binding: &'a WeightBinding,
    switch_host: &'a Mutex<SwitchHostState>,
    gpu: [u8; 16],
    shared_segments: &'a BTreeSet<storage::Segment>,
    empty_shared: &'a BTreeSet<storage::Segment>,
}

/// Queries `gpu`'s Storage Server reclaim context (`host_link_bytes_per_second`,
/// `shared_cache_segments`, `has_other_epoch`) from the host that owns `gpu` (local `head` on
/// this host, or the peer's local `hosts` connection over the peer link).
pub(crate) fn gpu_reclaim_info(
    head: &Mutex<StorageClient>,
    binding: &WeightBinding,
    gpu: [u8; 16],
) -> Result<ReclaimGpuInfo> {
    if let Some(info) = binding.peer_reclaim_info(gpu)? {
        return Ok(info);
    }
    Ok(lock(head).reclaim_gpu_info(gpu))
}

/// Reports switch reclaim outcome (`Request::Reclaimed`) for `gpu` to the host Storage Server that
/// owns `gpu` (the peer's local `hosts` connection for a peer GPU, or local `head` otherwise).
pub(crate) fn report_reclaimed(
    head: &Mutex<StorageClient>,
    binding: &WeightBinding,
    gpu: [u8; 16],
    exhausted: bool,
) -> Result<()> {
    if binding.report_peer_reclaimed(gpu, exhausted)? {
        return Ok(());
    }
    lock(head).reclaimed(gpu, exhausted)
}

/// Converts a scheduler-bounded unreserved unit extent `units` into the exact leading mapped
/// segment count that could still hold live pages in `BufferPool`, including borrowed peer tail
/// segments when `reserved + units` extends past `table`'s owned segments.
pub(crate) fn bounded_mapped_segments(
    table: &[(storage::Segment, u32, u32)],
    reserved: u32,
    units: u32,
) -> u32 {
    let end = reserved.saturating_add(units);
    let table_end = table
        .last()
        .map_or(0, |&(_, start, seg_units)| start.saturating_add(seg_units));
    if end <= table_end {
        let pos = table
            .iter()
            .position(|&(_, start, _)| start.max(reserved) >= end)
            .unwrap_or(table.len());
        u32::try_from(pos).unwrap_or(u32::MAX)
    } else {
        let tail_units = table
            .last()
            .map_or(1, |&(_, _, seg_units)| seg_units.max(1));
        let extra = (end - table_end).div_ceil(tail_units);
        u32::try_from(table.len())
            .unwrap_or(u32::MAX)
            .saturating_add(extra)
    }
}

/// Refreshes the scheduler's dual-arena unmapped free-pool units after parking or detaching
/// segments so `DualExpandPolicy` always sees exact live free capacity relative to the buffer
/// pool's reached extents (never phantom `free_units` from a peer-capped region).
fn sync_dual_pool_capacity(
    binding: &WeightBinding,
    inbox: &Sender<Message>,
    candidate: &ReclaimCandidate,
    peer_region: u8,
) -> Result<()> {
    if let Some((_, _, free_units, _)) =
        binding.dual_pool_units(&candidate.groups, candidate.number)?
    {
        let rw_region = if candidate.unsegmented {
            candidate.number
        } else {
            peer_region
        };
        let _ = inbox.send(Message::PoolFree(rw_region, free_units));
    }
    Ok(())
}

/// Result of returning peer-borrowed dual-arena handles to `DualPool::free_slots` before detaching
/// a candidate subregion (`NoBorrowedPeerDetach`).
enum PeerReturn {
    /// Either not a dual-arena region (`None`), or all peer-borrowed handles have been parked
    /// (`peer_borrowed == 0`).
    Ready(Option<DualReclaimInfo>),
    /// Running requests on a retained borrowing peer (`kv_ro`) still hold borrowed handles past
    /// the wait deadline; callers may defer into Pass 2 (where `kv_ro` compacts via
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
fn return_peer_borrowed_segments(
    schedulers: &[Sender<Message>],
    head: &Mutex<StorageClient>,
    binding: &WeightBinding,
    gpu: [u8; 16],
    candidate: &mut ReclaimCandidate,
    deadline: Instant,
    fast_wait: Duration,
) -> Result<PeerReturn> {
    let Some(mut info) = binding.dual_reclaim_info(&candidate.groups, candidate.number)? else {
        return Ok(PeerReturn::Ready(None));
    };
    if info.peer_borrowed == 0 || info.seg_units == 0 {
        return Ok(PeerReturn::Ready(Some(info)));
    }

    let (peer_scheduler, peer_reserved, peer_part_bytes, peer_retained) = {
        let head = lock(head);
        let (open, opened) = epoch::session(&head)?;
        let peer_sched =
            epoch::scheduler_of(open, opened, info.peer_region).unwrap_or(candidate.scheduler);
        let dual_mutable = epoch::dual_mutable_regions(open);
        let peer_idx = opened
            .regions
            .iter()
            .position(|&(num, _)| num == info.peer_region);
        let (peer_res, peer_part) = peer_idx
            .and_then(|idx| open.regions.get(idx))
            .map_or((0, candidate.part_bytes), |region| {
                (region.reserved, region.part_bytes)
            });
        let peer_ret = peer_idx.map_or(!candidate.retained, |idx| !dual_mutable.contains(&idx));
        (peer_sched, peer_res, peer_part.max(1), peer_ret)
    };
    let peer_inbox = schedulers
        .get(peer_scheduler)
        .ok_or_else(|| stopped(peer_scheduler))?;
    let target_peer_segs = info.peer_borrowed_floor.min(info.peer_mapped);
    let park_count = info.peer_mapped.saturating_sub(target_peer_segs);
    if park_count == 0 {
        return Ok(PeerReturn::Ready(Some(info)));
    }
    let target_peer_units = target_peer_segs
        .saturating_mul(info.seg_units)
        .saturating_sub(peer_reserved);

    // Enforce `NoStarveWriteArena` BEFORE issuing `Message::Bound` on a writable peer (`kv_rw`):
    // never cap writable `kv_rw` at or below its active `running_reach` while requests run, or
    // active decode freezes with zero free slots and deadlocks the serial operations thread.
    let peer_tail = ask(std::slice::from_ref(peer_inbox), |reply| {
        Message::InspectTail(info.peer_region, target_peer_units, Vec::new(), reply)
    })?
    .into_iter()
    .next();
    if let Some(ref tail) = peer_tail {
        let peer_running_reach_bytes =
            u64::from(tail.running_reach).saturating_mul(peer_part_bytes);
        let target_peer_bytes = u64::from(target_peer_units).saturating_mul(peer_part_bytes);
        if !hlse_core::buffer_pool::allows_switch_reclaim_bound(
            peer_retained,
            false,
            peer_running_reach_bytes,
            target_peer_bytes,
        ) {
            // `NoStarveWriteArena` forbids bounding writable `kv_rw` below live `running_reach`.
            // When reclaiming segmented `Immutable` (`kv_ro`) under `ExpandSingleSession`,
            // withdraw the already-unmapped tail past `info.mapped` from
            // `BufferPool::segments[kv_ro]` and atomically transfer ownership of the borrowed
            // handles to `Mutable` (`DualPoolInput::Rehome`), driving `peer_borrowed -> 0` so
            // `kv_ro` reclaims its unpinned cache without touching active `kv_rw` mappings.
            if !candidate.unsegmented {
                let single_session = {
                    let head = lock(head);
                    head.server_region_state(&candidate.name)
                        .ok()
                        .and_then(|(_, _, sessions)| sessions)
                        .is_some_and(|sessions| sessions <= 1)
                };
                if single_session {
                    let mapped_usable = info
                        .mapped
                        .saturating_mul(info.seg_units)
                        .saturating_sub(candidate.reserved);
                    if let Some(inbox) = schedulers.get(candidate.scheduler) {
                        let _ = ask(std::slice::from_ref(inbox), |reply| {
                            Message::Resize(candidate.number, mapped_usable, reply)
                        })?;
                    }
                    let (from, withdrawn) = epoch::withdraw_from(
                        &mut lock(head),
                        candidate.index,
                        info.mapped as usize,
                    );
                    if withdrawn.is_ok() && from <= info.mapped as usize {
                        // Keep `candidate.table` aligned with Storage Server's withdrawn table
                        // so subsequent `tail_plan` and `release_region_tail` steps target the
                        // remaining `Immutable`-owned segments rather than the rehomed tail.
                        candidate.table.truncate(from);
                        let _ =
                            binding.rehome_dual_segments(&candidate.groups, info.peer_region)?;
                        binding.place_peers(&mut lock(head), Some(&candidate.groups))?;
                        if let Some(updated) =
                            binding.dual_reclaim_info(&candidate.groups, candidate.number)?
                        {
                            info = updated;
                            if info.peer_borrowed == 0 {
                                tracing::info!(
                                    gpu = %platform::DeviceUuid(gpu),
                                    region = candidate.number,
                                    peer_region = info.peer_region,
                                    running_reach = tail.running_reach,
                                    "rehomed live borrowed Immutable handles to Mutable instead of starving kv_rw"
                                );
                                return Ok(PeerReturn::Ready(Some(info)));
                            }
                        }
                    }
                }
            }
            tracing::info!(
                gpu = %platform::DeviceUuid(gpu),
                region = candidate.number,
                peer_region = info.peer_region,
                peer_borrowed = info.peer_borrowed,
                peer_borrowed_floor = target_peer_segs,
                running_reach = tail.running_reach,
                target_peer_units,
                "deferring peer-borrowed return without bounding writable workspace below running_reach"
            );
            return Ok(PeerReturn::HeldWritable);
        }
    }

    let wait_started = Instant::now();
    // Never hold a long Pass 2 bound on writable `kv_rw`: cap to `fast_wait` so even a
    // microsecond race between `InspectTail` and `Bound` settles quickly without starving decode.
    let peer_deadline = if peer_retained {
        deadline
    } else {
        deadline.min(wait_started + fast_wait)
    };
    let outcome = ask(std::slice::from_ref(peer_inbox), |reply| {
        Message::Bound(
            info.peer_region,
            target_peer_units,
            peer_deadline,
            false,
            reply,
        )
    })?
    .into_iter()
    .next();
    let wait_ms = wait_started.elapsed().as_secs_f64() * 1e3;
    let held_status = if peer_retained {
        PeerReturn::Held
    } else {
        PeerReturn::HeldWritable
    };

    match outcome {
        Some(Bounded::Reached(_)) | None => {
            binding.park_dual_segments(&candidate.groups, info.peer_region, park_count)?;
            let mut updated = binding.dual_reclaim_info(&candidate.groups, candidate.number)?;
            let mut restored_peer_owned = 0_u32;
            // If writable `kv_rw` had its own handles stacked above buried `kv_ro` handles,
            // immediately re-map those `kv_rw`-owned handles back via owner-first `map_free` so
            // decode keeps full writable headroom while returned `kv_ro` handles stay parked.
            if !peer_retained
                && let Some(u) = updated
                && u.peer_borrowed == 0
            {
                let extra_peer_owned = park_count.saturating_sub(info.peer_borrowed);
                let restore_segs = extra_peer_owned.min(u.peer_parked_owned);
                if restore_segs > 0
                    && let Some((new_ro, new_rw, _, _)) = binding.map_free_segments(
                        &candidate.groups,
                        info.peer_region,
                        restore_segs,
                    )?
                {
                    restored_peer_owned = restore_segs;
                    binding.place_peers(&mut lock(head), Some(&candidate.groups))?;
                    let restored_units = (if candidate.unsegmented {
                        new_ro
                    } else {
                        new_rw
                    })
                    .saturating_sub(peer_reserved);
                    let _ = ask(std::slice::from_ref(peer_inbox), |reply| {
                        Message::Resize(info.peer_region, restored_units, reply)
                    })?;
                    updated = binding.dual_reclaim_info(&candidate.groups, candidate.number)?;
                }
            }
            if restored_peer_owned == 0 {
                binding.place_peers(&mut lock(head), Some(&candidate.groups))?;
            }
            sync_dual_pool_capacity(binding, peer_inbox, candidate, info.peer_region)?;
            tracing::info!(
                gpu = %platform::DeviceUuid(gpu),
                region = candidate.number,
                peer_region = info.peer_region,
                parked = park_count,
                peer_borrowed = info.peer_borrowed,
                restored_peer_owned,
                wait_ms,
                "parked peer-borrowed dual-arena handles before switch reclaim detach"
            );
            if updated.is_some_and(|u| u.peer_borrowed > 0) {
                Ok(held_status)
            } else {
                Ok(PeerReturn::Ready(updated))
            }
        }
        Some(Bounded::Held { units, reach, .. }) => {
            // Park any already-drained tail above `reach` when the peer is retained (`kv_ro`) or
            // when `keep_segs <= target_peer_segs` can actually finish clearing `peer_borrowed`.
            // Never shrink writable `kv_rw` down to `reach` with zero free headroom if borrowed
            // handles still sit pinned below `reach`.
            let keep_segs = peer_reserved
                .saturating_add(reach)
                .div_ceil(info.seg_units)
                .max(target_peer_segs);
            if keep_segs < info.peer_mapped && (peer_retained || keep_segs <= target_peer_segs) {
                let partial_kept = keep_segs
                    .saturating_mul(info.seg_units)
                    .saturating_sub(peer_reserved);
                let actual_units = if units > partial_kept {
                    ask(std::slice::from_ref(peer_inbox), |reply| {
                        Message::Resize(info.peer_region, partial_kept, reply)
                    })?
                    .into_iter()
                    .next()
                    .unwrap_or(units)
                } else {
                    units
                };
                let actual_segs = peer_reserved
                    .saturating_add(actual_units.max(partial_kept))
                    .div_ceil(info.seg_units)
                    .max(target_peer_segs);
                let parkable = info.peer_mapped.saturating_sub(actual_segs).min(park_count);
                if parkable > 0 {
                    binding.park_dual_segments(&candidate.groups, info.peer_region, parkable)?;
                    binding.place_peers(&mut lock(head), Some(&candidate.groups))?;
                    sync_dual_pool_capacity(binding, peer_inbox, candidate, info.peer_region)?;
                    let updated = binding.dual_reclaim_info(&candidate.groups, candidate.number)?;
                    if updated.is_none_or(|u| u.peer_borrowed == 0) {
                        return Ok(PeerReturn::Ready(updated));
                    }
                }
            }
            tracing::info!(
                gpu = %platform::DeviceUuid(gpu),
                region = candidate.number,
                peer_region = info.peer_region,
                peer_borrowed = info.peer_borrowed,
                reach,
                wait_ms,
                "peer dual-arena subregion still holds borrowed handles; deferring detach"
            );
            Ok(held_status)
        }
        Some(Bounded::Ended(_)) => Ok(PeerReturn::Cancelled),
        Some(Bounded::Unkept { .. }) => Ok(held_status),
    }
}

/// Harvests up to `remaining` bytes from handles owned by `candidate` that are already parked in
/// `DualPool::free_slots` (`peer_borrowed == 0 && parked_owned > 0`), without issuing
/// `Message::Bound`, evicting cached prefix blocks, or unmapping any live VA slot.
fn release_parked_owned_tail(
    ctx: &ReleaseContext<'_>,
    inbox: &Sender<Message>,
    candidate: &mut ReclaimCandidate,
    info: DualReclaimInfo,
    region_shared: &BTreeSet<storage::Segment>,
    remaining: u64,
    credited_peers: &mut BTreeSet<[u8; 16]>,
) -> Result<u64> {
    if info.peer_borrowed > 0 || info.parked_owned == 0 || remaining == 0 {
        return Ok(0);
    }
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
        ctx,
        inbox,
        candidate,
        release_from,
        info.mapped,
        Some(info.peer_region),
        "parked_tail",
        credited_peers,
    )
}

/// Withdraws and releases tail segments `[release_from..candidate.table.len())` of `candidate`,
/// passing the scheduler-verified `bounded_mapped` extent to `DualPool::detach`
/// (`NoUnboundedDetach`), re-checking live shared segments when `candidate.retained` is true,
/// updating `candidate.table` in place, crediting peer GPUs, and returning the unshared physical
/// bytes freed.
#[expect(clippy::too_many_arguments)]
fn release_region_tail(
    ctx: &ReleaseContext<'_>,
    inbox: &Sender<Message>,
    candidate: &mut ReclaimCandidate,
    release_from: usize,
    bounded_mapped: u32,
    dual_peer: Option<u8>,
    phase: &'static str,
    credited_peers: &mut BTreeSet<[u8; 16]>,
) -> Result<u64> {
    let release_from = if candidate.retained {
        let live_shared = gpu_reclaim_info(ctx.head, ctx.binding, ctx.gpu)?.shared_cache_segments;
        candidate
            .table
            .iter()
            .rposition(|(seg, _, _)| live_shared.contains(seg))
            .map_or(release_from, |pos| (pos + 1).max(release_from))
    } else {
        release_from
    };
    if release_from >= candidate.table.len() {
        return Ok(0);
    }

    // Snapshot per-GPU generations BEFORE `release_segments_bounded` sends `Request::Retain` so
    // `credit_freed` never subtracts this release from a fresh residual `Event::Reclaim` emitted
    // by the Storage Server after already accounting for the release.
    let pre_release_gens = lock(ctx.switch_host).snapshot_gens(&candidate.touched_gpus);
    let (from, withdrawn) = if candidate.unsegmented {
        (release_from, Ok(()))
    } else {
        let mut head = lock(ctx.head);
        epoch::withdraw_from_reclaim(&mut head, candidate.index, release_from, candidate.retained)
    };
    let mut released_bytes = 0u64;
    if from < candidate.table.len() {
        let from_u32 = u32::try_from(from).unwrap_or(u32::MAX);
        let (start_owned, keep_owned) = if dual_peer.is_some()
            && let Some(info) = ctx
                .binding
                .dual_reclaim_info(&candidate.groups, candidate.number)?
        {
            let safe = info.safe_keep_owned(from_u32, bounded_mapped);
            if safe >= info.owned {
                return Ok(0);
            }
            (info.owned, safe)
        } else {
            (
                u32::try_from(candidate.table.len()).unwrap_or(u32::MAX),
                from_u32,
            )
        };
        let steps = reclaim_release_steps(start_owned, keep_owned, MAX_RECLAIM_RELEASE_CHUNK);
        for chunk_keep in steps.iter().copied() {
            ctx.binding.release_segments_bounded(
                &candidate.groups,
                candidate.number,
                chunk_keep,
                bounded_mapped,
            )?;
        }
        ctx.binding
            .place_peers(&mut lock(ctx.head), Some(&candidate.groups))?;
        if let Some(peer_region) = dual_peer {
            sync_dual_pool_capacity(ctx.binding, inbox, candidate, peer_region)?;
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
                credited_peers.insert(peer_gpu);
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

/// Maximum segments detached and released in a single `release_segments_bounded` batch during
/// live switch reclaim (32 segments = ~512 MiB on 16 MiB segments). Keeping each batch small
/// bounds both Engine VMM unmap runs and TransferServer fabric-handle release bursts so live
/// decode stays flat even during 35 GiB cross-layout tail reclaim.
const MAX_RECLAIM_RELEASE_CHUNK: u32 = 32;

/// Produces descending `keep_owned` targets stepping from `start_owned` down to `keep_owned` in
/// chunks of at most `max_chunk` segments (always ending at `keep_owned`).
fn reclaim_release_steps(start_owned: u32, keep_owned: u32, max_chunk: u32) -> Vec<u32> {
    if keep_owned >= start_owned {
        return Vec::new();
    }
    let step = max_chunk.max(1);
    let mut cursor = start_owned;
    let mut out = Vec::new();
    while cursor > keep_owned {
        cursor = cursor.saturating_sub(step).max(keep_owned);
        out.push(cursor);
    }
    out
}

/// Computes a partial tail-release start segment and its scheduler-verified `bounded_mapped`
/// segment count strictly above `reach.max(kept)` when a non-preempting bound returns
/// `Bounded::Held`, shrinking the BufferPool region first so empty segments in `[reach..units)`
/// withdraw cleanly.
fn partial_release_from(
    inbox: &Sender<Message>,
    candidate: &ReclaimCandidate,
    kept: u32,
    units: u32,
    reach: u32,
) -> Result<Option<(usize, u32)>> {
    let end = candidate.reserved.saturating_add(reach.max(kept));
    let Some(pos) = candidate
        .table
        .iter()
        .position(|&(_, start, _)| start.max(candidate.reserved) >= end)
        .filter(|&pos| pos >= 1 && pos < candidate.table.len())
    else {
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
        let bounded = bounded_mapped_segments(&candidate.table, candidate.reserved, resized);
        let actual_end = candidate.reserved.saturating_add(resized.max(partial_kept));
        Ok(candidate
            .table
            .iter()
            .position(|&(_, start, _)| start.max(candidate.reserved) >= actual_end)
            .filter(|&p| p >= 1 && p < candidate.table.len())
            .map(|p| (p.max(bounded as usize), bounded))
            .filter(|&(p, _)| p < candidate.table.len()))
    } else {
        let bounded = bounded_mapped_segments(&candidate.table, candidate.reserved, units);
        let release_pos = pos.max(bounded as usize);
        Ok((release_pos < candidate.table.len()).then_some((release_pos, bounded)))
    }
}

/// Offloads unheld cached tail blocks past `kept` to the temporary switch host tier when present.
#[expect(clippy::too_many_arguments)]
fn offload_tail_unheld(
    schedulers: &[Sender<Message>],
    inbox: &Sender<Message>,
    head: &Mutex<StorageClient>,
    binding: &WeightBinding,
    switch_host: &Mutex<SwitchHostState>,
    config: &EngineConfig,
    gpu: [u8; 16],
    host_link_bps: Option<u64>,
    region: u8,
    kept: u32,
    tail: &crate::scheduler::TailState,
    unheld_keys: &[storage::Key],
) -> Result<()> {
    let has_unhosted_tail = tail.tail_by_class.iter().any(|&blocks| blocks > 0);
    let has_hosted_blocks = tail.hosted_by_class.iter().any(|&blocks| blocks > 0);
    if tail.reach <= kept
        || (tail.past_unowned == 0 && unheld_keys.is_empty())
        || (!has_unhosted_tail && !has_hosted_blocks && unheld_keys.is_empty())
    {
        return Ok(());
    }
    if has_unhosted_tail {
        ensure_switch_host_attached(
            schedulers,
            head,
            binding,
            switch_host,
            config,
            host_link_bps,
            &tail.tail_by_class,
            &tail.hosted_by_class,
            &tail.resident_by_class,
        )?;
    }

    // Submit the full unheld key list in one `Message::DemoteUnheld`: the scheduler reclaims
    // superseded decode checkpoints and tails directly in place and waves remaining host
    // `Request::Store` copies strictly within `copy_budget` on the low-priority CUDA copy stream
    // without blind wall-clock sleeps.
    let offload_started = Instant::now();
    let demoted = ask(std::slice::from_ref(inbox), |reply| {
        Message::DemoteUnheld(region, unheld_keys.to_vec(), reply)
    })?
    .into_iter()
    .next()
    .unwrap_or_default();
    let total_blocks = demoted.blocks;
    let total_bytes = demoted.bytes;
    if total_blocks > 0 || has_unhosted_tail {
        let offload_ms = offload_started.elapsed().as_secs_f64() * 1e3;
        let lower_bound_ms = host_link_bps
            .filter(|&bps| bps > 0)
            .map(|bps| total_bytes as f64 / bps as f64 * 1e3);
        tracing::info!(
            phase = "offload",
            gpu = %platform::DeviceUuid(gpu),
            region,
            kept,
            past_unowned = tail.past_unowned,
            blocks = total_blocks,
            bytes = total_bytes,
            offload_ms,
            lower_bound_ms,
            "offloaded unheld cached KV blocks to host tier for switch reclaim"
        );
    }
    Ok(())
}

/// Queries authoritative tail occupancy from `BufferPool` (`Request::Tail`) and classifies
/// unheld tail blocks on the owning scheduler (`Message::InspectTail`).
fn inspect_candidate_tail(
    head: &Mutex<StorageClient>,
    inbox: &Sender<Message>,
    candidate: &ReclaimCandidate,
    kept: u32,
) -> Result<Option<(crate::scheduler::TailState, Vec<storage::Key>)>> {
    let part = candidate.part_bytes.max(1);
    let bound_bytes = u64::from(kept).saturating_mul(part);
    let (pool_reach_bytes, pool_running_reach_bytes, unheld_keys) =
        lock(head).region_tail(&candidate.name, bound_bytes)?;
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
struct ReclaimCandidate {
    index: usize,
    name: String,
    number: u8,
    retained: bool,
    unsegmented: bool,
    scheduler: usize,
    reserved: u32,
    part_bytes: u64,
    table: Vec<(storage::Segment, u32, u32)>,
    groups: Vec<storage::runtime::GroupId>,
    unit_bytes: u64,
    touched_gpus: Vec<[u8; 16]>,
    target_bytes: u64,
    reach_bytes: u64,
    running_reach_bytes: u64,
    immediately_free_bytes: u64,
    unpinned_tail_bytes: u64,
    releasable_bytes: u64,
}

/// Computes the fewest tail segments (from segment 1 upward) of `table` needed to free at least
/// `needed_bytes` of unshared physical GPU memory (segments in `shared_segments` are held by
/// another epoch too and free 0 physical bytes when released), returning `(first_segment,
/// kept_units)`.
fn tail_plan(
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
///    Server's 120 s reclaim deadline.
pub(crate) fn reclaim_gpu(
    schedulers: &[Sender<Message>],
    head: &Mutex<StorageClient>,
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

#[expect(clippy::too_many_arguments)]
pub(super) fn reclaim_gpu_with_budgets(
    schedulers: &[Sender<Message>],
    head: &Mutex<StorageClient>,
    binding: &WeightBinding,
    switch_host: &Mutex<SwitchHostState>,
    config: &EngineConfig,
    gpu: [u8; 16],
    bytes: u64,
    fast_wait: Duration,
    wait_budget: Duration,
) -> Result<()> {
    let reclaim_started = Instant::now();
    // First determine whether this engine actually touches `gpu` (via its KV regions' rank rooms
    // across local and peer ranks, falling back to `serves_gpu_or_rankless` if the session has no
    // KV regions). A sibling replica of the same `(deployment, epoch)` placed exclusively on other
    // GPUs must ignore foreign `Event::Reclaim` signals rather than polluting `active_gpus` or
    // reporting `exhausted = true` on behalf of the entire epoch.
    let mut touches_gpu = false;
    let mut saw_kv_region = false;
    let mut matching_regions = Vec::new();
    {
        let head = lock(head);
        let (open, opened) = epoch::session(&head)?;
        for index in epoch::kv_regions(open) {
            let (Some(stated), Some(&(number, _))) =
                (open.regions.get(index), opened.regions.get(index))
            else {
                continue;
            };
            saw_kv_region = true;
            let groups = epoch::groups_of(open, index);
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
        tracing::debug!(
            gpu = %platform::DeviceUuid(gpu),
            requested_bytes = bytes,
            "ignoring Event::Reclaim for GPU not served by this engine"
        );
        return Ok(());
    }

    lock(switch_host).active_gpus.insert(gpu);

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
        let head = lock(head);
        let (open, opened) = epoch::session(&head)?;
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
        let dual_mutable = epoch::dual_mutable_regions(open);
        for (index, number, groups, unit_bytes, touched_gpus) in matching_regions {
            let Some(stated) = open.regions.get(index) else {
                continue;
            };
            let unsegmented = dual_mutable.contains(&index);
            let table = epoch::region_segment_table(open, opened, binding, index, number, &groups)?;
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
            let scheduler = epoch::scheduler_of(open, opened, number)?;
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
        tracing::info!(
            gpu = %platform::DeviceUuid(gpu),
            requested_bytes = bytes,
            "no releasable KV segments past segment 0 remain on GPU; reporting reclaim exhausted"
        );
        report_reclaimed(head, binding, gpu, true)?;
        return Ok(());
    }

    // Inspect every candidate's tail occupancy up front so we reclaim empty or unpinned tails
    // first before ever waiting on a region with running requests past the bound.
    for candidate in &mut candidates {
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
        head,
        binding,
        switch_host,
        gpu,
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
            schedulers,
            head,
            binding,
            gpu,
            &mut candidate,
            Instant::now() + fast_wait,
            fast_wait,
        )? {
            PeerReturn::Ready(info) => info,
            PeerReturn::Held => {
                held_by_running = true;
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
        // harvested without a long wait.
        let mut released_empty_tail = false;
        if let Some((ref state, _)) = tail
            && state.reach > kept
        {
            let part = candidate.part_bytes.max(1);
            let running_reach_bytes = u64::from(state.running_reach).saturating_mul(part);
            let safe_bytes = hlse_core::buffer_pool::safe_reclaim_bound(
                running_reach_bytes,
                u64::from(state.reach).saturating_mul(part),
            );
            let safe_units = u32::try_from(safe_bytes.div_ceil(part)).unwrap_or(u32::MAX);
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
                    let empty_outcome = ask(std::slice::from_ref(inbox), |reply| {
                        Message::Bound(candidate.number, partial_kept, deadline, false, reply)
                    })?
                    .into_iter()
                    .next();
                    match empty_outcome {
                        Some(Bounded::Reached(reached_units)) => {
                            let bounded = bounded_mapped_segments(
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
                                    release_from,
                                    bounded,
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
                                pos,
                                bounded,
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
                    {
                        offload_tail_unheld(
                            schedulers,
                            inbox,
                            head,
                            binding,
                            switch_host,
                            config,
                            gpu,
                            host_link_bps,
                            candidate.number,
                            unpinned_kept,
                            &unpinned_state,
                            &unheld_keys,
                        )?;
                    }
                    let wait_started = Instant::now();
                    let deadline = wait_started + fast_wait;
                    let outcome = ask(std::slice::from_ref(inbox), |reply| {
                        Message::Bound(candidate.number, unpinned_kept, deadline, false, reply)
                    })?
                    .into_iter()
                    .next();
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
                            let bounded = bounded_mapped_segments(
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
                                    release_from,
                                    bounded,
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
                                pos,
                                bounded,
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
                                    partial,
                                    bounded,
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
            held_by_running = true;
            if had_retained && !has_unshared_tail(&candidate.table, true) {
                retained_releasable = retained_releasable.saturating_sub(1);
            }
            // Enforce `NoStarveWriteArena`: only defer into Pass 2 when `allows_switch_reclaim_bound`
            // permits a non-preempting bound for the exact residual demand (retained `kv_ro`
            // compacts via `evacuate_tail`; writable `kv_rw` must never be blocked below
            // `running_reach` while requests run).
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
                    deferred.push(candidate);
                }
            }
            continue;
        }

        if !hlse_core::buffer_pool::allows_switch_reclaim_bound(
            candidate.retained,
            retained_releasable > 0,
            running_reach_bytes,
            kept_bytes,
        ) {
            if running_reach_bytes > 0 {
                held_by_running = true;
            }
            continue;
        }

        // Step 1c: Lazily attach/grow switch host tier and offload unheld cached tail blocks for
        // this unpinned region before issuing its short Pass 1 bound.
        if let Some((ref state, ref unheld_keys)) = tail {
            offload_tail_unheld(
                schedulers,
                inbox,
                head,
                binding,
                switch_host,
                config,
                gpu,
                host_link_bps,
                candidate.number,
                kept,
                state,
                unheld_keys,
            )?;
        }

        let empty_tail = tail.as_ref().is_some_and(|(state, _)| state.reach <= kept);
        let wait_started = Instant::now();
        let deadline = wait_started + fast_wait;
        let outcome = ask(std::slice::from_ref(inbox), |reply| {
            Message::Bound(candidate.number, kept, deadline, false, reply)
        })?
        .into_iter()
        .next();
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
                let bounded =
                    bounded_mapped_segments(&candidate.table, candidate.reserved, reached_units);
                let release_from = first.max(bounded as usize);
                (release_from < candidate.table.len()).then_some((release_from, bounded))
            }
            None => Some((first, u32::try_from(first).unwrap_or(u32::MAX))),
            Some(Bounded::Held {
                units,
                reach,
                requests,
            }) => {
                if requests > 0 {
                    held_by_running = true;
                }
                let partial = partial_release_from(inbox, &candidate, kept, units, reach)?;
                if let Some((pos, bounded)) = partial {
                    let released = release_region_tail(
                        &release_ctx,
                        inbox,
                        &mut candidate,
                        pos,
                        bounded,
                        dual_peer,
                        "fast_harvest_partial",
                        &mut credited_peers,
                    )?;
                    freed_bytes = freed_bytes.saturating_add(released);
                }
                if had_retained && !has_unshared_tail(&candidate.table, true) {
                    retained_releasable = retained_releasable.saturating_sub(1);
                }
                if requests > 0
                    && bytes > freed_bytes
                    && hlse_core::buffer_pool::allows_switch_reclaim_bound(
                        candidate.retained,
                        retained_releasable > 0,
                        u64::from(reach).saturating_mul(candidate.part_bytes.max(1)),
                        kept_bytes,
                    )
                {
                    deferred.push(candidate);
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
                pos,
                bounded,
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
    if !cancelled && freed_bytes < bytes && !deferred.is_empty() {
        let budget_end = Instant::now() + wait_budget;
        let deferred_len = deferred.len();
        for (idx, mut candidate) in deferred.into_iter().enumerate() {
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
                schedulers,
                head,
                binding,
                gpu,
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
            let Some((first, kept)) = tail_plan(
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
                held_by_running = true;
                continue;
            }
            if let Some((ref state, ref unheld_keys)) = tail {
                offload_tail_unheld(
                    schedulers,
                    inbox,
                    head,
                    binding,
                    switch_host,
                    config,
                    gpu,
                    host_link_bps,
                    candidate.number,
                    kept,
                    state,
                    unheld_keys,
                )?;
            }

            let empty_tail = tail.as_ref().is_some_and(|(state, _)| state.reach <= kept);
            let wait_started = Instant::now();
            let outcome = ask(std::slice::from_ref(inbox), |reply| {
                Message::Bound(candidate.number, kept, deadline, false, reply)
            })?
            .into_iter()
            .next();
            let wait_ms = wait_started.elapsed().as_secs_f64() * 1e3;
            tracing::info!(
                phase = "wait",
                gpu = %platform::DeviceUuid(gpu),
                region = candidate.number,
                kept,
                empty_tail,
                wait_ms,
                ?outcome,
                "completed Pass 2 bounded non-preempting wait phase for switch reclaim"
            );

            let release_plan = match outcome {
                Some(Bounded::Reached(reached_units)) => {
                    let bounded = bounded_mapped_segments(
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
                    if requests > 0 {
                        held_by_running = true;
                    }
                    partial_release_from(inbox, &candidate, kept, units, reach)?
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
                    pos,
                    bounded,
                    dual_peer,
                    "wait",
                    &mut credited_peers,
                )?;
                freed_bytes = freed_bytes.saturating_add(released);
            }
        }
    }

    if !cancelled {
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
        report_reclaimed(head, binding, gpu, exhausted)?;
        // Also report `Reclaimed(peer_gpu, false)` for every peer GPU whose pre-release queued
        // demand was cleared by our shared TP segment release so the Storage Server immediately
        // re-emits any residual shortfall instead of waiting for the pending deadline.
        for peer_gpu in credited_peers {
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
            requested_bytes = bytes,
            freed_bytes,
            exhausted,
            "reported switch reclaim outcome to the Storage Server"
        );
    }
    Ok(())
}

/// Lazily attaches or incrementally grows temporary canonical host regions via Interface v19
/// `AttachHost` for eligible context classes that have unheld tail blocks past `kept` in
/// `tail_by_class` and run with `host_tier = false`.
#[expect(clippy::too_many_arguments)]
fn ensure_switch_host_attached(
    schedulers: &[Sender<Message>],
    head: &Mutex<StorageClient>,
    binding: &WeightBinding,
    switch_host: &Mutex<SwitchHostState>,
    config: &EngineConfig,
    host_link_bps: Option<u64>,
    tail_by_class: &[u32],
    hosted_by_class: &[u32],
    resident_by_class: &[u32],
) -> Result<()> {
    let Some((cache_layout, _arena_bytes)) = binding.cache_layout() else {
        // Rankless CPU test harness: no device arena to map host parts onto.
        return Ok(());
    };
    let needed_by_class: Vec<u32> = tail_by_class
        .iter()
        .enumerate()
        .map(|(idx, &tail)| {
            if tail == 0 {
                return 0;
            }
            hosted_by_class
                .get(idx)
                .copied()
                .unwrap_or(0)
                .saturating_add(tail)
        })
        .collect();
    let (attached_units, attached_regions, already_bytes) = {
        let state = lock(switch_host);
        (
            state.attached_units(),
            state.attached_region_numbers(),
            state.attached_bytes(),
        )
    };
    let host_available = platform::host::available_memory().unwrap_or(0);
    let reserve = storage::ServerSettings::default().host_reserve_bytes();
    // Respect both Storage Server's host-tier half-of-available cap (`fit_host_tiers`) and its
    // host admission reserve (`admit_host`) so `HostPart` creation never oversubscribes host RAM.
    let host_budget = (host_available / 2)
        .min(host_available.saturating_sub(reserve))
        .saturating_sub(already_bytes);
    let page_size = crate::storage::pool::host_pages::os_page_size();
    let plans = {
        let head = lock(head);
        let (open, _) = epoch::session(&head)?;
        switch_host_attachments(
            config,
            &cache_layout,
            open,
            &needed_by_class,
            resident_by_class,
            &attached_units,
            host_budget,
            page_size,
        )?
    };
    if plans.is_empty() {
        return Ok(());
    }

    apply_switch_host_plans(
        plans,
        &attached_regions,
        switch_host,
        |attachment| lock(head).attach_host(attachment),
        |names| {
            let mut head = lock(head);
            for name in names {
                let _ = head.detach_host(name.clone());
            }
        },
        |attachments, entries| {
            binding
                .attach_temporary_host_parts(attachments, entries)
                .map_err(Into::into)
        },
        |names| {
            let _ = binding.detach_temporary_host_parts(names);
        },
        |new_classes| {
            ask(schedulers, |reply| {
                Message::AttachHost(new_classes.clone(), host_link_bps, reply)
            })
            .map(drop)
        },
    )
}

/// Applies temporary switch-time host attachment and in-place growth plans while upholding the
/// strict registration-before-publication invariant:
/// - **In-place growth (`plan.is_growth == true`)**: extends CUDA host mapping registration on
///   every local and peer worker BEFORE calling `attach_server` (`Request::AttachHost`) so the
///   Storage Server never exposes newly grown units to concurrent `Store`/`Demote` copies while
///   any rank's `HostMapping::registered_bytes` still reflects the smaller prefix. If another
///   epoch concurrently extended the same shared canonical region beyond `target_units`, a
///   follow-up registration covers the extra suffix.
/// - **Initial attach (`plan.is_growth == false`)**: creates the region on the Storage Server
///   first (while schedulers do not yet know the class has a host tier), maps and registers it on
///   every local and peer worker, and only then opens the class on schedulers via
///   `Message::AttachHost`.
#[expect(clippy::too_many_arguments)]
fn apply_switch_host_plans(
    plans: Vec<crate::process::topology::ranks::SwitchHostAttachment>,
    attached_regions: &BTreeMap<u8, u8>,
    switch_host: &Mutex<SwitchHostState>,
    mut attach_server: impl FnMut(storage::runtime::HostAttachment) -> Result<(u8, u32)>,
    mut detach_server: impl FnMut(&[String]),
    mut register_workers: impl FnMut(
        &[storage::runtime::HostAttachment],
        &[(u8, String, u64, u8)],
    ) -> Result<()>,
    mut detach_workers: impl FnMut(&[String]),
    mut open_schedulers: impl FnMut(Vec<u8>) -> Result<()>,
) -> Result<()> {
    let mut growth_plans = Vec::new();
    let mut new_plans = Vec::new();
    for plan in plans {
        if plan.is_growth
            && let Some(&region_number) = attached_regions.get(&plan.class)
        {
            growth_plans.push((plan, region_number));
        } else {
            new_plans.push(plan);
        }
    }

    // Phase 1: pre-register the target grown prefix on every local and peer worker before the
    // Storage Server expands the live host region.
    if !growth_plans.is_empty() {
        let pre_attachments: Vec<storage::runtime::HostAttachment> = growth_plans
            .iter()
            .map(|(plan, _)| plan.attachment.clone())
            .collect();
        let pre_entries: Vec<(u8, String, u64, u8)> = growth_plans
            .iter()
            .map(|(plan, region_number)| {
                (
                    plan.class,
                    plan.attachment.region.name.clone(),
                    plan.attachment.region.part_bytes,
                    *region_number,
                )
            })
            .collect();
        register_workers(&pre_attachments, &pre_entries)?;
    }

    // Phase 2: commit growth and initial-attach plans on the Storage Server.
    let mut post_entries: Vec<(u8, String, u64, u8)> = Vec::new();
    let mut post_attachments: Vec<storage::runtime::HostAttachment> = Vec::new();
    let mut new_classes = Vec::new();
    let mut newly_recorded = Vec::new();
    let mut grown_updates: Vec<(u8, u8, u32)> = Vec::new();

    let server_result: Result<()> = (|| {
        for (mut plan, existing_region) in growth_plans {
            let class = plan.class;
            let name = plan.attachment.region.name.clone();
            let part_bytes = plan.attachment.region.part_bytes;
            let limit_units = plan.attachment.region.limit;
            let unit_bytes = plan.attachment.region.unit_bytes;
            let pre_registered_units = plan.attachment.region.units;
            let (region_number, actual_units) = attach_server(plan.attachment.clone())?;
            plan.attachment.region.units = actual_units;
            let pinned_bytes = u64::from(actual_units).saturating_mul(unit_bytes);
            tracing::info!(
                class,
                region = %name,
                region_number,
                active_units = actual_units,
                limit_units,
                part_bytes,
                pinned_bytes,
                limit_bytes = plan.limit_bytes,
                is_growth = true,
                "attached temporary switch-time host region for KV offload"
            );
            grown_updates.push((class, region_number, actual_units));
            if actual_units > pre_registered_units || region_number != existing_region {
                post_entries.push((class, name, part_bytes, region_number));
                post_attachments.push(plan.attachment);
            }
        }

        for mut plan in new_plans {
            let class = plan.class;
            let name = plan.attachment.region.name.clone();
            let part_bytes = plan.attachment.region.part_bytes;
            let limit_units = plan.attachment.region.limit;
            let unit_bytes = plan.attachment.region.unit_bytes;
            let (region_number, actual_units) = attach_server(plan.attachment.clone())?;
            plan.attachment.region.units = actual_units;
            let pinned_bytes = u64::from(actual_units).saturating_mul(unit_bytes);
            tracing::info!(
                class,
                region = %name,
                region_number,
                active_units = actual_units,
                limit_units,
                part_bytes,
                pinned_bytes,
                limit_bytes = plan.limit_bytes,
                is_growth = plan.is_growth,
                "attached temporary switch-time host region for KV offload"
            );
            post_entries.push((class, name.clone(), part_bytes, region_number));
            post_attachments.push(plan.attachment);
            if plan.is_growth {
                grown_updates.push((class, region_number, actual_units));
            } else {
                new_classes.push(class);
                newly_recorded.push(TemporaryHost {
                    class,
                    name,
                    region_number,
                    limit_units,
                    active_units: actual_units,
                    limit_bytes: plan.limit_bytes,
                });
            }
        }
        Ok(())
    })();

    // Persist any already-committed growth before propagating errors from later plans.
    if !grown_updates.is_empty() {
        let mut state = lock(switch_host);
        for &(class, region_number, active_units) in &grown_updates {
            if let Some(entry) = state.attached.iter_mut().find(|entry| entry.class == class) {
                entry.region_number = region_number;
                entry.active_units = entry.active_units.max(active_units);
            }
        }
    }

    if let Err(error) = server_result {
        if !newly_recorded.is_empty() {
            let names: Vec<String> = newly_recorded
                .iter()
                .map(|entry| entry.name.clone())
                .collect();
            detach_server(&names);
        }
        return Err(error);
    }

    // Phase 3: map and register newly attached classes (plus any externally extended suffix) on
    // every local and peer worker before opening new classes to schedulers.
    if !post_entries.is_empty()
        && let Err(error) = register_workers(&post_attachments, &post_entries)
    {
        if !newly_recorded.is_empty() {
            let names: Vec<String> = newly_recorded
                .iter()
                .map(|entry| entry.name.clone())
                .collect();
            detach_workers(&names);
            detach_server(&names);
        }
        return Err(error);
    }

    // Phase 4: open newly attached classes on schedulers and record them in `SwitchHostState`.
    if !new_classes.is_empty() {
        open_schedulers(new_classes)?;
    }
    if !newly_recorded.is_empty() {
        lock(switch_host).attached.extend(newly_recorded);
    }
    Ok(())
}

/// Zero-copy adopts any live canonical temporary switch-time host regions (`host kv <class> <hash>`)
/// already created by a same-layout predecessor on the Storage Server, maps their active host
/// parts on every rank, attaches their classes on all schedulers (`Message::AttachHost`), and
/// refreshes each scheduler's catalogue (`Message::Relist`).
///
/// Called for same-layout successors (`shares_regions == Some(true)`) before parking
/// (`ReadyPromotionJob`) and again asynchronously after promotion (`MainProcess::opened`, outside
/// the admission-pause critical section):
/// - Keeps the Storage Server session refcount above zero so predecessor shutdown preserves host
///   memfds until this epoch finishes regrowing `kv_ro` after predecessor exit.
/// - Probes `server_region_state` first and skips `attach_host` when an already-adopted class has
///   not grown; only maps new parts and sends `Message::Relist` when a new class is adopted or an
///   existing host region actually grew (`!entries.is_empty()`).
/// - Returns the number of live switch-host classes currently attached after the probe.
pub(crate) fn adopt_existing_switch_host(
    schedulers: &[Sender<Message>],
    head: &Mutex<StorageClient>,
    binding: &WeightBinding,
    switch_host: &Mutex<SwitchHostState>,
    config: &EngineConfig,
) -> Result<usize> {
    let Some((cache_layout, _arena_bytes)) = binding.cache_layout() else {
        // Rankless CPU test harness: no device arena to map host parts onto.
        return Ok(0);
    };
    let class_count = cache_layout.classes.len();
    if class_count == 0 {
        return Ok(0);
    }

    let ones = vec![1u32; class_count];
    let empty_attached = BTreeMap::new();
    let page_size = crate::storage::pool::host_pages::os_page_size();
    let plans = {
        let head = lock(head);
        let (open, _) = epoch::session(&head)?;
        switch_host_attachments(
            config,
            &cache_layout,
            open,
            &ones,
            &ones,
            &empty_attached,
            u64::MAX / 2,
            page_size,
        )?
    };
    if plans.is_empty() {
        return Ok(0);
    }

    let existing_attached = lock(switch_host).attached_units();
    let mut entries: Vec<(u8, String, u64, u8)> = Vec::new();
    let mut raw_attachments = Vec::new();
    let mut new_classes = Vec::new();
    let mut newly_recorded = Vec::new();
    let mut grown_updates: Vec<(u8, u8, u32, u64)> = Vec::new();
    {
        let mut head = lock(head);
        for mut plan in plans {
            let class = plan.class;
            let name = plan.attachment.region.name.clone();
            let part_bytes = plan.attachment.region.part_bytes;
            let unit_bytes = plan.attachment.region.unit_bytes;

            // Probe existence and current live host units without mutating session state:
            // `BufferPool::region_peer_state` succeeds iff the deployment's buffer pool already
            // numbers `name`, and `Deployment::segments` reports live host units in the second
            // tuple slot. Skip `attach_host` completely when an already-adopted class has not
            // grown.
            let Ok((_, server_units, _)) = head.server_region_state(&name) else {
                continue;
            };
            if server_units == Some(0) {
                continue;
            }
            if let Some(&(cur_active, _)) = existing_attached.get(&class)
                && server_units.is_some_and(|units| units <= cur_active)
            {
                continue;
            }

            // Reopen zero-copy (`units = 0` allocates zero new units and returns the live region's
            // current `actual_units`). Immediately detach if the region was already closed/empty.
            plan.attachment.region.units = 0;
            let (region_number, actual_units) = head.attach_host(plan.attachment.clone())?;
            if actual_units == 0 {
                if !existing_attached.contains_key(&class) {
                    let _ = head.detach_host(name);
                }
                continue;
            }

            if let Some(&(cur_active, _)) = existing_attached.get(&class) {
                if actual_units <= cur_active {
                    continue;
                }
                plan.attachment.region.units = actual_units;
                plan.attachment.region.limit = plan.attachment.region.limit.max(actual_units);
                let limit_bytes = u64::from(actual_units).saturating_mul(unit_bytes);
                entries.push((class, name, part_bytes, region_number));
                raw_attachments.push(plan.attachment);
                grown_updates.push((class, region_number, actual_units, limit_bytes));
            } else {
                plan.attachment.region.units = actual_units;
                plan.attachment.region.limit = plan.attachment.region.limit.max(actual_units);
                let limit_bytes = u64::from(actual_units).saturating_mul(unit_bytes);
                tracing::info!(
                    class,
                    region = %name,
                    region_number,
                    active_units = actual_units,
                    part_bytes,
                    pinned_bytes = limit_bytes,
                    "adopted predecessor's live temporary switch-time host region"
                );
                entries.push((class, name.clone(), part_bytes, region_number));
                raw_attachments.push(plan.attachment);
                new_classes.push(class);
                newly_recorded.push(TemporaryHost {
                    class,
                    name,
                    region_number,
                    limit_units: actual_units,
                    active_units: actual_units,
                    limit_bytes,
                });
            }
        }
    }

    if !entries.is_empty() {
        let attach_result = binding.attach_temporary_host_parts(&raw_attachments, &entries);
        if let Err(error) = attach_result {
            if !newly_recorded.is_empty() {
                let names: Vec<String> = newly_recorded
                    .iter()
                    .map(|entry| entry.name.clone())
                    .collect();
                let _ = binding.detach_temporary_host_parts(&names);
                let mut head = lock(head);
                for name in names {
                    let _ = head.detach_host(name);
                }
            }
            return Err(error.into());
        }
        if !new_classes.is_empty() {
            ask(schedulers, |reply| {
                Message::AttachHost(new_classes.clone(), None, reply)
            })?;
        }
        let mut state = lock(switch_host);
        for (class, region_number, active_units, limit_bytes) in grown_updates {
            if let Some(entry) = state.attached.iter_mut().find(|entry| entry.class == class) {
                entry.region_number = region_number;
                entry.active_units = entry.active_units.max(active_units);
                entry.limit_units = entry.limit_units.max(active_units);
                entry.limit_bytes = entry.limit_bytes.max(limit_bytes);
            }
        }
        state.attached.extend(newly_recorded);
        for scheduler in schedulers {
            let _ = scheduler.send(Message::Relist);
        }
    }

    let total_attached = lock(switch_host).attached.len();
    Ok(total_attached)
}

/// Responds to `Event::LiftReclaim { gpu }` on the serial operations thread: regrows KV cache
/// segments into newly available room and detaches temporary switch host regions once no GPU
/// remains under active reclaim and this lift has not been superseded by a newer reclaim.
pub(crate) fn lift_reclaim(
    schedulers: &[Sender<Message>],
    head: &Mutex<StorageClient>,
    binding: &WeightBinding,
    switch_host: &Mutex<SwitchHostState>,
    gpu: [u8; 16],
    lift_gen: u64,
) -> Result<()> {
    let should_grow_and_detach = {
        let mut state = lock(switch_host);
        if !state.is_current_lift(gpu, lift_gen) {
            return Ok(());
        }
        state.active_gpus.remove(&gpu);
        state.active_gpus.is_empty() && state.pending_reclaim.is_empty()
    };

    if !should_grow_and_detach {
        return Ok(());
    }

    // Re-issue region resizes up to already-mapped segments BEFORE checking `has_other_epoch(gpu)`:
    // `Event::LiftReclaim` is also triggered by `Output::RegionCapLifted` when an older predecessor
    // transitions to passive read-only lender or closes while still holding non-KV reservations.
    // `epoch::grow_regions` allocates zero GPU segments and lets the buffer pool enforce any
    // remaining active-writer peer cap authoritatively.
    if let Err(error) = epoch::grow_regions(schedulers, head, binding) {
        tracing::warn!(
            gpu = %platform::DeviceUuid(gpu),
            %error,
            "re-issuing region resizes after Event::LiftReclaim failed"
        );
    }

    // While another epoch of this deployment still holds reservations on `gpu` (an epoch switch is
    // still preparing beside this predecessor), defer regrowing reclaimed KV segments and
    // detaching temporary switch host regions so we do not immediately steal back the space we
    // just freed for the successor. On rollback or promotion, `Command::Grow` / `CacheChange::Grow`
    // or a subsequent `LiftReclaim` once the other epoch exits regrows and detaches cleanly.
    if gpu_reclaim_info(head, binding, gpu).is_ok_and(|info| info.has_other_epoch) {
        return Ok(());
    }

    if let Err(error) = epoch::grow(schedulers, head, binding) {
        tracing::warn!(
            gpu = %platform::DeviceUuid(gpu),
            %error,
            "regrowing KV cache after Event::LiftReclaim encountered an error"
        );
    }

    // Re-check after `grow`: only detach temporary switch host regions if no new `Event::Reclaim`
    // arrived while `grow` ran.
    if lock(switch_host).ready_to_detach() {
        detach_switch_host(schedulers, head, binding, switch_host)?;
    }
    Ok(())
}

/// Detaches all temporary switch-time host regions from schedulers, ranks (local + peers), and
/// the Storage Server head connection, restoring steady-state `host_tier = false` cleanly.
pub(crate) fn detach_switch_host(
    schedulers: &[Sender<Message>],
    head: &Mutex<StorageClient>,
    binding: &WeightBinding,
    switch_host: &Mutex<SwitchHostState>,
) -> Result<()> {
    let attached = {
        let mut state = lock(switch_host);
        state.active_gpus.clear();
        std::mem::take(&mut state.attached)
    };
    if attached.is_empty() {
        return Ok(());
    }

    let classes: Vec<u8> = attached.iter().map(|entry| entry.class).collect();
    let names: Vec<String> = attached.iter().map(|entry| entry.name.clone()).collect();

    // Ignore stopped schedulers during shutdown/drain cleanup.
    let _ = ask(schedulers, |reply| {
        Message::DetachHost(classes.clone(), reply)
    });
    let detach_result = binding.detach_temporary_host_parts(&names);
    if let Err(error) = detach_result {
        tracing::warn!(%error, "detaching temporary switch host parts on ranks failed");
    }
    let mut head = lock(head);
    for name in names {
        match head.detach_host(name.clone()) {
            Ok(retired) => {
                tracing::info!(
                    region = %name,
                    retired,
                    "detached temporary switch-time host region"
                );
            }
            Err(error) => {
                tracing::warn!(
                    region = %name,
                    %error,
                    "detaching temporary switch-time host region at Storage Server failed"
                );
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn credit_freed_skips_residual_reclaim_arrived_during_release_and_reports_cleared_peers() {
        let gpu_a = [1u8; 16];
        let gpu_b = [2u8; 16];
        let gpu_c = [3u8; 16];
        let mut state = SwitchHostState::default();

        // Both GPU A and GPU C have pre-release queued demands; GPU B has none yet.
        assert!(state.enqueue_reclaim(gpu_a, 2_300_000_000));
        assert!(state.enqueue_reclaim(gpu_c, 2_000_000_000));
        assert_eq!(state.take_queued(gpu_a), Some(2_300_000_000));

        // Snapshot generations before `release_segments` starts across all touched GPUs.
        let pre_gens = state.snapshot_gens(&[gpu_a, gpu_b, gpu_c]);

        // While `release_segments` is in flight, Storage Server already accounts for our 2.3 GiB
        // release on GPU B and emits a fresh 26.7 MiB residual shortfall for GPU B.
        assert!(state.enqueue_reclaim(gpu_b, 26_700_000));

        // Crediting 2.3 GiB MUST clear pre-release GPU C (returning it so the caller still reports
        // `head.reclaimed(gpu_c, false)`), and MUST NOT wipe out GPU B's post-release residual.
        let cleared = state.credit_freed(&pre_gens, 2_300_000_000);
        assert_eq!(cleared, vec![gpu_c]);
        assert_eq!(state.take_queued(gpu_c), None);
        assert_eq!(state.take_queued(gpu_b), Some(26_700_000));
    }

    #[test]
    fn enqueue_reclaim_supersedes_stale_larger_demand_with_latest_residual_shortfall() {
        let gpu_b = [2u8; 16];
        let mut state = SwitchHostState::default();

        assert!(state.enqueue_reclaim(gpu_b, 2_300_000_000));
        let pre_gens = state.snapshot_gens(&[gpu_b]);

        // Server already accounted for a peer release and sends the smaller residual shortfall.
        assert!(!state.enqueue_reclaim(gpu_b, 26_700_000));
        // Generation advanced, so `credit_freed` must not double-credit and wipe it out.
        let cleared = state.credit_freed(&pre_gens, 2_300_000_000);
        assert!(cleared.is_empty());
        assert_eq!(state.take_queued(gpu_b), Some(26_700_000));
    }

    #[test]
    fn reclaimable_tail_order_prefers_retained_immutable_cache_before_local_mutable_arena() {
        use hlse_core::buffer_pool::{TailReclaimEntry, reclaimable_tail_order};

        let gib = 1024 * 1024 * 1024u64;
        let make = |region,
                    retained,
                    reach_bytes,
                    running_reach_bytes,
                    immediately_free_bytes,
                    unpinned_tail_bytes| TailReclaimEntry {
            region,
            retained,
            target_bytes: 16 * gib,
            reach_bytes,
            running_reach_bytes,
            immediately_free_bytes,
            unpinned_tail_bytes,
            releasable_bytes: gib,
        };

        // Even when local MutableArena (`retained = false`) has an empty tail and more immediately
        // free bytes than retained ImmutableArena (`retained = true`) holding published prefix
        // blocks, unpinned ImmutableArena must be reclaimed first.
        let mutable_empty = make(0, false, 16 * gib, 16 * gib, 17 * gib, 17 * gib);
        let immutable_cached = make(1, true, 24 * gib, 16 * gib, 7 * gib, 17 * gib);
        let ordered = reclaimable_tail_order(&vec![mutable_empty, immutable_cached]);
        assert_eq!(ordered[0].region, 1);
        assert_eq!(ordered[1].region, 0);

        // A retained ImmutableArena with running requests past `target` AND an unpinned cached tail
        // above `running_reach` also takes priority over squeezing local MutableArena.
        let immutable_partial = make(1, true, 32 * gib, 20 * gib, 0, 9 * gib);
        let ordered = reclaimable_tail_order(&vec![mutable_empty, immutable_partial]);
        assert_eq!(ordered[0].region, 1);

        // Even when a retained ImmutableArena has live blocks near its tail (`unpinned_tail = 0`),
        // it still holds releasable segments and must strictly precede draining local MutableArena
        // (`NoReclaimRwBeforeRoReleasable`) so active decode never starves.
        let immutable_pinned = make(1, true, 32 * gib, 32 * gib, 0, 0);
        let ordered = reclaimable_tail_order(&vec![immutable_pinned, mutable_empty]);
        assert_eq!(ordered[0].region, 1);
        assert_eq!(ordered[1].region, 0);
    }

    #[test]
    fn wait_slice_shares_one_bounded_budget_across_remaining_pinned_regions() {
        let start = Instant::now();
        let budget_end = start + Duration::from_secs(45);

        // Two pinned regions share 45 s -> first gets 22.5 s (strictly below 120 s deadline).
        let first = wait_slice(start, budget_end, 2).expect("budget available");
        assert_eq!(first.duration_since(start), Duration::from_millis(22_500));

        // Second region after 22.5 s elapsed gets the remaining 22.5 s, ending at `budget_end`.
        let second = wait_slice(first, budget_end, 1).expect("remaining budget available");
        assert_eq!(second, budget_end);

        // Exhausted budget returns None immediately without overshooting.
        assert_eq!(wait_slice(budget_end, budget_end, 1), None);
        assert_eq!(
            wait_slice(budget_end + Duration::from_millis(1), budget_end, 1),
            None
        );
    }

    #[test]
    fn reclaim_release_steps_chunks_large_tails_to_bounded_descending_targets() {
        assert!(reclaim_release_steps(100, 100, MAX_RECLAIM_RELEASE_CHUNK).is_empty());
        assert!(reclaim_release_steps(100, 120, MAX_RECLAIM_RELEASE_CHUNK).is_empty());
        assert_eq!(
            reclaim_release_steps(6956, 6951, MAX_RECLAIM_RELEASE_CHUNK),
            vec![6951]
        );
        assert_eq!(
            reclaim_release_steps(150, 50, MAX_RECLAIM_RELEASE_CHUNK),
            vec![118, 86, 54, 50]
        );
    }

    #[test]
    fn execute_local_copy_with_submits_critical_p2p_ops_and_falls_back_cleanly() {
        use crate::storage::pool::local_copy::{DeviceBufferRegistry, LiveDeviceBuffer};
        use platform::DeviceId;
        use platform::runtime::{CopyOp, CopyPriority, DeviceKind, MockRuntime, RuntimeConfig};
        use storage::protocol::{Region, Span};
        use storage::{Key, Location};

        let rt = MockRuntime::open(
            DeviceKind::Cpu,
            &RuntimeConfig {
                devices: vec![DeviceId(0), DeviceId(1)],
                slab_bytes: None,
                preallocate_bytes: Vec::new(),
            },
        )
        .expect("open MockRuntime");

        let registry = Arc::new(DeviceBufferRegistry::new());
        let gpu0 = [0x11u8; 16];
        let gpu1 = [0x22u8; 16];
        let k_src = Key([0xAAu8; 32]);
        let k_dst = Key([0xBBu8; 32]);

        let _src_reg = registry.register(
            k_src,
            LiveDeviceBuffer::new(DeviceId(0), gpu0, 0x1000_0000, None, 4096, Arc::new(())),
        );
        // Destination is DualReadOnly with a distinct base-private write alias.
        let _dst_reg = registry.register(
            k_dst,
            LiveDeviceBuffer::new(
                DeviceId(1),
                gpu1,
                0x2000_0000,
                Some(0x3000_0000),
                4096,
                Arc::new(()),
            ),
        );

        let span = Span {
            source: Region::Tensor {
                key: k_src,
                at: Some(Location::Device { gpu: gpu0 }),
            },
            source_offset: 256,
            destination: Region::Tensor {
                key: k_dst,
                at: Some(Location::Device { gpu: gpu1 }),
            },
            destination_offset: 512,
            bytes: 1024,
            rows: 0,
            source_pitch: 0,
            destination_pitch: 0,
        };

        // 1. Live buffers + runtime -> executes at Critical priority onto dst write alias.
        assert_eq!(
            execute_local_copy_with(Some(&rt), &registry, std::slice::from_ref(&span)),
            (true, false)
        );
        assert_eq!(
            rt.recorded_copy_ops(),
            vec![(
                CopyPriority::Critical,
                CopyOp::linear(DeviceId(0), 0x1000_0100, DeviceId(1), 0x3000_0200, 1024)
            )]
        );

        // 2. Missing runtime -> clean fallback.
        assert_eq!(
            execute_local_copy_with(None, &registry, &[span]),
            (false, true)
        );

        // 3. Unregistered destination key -> clean fallback with zero additional ops.
        let missing_span = Span {
            source: Region::Tensor {
                key: k_src,
                at: Some(Location::Device { gpu: gpu0 }),
            },
            source_offset: 0,
            destination: Region::Tensor {
                key: Key([0xCCu8; 32]),
                at: Some(Location::Device { gpu: gpu1 }),
            },
            destination_offset: 0,
            bytes: 128,
            rows: 0,
            source_pitch: 0,
            destination_pitch: 0,
        };
        assert_eq!(
            execute_local_copy_with(Some(&rt), &registry, &[missing_span]),
            (false, true)
        );
        assert_eq!(rt.recorded_copy_ops().len(), 1);
    }

    #[test]
    fn local_copy_pipeline_overlaps_submissions_without_blocking_on_prior_completion() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::{Condvar, Mutex};

        use crate::storage::pool::local_copy::{DeviceBufferRegistry, LiveDeviceBuffer};
        use platform::DeviceId;
        use platform::runtime::{DeviceKind, DeviceRuntime, MockRuntime, RuntimeConfig};
        use storage::protocol::{Region, Span};
        use storage::{Key, Location};

        let rt = Arc::new(
            MockRuntime::open(
                DeviceKind::Cpu,
                &RuntimeConfig {
                    devices: vec![DeviceId(0), DeviceId(1)],
                    slab_bytes: None,
                    preallocate_bytes: Vec::new(),
                },
            )
            .expect("open MockRuntime"),
        );
        let rt_dyn: Arc<dyn DeviceRuntime> = Arc::clone(&rt) as Arc<dyn DeviceRuntime>;

        let registry = Arc::new(DeviceBufferRegistry::new());
        let gpu0 = [0x11u8; 16];
        let gpu1 = [0x22u8; 16];
        let k_src = Key([0x10u8; 32]);
        let k_dst = Key([0x20u8; 32]);
        let _s = registry.register(
            k_src,
            LiveDeviceBuffer::new(DeviceId(0), gpu0, 0x1000_0000, None, 16384, Arc::new(())),
        );
        let _d = registry.register(
            k_dst,
            LiveDeviceBuffer::new(
                DeviceId(1),
                gpu1,
                0x2000_0000,
                Some(0x3000_0000),
                16384,
                Arc::new(()),
            ),
        );

        let make_span = |idx: u64| Span {
            source: Region::Tensor {
                key: k_src,
                at: Some(Location::Device { gpu: gpu0 }),
            },
            source_offset: idx * 512,
            destination: Region::Tensor {
                key: k_dst,
                at: Some(Location::Device { gpu: gpu1 }),
            },
            destination_offset: idx * 512,
            bytes: 128,
            rows: 2,
            source_pitch: 256,
            destination_pitch: 256,
        };

        let (tx, rx) = crossbeam_channel::unbounded();
        for n in 1..=6u64 {
            tx.send((n, vec![make_span(n)])).expect("send local copy");
        }
        // Include a non-local fallback item interleaved in the stream.
        tx.send((
            7,
            vec![Span {
                source: Region::Tensor {
                    key: Key([0xFFu8; 32]),
                    at: Some(Location::Device { gpu: gpu0 }),
                },
                source_offset: 0,
                destination: Region::Tensor {
                    key: k_dst,
                    at: Some(Location::Device { gpu: gpu1 }),
                },
                destination_offset: 0,
                bytes: 64,
                rows: 0,
                source_pitch: 0,
                destination_pitch: 0,
            }],
        ))
        .expect("send fallback item");
        drop(tx);

        // Hold completion #1 in `on_done` until the submitter has already submitted all 6 GPU items.
        // A serial submit-then-wait loop would deadlock here; the pipelined submitter advances
        // through #2..#6 immediately and notifies the condvar.
        let submitted = Arc::new((Mutex::new(0usize), Condvar::new()));
        let submitted_for_rt = Arc::clone(&submitted);
        let submitted_for_done = Arc::clone(&submitted);
        let seen_done = Arc::new(Mutex::new(Vec::new()));
        let seen_done_for_cb = Arc::clone(&seen_done);
        let first_blocked = Arc::new(AtomicUsize::new(0));
        let first_blocked_for_cb = Arc::clone(&first_blocked);

        run_local_copy_pipeline(
            rx,
            move || {
                let (lock_cnt, cv) = &*submitted_for_rt;
                let mut count = lock_cnt.lock().expect("lock");
                *count += 1;
                cv.notify_all();
                Some(Arc::clone(&rt_dyn))
            },
            &registry,
            move |number, ok, fallback| {
                if number == 1 {
                    let (lock_cnt, cv) = &*submitted_for_done;
                    let count = lock_cnt.lock().expect("lock");
                    let (guard, timed_out) = cv
                        .wait_timeout_while(count, Duration::from_secs(2), |c| *c < 6)
                        .expect("wait");
                    assert!(
                        !timed_out.timed_out(),
                        "submitter stalled behind completion #1 (submitted={})",
                        *guard
                    );
                    first_blocked_for_cb.store(*guard, Ordering::Release);
                    drop(guard);
                }
                seen_done_for_cb
                    .lock()
                    .expect("lock")
                    .push((number, ok, fallback));
            },
        );

        assert!(first_blocked.load(Ordering::Acquire) >= 6);
        let mut results = seen_done.lock().expect("lock").clone();
        results.sort_by_key(|&(n, _, _)| n);
        assert_eq!(
            results,
            vec![
                (1, true, false),
                (2, true, false),
                (3, true, false),
                (4, true, false),
                (5, true, false),
                (6, true, false),
                (7, false, true),
            ]
        );
        // Every 2D strided span stayed a single native 2D CopyOp (6 ops, not 12 unrolled rows).
        assert_eq!(rt.copy_engine().stats().ops_submitted, 6);
        assert_eq!(rt.copy_engine().stats().strided_ops_submitted, 6);
    }

    #[test]
    fn switch_host_growth_registers_workers_before_expanding_storage_server() {
        use crate::process::topology::ranks::SwitchHostAttachment;

        let make_plan =
            |class: u8, name: &str, units: u32, limit: u32, is_growth: bool| SwitchHostAttachment {
                class,
                attachment: storage::runtime::HostAttachment {
                    region: storage::runtime::Region {
                        name: name.to_owned(),
                        tier: storage::runtime::Medium::Host,
                        space: name.to_owned(),
                        unit_bytes: 4 * 655360,
                        part_bytes: 655360,
                        reserved: 0,
                        units,
                        limit,
                        memory: String::new(),
                        segments: Vec::new(),
                    },
                    bindings: vec![(class, 1)],
                    parts: Vec::new(),
                },
                limit_bytes: if is_growth {
                    0
                } else {
                    u64::from(limit) * 4 * 655360
                },
                is_growth,
            };

        // Case 1: Mixed batch — class 0 grows in place (already attached as region 3) while class
        // 2 is brand-new (assigned region 7 by Storage Server). Growth MUST register on workers
        // strictly BEFORE Storage Server opens the expanded units, and brand-new class 2 MUST
        // register on workers strictly BEFORE schedulers open it.
        let switch_host = Mutex::new(SwitchHostState {
            attached: vec![TemporaryHost {
                class: 0,
                name: "host kv 0 abc".to_owned(),
                region_number: 3,
                limit_units: 9388,
                active_units: 368,
                limit_bytes: 9388 * 4 * 655360,
            }],
            ..SwitchHostState::default()
        });
        let attached_regions = lock(&switch_host).attached_region_numbers();
        let events: std::cell::RefCell<Vec<String>> = std::cell::RefCell::new(Vec::new());
        apply_switch_host_plans(
            vec![
                make_plan(0, "host kv 0 abc", 647, 9388, true),
                make_plan(2, "host kv 2 def", 992, 14154, false),
            ],
            &attached_regions,
            &switch_host,
            |attach| {
                let name = attach.region.name.clone();
                let units = attach.region.units;
                events
                    .borrow_mut()
                    .push(format!("server_attach:{name}:{units}"));
                let num = if name.contains("kv 0") { 3 } else { 7 };
                Ok((num, units))
            },
            |names| events.borrow_mut().push(format!("server_detach:{names:?}")),
            |attachments, entries| {
                for (attach, (class, name, _, num)) in attachments.iter().zip(entries) {
                    events.borrow_mut().push(format!(
                        "worker_reg:c{class}:{name}:r{num}:u{}",
                        attach.region.units
                    ));
                }
                Ok(())
            },
            |names| events.borrow_mut().push(format!("worker_detach:{names:?}")),
            |classes| {
                events.borrow_mut().push(format!("sched_open:{classes:?}"));
                Ok(())
            },
        )
        .expect("mixed growth + new attach succeeds");

        assert_eq!(
            events.into_inner(),
            vec![
                "worker_reg:c0:host kv 0 abc:r3:u647",
                "server_attach:host kv 0 abc:647",
                "server_attach:host kv 2 def:992",
                "worker_reg:c2:host kv 2 def:r7:u992",
                "sched_open:[2]",
            ]
        );
        let state = lock(&switch_host);
        assert_eq!(state.attached_units().get(&0), Some(&(647, 9388)));
        assert_eq!(state.attached_units().get(&2), Some(&(992, 14154)));
        assert_eq!(state.attached_region_numbers().get(&2), Some(&7));
        drop(state);

        // Case 2: If worker pre-registration fails during growth, Storage Server MUST NOT be
        // called at all (zero unmapped units exposed).
        let mut server_called = false;
        let attached_regions = lock(&switch_host).attached_region_numbers();
        let failed = apply_switch_host_plans(
            vec![make_plan(0, "host kv 0 abc", 700, 9388, true)],
            &attached_regions,
            &switch_host,
            |_| {
                server_called = true;
                Ok((3, 700))
            },
            |_| {},
            |_, _| Err(anyhow::anyhow!("cuMemHostRegister failed")),
            |_| {},
            |_| Ok(()),
        );
        assert!(failed.is_err());
        assert!(
            !server_called,
            "Storage Server must not expand host region when worker pre-registration fails"
        );
        assert_eq!(
            lock(&switch_host).attached_units().get(&0),
            Some(&(647, 9388))
        );

        // Case 3: If another epoch concurrently grew the shared canonical region further on
        // Storage Server (`actual_units = 768 > target = 700`), a follow-up worker registration
        // covers the extra suffix `768`.
        let mut reg_units = Vec::new();
        apply_switch_host_plans(
            vec![make_plan(0, "host kv 0 abc", 700, 9388, true)],
            &attached_regions,
            &switch_host,
            |_| Ok((3, 768)),
            |_| {},
            |attachments, _| {
                reg_units.extend(attachments.iter().map(|a| a.region.units));
                Ok(())
            },
            |_| {},
            |_| Ok(()),
        )
        .expect("external concurrent growth follows up registration");
        assert_eq!(reg_units, vec![700, 768]);
        assert_eq!(
            lock(&switch_host).attached_units().get(&0),
            Some(&(768, 9388))
        );
    }
}
