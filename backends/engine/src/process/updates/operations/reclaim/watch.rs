//! Background Storage Server event watcher (`Event::Reclaim`, `Event::LiftReclaim`, and
//! pipelined in-process `Event::LocalCopy`).

use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::Instant;

use anyhow::{Context as _, Result};
use crossbeam_channel::Sender;
use storage::protocol::Event;

use crate::storage::client::StorageClient;

/// Unsolicited reclaim and hand over signals delivered from the Storage Server head connection.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum ReclaimSignal {
    Reclaim {
        gpu: [u8; 16],
        bytes: u64,
    },
    LiftReclaim {
        gpu: [u8; 16],
    },
    /// State the epoch's release plan of `gpu`; a demand of `need` bytes waits for it.
    DescribeRelease {
        gpu: [u8; 16],
        need: u64,
    },
    /// Release the plan's `objects` on `gpu` and report `command` done.
    Release {
        gpu: [u8; 16],
        command: u64,
        objects: Vec<u64>,
    },
    /// Hand `request` over to the deployment's other epoch and report `command` done.
    Hand {
        gpu: [u8; 16],
        command: u64,
        request: storage::protocol::RequestKey,
    },
}

/// Background watcher consuming unsolicited `Event::Reclaim`, `Event::LiftReclaim`, and same-PID
/// `Event::LocalCopy` directly from the full-duplex [`StorageClient`] event channel without
/// polling or lock contention against concurrent RPCs.
pub(crate) struct ReclaimWatch {
    head: StorageClient,
    local_copy_registered: bool,
    thread: Option<JoinHandle<()>>,
    local_copy_tx: Option<Sender<(u64, Vec<storage::protocol::Span>)>>,
    local_copy_thread: Option<JoinHandle<()>>,
    local_copy_bg_tx: Option<Sender<(u64, Vec<storage::protocol::Span>)>>,
    local_copy_bg_thread: Option<JoinHandle<()>>,
}

/// Maximum in-flight asynchronous `LocalCopy` tickets pipelined between the submitter and
/// completion-waiter stages of `head-local-copy`.
const MAX_INFLIGHT_LOCAL_COPIES: usize = 32;

/// One submitted in-process `LocalCopy` burst (one or more immediately ready `Event::LocalCopy`
/// requests coalesced onto the same `CopyEngine` submission) waiting for its asynchronous
/// [`CopyTicket`] to complete while keeping every source/destination buffer mapping and active
/// lease pinned via `_plans`.
///
/// Field drop order + [`Drop`] are load-bearing: `Drop` awaits any unconsumed `ticket` BEFORE
/// `_plans` drops its `BufferLeaseGuard`s and `Arc<Storage>` keepalives, making it structurally
/// impossible to release a segment copy lease while an asynchronous GPU DMA is still in flight.
struct InFlightLocalCopy {
    numbers: Vec<u64>,
    ticket: Option<platform::runtime::CopyTicket>,
    _plans: Vec<crate::storage::pool::local_copy::ResolvedCopyPlan>,
    ops: usize,
    bytes: u64,
    resolve_ms: f64,
    submit_ms: f64,
    started: Instant,
}

impl Drop for InFlightLocalCopy {
    fn drop(&mut self) {
        if let Some(ticket) = self.ticket.take()
            && let Err(error) = ticket.wait()
        {
            tracing::warn!(
                number = self.numbers.first().copied().unwrap_or(0),
                burst = self.numbers.len(),
                %error,
                ops = self.ops,
                bytes = self.bytes,
                "in-process LocalCopy failed while draining on drop"
            );
        }
    }
}

enum LocalCopySubmission {
    InFlight(InFlightLocalCopy),
    Immediate { ok: bool, fallback: bool },
}

/// Outcome of resolving and submitting a burst of immediately ready `Event::LocalCopy` requests.
struct BurstSubmission {
    /// Requests that failed local resolution (or had no runtime) and should immediately notify
    /// `(number, ok, fallback)`.
    immediate: Vec<(u64, bool, bool)>,
    /// Combined asynchronous GPU submission covering every resolved request in the burst.
    in_flight: Option<InFlightLocalCopy>,
}

/// Submission adapter allowing [`submit_local_copy_via`] to submit both `ReadOnly` and
/// `ReadWrite` copy batches through [`platform::runtime::CopyEngine`] in production and through
/// deterministic failure-injection submitters in unit tests.
trait BatchTicket: Sized {
    fn join(&mut self, other: Self);
    fn wait(self) -> platform::Result<()>;
}

impl BatchTicket for platform::runtime::CopyTicket {
    fn join(&mut self, other: Self) {
        platform::runtime::CopyTicket::join(self, other);
    }

    fn wait(self) -> platform::Result<()> {
        platform::runtime::CopyTicket::wait(self)
    }
}

trait PlanSubmitter {
    type Ticket: BatchTicket;

    fn completed(&self) -> Self::Ticket;

    fn submit<A: platform::Access>(
        &self,
        ops: &[(platform::DeviceId, platform::DeviceId, platform::Pitched<A>)],
    ) -> platform::Result<Self::Ticket>;
}

/// Selects which `CopyEngine` priority lane submits a delegated `Event::LocalCopy`.
#[derive(Clone, Copy)]
enum LocalCopyLane<'a> {
    Critical,
    Background(&'a platform::Background),
}

struct EngineCopySubmitter<'a> {
    engine: &'a platform::runtime::CopyEngine,
    lane: LocalCopyLane<'a>,
}

impl PlanSubmitter for EngineCopySubmitter<'_> {
    type Ticket = platform::runtime::CopyTicket;

    fn completed(&self) -> Self::Ticket {
        platform::runtime::CopyTicket::completed()
    }

    fn submit<A: platform::Access>(
        &self,
        ops: &[(platform::DeviceId, platform::DeviceId, platform::Pitched<A>)],
    ) -> platform::Result<Self::Ticket> {
        // In-process `Event::LocalCopy` moves page-tracked KV/state arena blocks whose source
        // contents were written in `Range::Page` space during model forwards; use `*_paged` so
        // `CopyEngine` keeps every source/destination lease pinned and traces destination writes
        // without double-tracing page-tracked sources in `Range::Address` space.
        match self.lane {
            LocalCopyLane::Critical => self.engine.submit_critical_paged(ops),
            LocalCopyLane::Background(background) => {
                self.engine.submit_background_paged(background, ops)
            }
        }
    }
}

/// Resolves `spans` against `registry` and asynchronously submits them to `runtime.copy_engine()`
/// on `lane`, returning an [`InFlightLocalCopy`] whose `_plans` pin every source and destination
/// mapping until completion.
fn submit_local_copy_on(
    number: u64,
    runtime: Option<&dyn platform::runtime::DeviceRuntime>,
    registry: &crate::storage::pool::local_copy::DeviceBufferRegistry,
    spans: &[storage::protocol::Span],
    lane: LocalCopyLane<'_>,
) -> LocalCopySubmission {
    let Some(runtime) = runtime else {
        return LocalCopySubmission::Immediate {
            ok: false,
            fallback: true,
        };
    };
    let submitter = EngineCopySubmitter {
        engine: runtime.copy_engine(),
        lane,
    };
    submit_local_copy_via(
        number,
        &submitter,
        registry,
        spans,
        |plan| (&plan.ops, &plan.write_alias_ops),
        |ticket| ticket,
    )
}

/// Resolves `spans` against `registry` and asynchronously submits them to `runtime.copy_engine()`
/// at `CopyPriority::Critical`, returning an [`InFlightLocalCopy`] whose `_plans` pin every source
/// and destination mapping until completion.
#[cfg(test)]
fn submit_local_copy_with(
    number: u64,
    runtime: Option<&dyn platform::runtime::DeviceRuntime>,
    registry: &crate::storage::pool::local_copy::DeviceBufferRegistry,
    spans: &[storage::protocol::Span],
) -> LocalCopySubmission {
    submit_local_copy_on(number, runtime, registry, spans, LocalCopyLane::Critical)
}

/// Resolves a burst of already-queued `Event::LocalCopy` requests and submits every locally
/// resolved request in one combined `CopyEngine` pass on `lane` so concurrent imports share GPU
/// batches, cross-request coalescing, and completion events rather than paying per-request event
/// creation and driver submission overhead.
///
/// Requests whose spans do not resolve locally are returned in `immediate` with `fallback = true`
/// without disrupting resolvable siblings in the same burst.
fn submit_local_copy_burst_with(
    batch: &[(u64, Vec<storage::protocol::Span>)],
    runtime: Option<&dyn platform::runtime::DeviceRuntime>,
    registry: &crate::storage::pool::local_copy::DeviceBufferRegistry,
    lane: LocalCopyLane<'_>,
) -> BurstSubmission {
    let Some(runtime) = runtime else {
        return BurstSubmission {
            immediate: batch.iter().map(|(n, _)| (*n, false, true)).collect(),
            in_flight: None,
        };
    };
    if batch.len() == 1 {
        let (number, spans) = &batch[0];
        return match submit_local_copy_on(*number, Some(runtime), registry, spans, lane) {
            LocalCopySubmission::InFlight(entry) => BurstSubmission {
                immediate: Vec::new(),
                in_flight: Some(entry),
            },
            LocalCopySubmission::Immediate { ok, fallback } => BurstSubmission {
                immediate: vec![(*number, ok, fallback)],
                in_flight: None,
            },
        };
    }

    let t_resolve = Instant::now();
    let mut immediate = Vec::new();
    let mut numbers = Vec::with_capacity(batch.len());
    let mut plans = Vec::with_capacity(batch.len());
    let mut ops_total = 0usize;
    let mut alias_total = 0usize;
    let mut bytes_total = 0u64;

    for (number, spans) in batch {
        if let Some(plan) = registry.resolve_spans(spans) {
            ops_total += plan.ops.len();
            alias_total += plan.write_alias_ops.len();
            bytes_total = bytes_total.saturating_add(plan.total_bytes);
            numbers.push(*number);
            plans.push(plan);
        } else {
            immediate.push((*number, false, true));
        }
    }
    let resolve_ms = t_resolve.elapsed().as_secs_f64() * 1e3;

    if plans.is_empty() {
        return BurstSubmission {
            immediate,
            in_flight: None,
        };
    }

    let mut combined_ops = Vec::with_capacity(ops_total);
    let mut combined_alias_ops = Vec::with_capacity(alias_total);
    for plan in &mut plans {
        combined_ops.append(&mut plan.ops);
        combined_alias_ops.append(&mut plan.write_alias_ops);
    }

    let submitter = EngineCopySubmitter {
        engine: runtime.copy_engine(),
        lane,
    };
    let started = Instant::now();
    let mut ticket = submitter.completed();
    let submitted: platform::Result<()> = (|| {
        if !combined_ops.is_empty() {
            ticket.join(submitter.submit(&combined_ops)?);
        }
        if !combined_alias_ops.is_empty() {
            ticket.join(submitter.submit(&combined_alias_ops)?);
        }
        Ok(())
    })();
    let submit_ms = started.elapsed().as_secs_f64() * 1e3;
    drop(combined_ops);
    drop(combined_alias_ops);

    match submitted {
        Ok(()) => BurstSubmission {
            immediate,
            in_flight: Some(InFlightLocalCopy {
                numbers,
                ticket: Some(ticket),
                _plans: plans,
                ops: ops_total + alias_total,
                bytes: bytes_total,
                resolve_ms,
                submit_ms,
                started,
            }),
        },
        Err(error) => {
            if let Err(drain_error) = ticket.wait() {
                tracing::warn!(
                    number = numbers.first().copied().unwrap_or(0),
                    burst = numbers.len(),
                    %drain_error,
                    ops = ops_total + alias_total,
                    bytes = bytes_total,
                    "in-process LocalCopy burst failed while draining partial batch on error"
                );
            }
            drop(plans);
            tracing::warn!(
                number = numbers.first().copied().unwrap_or(0),
                burst = numbers.len(),
                %error,
                ops = ops_total + alias_total,
                bytes = bytes_total,
                "in-process LocalCopy burst submission failed on CopyEngine"
            );
            immediate.extend(numbers.into_iter().map(|n| (n, false, false)));
            BurstSubmission {
                immediate,
                in_flight: None,
            }
        }
    }
}

fn submit_local_copy_via<S, B1, B2>(
    number: u64,
    submitter: &S,
    registry: &crate::storage::pool::local_copy::DeviceBufferRegistry,
    spans: &[storage::protocol::Span],
    batches: impl FnOnce(
        &crate::storage::pool::local_copy::ResolvedCopyPlan,
    ) -> (
        &[(
            platform::DeviceId,
            platform::DeviceId,
            platform::Pitched<B1>,
        )],
        &[(
            platform::DeviceId,
            platform::DeviceId,
            platform::Pitched<B2>,
        )],
    ),
    into_copy_ticket: impl FnOnce(S::Ticket) -> platform::runtime::CopyTicket,
) -> LocalCopySubmission
where
    S: PlanSubmitter,
    B1: platform::Access,
    B2: platform::Access,
{
    let t_resolve = Instant::now();
    let Some(mut plan) = registry.resolve_spans(spans) else {
        return LocalCopySubmission::Immediate {
            ok: false,
            fallback: true,
        };
    };
    let resolve_ms = t_resolve.elapsed().as_secs_f64() * 1e3;
    let ops = plan.op_count();
    let bytes = plan.total_bytes;
    let started = Instant::now();
    let mut ticket = submitter.completed();
    let submitted: platform::Result<()> = {
        let (first, second) = batches(&plan);
        (|| {
            if !first.is_empty() {
                ticket.join(submitter.submit(first)?);
            }
            if !second.is_empty() {
                ticket.join(submitter.submit(second)?);
            }
            Ok(())
        })()
    };
    let submit_ms = started.elapsed().as_secs_f64() * 1e3;
    match submitted {
        Ok(()) => {
            // Transfer trace-lease lifetime solely to `ticket` so `CopyTicket::wait()` returns
            // every `Lease` before `_plans` drops its `BufferLeaseGuard`s to unblock VMM unmap.
            plan.release_submitted_ops();
            LocalCopySubmission::InFlight(InFlightLocalCopy {
                numbers: vec![number],
                ticket: Some(into_copy_ticket(ticket)),
                _plans: vec![plan],
                ops,
                bytes,
                resolve_ms,
                submit_ms,
                started,
            })
        }
        Err(error) => {
            // Drain any already-enqueued batch BEFORE dropping `plan`'s `BufferLeaseGuard`s so
            // concurrent `Storage::prepare_unmap_segments` cannot unmap pages while earlier GPU
            // DMA is still in flight.
            if let Err(drain_error) = ticket.wait() {
                tracing::warn!(
                    number,
                    %drain_error,
                    ops,
                    bytes,
                    "in-process LocalCopy failed while draining partial batch on error"
                );
            }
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

/// Waits for `entry.ticket` to finish on the device copy stream, drops its buffer leases and
/// keepalives, and emits the completion log.
fn finish_local_copy(mut entry: InFlightLocalCopy) -> (bool, bool) {
    let number = entry.numbers.first().copied().unwrap_or(0);
    let burst = entry.numbers.len();
    let ops = entry.ops;
    let bytes = entry.bytes;
    let resolve_ms = entry.resolve_ms;
    let submit_ms = entry.submit_ms;
    let started = entry.started;
    let t_wait = Instant::now();
    let result = entry
        .ticket
        .take()
        .map_or(Ok(()), platform::runtime::CopyTicket::wait);
    let wait_ms = t_wait.elapsed().as_secs_f64() * 1e3;
    // Drop `entry` (releasing `_plans`'s `BufferLeaseGuard`s and `Arc<Storage>` keepalives) ONLY
    // AFTER `ticket.wait()` has completed on the device stream.
    drop(entry);
    let elapsed_ms = started.elapsed().as_secs_f64() * 1e3;
    match result {
        Ok(()) => {
            tracing::info!(
                number,
                burst,
                ops,
                bytes,
                resolve_ms,
                submit_ms,
                wait_ms,
                elapsed_ms,
                "completed in-process LocalCopy via CopyEngine"
            );
            (true, false)
        }
        Err(error) => {
            tracing::warn!(
                number,
                burst,
                %error,
                ops,
                bytes,
                resolve_ms,
                submit_ms,
                wait_ms,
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
#[cfg(test)]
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

/// Runs the two-stage asynchronous `LocalCopy` pipeline on the critical `CopyEngine` lane.
#[cfg(test)]
pub(super) fn run_local_copy_pipeline<R, F>(
    rx: crossbeam_channel::Receiver<(u64, Vec<storage::protocol::Span>)>,
    runtime: R,
    registry: &crate::storage::pool::local_copy::DeviceBufferRegistry,
    on_done: F,
) where
    R: FnMut() -> Option<Arc<dyn platform::runtime::DeviceRuntime>>,
    F: Fn(u64, bool, bool) + Sync,
{
    run_local_copy_pipeline_on(
        rx,
        runtime,
        registry,
        LocalCopyLane::Critical,
        "head-local-copy-wait",
        on_done,
    );
}

/// Runs the two-stage asynchronous `LocalCopy` pipeline on `lane`: the calling thread drains all
/// immediately ready `Event::LocalCopy` requests from `rx` into one coalesced burst and submits
/// them onto `CopyEngine` without waiting on prior GPU events, while a scoped completion thread
/// blocks on each `CopyTicket` in FIFO stream order, releases its buffer keepalives, and reports
/// completion for every request in the burst via `on_done`.
fn run_local_copy_pipeline_on<R, F>(
    rx: crossbeam_channel::Receiver<(u64, Vec<storage::protocol::Span>)>,
    mut runtime: R,
    registry: &crate::storage::pool::local_copy::DeviceBufferRegistry,
    lane: LocalCopyLane<'_>,
    waiter_name: &str,
    on_done: F,
) where
    R: FnMut() -> Option<Arc<dyn platform::runtime::DeviceRuntime>>,
    F: Fn(u64, bool, bool) + Sync,
{
    let (wait_tx, wait_rx) =
        crossbeam_channel::bounded::<InFlightLocalCopy>(MAX_INFLIGHT_LOCAL_COPIES);
    let wait_ctx = crate::process::control::host::EpochContext::current();
    let on_done_ref = &on_done;

    std::thread::scope(|scope| {
        let waiter = std::thread::Builder::new()
            .name(waiter_name.into())
            .spawn_scoped(scope, move || {
                let _ctx = wait_ctx.enter();
                for entry in wait_rx {
                    let numbers = entry.numbers.clone();
                    let (ok, fallback) = finish_local_copy(entry);
                    for number in numbers {
                        on_done_ref(number, ok, fallback);
                    }
                }
            });

        match waiter {
            Ok(_) => {
                while let Ok(first) = rx.recv() {
                    let mut burst = vec![first];
                    while burst.len() < MAX_INFLIGHT_LOCAL_COPIES {
                        match rx.try_recv() {
                            Ok(next) => burst.push(next),
                            Err(_) => break,
                        }
                    }
                    let rt = runtime();
                    let submitted =
                        submit_local_copy_burst_with(&burst, rt.as_deref(), registry, lane);
                    for (number, ok, fallback) in submitted.immediate {
                        on_done_ref(number, ok, fallback);
                    }
                    if let Some(entry) = submitted.in_flight
                        && let Err(send_err) = wait_tx.send(entry)
                    {
                        let entry = send_err.into_inner();
                        let numbers = entry.numbers.clone();
                        let (ok, fallback) = finish_local_copy(entry);
                        for number in numbers {
                            on_done_ref(number, ok, fallback);
                        }
                        break;
                    }
                }
                drop(wait_tx);
            }
            Err(error) => {
                drop(wait_tx);
                tracing::warn!(
                    %error,
                    waiter_name,
                    "failed to spawn local-copy waiter thread; running LocalCopy synchronously"
                );
                for (number, spans) in rx {
                    let rt = runtime();
                    let (ok, fallback) =
                        match submit_local_copy_on(number, rt.as_deref(), registry, &spans, lane) {
                            LocalCopySubmission::InFlight(entry) => finish_local_copy(entry),
                            LocalCopySubmission::Immediate { ok, fallback } => (ok, fallback),
                        };
                    on_done_ref(number, ok, fallback);
                }
            }
        }
    });
}

/// Runs one `LocalCopy` worker thread (`Critical` or `Background`) with its own pipelined
/// `Request::LocalCopyDone` acknowledgment thread.
fn run_local_copy_worker(
    copy_head: StorageClient,
    copy_ctx: crate::process::control::host::EpochContext,
    rx: crossbeam_channel::Receiver<(u64, Vec<storage::protocol::Span>)>,
    lane: LocalCopyLane<'_>,
    waiter_name: &str,
    ack_name: &str,
) {
    let _ctx = copy_ctx.enter();
    let buffers = Arc::clone(copy_head.device_buffers());
    let runtime = copy_head.runtime().cloned();
    // Pipeline `Request::LocalCopyDone` acknowledgments on a scoped thread so the waiter thread
    // never blocks draining finished `CopyTicket`s behind sequential Unix-socket round-trips.
    let (ack_tx, ack_rx) = crossbeam_channel::unbounded::<(
        u64,
        bool,
        bool,
        crate::storage::client::PendingLocalCopyDone,
    )>();
    std::thread::scope(|scope| {
        let ack_ctx = copy_ctx.clone();
        let ack_spawn = std::thread::Builder::new()
            .name(ack_name.into())
            .spawn_scoped(scope, move || {
                let _ctx = ack_ctx.enter();
                for (number, ok, fallback, pending) in ack_rx {
                    if let Err(error) = pending.wait() {
                        tracing::warn!(
                            number,
                            ok,
                            fallback,
                            %error,
                            "reporting LocalCopyDone to Storage Server failed"
                        );
                    }
                }
            });
        let ack_tx = ack_spawn.ok().map(|_| ack_tx);
        run_local_copy_pipeline_on(
            rx,
            move || runtime.clone(),
            &buffers,
            lane,
            waiter_name,
            move |number, ok, fallback| match copy_head.submit_local_copy_done(number, ok, fallback)
            {
                Ok(pending) => {
                    if let Some(tx) = &ack_tx {
                        if let Err(send_err) = tx.send((number, ok, fallback, pending))
                            && let Err(error) = send_err.into_inner().3.wait()
                        {
                            tracing::warn!(
                                number,
                                ok,
                                fallback,
                                %error,
                                "reporting LocalCopyDone to Storage Server failed"
                            );
                        }
                    } else if let Err(error) = pending.wait() {
                        tracing::warn!(
                            number,
                            ok,
                            fallback,
                            %error,
                            "reporting LocalCopyDone to Storage Server failed"
                        );
                    }
                }
                Err(error) => {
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
    });
}

impl ReclaimWatch {
    /// Starts watching `head` for unsolicited reclaim and same-PID `LocalCopy` events, invoking
    /// `deliver` on each reclaim signal and executing critical and background `Event::LocalCopy`
    /// batches on separate pipelined copy workers so reclaim delivery never blocks on P2P
    /// transfers and critical cutover imports never queue behind background warming pre-copy waves.
    pub(crate) fn start(
        head: &StorageClient,
        deliver: impl Fn(&platform::Background, ReclaimSignal) + Send + 'static,
    ) -> Result<Self> {
        head.enable_events();
        let slot_ctx = crate::process::control::host::EpochContext::current();
        let admission = slot_ctx.admission();

        let (local_copy_tx, local_copy_rx) =
            crossbeam_channel::unbounded::<(u64, Vec<storage::protocol::Span>)>();
        let copy_head = head.clone();
        let copy_ctx = slot_ctx.clone();
        let local_copy_thread = std::thread::Builder::new()
            .name("head-local-copy".into())
            .spawn(move || {
                run_local_copy_worker(
                    copy_head,
                    copy_ctx,
                    local_copy_rx,
                    LocalCopyLane::Critical,
                    "head-local-copy-wait",
                    "head-local-copy-ack",
                );
            })
            .context("spawning head local-copy executor thread")?;

        let (local_copy_bg_tx, local_copy_bg_rx) =
            crossbeam_channel::unbounded::<(u64, Vec<storage::protocol::Span>)>();
        let bg_copy_head = head.clone();
        let bg_copy_ctx = slot_ctx.clone();
        let local_copy_bg_thread = platform::background::spawn(
            std::thread::Builder::new().name("head-local-copy-bg".into()),
            admission.clone(),
            move |background| {
                run_local_copy_worker(
                    bg_copy_head,
                    bg_copy_ctx,
                    local_copy_bg_rx,
                    LocalCopyLane::Background(background),
                    "head-local-copy-bg-wait",
                    "head-local-copy-bg-ack",
                );
            },
        )
        .context("spawning head background local-copy executor thread")?;

        let watch_copy_tx = local_copy_tx.clone();
        let watch_copy_bg_tx = local_copy_bg_tx.clone();
        let watch_head = head.clone();
        // The watcher hands each signal its capability of background work: a reclaim releases
        // free slabs and waits for the release thread, in the epoch's admission.
        let thread = platform::background::spawn(
            std::thread::Builder::new().name("head-reclaim-watch".into()),
            admission,
            move |background| {
                let _ctx = slot_ctx.enter();
                while let Some(event) = watch_head.recv_event() {
                    match event {
                        Event::Reclaim { gpu, bytes } => {
                            deliver(background, ReclaimSignal::Reclaim { gpu, bytes });
                        }
                        Event::LiftReclaim { gpu } => {
                            deliver(background, ReclaimSignal::LiftReclaim { gpu });
                        }
                        Event::DescribeRelease { gpu, need } => {
                            deliver(background, ReclaimSignal::DescribeRelease { gpu, need });
                        }
                        Event::Release {
                            gpu,
                            command,
                            objects,
                        } => {
                            deliver(
                                background,
                                ReclaimSignal::Release {
                                    gpu,
                                    command,
                                    objects,
                                },
                            );
                        }
                        // Either hand over moves the request's pages to the host: a request a
                        // drain lent and one that runs end the same way (`handover`).
                        Event::Hand {
                            gpu,
                            command,
                            request,
                            ..
                        } => {
                            deliver(
                                background,
                                ReclaimSignal::Hand {
                                    gpu,
                                    command,
                                    request,
                                },
                            );
                        }
                        Event::LocalCopy {
                            number,
                            spans,
                            background,
                        } => {
                            if background {
                                let _ = watch_copy_bg_tx.send((number, spans));
                            } else {
                                let _ = watch_copy_tx.send((number, spans));
                            }
                        }
                        _ => {}
                    }
                }
            },
        )
        .context("spawning head reclaim watcher thread")?;

        let mut watch = Self {
            head: head.clone(),
            local_copy_registered: false,
            thread: Some(thread),
            local_copy_tx: Some(local_copy_tx),
            local_copy_thread: Some(local_copy_thread),
            local_copy_bg_tx: Some(local_copy_bg_tx),
            local_copy_bg_thread: Some(local_copy_bg_thread),
        };
        // Opt in ONLY after `head-reclaim-watch` and both local-copy lanes are running so the
        // Storage Server never dispatches `Event::LocalCopy` before a live handler exists. If
        // opt-in fails, dropping `watch` cleanly stops and joins all three threads.
        watch
            .head
            .set_local_copy(true)
            .context("enabling same-PID LocalCopy delegation on Storage Server")?;
        watch.local_copy_registered = true;
        Ok(watch)
    }
}

impl Drop for ReclaimWatch {
    fn drop(&mut self) {
        // Opt out first via synchronous RPC so the Storage Server stops delegating new
        // `Event::LocalCopy` tasks before we stop the event queue; because the head socket is FIFO,
        // every `Event::LocalCopy` dispatched before `Response::LocalCopyNoted` is already queued
        // in `EventQueue` and drains through its copy lane before `join()` returns.
        if self.local_copy_registered {
            let _ = self.head.set_local_copy(false);
        }
        self.head.stop_events();
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
        drop(self.local_copy_tx.take());
        drop(self.local_copy_bg_tx.take());
        if let Some(thread) = self.local_copy_thread.take() {
            let _ = thread.join();
        }
        if let Some(thread) = self.local_copy_bg_thread.take() {
            let _ = thread.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Barrier, Mutex};

    use platform::DeviceId;
    use platform::runtime::{DeviceKind, DeviceRuntime, MockRuntime, RuntimeConfig};
    use storage::protocol::{Region, Span};
    use storage::{Key, Location};

    use super::{
        LocalCopySubmission, finish_local_copy, run_local_copy_pipeline, submit_local_copy_with,
    };
    use crate::storage::pool::local_copy::{DeviceBufferRegistry, LiveDeviceBuffer};

    #[test]
    fn in_flight_local_copy_blocks_segment_unmap_drain_until_finished_and_falls_back_cleanly() {
        platform::background::run(platform::Admission::Immediate, |background| {
            let rt = Arc::new(
                MockRuntime::open(
                    background,
                    DeviceKind::Cpu,
                    &RuntimeConfig {
                        devices: vec![DeviceId(0), DeviceId(1)],
                        slab_bytes: None,
                        preallocate_bytes: Vec::new(),
                    },
                )
                .expect("open MockRuntime"),
            );

            let registry = Arc::new(DeviceBufferRegistry::new());
            let gpu0 = [0x91u8; 16];
            let gpu1 = [0x92u8; 16];
            let k_src = Key([0xD1u8; 32]);
            let k_dst = Key([0xD2u8; 32]);

            let src_owner: Arc<dyn std::any::Any + Send + Sync> = Arc::new(1u64);
            let dst_owner: Arc<dyn std::any::Any + Send + Sync> = Arc::new(2u64);
            let r_src = registry.register(
                k_src,
                LiveDeviceBuffer::new_weak(
                    DeviceId(0),
                    gpu0,
                    0x1000_0000,
                    None,
                    4096,
                    Arc::downgrade(&src_owner),
                ),
            );
            let _r_dst = registry.register(
                k_dst,
                LiveDeviceBuffer::new_weak(
                    DeviceId(1),
                    gpu1,
                    0x2000_0000,
                    Some(0x3000_0000),
                    4096,
                    Arc::downgrade(&dst_owner),
                ),
            );

            let span = Span {
                source: Region::Tensor {
                    key: k_src,
                    at: Some(Location::Device { gpu: gpu0 }),
                },
                source_offset: 0,
                destination: Region::Tensor {
                    key: k_dst,
                    at: Some(Location::Device { gpu: gpu1 }),
                },
                destination_offset: 0,
                bytes: 256,
                rows: 0,
                source_pitch: 0,
                destination_pitch: 0,
            };

            // 1. Submit an in-flight copy; hold the returned `InFlightLocalCopy` before `finish_local_copy`.
            let entry = match submit_local_copy_with(
                1,
                Some(rt.as_ref()),
                &registry,
                std::slice::from_ref(&span),
            ) {
                LocalCopySubmission::InFlight(entry) => entry,
                LocalCopySubmission::Immediate { .. } => panic!("expected in-flight submission"),
            };

            // 2. Concurrent give-back detaches `r_src` and blocks on `drain.wait()` until `entry` finishes.
            let detached = Arc::new(Barrier::new(2));
            let unmapped = Arc::new(AtomicBool::new(false));
            let detached_bg = Arc::clone(&detached);
            let unmapped_bg = Arc::clone(&unmapped);
            let give_back = std::thread::spawn(move || {
                let drain = r_src.detach();
                detached_bg.wait();
                drain.wait(None).expect("drain completes");
                unmapped_bg.store(true, Ordering::Release);
            });

            detached.wait();
            assert!(!unmapped.load(Ordering::Acquire));

            // 3. A newly arriving `LocalCopy` immediately falls back to Transfer Server (`fallback=true`).
            assert!(matches!(
                submit_local_copy_with(
                    2,
                    Some(rt.as_ref()),
                    &registry,
                    std::slice::from_ref(&span)
                ),
                LocalCopySubmission::Immediate {
                    ok: false,
                    fallback: true,
                }
            ));
            assert!(!unmapped.load(Ordering::Acquire));

            // 4. Completing `entry` drops its lease guard and unblocks give-back.
            assert_eq!(finish_local_copy(entry), (true, false));
            give_back.join().expect("give-back thread joins");
            assert!(unmapped.load(Ordering::Acquire));

            // 5. Verify `run_local_copy_pipeline` handles live-then-detached items cleanly.
            let r_src2 = registry.register(
                k_src,
                LiveDeviceBuffer::new_weak(
                    DeviceId(0),
                    gpu0,
                    0x1000_0000,
                    None,
                    4096,
                    Arc::downgrade(&src_owner),
                ),
            );
            let (tx, rx) = crossbeam_channel::unbounded();
            let (done_tx, done_rx) = crossbeam_channel::unbounded();
            let outcomes = Arc::new(Mutex::new(Vec::new()));
            let outcomes_cb = Arc::clone(&outcomes);
            let rt_dyn: Arc<dyn DeviceRuntime> = Arc::clone(&rt) as Arc<dyn DeviceRuntime>;

            std::thread::scope(|scope| {
                let reg_ref = &registry;
                scope.spawn(move || {
                    run_local_copy_pipeline(
                        rx,
                        move || Some(Arc::clone(&rt_dyn)),
                        reg_ref,
                        move |number, ok, fallback| {
                            outcomes_cb
                                .lock()
                                .expect("lock")
                                .push((number, ok, fallback));
                            let _ = done_tx.send(number);
                        },
                    );
                });

                tx.send((10, vec![span.clone()])).expect("send item 10");
                assert_eq!(done_rx.recv().expect("item 10 completes"), 10);

                r_src2
                    .unregister_and_drain(None)
                    .expect("drain after pipeline completion");

                tx.send((11, vec![span])).expect("send item 11");
                assert_eq!(done_rx.recv().expect("item 11 completes"), 11);
                drop(tx);
            });

            assert_eq!(
                *outcomes.lock().expect("lock"),
                vec![(10, true, false), (11, false, true)]
            );
        })
    }

    #[test]
    fn partial_dual_batch_failure_drains_first_ticket_before_dropping_lease_guards() {
        use std::sync::atomic::AtomicUsize;

        use super::{BatchTicket, PlanSubmitter, submit_local_copy_via};

        struct ProbeTicket {
            enqueued: usize,
            waited: bool,
            src_owner: std::sync::Weak<dyn std::any::Any + Send + Sync>,
            waited_with_active_lease: Arc<AtomicBool>,
            dropped_without_wait: Arc<AtomicBool>,
        }

        impl BatchTicket for ProbeTicket {
            fn join(&mut self, mut other: Self) {
                self.enqueued += other.enqueued;
                other.waited = true;
            }

            fn wait(mut self) -> platform::Result<()> {
                self.waited = true;
                if self.enqueued > 0 {
                    // `ResolvedCopyPlan` must still pin `src_owner` (`strong_count == 2`: test
                    // binding + `plan._keepalives`) while the earlier enqueued batch drains.
                    assert_eq!(
                        self.src_owner.strong_count(),
                        2,
                        "BufferLeaseGuard / keepalive dropped before first-batch ticket.wait() drained"
                    );
                    self.waited_with_active_lease.store(true, Ordering::Release);
                }
                Ok(())
            }
        }

        impl Drop for ProbeTicket {
            fn drop(&mut self) {
                if self.enqueued > 0 && !self.waited {
                    self.dropped_without_wait.store(true, Ordering::Release);
                }
            }
        }

        struct FailSecondSubmitter {
            calls: AtomicUsize,
            src_owner: std::sync::Weak<dyn std::any::Any + Send + Sync>,
            waited_with_active_lease: Arc<AtomicBool>,
            dropped_without_wait: Arc<AtomicBool>,
        }

        impl PlanSubmitter for FailSecondSubmitter {
            type Ticket = ProbeTicket;

            fn completed(&self) -> Self::Ticket {
                ProbeTicket {
                    enqueued: 0,
                    waited: false,
                    src_owner: std::sync::Weak::clone(&self.src_owner),
                    waited_with_active_lease: Arc::clone(&self.waited_with_active_lease),
                    dropped_without_wait: Arc::clone(&self.dropped_without_wait),
                }
            }

            fn submit<A: platform::Access>(
                &self,
                ops: &[(platform::DeviceId, platform::DeviceId, platform::Pitched<A>)],
            ) -> platform::Result<Self::Ticket> {
                let call = self.calls.fetch_add(1, Ordering::AcqRel);
                if call == 0 {
                    Ok(ProbeTicket {
                        enqueued: ops.len(),
                        waited: false,
                        src_owner: std::sync::Weak::clone(&self.src_owner),
                        waited_with_active_lease: Arc::clone(&self.waited_with_active_lease),
                        dropped_without_wait: Arc::clone(&self.dropped_without_wait),
                    })
                } else {
                    Err(platform::Error::InvalidArgument(
                        "injected second-batch failure".to_owned(),
                    ))
                }
            }
        }

        let registry = Arc::new(DeviceBufferRegistry::new());
        let gpu0 = [0xA1u8; 16];
        let gpu1 = [0xA2u8; 16];
        let k_src = Key([0xE1u8; 32]);
        let k_dst_rw = Key([0xE2u8; 32]);
        let k_dst_ro = Key([0xE3u8; 32]);

        let src_owner: Arc<dyn std::any::Any + Send + Sync> = Arc::new(11u64);
        let dst_rw_owner: Arc<dyn std::any::Any + Send + Sync> = Arc::new(22u64);
        let dst_ro_owner: Arc<dyn std::any::Any + Send + Sync> = Arc::new(33u64);

        let r_src = registry.register(
            k_src,
            LiveDeviceBuffer::new_weak(
                DeviceId(0),
                gpu0,
                0x1000_0000,
                None,
                4096,
                Arc::downgrade(&src_owner),
            ),
        );
        let _r_dst_rw = registry.register(
            k_dst_rw,
            LiveDeviceBuffer::new_weak(
                DeviceId(1),
                gpu1,
                0x2000_0000,
                None,
                4096,
                Arc::downgrade(&dst_rw_owner),
            ),
        );
        let _r_dst_ro = registry.register(
            k_dst_ro,
            LiveDeviceBuffer::new_weak(
                DeviceId(1),
                gpu1,
                0x3000_0000,
                Some(0x4000_0000),
                4096,
                Arc::downgrade(&dst_ro_owner),
            ),
        );

        // One span targets a normal RW destination (`plan.ops`), and the second targets a
        // `DualReadOnly` destination via its write alias (`plan.write_alias_ops`).
        let spans = [
            Span {
                source: Region::Tensor {
                    key: k_src,
                    at: Some(Location::Device { gpu: gpu0 }),
                },
                source_offset: 0,
                destination: Region::Tensor {
                    key: k_dst_rw,
                    at: Some(Location::Device { gpu: gpu1 }),
                },
                destination_offset: 0,
                bytes: 256,
                rows: 0,
                source_pitch: 0,
                destination_pitch: 0,
            },
            Span {
                source: Region::Tensor {
                    key: k_src,
                    at: Some(Location::Device { gpu: gpu0 }),
                },
                source_offset: 256,
                destination: Region::Tensor {
                    key: k_dst_ro,
                    at: Some(Location::Device { gpu: gpu1 }),
                },
                destination_offset: 0,
                bytes: 256,
                rows: 0,
                source_pitch: 0,
                destination_pitch: 0,
            },
        ];

        let waited_with_active_lease = Arc::new(AtomicBool::new(false));
        let dropped_without_wait = Arc::new(AtomicBool::new(false));
        let submitter = FailSecondSubmitter {
            calls: AtomicUsize::new(0),
            src_owner: Arc::downgrade(&src_owner),
            waited_with_active_lease: Arc::clone(&waited_with_active_lease),
            dropped_without_wait: Arc::clone(&dropped_without_wait),
        };

        let result = submit_local_copy_via(
            99,
            &submitter,
            &registry,
            &spans,
            |plan| (&plan.ops[..1], &plan.ops[1..]),
            |_| panic!("second batch fails before reaching InFlightLocalCopy"),
        );
        assert_eq!(
            Arc::strong_count(&src_owner),
            1,
            "plan keepalive must drop after ticket.wait() drains"
        );
        assert!(matches!(
            result,
            LocalCopySubmission::Immediate {
                ok: false,
                fallback: false,
            }
        ));
        assert_eq!(submitter.calls.load(Ordering::Acquire), 2);
        assert!(
            waited_with_active_lease.load(Ordering::Acquire),
            "first batch ticket must be waited while BufferLeaseGuard is still held"
        );
        assert!(
            !dropped_without_wait.load(Ordering::Acquire),
            "enqueued ticket must never drop without waiting on partial submission failure"
        );

        // Once the failed submission returns, all `BufferLeaseGuard`s are released and drain
        // completes immediately.
        r_src
            .unregister_and_drain(None)
            .expect("source buffer drains cleanly after partial submission failure");
    }

    #[test]
    fn burst_pipeline_coalesces_ready_requests_and_isolates_unresolvable_fallback() {
        platform::background::run(platform::Admission::Immediate, |background| {
            let rt = Arc::new(
                MockRuntime::open(
                    background,
                    DeviceKind::Cpu,
                    &RuntimeConfig {
                        devices: vec![DeviceId(0), DeviceId(1)],
                        slab_bytes: None,
                        preallocate_bytes: Vec::new(),
                    },
                )
                .expect("open MockRuntime"),
            );

            let registry = Arc::new(DeviceBufferRegistry::new());
            let gpu0 = [0xA1u8; 16];
            let gpu1 = [0xA2u8; 16];
            let k_src = Key([0xE1u8; 32]);
            let k_dst = Key([0xE2u8; 32]);
            let k_missing = Key([0xE3u8; 32]);

            let src_owner: Arc<dyn std::any::Any + Send + Sync> = Arc::new(11u64);
            let dst_owner: Arc<dyn std::any::Any + Send + Sync> = Arc::new(12u64);
            let _r_src = registry.register(
                k_src,
                LiveDeviceBuffer::new_weak(
                    DeviceId(0),
                    gpu0,
                    0x1000_0000,
                    None,
                    4096,
                    Arc::downgrade(&src_owner),
                ),
            );
            let _r_dst = registry.register(
                k_dst,
                LiveDeviceBuffer::new_weak(
                    DeviceId(1),
                    gpu1,
                    0x2000_0000,
                    Some(0x3000_0000),
                    4096,
                    Arc::downgrade(&dst_owner),
                ),
            );

            let span_ok = |off: u64| Span {
                source: Region::Tensor {
                    key: k_src,
                    at: Some(Location::Device { gpu: gpu0 }),
                },
                source_offset: off,
                destination: Region::Tensor {
                    key: k_dst,
                    at: Some(Location::Device { gpu: gpu1 }),
                },
                destination_offset: off,
                bytes: 256,
                rows: 0,
                source_pitch: 0,
                destination_pitch: 0,
            };
            let span_missing = Span {
                source: Region::Tensor {
                    key: k_missing,
                    at: Some(Location::Device { gpu: gpu0 }),
                },
                source_offset: 0,
                destination: Region::Tensor {
                    key: k_dst,
                    at: Some(Location::Device { gpu: gpu1 }),
                },
                destination_offset: 0,
                bytes: 256,
                rows: 0,
                source_pitch: 0,
                destination_pitch: 0,
            };

            let (tx, rx) = crossbeam_channel::unbounded();
            // Pre-fill 3 queued requests before starting the pipeline so all 3 coalesce into one
            // burst: #10 and #12 resolve cleanly (adjacent spans), while #11 falls back.
            tx.send((10, vec![span_ok(0)])).unwrap();
            tx.send((11, vec![span_missing])).unwrap();
            tx.send((12, vec![span_ok(256)])).unwrap();
            drop(tx);

            let completions = Arc::new(Mutex::new(Vec::new()));
            let completions_out = Arc::clone(&completions);
            let rt_clone: Arc<dyn DeviceRuntime> = rt;
            run_local_copy_pipeline(
                rx,
                move || Some(Arc::clone(&rt_clone)),
                &registry,
                move |number, ok, fallback| {
                    completions_out.lock().unwrap().push((number, ok, fallback));
                },
            );

            let mut results = completions.lock().unwrap().clone();
            results.sort_by_key(|(n, _, _)| *n);
            assert_eq!(
                results,
                vec![(10, true, false), (11, false, true), (12, true, false)]
            );
        });
    }

    #[test]
    fn background_and_critical_local_copy_lanes_select_distinct_copy_priorities() {
        platform::background::run(platform::Admission::Immediate, |background| {
            let rt = Arc::new(
                MockRuntime::open(
                    background,
                    DeviceKind::Cpu,
                    &RuntimeConfig {
                        devices: vec![DeviceId(0), DeviceId(1)],
                        slab_bytes: None,
                        preallocate_bytes: Vec::new(),
                    },
                )
                .expect("open MockRuntime"),
            );

            let registry = Arc::new(DeviceBufferRegistry::new());
            let gpu0 = [0x61u8; 16];
            let gpu1 = [0x62u8; 16];
            let k_src = Key([0x71u8; 32]);
            let k_dst = Key([0x72u8; 32]);
            let src_owner: Arc<dyn std::any::Any + Send + Sync> = Arc::new(1u64);
            let dst_owner: Arc<dyn std::any::Any + Send + Sync> = Arc::new(2u64);
            let _r_src = registry.register(
                k_src,
                LiveDeviceBuffer::new_weak(
                    DeviceId(0),
                    gpu0,
                    0x5000_0000,
                    None,
                    4096,
                    Arc::downgrade(&src_owner),
                ),
            );
            let _r_dst = registry.register(
                k_dst,
                LiveDeviceBuffer::new_weak(
                    DeviceId(1),
                    gpu1,
                    0x6000_0000,
                    None,
                    4096,
                    Arc::downgrade(&dst_owner),
                ),
            );
            let span = Span {
                source: Region::Tensor {
                    key: k_src,
                    at: Some(Location::Device { gpu: gpu0 }),
                },
                source_offset: 0,
                destination: Region::Tensor {
                    key: k_dst,
                    at: Some(Location::Device { gpu: gpu1 }),
                },
                destination_offset: 0,
                bytes: 256,
                rows: 0,
                source_pitch: 0,
                destination_pitch: 0,
            };

            let (tx_bg, rx_bg) = crossbeam_channel::unbounded();
            tx_bg.send((21, vec![span.clone()])).unwrap();
            drop(tx_bg);
            let bg_done = Arc::new(Mutex::new(Vec::new()));
            let bg_done_out = Arc::clone(&bg_done);
            let rt_bg: Arc<dyn DeviceRuntime> = Arc::clone(&rt) as Arc<dyn DeviceRuntime>;
            super::run_local_copy_pipeline_on(
                rx_bg,
                move || Some(Arc::clone(&rt_bg)),
                &registry,
                super::LocalCopyLane::Background(background),
                "test-local-copy-bg-wait",
                move |number, ok, fallback| {
                    bg_done_out.lock().unwrap().push((number, ok, fallback));
                },
            );
            assert_eq!(*bg_done.lock().unwrap(), vec![(21, true, false)]);

            let stats_after_bg = rt.copy_engine().stats();
            assert_eq!(stats_after_bg.batches_submitted, 1);
            assert!(
                stats_after_bg.background_chunks >= 1,
                "background LocalCopy lane must submit through CopyPriority::Background"
            );

            let (tx_crit, rx_crit) = crossbeam_channel::unbounded();
            tx_crit.send((22, vec![span])).unwrap();
            drop(tx_crit);
            let crit_done = Arc::new(Mutex::new(Vec::new()));
            let crit_done_out = Arc::clone(&crit_done);
            let rt_crit: Arc<dyn DeviceRuntime> = Arc::clone(&rt) as Arc<dyn DeviceRuntime>;
            run_local_copy_pipeline(
                rx_crit,
                move || Some(Arc::clone(&rt_crit)),
                &registry,
                move |number, ok, fallback| {
                    crit_done_out.lock().unwrap().push((number, ok, fallback));
                },
            );
            assert_eq!(*crit_done.lock().unwrap(), vec![(22, true, false)]);

            let stats_after_crit = rt.copy_engine().stats();
            assert_eq!(stats_after_crit.batches_submitted, 2);
            assert_eq!(
                stats_after_crit.background_chunks, stats_after_bg.background_chunks,
                "critical LocalCopy lane must submit through CopyPriority::Critical without background chunking"
            );
        });
    }
}
