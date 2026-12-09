//! Background Storage Server event watcher (`Event::Reclaim`, `Event::LiftReclaim`, and
//! pipelined in-process `Event::LocalCopy`).

use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::Instant;

use anyhow::{Context as _, Result};
use crossbeam_channel::Sender;
use storage::protocol::Event;

use crate::storage::client::StorageClient;

/// Unsolicited reclaim signals delivered from the Storage Server head connection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ReclaimSignal {
    Reclaim { gpu: [u8; 16], bytes: u64 },
    LiftReclaim { gpu: [u8; 16] },
}

/// Background watcher consuming unsolicited `Event::Reclaim`, `Event::LiftReclaim`, and same-PID
/// `Event::LocalCopy` directly from the full-duplex [`StorageClient`] event channel without
/// polling or lock contention against concurrent RPCs.
pub(crate) struct ReclaimWatch {
    head: StorageClient,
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
pub(super) fn run_local_copy_pipeline<R, F>(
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
    /// copy worker so reclaim delivery never blocks on P2P transfers and concurrent imports
    /// overlap without host-side head-of-line stalls or lock inversion.
    pub(crate) fn start(
        head: &StorageClient,
        deliver: impl Fn(ReclaimSignal) + Send + 'static,
    ) -> Result<Self> {
        head.enable_events();
        let slot_ctx = crate::process::control::host::SlotContext::current();

        let (local_copy_tx, local_copy_rx) =
            crossbeam_channel::unbounded::<(u64, Vec<storage::protocol::Span>)>();
        let copy_head = head.clone();
        let copy_ctx = slot_ctx.clone();
        let local_copy_thread = std::thread::Builder::new()
            .name("head-local-copy".into())
            .spawn(move || {
                let _ctx = copy_ctx.enter();
                let buffers = Arc::clone(copy_head.device_buffers());
                run_local_copy_pipeline(
                    local_copy_rx,
                    crate::process::control::host::current_runtime,
                    &buffers,
                    move |number, ok, fallback| {
                        if let Err(error) = copy_head.local_copy_done(number, ok, fallback) {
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
        let watch_head = head.clone();
        let thread = std::thread::Builder::new()
            .name("head-reclaim-watch".into())
            .spawn(move || {
                let _ctx = slot_ctx.enter();
                while let Some(event) = watch_head.recv_event() {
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
            })
            .context("spawning head reclaim watcher thread")?;

        Ok(Self {
            head: head.clone(),
            thread: Some(thread),
            local_copy_tx: Some(local_copy_tx),
            local_copy_thread: Some(local_copy_thread),
        })
    }
}

impl Drop for ReclaimWatch {
    fn drop(&mut self) {
        self.head.stop_events();
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
        drop(self.local_copy_tx.take());
        if let Some(thread) = self.local_copy_thread.take() {
            let _ = thread.join();
        }
    }
}
