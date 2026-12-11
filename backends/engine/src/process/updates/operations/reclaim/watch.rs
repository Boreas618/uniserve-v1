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
    local_copy_registered: bool,
    thread: Option<JoinHandle<()>>,
    local_copy_tx: Option<Sender<(u64, Vec<storage::protocol::Span>)>>,
    local_copy_thread: Option<JoinHandle<()>>,
}

/// Maximum in-flight asynchronous `LocalCopy` tickets pipelined between the submitter and
/// completion-waiter stages of `head-local-copy`.
const MAX_INFLIGHT_LOCAL_COPIES: usize = 32;

/// One submitted in-process `LocalCopy` waiting for its asynchronous [`CopyTicket`] to complete
/// while keeping every source/destination buffer mapping and active lease pinned via `_plan`.
///
/// Field drop order + [`Drop`] are load-bearing: `Drop` awaits any unconsumed `ticket` BEFORE
/// `_plan` drops its `BufferLeaseGuard`s and `Arc<Storage>` keepalives, making it structurally
/// impossible to release a segment copy lease while an asynchronous GPU DMA is still in flight.
struct InFlightLocalCopy {
    number: u64,
    ticket: Option<platform::runtime::CopyTicket>,
    _plan: crate::storage::pool::local_copy::ResolvedCopyPlan,
    ops: usize,
    bytes: u64,
    started: Instant,
}

impl Drop for InFlightLocalCopy {
    fn drop(&mut self) {
        if let Some(ticket) = self.ticket.take()
            && let Err(error) = ticket.wait()
        {
            tracing::warn!(
                number = self.number,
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
            ticket: Some(ticket),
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

/// Waits for `entry.ticket` to finish on the device copy stream, drops its buffer leases and
/// keepalives, and emits the completion log.
fn finish_local_copy(mut entry: InFlightLocalCopy) -> (bool, bool) {
    let number = entry.number;
    let ops = entry.ops;
    let bytes = entry.bytes;
    let started = entry.started;
    let result = entry
        .ticket
        .take()
        .map_or(Ok(()), platform::runtime::CopyTicket::wait);
    // Drop `entry` (releasing `_plan`'s `BufferLeaseGuard`s and `Arc<Storage>` keepalives) ONLY
    // AFTER `ticket.wait()` has completed on the device stream.
    drop(entry);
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
    let wait_ctx = crate::process::control::host::EpochContext::current();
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
                            if let Err(send_err) = wait_tx.send(entry) {
                                let entry = send_err.into_inner();
                                let number = entry.number;
                                let (ok, fallback) = finish_local_copy(entry);
                                on_done_ref(number, ok, fallback);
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
        let slot_ctx = crate::process::control::host::EpochContext::current();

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

        let mut watch = Self {
            head: head.clone(),
            local_copy_registered: false,
            thread: Some(thread),
            local_copy_tx: Some(local_copy_tx),
            local_copy_thread: Some(local_copy_thread),
        };
        // Opt in ONLY after both `head-reclaim-watch` and `head-local-copy` are running so the
        // Storage Server never dispatches `Event::LocalCopy` before a live handler exists. If
        // opt-in fails, dropping `watch` cleanly stops and joins both threads.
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
        // in `EventQueue` and drains through `local_copy_thread` before `join()` returns.
        if self.local_copy_registered {
            let _ = self.head.set_local_copy(false);
        }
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
    use crate::storage::pool::local_copy::{
        COPY_DRAIN_BOUND, DeviceBufferRegistry, LiveDeviceBuffer,
    };

    #[test]
    fn in_flight_local_copy_blocks_segment_unmap_drain_until_finished_and_falls_back_cleanly() {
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
            drain.wait(COPY_DRAIN_BOUND).expect("drain completes");
            unmapped_bg.store(true, Ordering::Release);
        });

        detached.wait();
        assert!(!unmapped.load(Ordering::Acquire));

        // 3. A newly arriving `LocalCopy` immediately falls back to Transfer Server (`fallback=true`).
        assert!(matches!(
            submit_local_copy_with(2, Some(rt.as_ref()), &registry, std::slice::from_ref(&span)),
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
                .unregister_and_drain(COPY_DRAIN_BOUND)
                .expect("drain after pipeline completion");

            tx.send((11, vec![span])).expect("send item 11");
            assert_eq!(done_rx.recv().expect("item 11 completes"), 11);
            drop(tx);
        });

        assert_eq!(
            *outcomes.lock().expect("lock"),
            vec![(10, true, false), (11, false, true)]
        );
    }
}
