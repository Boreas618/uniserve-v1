//! Deterministic multi-host shutdown regression tests covering:
//! - Defect 2 (`HANDOFF.md:238-245`): unique worker ownership on peer hosts (no leaked
//!   `Arc<Worker>` from `Upstream` or `operations::operator`), peer worker join and storage
//!   teardown completing strictly before closing the upstream TCP connection, and aborting
//!   communicators before joining a worker blocked in a collective after abrupt peer loss.
//! - Defect 3 (`HANDOFF.md:247-254`): two-phase cross-host shutdown so leader and peer workers
//!   enter collective expert-exchange retirement (`Transport::release`) concurrently without
//!   deadlocking, including cross-host `StopEpoch` skew when the peer closes first.

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::os::unix::net::UnixStream;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Barrier, Mutex};

use arc_swap::ArcSwap;
use crossbeam_channel::{Receiver, Sender};
use hlse_core::updater::FIRST_GENERATION;
use ops::Generation;
use platform::{Completed, Event};
use proto::config::{SchedulerConfig, Tuning};
use service::Connection;
use storage::runtime::GroupId;
use testkit::LONG;

use super::planes::{EpochTransition, ExecutionPlane, Observability, PeerLinks, SchedulerPlane};
use super::{Engine, LoadTarget};
use crate::batch::{BatchId, BatchOutput, Columns, Generations, Numerics, ScheduleOutput, Shape};
use crate::executor::Route;
use crate::executor::peers::{Liveness, PeerCloseAck, Remote};
use crate::executor::upstream::{Operate, PeerCancelHooks, Upstream};
use crate::process::control::host::CancelSignal;
use crate::process::topology::binding::WeightBinding;
use crate::process::topology::shapes::Bounds;
use crate::runner::Runner;
use crate::runner::buckets::Bucket;
use crate::runner::graphs::{Forward, Graphs};
use crate::storage::pool::PageTable;
use crate::worker::{Error, Result as WorkerResult, Watermark, Worker};

const GROUP: GroupId = GroupId(7);

/// No-op [`ops::Packages`] for meta-device shutdown tests that never launch GPU/Wasm kernels,
/// avoiding the multi-second built-in Wasm compilation cost of `graphs::tests::packages()`.
struct NoopPackages;

impl ops::Packages for NoopPackages {
    fn launch(
        &self,
        key: &str,
        _arguments: &[ops::Argument<'_>],
        _extents: Option<&dyn ops::Extents>,
    ) -> ops::Result<String> {
        Err(ops::Error::Unsupported {
            operation: "noop shutdown test package",
            reason: key.to_owned(),
        })
    }
}

/// Minimal meta-device [`Runner`] whose execution can optionally block on a simulated collective
/// channel (unblocked by communicator abort) and whose `Drop` inside `Thread::retire` can
/// participate in a shared [`Barrier`] modeling cross-host Expert Union `Transport::release`.
struct ShutdownRunner {
    functions: Vec<String>,
    graphs: Graphs,
    /// Optional barrier synchronized inside `Runner::warm`, modeling cross-host lazy P2P setup
    /// during foreground capture (such as 8-rank Ulysses `start_gather_rows`).
    warm_barrier: Option<Arc<Barrier>>,
    /// Optional `(entered_tx, unblock_rx)` gate pausing `execute` inside a simulated collective.
    collective_gate: Option<(Sender<()>, Receiver<()>)>,
    /// Optional collective retirement barrier shared across leader & peer workers.
    retire_barrier: Option<Arc<Barrier>>,
    /// Optional hook executed when the serving runner drops inside `Thread::retire`.
    on_retire: Option<Box<dyn FnOnce() + Send>>,
}

impl Drop for ShutdownRunner {
    fn drop(&mut self) {
        if !std::thread::panicking()
            && let Some(barrier) = self.retire_barrier.take()
        {
            barrier.wait();
        }
        if let Some(on_retire) = self.on_retire.take() {
            on_retire();
        }
    }
}

impl ShutdownRunner {
    fn new(
        kernels: Arc<Generation>,
        collective_gate: Option<(Sender<()>, Receiver<()>)>,
        retire_barrier: Option<Arc<Barrier>>,
        on_retire: Option<Box<dyn FnOnce() + Send>>,
    ) -> Self {
        Self {
            functions: vec!["decode".to_owned()],
            graphs: Graphs::meta(kernels, 0),
            warm_barrier: None,
            collective_gate,
            retire_barrier,
            on_retire,
        }
    }

    fn with_warm_barrier(mut self, barrier: Arc<Barrier>) -> Self {
        self.warm_barrier = Some(barrier);
        self
    }
}

impl Forward for ShutdownRunner {
    fn buckets(&self) -> Vec<Bucket> {
        Vec::new()
    }

    fn forward(&self, _bucket: &Bucket) -> WorkerResult<Vec<tensor::Tensor>> {
        Ok(Vec::new())
    }

    fn idle_inputs(&self, _bucket: &Bucket, _columns: &mut [u8]) -> WorkerResult<()> {
        Ok(())
    }

    fn graphs(&self) -> &Graphs {
        &self.graphs
    }

    fn packages(&self) -> Arc<dyn ops::Packages> {
        Arc::new(NoopPackages)
    }
}

impl Runner for ShutdownRunner {
    fn functions(&self) -> &[String] {
        &self.functions
    }

    fn capturer(&self, graphs: Graphs) -> WorkerResult<Box<dyn Forward>> {
        Ok(Box::new(crate::runner::HostForward::new(
            graphs,
            Arc::new(NoopPackages),
        )))
    }

    fn warm(&mut self, _: &platform::Background) -> WorkerResult<()> {
        if let Some(barrier) = &self.warm_barrier {
            barrier.wait();
        }
        Ok(())
    }

    fn prepare_inputs(
        &mut self,
        batch: &ScheduleOutput,
        _tables: &PageTable,
    ) -> WorkerResult<Bucket> {
        Ok(Bucket::decode(
            batch.shape.rows,
            batch.shape.mode.is_greedy(),
        ))
    }

    fn execute(
        &mut self,
        _batch: &ScheduleOutput,
        _tables: &PageTable,
    ) -> WorkerResult<Event<Completed, BatchOutput>> {
        if let Some((entered_tx, unblock_rx)) = &self.collective_gate {
            let _ = entered_tx.send(());
            unblock_rx
                .recv_timeout(LONG)
                .map_err(|_| Error::State("simulated collective timed out without abort"))?;
            return Err(Error::State("communicator aborted during collective"));
        }
        Ok(Event::pending(BatchOutput::default(), Vec::new(), Vec::new()).wait()?)
    }
}

/// Spawns one local meta worker wrapped in `Arc<Worker>` together with its `Route`.
fn spawn_worker_route(
    background: &platform::Background,
    collective_gate: Option<(Sender<()>, Receiver<()>)>,
    retire_barrier: Option<Arc<Barrier>>,
    on_retire: Option<Box<dyn FnOnce() + Send>>,
) -> (Arc<Worker>, Arc<Route>) {
    let kernels = Arc::new(crate::modules::kernels::meta_generation(FIRST_GENERATION));
    let watermark = Watermark::new(GROUP, 1, Vec::new());
    let tables = PageTable::new(GROUP, &[(0, 1024)], &[0]);
    let runner = ShutdownRunner::new(
        Arc::clone(&kernels),
        collective_gate,
        retire_barrier,
        on_retire,
    );
    let worker = Arc::new(
        Worker::spawn(
            background,
            None,
            vec![Box::new(runner)],
            kernels,
            tables,
            Arc::clone(&watermark),
            0,
            crate::worker::WorkerTelemetry::default(),
        )
        .expect("worker spawns"),
    );
    let route = Arc::new(
        Route::new(vec![watermark], vec![Arc::clone(&worker)], Vec::new()).expect("route builds"),
    );
    (worker, route)
}

/// Opens a connected local socket pair `(leader_conn, peer_conn)`.
fn tcp_pair() -> (Connection, Connection) {
    let (a, b) = UnixStream::pair().expect("unix stream pair");
    (
        Connection::new(a).expect("leader connection"),
        Connection::new(b).expect("peer connection"),
    )
}

/// Pure in-memory [`proto::config::EngineConfig`] with empty package metadata so shutdown tests
/// never pack Wasm built-ins or touch disk.
fn test_engine_config() -> proto::config::EngineConfig {
    let group = proto::config::WorkerGroupConfig::placed(
        &["localhost".to_owned()],
        proto::config::DeviceKind::Meta,
        1,
        2,
        proto::config::WorkerGroupConfig::single_block(proto::config::DEFAULT_BLOCK, 1),
    );
    proto::config::EngineConfig {
        executable: proto::BUILD.to_owned(),
        model: proto::config::ModelConfig {
            model: "meta-shutdown-test".to_owned(),
            root: None,
            locks: proto::checkpoint::Locks::default(),
            base: None,
            lora_path: None,
            max_model_len: 64,
            dtype: proto::request::ModelDtype::BFloat16,
            generation_limits: Default::default(),
            bos: 1,
            eos: vec![2],
        },
        parallel: proto::config::ParallelConfig {
            tensor_parallel_size: std::num::NonZeroUsize::MIN,
            data_parallel_size: std::num::NonZeroUsize::MIN,
            engine_host: "localhost".to_owned(),
            worker_groups: vec![group],
            role: proto::config::ReplicaRole::Unified,
            replicas: Vec::new(),
        },
        max_running_requests: std::num::NonZeroUsize::new(4).expect("nonzero"),
        max_num_batched_tokens: None,
        max_logprobs: 2,
        device: Default::default(),
        scheduler: SchedulerConfig::default(),
        media: Default::default(),
        mem_fraction_static: 0.9,
        load: Default::default(),
        kv_cache: Default::default(),
        moe: Default::default(),
        cuda_graph: Default::default(),
        builder: Default::default(),
        worker: Default::default(),
        sanitizer: Default::default(),
        speculative: Default::default(),
        video: Default::default(),
        processor_options: Default::default(),
        chat: Default::default(),
        profiling: Default::default(),
        kv_events: Default::default(),
        package: None,
        builtins: Default::default(),
    }
}

/// Builds a minimal [`Engine`] owning `workers`, `route`, `peers`, and `session`.
fn build_engine(
    workers: Vec<Arc<Worker>>,
    route: Arc<Route>,
    peers: PeerLinks,
    session: Box<dyn FnOnce() -> anyhow::Result<()> + Send>,
) -> Engine {
    let config = test_engine_config();
    let scheduling = SchedulerConfig::of(&config, config.scheduler.max_batch.get(), 1);
    Engine {
        schedulers: SchedulerPlane {
            threads: Vec::new(),
            bounds: Bounds::of(
                Vec::new(),
                crate::scheduler::ceilings(std::iter::empty::<&crate::batch::Capacity>()),
                config.model.generation_limits.clone(),
                (scheduling, None),
            ),
            tuning: Arc::new(ArcSwap::from_pointee(Tuning::of(&config, 0))),
            max_running_requests: config.scheduler.max_batch.get(),
            served: Arc::new(Generations::new(FIRST_GENERATION, FIRST_GENERATION)),
            numerics: Numerics(storage::Key([0_u8; 32])),
            storage_endpoint: None,
        },
        execution: ExecutionPlane {
            workers,
            groups: Some(route),
            binding: Arc::new(WeightBinding::new(
                Vec::new(),
                LoadTarget::of(&config, BTreeMap::new()),
                Vec::new(),
            )),
            head: None,
            session,
        },
        peers,
        transition: EpochTransition::none(),
        observability: Observability::for_config(&config, None),
    }
}

/// Builds a dummy single-row decode batch for triggering [`ShutdownRunner::execute`].
fn decode_batch(id: u64) -> ScheduleOutput {
    ScheduleOutput {
        id: BatchId(id),
        group: GROUP,
        function: Cow::Borrowed("decode"),
        kernels: 0,
        schedule: 0,
        revision: 0,
        copy_budget: 0,
        shape: Shape::decode(1, true),
        requests: Vec::new(),
        columns: Columns::default(),
        media: Vec::new(),
        new_slots: Vec::new(),
    }
}

/// Defect 2a (`HANDOFF.md:238-245`): on a peer host, `ExecutionPlane` must hold unique strong
/// ownership of every worker when joining (`Arc::into_inner` succeeds with zero leaked refs),
/// `Upstream` and its `Operate` closure must release all references before workers join, and the
/// peer's held upstream TCP connection must close strictly AFTER workers retire and the storage
/// session closes.
#[test]
fn peer_close_has_unique_worker_ownership_and_joins_before_closing_upstream_socket() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let (leader_conn, peer_conn) = tcp_pair();

        let (peer_closed_tx, peer_closed_rx) = crossbeam_channel::bounded::<()>(1);
        let peer_liveness = Liveness::with_cancel(
            Arc::new(move || {
                let _ = peer_closed_tx.send(());
            }),
            Arc::new(CancelSignal::default()),
            LONG,
        );
        let leader_liveness =
            Liveness::with_cancel(Arc::new(|| {}), Arc::new(CancelSignal::default()), LONG);

        let worker_retired = Arc::new(AtomicBool::new(false));
        let session_closed = Arc::new(AtomicBool::new(false));
        let worker_retired_hook = Arc::clone(&worker_retired);

        let (worker, route) = spawn_worker_route(
            background,
            None,
            None,
            Some(Box::new(move || {
                worker_retired_hook.store(true, Ordering::Release);
            })),
        );
        // Model `operations::operator` holding `Weak<Worker>` (non-owning!), proving it adds zero
        // strong refs to `worker`.
        let weak_worker = Arc::downgrade(&worker);
        let strong_before_upstream = Arc::strong_count(&worker);
        let operate: Operate = std::sync::Arc::new(move |_, _op| {
            let _upgraded = weak_worker.upgrade().ok_or_else(|| {
                crate::executor::messages::MainProcessResponseError::non_fatal("peer worker closed")
            })?;
            Ok(crate::executor::messages::OperatedReply::Unit)
        });
        assert_eq!(
            Arc::strong_count(&worker),
            strong_before_upstream,
            "peer Operate closure must hold Weak<Worker>, not Arc<Worker>"
        );

        let upstream = Upstream::serve(
            peer_conn,
            Arc::clone(&route),
            Arc::clone(&peer_liveness),
            operate,
            PeerCancelHooks::default(),
        )
        .expect("upstream serves");
        let remote = Remote::spawn(1, leader_conn, leader_liveness).expect("remote spawns");

        let session_closed_hook = Arc::clone(&session_closed);
        let worker_retired_check = Arc::clone(&worker_retired);
        let peer_engine = build_engine(
            vec![worker],
            route,
            PeerLinks {
                peer_hosts: None,
                remotes: Vec::new(),
                upstream: Some(upstream),
                peer_modules: None,
                sanitizer_member: None,
                liveness: Some(Arc::clone(&peer_liveness)),
            },
            Box::new(move || {
                assert!(
                    worker_retired_check.load(Ordering::Acquire),
                    "worker thread must have fully retired before storage session closes"
                );
                session_closed_hook.store(true, Ordering::Release);
                Ok(())
            }),
        );

        // Phase 1: leader sends `Close`; peer immediately replies `CloseAck` and wakes
        // `peer_liveness` while keeping the TCP connection open.
        remote.end_epoch(LONG);
        assert_eq!(
            remote.wait_close_ack(),
            PeerCloseAck::Prepared,
            "peer must send Phase-1 CloseAck immediately on receiving Close"
        );
        peer_closed_rx
            .recv_timeout(LONG)
            .expect("peer liveness callback must fire on Close");
        assert!(peer_liveness.closed());

        // Start leader's Phase-2 socket-close wait on a background thread and verify it stays
        // blocked until `peer_engine.close` finishes workers + storage session and drops `upstream`
        // last.
        let (leader_done_tx, leader_done_rx) = crossbeam_channel::bounded::<()>(1);
        let remote_wait = Arc::clone(&remote);
        let leader_wait = std::thread::spawn(move || {
            remote_wait.close();
            let _ = leader_done_tx.send(());
        });
        assert!(
            leader_done_rx.try_recv().is_err(),
            "leader remote.close() must wait until peer finishes closing and drops upstream"
        );

        // Peer runs orderly close: must succeed with unique worker ownership (zero leaked Arc
        // refs).
        peer_engine
            .close(background, |_, _| {})
            .expect("peer Engine::close must obtain unique worker ownership and join cleanly");

        leader_done_rx
            .recv_timeout(LONG)
            .expect("leader remote.close() must return once peer drops upstream");
        leader_wait.join().expect("leader wait thread");
        assert!(worker_retired.load(Ordering::Acquire));
        assert!(session_closed.load(Ordering::Acquire));
    });
}

/// Defect 3 (`HANDOFF.md:247-254`): cross-host Expert Union collective teardown barrier.
///
/// Both the leader's worker and the peer's worker must enter `Thread::retire` concurrently to pass
/// a shared 2-rank barrier modeling collective `Transport::release`. Under the old single-phase
/// close (leader joined local workers in Step 4 before notifying peers in Step 5), this deadlocked
/// permanently. Two-phase close notifies peers first (Phase 1) and joins all hosts' workers
/// concurrently (Phase 2).
#[test]
fn cross_host_expert_union_two_phase_close_meets_collective_retire_without_deadlock() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let (leader_conn, peer_conn) = tcp_pair();

        let collective_release = Arc::new(Barrier::new(2));
        let retired_count = Arc::new(AtomicUsize::new(0));

        let leader_liveness =
            Liveness::with_cancel(Arc::new(|| {}), Arc::new(CancelSignal::default()), LONG);
        let (peer_close_tx, peer_close_rx) = crossbeam_channel::bounded::<()>(1);
        let peer_liveness = Liveness::with_cancel(
            Arc::new(move || {
                let _ = peer_close_tx.send(());
            }),
            Arc::new(CancelSignal::default()),
            LONG,
        );

        let r1 = Arc::clone(&retired_count);
        let (leader_worker, leader_route) = spawn_worker_route(
            background,
            None,
            Some(Arc::clone(&collective_release)),
            Some(Box::new(move || {
                r1.fetch_add(1, Ordering::AcqRel);
            })),
        );
        let r2 = Arc::clone(&retired_count);
        let (peer_worker, peer_route) = spawn_worker_route(
            background,
            None,
            Some(Arc::clone(&collective_release)),
            Some(Box::new(move || {
                r2.fetch_add(1, Ordering::AcqRel);
            })),
        );

        let upstream = Upstream::serve_jobs(
            peer_conn,
            Arc::clone(&peer_route),
            Arc::clone(&peer_liveness),
        )
        .expect("peer upstream serves");
        let remote =
            Remote::spawn(1, leader_conn, Arc::clone(&leader_liveness)).expect("remote spawns");

        let leader_engine = build_engine(
            vec![leader_worker],
            leader_route,
            PeerLinks {
                peer_hosts: None,
                remotes: vec![remote],
                upstream: None,
                peer_modules: None,
                sanitizer_member: None,
                liveness: Some(leader_liveness),
            },
            Box::new(|| Ok(())),
        );
        let peer_engine = build_engine(
            vec![peer_worker],
            peer_route,
            PeerLinks {
                peer_hosts: None,
                remotes: Vec::new(),
                upstream: Some(upstream),
                peer_modules: None,
                sanitizer_member: None,
                liveness: Some(peer_liveness),
            },
            Box::new(|| Ok(())),
        );

        // Peer control loop waits for `liveness.close()` from leader's Phase 1, then calls
        // `close()`.
        let peer_thread = platform::background::spawn(
            std::thread::Builder::new(),
            platform::Admission::Immediate,
            move |background| {
                peer_close_rx
                    .recv_timeout(LONG)
                    .expect("peer must be notified in Phase 1 before leader blocks on worker join");
                peer_engine.close(background, |_, _| {})
            },
        )
        .expect("the operating system starts a thread");

        // Leader runs `Engine::close()` — if Phase 1 did not notify the peer first, leader's worker
        // would deadlock forever on `collective_release.wait()`.
        let (done_tx, done_rx) = crossbeam_channel::bounded::<anyhow::Result<()>>(1);
        let leader_thread = platform::background::spawn(
            std::thread::Builder::new(),
            platform::Admission::Immediate,
            move |background| {
                let _ = done_tx.send(leader_engine.close(background, |_, _| {}));
            },
        )
        .expect("the operating system starts a thread");

        let leader_res = done_rx.recv_timeout(LONG).expect(
            "two-phase close must complete without deadlocking on cross-host collective retire",
        );
        leader_res.expect("leader Engine::close succeeds");
        leader_thread.join().expect("leader thread");
        peer_thread
            .join()
            .expect("peer thread")
            .expect("peer Engine::close succeeds");

        assert_eq!(retired_count.load(Ordering::Acquire), 2);
    });
}

/// Defect 2b (`HANDOFF.md:238-245`): when a remote peer crashes abruptly (no `CloseAck`, no
/// `Closing`) while a local worker thread is blocked inside an NCCL collective, `Engine::close()`
/// must abort this epoch's communicators BEFORE stopping upstream responders or joining worker
/// threads, unblocking the stuck worker immediately. Tested on BOTH leader and peer roles.
#[test]
fn degraded_close_after_abrupt_peer_loss_aborts_communicators_before_joining_stuck_worker() {
    platform::background::run(platform::Admission::Immediate, |background| {
        // --- Case A: Leader closes after peer crashes abruptly ---
        {
            let (leader_conn, peer_conn) = tcp_pair();
            let (lost_tx, lost_rx) = crossbeam_channel::bounded::<()>(1);
            let leader_liveness = Liveness::with_cancel(
                Arc::new(move || {
                    let _ = lost_tx.send(());
                }),
                Arc::new(CancelSignal::default()),
                LONG,
            );

            let events = Arc::new(Mutex::new(Vec::<&'static str>::new()));
            let (entered_tx, entered_rx) = crossbeam_channel::bounded::<()>(1);
            let (unblock_tx, unblock_rx) = crossbeam_channel::bounded::<()>(1);

            let events_retire = Arc::clone(&events);
            let (worker, route) = spawn_worker_route(
                background,
                Some((entered_tx, unblock_rx)),
                None,
                Some(Box::new(move || {
                    service::lock(&events_retire).push("worker_retired");
                })),
            );
            let events_abort = Arc::clone(&events);
            worker.on_communicator_abort(move || {
                service::lock(&events_abort).push("abort_communicators");
                let _ = unblock_tx.send(());
            });

            // Submit a batch that blocks the worker thread inside the simulated collective.
            let _submission = worker.submit(1, decode_batch(1)).expect("submit batch");
            entered_rx
                .recv_timeout(LONG)
                .expect("worker entered simulated collective");

            let remote =
                Remote::spawn(1, leader_conn, Arc::clone(&leader_liveness)).expect("remote spawns");
            // Simulate abrupt peer `SIGKILL` (drop socket without `Closing` or `CloseAck`).
            drop(peer_conn);
            lost_rx
                .recv_timeout(LONG)
                .expect("leader observed abrupt peer loss");

            let engine = build_engine(
                vec![worker],
                route,
                PeerLinks {
                    peer_hosts: None,
                    remotes: vec![remote],
                    upstream: None,
                    peer_modules: None,
                    sanitizer_member: None,
                    liveness: Some(leader_liveness),
                },
                Box::new(|| Ok(())),
            );

            let (done_tx, done_rx) = crossbeam_channel::bounded::<anyhow::Result<()>>(1);
            let closer = platform::background::spawn(
                std::thread::Builder::new(),
                platform::Admission::Immediate,
                move |background| {
                    let _ = done_tx.send(engine.close(background, |_, _| {}));
                },
            )
            .expect("the operating system starts a thread");
            done_rx
                .recv_timeout(LONG)
                .expect("degraded leader close must abort communicators and unblock stuck worker")
                .expect("leader close succeeds");
            closer.join().expect("closer thread");

            let trace = service::lock(&events).clone();
            assert_eq!(
                trace,
                vec!["abort_communicators", "worker_retired"],
                "communicator abort must run strictly before worker join/retire"
            );
        }

        // --- Case B: Peer closes after leader crashes abruptly (even if cancel was already set) ---
        {
            let (leader_conn, peer_conn) = tcp_pair();
            let cancel = Arc::new(CancelSignal::default());
            let peer_liveness = Liveness::with_cancel(Arc::new(|| {}), Arc::clone(&cancel), LONG);

            let events = Arc::new(Mutex::new(Vec::<&'static str>::new()));
            let (entered_tx, entered_rx) = crossbeam_channel::bounded::<()>(1);
            let (unblock_tx, unblock_rx) = crossbeam_channel::bounded::<()>(1);

            let events_retire = Arc::clone(&events);
            let (worker, route) = spawn_worker_route(
                background,
                Some((entered_tx, unblock_rx)),
                None,
                Some(Box::new(move || {
                    service::lock(&events_retire).push("worker_retired");
                })),
            );
            let events_abort = Arc::clone(&events);
            worker.on_communicator_abort(move || {
                service::lock(&events_abort).push("abort_communicators");
                let _ = unblock_tx.send(());
            });

            let upstream =
                Upstream::serve_jobs(peer_conn, Arc::clone(&route), Arc::clone(&peer_liveness))
                    .expect("upstream serves");

            // Block peer worker in simulated collective.
            let _submission = worker.submit(1, decode_batch(2)).expect("submit batch");
            entered_rx
                .recv_timeout(LONG)
                .expect("peer worker entered simulated collective");

            // Trigger cancel FIRST (modeling `EpochLoop::end()` racing an abrupt leader crash!) and
            // drop `leader_conn` abruptly; `stop_upstream_link()` detects the broken pipe / EOF and
            // triggers `abort_communicators()` before joining responders or the stuck worker!
            cancel.trigger();
            drop(leader_conn);

            let peer_engine = build_engine(
                vec![worker],
                route,
                PeerLinks {
                    peer_hosts: None,
                    remotes: Vec::new(),
                    upstream: Some(upstream),
                    peer_modules: None,
                    sanitizer_member: None,
                    liveness: Some(peer_liveness),
                },
                Box::new(|| Ok(())),
            );

            let (done_tx, done_rx) = crossbeam_channel::bounded::<anyhow::Result<()>>(1);
            let closer = platform::background::spawn(
                std::thread::Builder::new(),
                platform::Admission::Immediate,
                move |background| {
                    let _ = done_tx.send(peer_engine.close(background, |_, _| {}));
                },
            )
            .expect("the operating system starts a thread");
            done_rx
                .recv_timeout(LONG)
                .expect("degraded peer close must abort communicators and unblock stuck worker")
                .expect("peer close succeeds");
            closer.join().expect("closer thread");

            let trace = service::lock(&events).clone();
            assert_eq!(
                trace,
                vec!["abort_communicators", "worker_retired"],
                "peer communicator abort must run strictly before upstream stop and worker join"
            );
        }
    });
}

/// Cross-host `StopEpoch` skew: when the peer receives `StopEpoch` first and closes its upstream
/// link with `MainProcessResponse::Closing` before the leader enters `Engine::close()`, the leader
/// must classify the peer as orderly-prepared (not abruptly lost), skip spurious communicator
/// aborts, and still meet the peer cleanly in the collective retirement barrier.
#[test]
fn cross_host_stop_epoch_skew_peer_closes_first_still_completes_cleanly() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let (leader_conn, peer_conn) = tcp_pair();

        let collective_release = Arc::new(Barrier::new(2));
        let spurious_aborts = Arc::new(AtomicUsize::new(0));

        let (leader_notified_tx, leader_notified_rx) = crossbeam_channel::bounded::<()>(1);
        let leader_liveness = Liveness::with_cancel(
            Arc::new(move || {
                let _ = leader_notified_tx.send(());
            }),
            Arc::new(CancelSignal::default()),
            LONG,
        );
        let peer_liveness =
            Liveness::with_cancel(Arc::new(|| {}), Arc::new(CancelSignal::default()), LONG);

        let (leader_worker, leader_route) = spawn_worker_route(
            background,
            None,
            Some(Arc::clone(&collective_release)),
            None,
        );
        let aborts_hook = Arc::clone(&spurious_aborts);
        leader_worker.on_communicator_abort(move || {
            aborts_hook.fetch_add(1, Ordering::AcqRel);
        });
        let (peer_worker, peer_route) = spawn_worker_route(
            background,
            None,
            Some(Arc::clone(&collective_release)),
            None,
        );

        let upstream = Upstream::serve_jobs(
            peer_conn,
            Arc::clone(&peer_route),
            Arc::clone(&peer_liveness),
        )
        .expect("peer upstream serves");
        let remote =
            Remote::spawn(1, leader_conn, Arc::clone(&leader_liveness)).expect("remote spawns");

        let leader_engine = build_engine(
            vec![leader_worker],
            leader_route,
            PeerLinks {
                peer_hosts: None,
                remotes: vec![remote],
                upstream: None,
                peer_modules: None,
                sanitizer_member: None,
                liveness: Some(Arc::clone(&leader_liveness)),
            },
            Box::new(|| Ok(())),
        );
        let peer_engine = build_engine(
            vec![peer_worker],
            peer_route,
            PeerLinks {
                peer_hosts: None,
                remotes: Vec::new(),
                upstream: Some(upstream),
                peer_modules: None,
                sanitizer_member: None,
                liveness: Some(peer_liveness),
            },
            Box::new(|| Ok(())),
        );

        // Peer starts `Engine::close()` FIRST (sending `MainProcessResponse::Closing`), then blocks
        // on `collective_release` waiting for leader's worker.
        let peer_thread = platform::background::spawn(
            std::thread::Builder::new(),
            platform::Admission::Immediate,
            move |background| peer_engine.close(background, |_, _| {}),
        )
        .expect("the operating system starts a thread");

        // Wait until leader receives `MainProcessResponse::Closing`, then leader closes too.
        leader_notified_rx
            .recv_timeout(LONG)
            .expect("leader observed peer's orderly Closing frame");
        assert!(leader_liveness.peer_closed_in_order());

        let (done_tx, done_rx) = crossbeam_channel::bounded::<anyhow::Result<()>>(1);
        let leader_thread = platform::background::spawn(
            std::thread::Builder::new(),
            platform::Admission::Immediate,
            move |background| {
                let _ = done_tx.send(leader_engine.close(background, |_, _| {}));
            },
        )
        .expect("the operating system starts a thread");

        done_rx
            .recv_timeout(LONG)
            .expect("skewed peer-first close must meet collective retire cleanly")
            .expect("leader close succeeds");
        leader_thread.join().expect("leader thread");
        peer_thread
            .join()
            .expect("peer thread")
            .expect("peer close succeeds");

        assert_eq!(
            spurious_aborts.load(Ordering::Acquire),
            0,
            "orderly peer-first Closing must not trigger spurious communicator aborts on leader"
        );
    });
}

/// Asymmetric local queue cancellation: when one TP sibling rank is blocked inside a collective
/// batch while another sibling rank still has that batch pending in its queue (cancelled by
/// `ExecutionPlane::close_queues`), `Engine::close()` must abort communicators before joining so
/// the in-flight rank does not deadlock waiting for a sibling whose batch was cancelled.
#[test]
fn asymmetric_queue_close_with_in_flight_worker_aborts_communicators_before_join() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let kernels = Arc::new(crate::modules::kernels::meta_generation(FIRST_GENERATION));
        let watermark = Watermark::new(GROUP, 2, Vec::new());

        let (r0_entered_tx, r0_entered_rx) = crossbeam_channel::bounded::<()>(1);
        let (r0_unblock_tx, r0_unblock_rx) = crossbeam_channel::bounded::<()>(1);
        let (r1_entered_tx, r1_entered_rx) = crossbeam_channel::bounded::<()>(1);
        let (r1_unblock_tx, r1_unblock_rx) = crossbeam_channel::bounded::<()>(1);

        let r0 = ShutdownRunner::new(
            Arc::clone(&kernels),
            Some((r0_entered_tx, r0_unblock_rx)),
            None,
            None,
        );
        let r1 = ShutdownRunner::new(
            Arc::clone(&kernels),
            Some((r1_entered_tx, r1_unblock_rx)),
            None,
            None,
        );
        let w0 = Arc::new(
            Worker::spawn(
                background,
                None,
                vec![Box::new(r0)],
                Arc::clone(&kernels),
                PageTable::new(GROUP, &[(0, 1024)], &[0]),
                Arc::clone(&watermark),
                0,
                crate::worker::WorkerTelemetry::default(),
            )
            .expect("rank 0 worker"),
        );
        let w1 = Arc::new(
            Worker::spawn(
                background,
                None,
                vec![Box::new(r1)],
                kernels,
                PageTable::new(GROUP, &[(0, 1024)], &[0]),
                Arc::clone(&watermark),
                1,
                crate::worker::WorkerTelemetry::default(),
            )
            .expect("rank 1 worker"),
        );
        let route = Arc::new(
            Route::new(
                vec![watermark],
                vec![Arc::clone(&w0), Arc::clone(&w1)],
                Vec::new(),
            )
            .expect("route"),
        );

        let aborts = Arc::new(AtomicUsize::new(0));
        let a0 = Arc::clone(&aborts);
        w0.on_communicator_abort(move || {
            a0.fetch_add(1, Ordering::AcqRel);
            let _ = r0_unblock_tx.send(());
        });
        let a1 = Arc::clone(&aborts);
        w1.on_communicator_abort(move || {
            a1.fetch_add(1, Ordering::AcqRel);
            let _ = r1_unblock_tx.send(());
        });

        // Block rank 0 inside batch 1 and rank 1 inside batch 1, then queue batch 2 onto rank 1 so
        // `close_queues()` cancels a pending `Job::Execute` while both ranks are in flight.
        let _s0 = w0.submit(1, decode_batch(1)).expect("rank 0 batch 1");
        let _s1 = w1.submit(1, decode_batch(1)).expect("rank 1 batch 1");
        r0_entered_rx
            .recv_timeout(LONG)
            .expect("rank 0 entered collective");
        r1_entered_rx
            .recv_timeout(LONG)
            .expect("rank 1 entered collective");
        let pending_batch2 = w1.submit(2, decode_batch(2)).expect("rank 1 batch 2");

        let engine = build_engine(
            vec![w0, w1],
            route,
            PeerLinks::standalone(),
            Box::new(|| Ok(())),
        );
        let (done_tx, done_rx) = crossbeam_channel::bounded::<anyhow::Result<()>>(1);
        let closer = platform::background::spawn(
            std::thread::Builder::new(),
            platform::Admission::Immediate,
            move |background| {
                let _ = done_tx.send(engine.close(background, |_, _| {}));
            },
        )
        .expect("the operating system starts a thread");
        done_rx
            .recv_timeout(LONG)
            .expect("asymmetric queue close must abort communicators and unblock in-flight ranks")
            .expect("engine close succeeds");
        closer.join().expect("closer thread");

        assert_eq!(aborts.load(Ordering::Acquire), 2);
        assert!(matches!(
            pending_batch2.wait(),
            crate::worker::completion::Status::Cancelled
        ));
    });
}

/// P0-2 regression: when rank 0 is blocked in a collective while sibling rank 1 is completely idle
/// in `Queue::next()`, `Engine::close()` must execute `begin_close_queues -> abort_communicators
/// -> finish_close_queues` so the idle rank CANNOT enter `Thread::retire()` -> `ncclCommDestroy()`
/// (holding the communicator's `teardown` lock) ahead of `abort_communicators()`, eliminating the
/// AB-BA deadlock.
#[test]
fn idle_sibling_rank_cannot_enter_retire_before_abort_communicators() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let (leader_conn, peer_conn) = tcp_pair();
        let (lost_tx, lost_rx) = crossbeam_channel::bounded::<()>(1);
        let leader_liveness = Liveness::with_cancel(
            Arc::new(move || {
                let _ = lost_tx.send(());
            }),
            Arc::new(CancelSignal::default()),
            LONG,
        );

        let kernels = Arc::new(crate::modules::kernels::meta_generation(FIRST_GENERATION));
        let watermark = Watermark::new(GROUP, 2, Vec::new());

        let events = Arc::new(Mutex::new(Vec::<&'static str>::new()));
        let (r0_entered_tx, r0_entered_rx) = crossbeam_channel::bounded::<()>(1);
        let (r0_unblock_tx, r0_unblock_rx) = crossbeam_channel::bounded::<()>(1);
        // Models `CommLifecycle::teardown` on idle rank 1: if `retire` acquires it before
        // `abort_communicators`, `ncclCommDestroy` blocks on `r0_retired_rx` while holding the
        // lock, reproducing the exact AB-BA deadlock against `abort_communicators`.
        let r1_teardown_aborted = Arc::new(Mutex::new(false));
        let (r0_retired_tx, r0_retired_rx) = crossbeam_channel::bounded::<()>(1);

        let events_r0_retire = Arc::clone(&events);
        let r0 = ShutdownRunner::new(
            Arc::clone(&kernels),
            Some((r0_entered_tx, r0_unblock_rx)),
            None,
            Some(Box::new(move || {
                service::lock(&events_r0_retire).push("rank0_retired");
                let _ = r0_retired_tx.send(());
            })),
        );
        let events_r1_retire = Arc::clone(&events);
        let r1_teardown_retire = Arc::clone(&r1_teardown_aborted);
        let r1 = ShutdownRunner::new(
            Arc::clone(&kernels),
            None,
            None,
            Some(Box::new(move || {
                let aborted = service::lock(&r1_teardown_retire);
                if !*aborted {
                    // Simulate collective `ncclCommDestroy` blocking while holding `teardown`.
                    let _ = r0_retired_rx.recv();
                }
                service::lock(&events_r1_retire).push("rank1_retired");
            })),
        );

        let w0 = Arc::new(
            Worker::spawn(
                background,
                None,
                vec![Box::new(r0)],
                Arc::clone(&kernels),
                PageTable::new(GROUP, &[(0, 1024)], &[0]),
                Arc::clone(&watermark),
                0,
                crate::worker::WorkerTelemetry::default(),
            )
            .expect("rank 0 worker"),
        );
        let w1 = Arc::new(
            Worker::spawn(
                background,
                None,
                vec![Box::new(r1)],
                kernels,
                PageTable::new(GROUP, &[(0, 1024)], &[0]),
                Arc::clone(&watermark),
                1,
                crate::worker::WorkerTelemetry::default(),
            )
            .expect("rank 1 worker"),
        );
        let route = Arc::new(
            Route::new(
                vec![watermark],
                vec![Arc::clone(&w0), Arc::clone(&w1)],
                Vec::new(),
            )
            .expect("route"),
        );

        let events_a0 = Arc::clone(&events);
        w0.on_communicator_abort(move || {
            service::lock(&events_a0).push("abort_rank0");
            let _ = r0_unblock_tx.send(());
        });
        let events_a1 = Arc::clone(&events);
        let r1_teardown_abort = Arc::clone(&r1_teardown_aborted);
        w1.on_communicator_abort(move || {
            *service::lock(&r1_teardown_abort) = true;
            service::lock(&events_a1).push("abort_rank1");
        });

        // Block only rank 0 inside a collective; rank 1 stays completely idle in `Queue::next()`.
        let _s0 = w0.submit(1, decode_batch(1)).expect("rank 0 batch");
        r0_entered_rx
            .recv_timeout(LONG)
            .expect("rank 0 entered collective");

        let remote =
            Remote::spawn(1, leader_conn, Arc::clone(&leader_liveness)).expect("remote spawns");
        drop(peer_conn);
        lost_rx
            .recv_timeout(LONG)
            .expect("leader observed abrupt peer loss");

        let engine = build_engine(
            vec![w0, w1],
            route,
            PeerLinks {
                peer_hosts: None,
                remotes: vec![remote],
                upstream: None,
                peer_modules: None,
                sanitizer_member: None,
                liveness: Some(leader_liveness),
            },
            Box::new(|| Ok(())),
        );

        let (done_tx, done_rx) = crossbeam_channel::bounded::<anyhow::Result<()>>(1);
        let closer = platform::background::spawn(
            std::thread::Builder::new(),
            platform::Admission::Immediate,
            move |background| {
                let _ = done_tx.send(engine.close(background, |_, _| {}));
            },
        )
        .expect("the operating system starts a thread");
        done_rx
            .recv_timeout(LONG)
            .expect(
                "two-phase queue close must prevent idle rank from deadlocking abort_communicators",
            )
            .expect("engine close succeeds");
        closer.join().expect("closer thread");

        let trace = service::lock(&events).clone();
        assert_eq!(
            &trace[..2],
            &["abort_rank0", "abort_rank1"],
            "both communicator aborts must complete before any worker enters retire: {trace:?}"
        );
        assert!(trace.contains(&"rank0_retired"));
        assert!(trace.contains(&"rank1_retired"));
    });
}

/// P0-3 regression: under normal Phase-1 `Close`/`CloseAck` on a multi-host engine with active
/// traffic, when the leader has batch B in flight inside a collective (`any_in_flight = true,
/// cancelled_execute = false`) while the peer cancels batch B from its queue, BOTH sides must
/// abort communicators before releasing workers into retirement so neither side deadlocks on the
/// collective or `ncclCommDestroy`.
#[test]
fn multi_host_active_traffic_asymmetric_close_aborts_both_sides() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let (leader_conn, peer_conn) = tcp_pair();

        let leader_liveness =
            Liveness::with_cancel(Arc::new(|| {}), Arc::new(CancelSignal::default()), LONG);
        let (peer_closed_tx, peer_closed_rx) = crossbeam_channel::bounded::<()>(1);
        let peer_liveness = Liveness::with_cancel(
            Arc::new(move || {
                let _ = peer_closed_tx.send(());
            }),
            Arc::new(CancelSignal::default()),
            LONG,
        );

        let (leader_entered_tx, leader_entered_rx) = crossbeam_channel::bounded::<()>(1);
        let (leader_unblock_tx, leader_unblock_rx) = crossbeam_channel::bounded::<()>(1);
        let (peer_entered_tx, peer_entered_rx) = crossbeam_channel::bounded::<()>(1);
        let (peer_unblock_tx, peer_unblock_rx) = crossbeam_channel::bounded::<()>(1);

        let leader_aborts = Arc::new(AtomicUsize::new(0));
        let peer_aborts = Arc::new(AtomicUsize::new(0));
        let peer_aborted_flag = Arc::new(AtomicBool::new(false));
        let (never_tx, never_rx) = crossbeam_channel::bounded::<()>(1);

        let (leader_worker, leader_route) = spawn_worker_route(
            background,
            Some((leader_entered_tx, leader_unblock_rx)),
            None,
            None,
        );
        let la = Arc::clone(&leader_aborts);
        leader_worker.on_communicator_abort(move || {
            la.fetch_add(1, Ordering::AcqRel);
            let _ = leader_unblock_tx.send(());
        });

        // On the peer, retiring without an abort models collective `ncclCommDestroy` waiting
        // forever for the leader (which already aborted rather than entering `ncclCommDestroy`).
        let peer_aborted_retire = Arc::clone(&peer_aborted_flag);
        let (peer_worker, peer_route) = spawn_worker_route(
            background,
            Some((peer_entered_tx, peer_unblock_rx)),
            None,
            Some(Box::new(move || {
                if !peer_aborted_retire.load(Ordering::Acquire) {
                    let _ = never_rx.recv();
                }
            })),
        );
        let pa = Arc::clone(&peer_aborts);
        let peer_aborted_hook = Arc::clone(&peer_aborted_flag);
        peer_worker.on_communicator_abort(move || {
            peer_aborted_hook.store(true, Ordering::Release);
            pa.fetch_add(1, Ordering::AcqRel);
            let _ = peer_unblock_tx.send(());
        });

        // Leader has batch B in flight inside its collective (`any_in_flight = true`, zero pending
        // cancelled jobs on leader).
        let _leader_batch = leader_worker
            .submit(1, decode_batch(10))
            .expect("leader batch");
        leader_entered_rx
            .recv_timeout(LONG)
            .expect("leader worker entered collective");

        // Peer holds batch 9 in flight and batch 10 queued (`cancelled_execute = true`).
        let _peer_inflight = peer_worker
            .submit(1, decode_batch(9))
            .expect("peer batch 9");
        peer_entered_rx
            .recv_timeout(LONG)
            .expect("peer worker entered batch 9");
        let peer_pending_b = peer_worker
            .submit(2, decode_batch(10))
            .expect("peer pending batch 10");

        let upstream = Upstream::serve_jobs(
            peer_conn,
            Arc::clone(&peer_route),
            Arc::clone(&peer_liveness),
        )
        .expect("peer upstream serves");
        let remote =
            Remote::spawn(1, leader_conn, Arc::clone(&leader_liveness)).expect("remote spawns");

        let leader_engine = build_engine(
            vec![leader_worker],
            leader_route,
            PeerLinks {
                peer_hosts: None,
                remotes: vec![remote],
                upstream: None,
                peer_modules: None,
                sanitizer_member: None,
                liveness: Some(leader_liveness),
            },
            Box::new(|| Ok(())),
        );
        let peer_engine = build_engine(
            vec![peer_worker],
            peer_route,
            PeerLinks {
                peer_hosts: None,
                remotes: Vec::new(),
                upstream: Some(upstream),
                peer_modules: None,
                sanitizer_member: None,
                liveness: Some(peer_liveness),
            },
            Box::new(|| Ok(())),
        );

        let peer_thread = platform::background::spawn(
            std::thread::Builder::new(),
            platform::Admission::Immediate,
            move |background| {
                peer_closed_rx
                    .recv_timeout(LONG)
                    .expect("peer observed leader Phase-1 Close");
                peer_engine.close(background, |_, _| {})
            },
        )
        .expect("the operating system starts a thread");

        let (done_tx, done_rx) = crossbeam_channel::bounded::<anyhow::Result<()>>(1);
        let leader_thread = platform::background::spawn(
            std::thread::Builder::new(),
            platform::Admission::Immediate,
            move |background| {
                let _ = done_tx.send(leader_engine.close(background, |_, _| {}));
            },
        )
        .expect("the operating system starts a thread");

        done_rx
            .recv_timeout(LONG)
            .expect("multi-host active-traffic close must abort both sides without deadlocking")
            .expect("leader close succeeds");
        leader_thread.join().expect("leader thread");
        peer_thread
            .join()
            .expect("peer thread")
            .expect("peer close succeeds");

        drop(never_tx);
        assert_eq!(
            leader_aborts.load(Ordering::Acquire),
            1,
            "leader must abort communicators when closing a multi-host engine with in-flight work"
        );
        assert_eq!(
            peer_aborts.load(Ordering::Acquire),
            1,
            "peer must abort communicators before retiring when closing with active/cancelled work"
        );
        assert!(matches!(
            peer_pending_b.wait(),
            crate::worker::completion::Status::Cancelled
        ));
    });
}

#[test]
fn multi_host_startup_warms_concurrently_before_route_stage_cold_install_handshake() {
    platform::background::run(platform::Admission::Immediate, |background| {
        use crate::executor::messages::{FromPeer, MainProcessResponse};
        use crate::executor::peers::session as recv_session;
        use crate::process::topology::start::peer::warm_up;
        use crate::runner::buckets::WarmupProfile;
        use storage::runtime::{Open, Opened, VERSIONS};

        let (leader_conn, mut peer_conn) = tcp_pair();
        let leader_liveness = Liveness::new(Arc::new(|| {}));
        let peer_liveness = Liveness::new(Arc::new(|| {}));
        let remote = Remote::spawn(1, leader_conn, Arc::clone(&leader_liveness)).expect("remote");

        let open = Open {
            oldest: VERSIONS.newest(),
            newest: Some(VERSIONS.newest()),
            epoch: 1,
            trial: false,
            regions: Vec::new(),
            classes: Vec::new(),
            trajectory: 0,
            groups: Vec::new(),
            schedulers: Vec::new(),
        };
        let opened = Opened {
            version: Some(VERSIONS.newest()),
            regions: Vec::new(),
            registers: Vec::new(),
            segments: Vec::new(),
            limits: Vec::new(),
            session: 0,
            transports: Vec::new(),
        };
        let pending_placed = remote.session(&open, &opened).expect("send session");

        // Cross-host collective barrier inside `Runner::warm()`, mirroring 8-rank Ulysses
        // `start_gather_rows` lazy P2P setup during `MediaRunner::warm_buckets`: neither host can
        // finish `warm_up` unless the other host enters `warm_up` concurrently.
        let warm_barrier = Arc::new(Barrier::new(2));
        let peer_warm_barrier = Arc::clone(&warm_barrier);
        let (peer_done_tx, peer_done_rx) = crossbeam_channel::bounded::<(Arc<Worker>, Upstream)>(1);

        let peer_thread = platform::background::spawn(
            std::thread::Builder::new(),
            platform::Admission::Immediate,
            move |background| {
                let (id, _, _) = recv_session(&mut peer_conn, None).expect("peer receives session");
                let kernels = Arc::new(crate::modules::kernels::meta_generation(FIRST_GENERATION));
                let peer_wm = Watermark::new(GROUP, 1, Vec::new());
                let peer_runner = ShutdownRunner::new(Arc::clone(&kernels), None, None, None)
                    .with_warm_barrier(peer_warm_barrier);
                let peer_worker = Arc::new(
                    Worker::spawn(
                        background,
                        None,
                        vec![Box::new(peer_runner)],
                        kernels,
                        PageTable::new(GROUP, &[(0, 1024)], &[0]),
                        Arc::clone(&peer_wm),
                        0,
                        crate::worker::WorkerTelemetry::default(),
                    )
                    .expect("peer worker"),
                );
                warm_up(std::slice::from_ref(&peer_worker), WarmupProfile::Cold)
                    .expect("peer warm_up completes concurrently with leader");

                let peer_route = Arc::new(
                    Route::new(vec![peer_wm], vec![Arc::clone(&peer_worker)], Vec::new())
                        .expect("peer route"),
                );
                peer_conn
                    .deliver(&FromPeer {
                        id,
                        response: MainProcessResponse::Placed {
                            endpoint: String::new(),
                            created: Vec::new(),
                            places: Vec::new(),
                            capacities: Vec::new(),
                        },
                    })
                    .expect("peer delivers Placed");
                let upstream = Upstream::serve_jobs(peer_conn, peer_route, peer_liveness)
                    .expect("peer upstream");
                let _ = peer_done_tx.send((peer_worker, upstream));
            },
        )
        .expect("the operating system starts a thread");

        let kernels = Arc::new(crate::modules::kernels::meta_generation(FIRST_GENERATION));
        let leader_wm = Watermark::new(GROUP, 2, Vec::new());
        let leader_runner = ShutdownRunner::new(Arc::clone(&kernels), None, None, None)
            .with_warm_barrier(warm_barrier);
        let leader_worker = Arc::new(
            Worker::spawn(
                background,
                None,
                vec![Box::new(leader_runner)],
                kernels,
                PageTable::new(GROUP, &[(0, 1024)], &[0]),
                Arc::clone(&leader_wm),
                0,
                crate::worker::WorkerTelemetry::default(),
            )
            .expect("leader worker"),
        );

        // Leader enters `warm_up` BEFORE constructing `Route` (which sends `StageColdInstall`), so
        // both hosts meet at `warm_barrier` without AB-BA deadlocking on `Upstream::serve`.
        let (warmed_tx, warmed_rx) = crossbeam_channel::bounded::<anyhow::Result<()>>(1);
        let leader_worker_for_warm = Arc::clone(&leader_worker);
        let warm_thread = std::thread::spawn(move || {
            let _ = warmed_tx.send(warm_up(
                std::slice::from_ref(&leader_worker_for_warm),
                WarmupProfile::Cold,
            ));
        });
        warmed_rx
            .recv_timeout(LONG)
            .expect("concurrent leader+peer warm_up must not AB-BA deadlock on StageColdInstall")
            .expect("leader warm_up succeeds");
        warm_thread.join().expect("warm thread");

        let (_never_tx, cancel_rx) = crossbeam_channel::bounded::<()>(0);
        let placed = super::placed_all(&[(1, pending_placed)], &cancel_rx).expect("placed_all");
        assert_eq!(placed.len(), 1);

        // Now that peer replied `Placed` and started `Upstream::serve`, `Route::new` completes
        // `StageColdInstall` cleanly and can dispatch a real cross-host batch.
        let route = Route::new(
            vec![leader_wm],
            vec![Arc::clone(&leader_worker)],
            vec![(vec![GROUP], Arc::clone(&remote))],
        )
        .expect("Route::new completes StageColdInstall after placed_all");

        let status = route.submit(decode_batch(1)).expect("submit batch").wait();
        assert!(
            matches!(status, crate::worker::completion::Status::Success(_)),
            "post-startup cross-host batch failed: {status:?}"
        );

        let (peer_worker, upstream) = peer_done_rx.recv_timeout(LONG).expect("peer finished");
        peer_thread.join().expect("peer thread");
        drop(route);
        remote.close();
        drop(upstream);
        for worker in [leader_worker, peer_worker] {
            worker.close_queue();
            drop(worker);
        }
    });
}

/// Regression test for the rollback worker-join sticky fault (`planes.rs:216`):
///
/// Off-control-thread background jobs (`Lane::Serial` drain step-page release, promote/sleep/wake,
/// generation prepare/switch/commit/rollback) and trial bucket switcher threads hold strong
/// `Arc<Route>` and `Arc<Worker>` clones. `Engine::close_with` must close local worker queues and
/// invoke `quiesce_background` (joining those threads so they unwind and drop their `Arc`s)
/// strictly BEFORE `ExecutionPlane::join_workers` asserts unique `Arc<Worker>` ownership via
/// `Arc::into_inner`.
#[test]
fn close_with_quiesces_background_route_and_worker_holders_before_joining_workers() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let events = Arc::new(Mutex::new(Vec::<&'static str>::new()));
        let (worker, route) = spawn_worker_route(background, None, None, None);

        // Background holder 1: models an off-control-thread job holding `Arc<Route>` (for example,
        // `epoch_ctrl::drain` idle step-page release on `Lane::Serial` or `generation::Switching`)
        // that is still running when `SIGTERM` / rollback teardown enters `Engine::close_with`.
        let (route_entered_tx, route_entered_rx) = crossbeam_channel::bounded::<()>(1);
        let (route_release_tx, route_release_rx) = crossbeam_channel::bounded::<()>(1);
        let bg_route = Arc::clone(&route);
        let events_route = Arc::clone(&events);
        let route_holder = std::thread::spawn(move || {
            let _ = route_entered_tx.send(());
            route_release_rx
                .recv_timeout(LONG)
                .expect("close_with must invoke quiesce_background before joining workers");
            drop(bg_route);
            service::lock(&events_route).push("route_holder_dropped");
        });
        route_entered_rx
            .recv_timeout(LONG)
            .expect("route holder started");

        // Background holder 2: models a background job or trial switcher holding `Arc<Worker>`
        // parked on a worker queue submission (`ready`) that only unwinds once Step 5a closes local
        // worker queues.
        let (worker_entered_tx, worker_entered_rx) = crossbeam_channel::bounded::<()>(1);
        let bg_worker = Arc::clone(&worker);
        let events_worker = Arc::clone(&events);
        let worker_holder = std::thread::spawn(move || {
            let pending = bg_worker.ready(FIRST_GENERATION + 1, None);
            let _ = worker_entered_tx.send(());
            let _ = pending.wait();
            drop(bg_worker);
            service::lock(&events_worker).push("worker_holder_dropped");
        });
        worker_entered_rx
            .recv_timeout(LONG)
            .expect("worker holder submitted pending readiness wait");

        assert!(
            Arc::strong_count(&worker) >= 3,
            "expected execution plane, route, and background holders to hold strong worker refs"
        );

        let events_session = Arc::clone(&events);
        let engine = build_engine(
            vec![worker],
            route,
            PeerLinks::standalone(),
            Box::new(move || {
                service::lock(&events_session).push("session_closed");
                Ok(())
            }),
        );

        let events_quiesce = Arc::clone(&events);
        let closed = engine.close_with(
            background,
            &mut (),
            |(), _, _| {},
            move |()| {
                // Step 5a already closed worker queues and shut down readiness, so `worker_holder`
                // unwinds without deadlocking, and releasing + joining `route_holder` drops every
                // external `Arc<Route>` / `Arc<Worker>` before Step 5c runs `Arc::into_inner`.
                worker_holder
                    .join()
                    .expect("worker holder unwinds after worker queue close");
                let _ = route_release_tx.send(());
                route_holder
                    .join()
                    .expect("route holder exits during quiesce_background");
                service::lock(&events_quiesce).push("background_quiesced");
            },
        );
        assert!(
            closed.is_ok(),
            "Engine::close_with must succeed without strong-ref worker join error: {closed:?}"
        );

        let trace = service::lock(&events).clone();
        let quiesce_pos = trace
            .iter()
            .position(|e| *e == "background_quiesced")
            .expect("background_quiesced recorded");
        let session_pos = trace
            .iter()
            .position(|e| *e == "session_closed")
            .expect("session_closed recorded");
        assert!(
            quiesce_pos < session_pos,
            "background holders must quiesce before storage session teardown: {trace:?}"
        );
    });
}

#[test]
fn readiness_wait_submitted_after_worker_queue_close_cancels_immediately() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let (worker, route) = spawn_worker_route(background, None, None, None);
        let _ = worker.begin_close_queue();
        worker.finish_close_queue();
        let late_wait = worker.ready(FIRST_GENERATION + 1, None);
        assert!(
            matches!(
                late_wait.wait(),
                crate::worker::completion::Status::Cancelled
            ),
            "late Readiness::wait after worker shutdown must cancel immediately"
        );
        drop(route);
        Arc::into_inner(worker)
            .expect("unique worker ownership after route drop")
            .close()
            .expect("worker closes cleanly");
    });
}
