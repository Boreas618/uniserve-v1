//! Real-ownership planes that compose a started [`Engine`](super::Engine).
//!
//! Each plane owns a distinct lifecycle and teardown phase in [`Engine::close`](super::Engine::close):
//! - [`SchedulerPlane`]: scheduler threads, serving bounds, live tuning snapshot, and serving
//!   numerics.
//! - [`ExecutionPlane`]: local GPU workers, worker-group route, weight binding, and Storage Server
//!   session (splitting worker teardown from deferred storage/context teardown via
//!   [`StorageTeardown`]).
//! - [`PeerLinks`]: multi-host cluster peer links, peer module staging, sanitizer member, peer
//!   host storage client, and liveness.
//! - [`EpochTransition`]: epoch-update transition state (region sharing, predecessor relist,
//!   transfer session, overlapped early sanitizer).
//! - [`Observability`]: probes, GPU range markers, CUPTI counters/streams/kernel records, and NVTX
//!   switch.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;

use anyhow::{Context as _, Result};
use arc_swap::ArcSwap;
use crossbeam_channel::{Receiver, Sender};
use proto::config::{EngineConfig, Tuning};

use crate::batch::{Generations, Numerics};
use crate::executor::Route;
use crate::executor::peers::{Liveness, Remote};
use crate::executor::upstream::Upstream;
use crate::process::sanitizer::SanitizerMember;
use crate::process::topology::binding::WeightBinding;
use crate::process::topology::shapes::Bounds;
use crate::process::updates::{epoch, generation};
use crate::profiling::counters::Counters;
use crate::scheduler::{Message, Output};
use crate::storage::client::StorageClient;
use crate::worker::Worker;
use platform::Background;

/// One scheduler of an [`Engine`](super::Engine) and how the control thread reaches it.
pub(crate) struct SchedulerThread {
    /// The scheduler's one channel in.
    pub(crate) inbox: Sender<Message>,
    /// The scheduler's one channel out.
    pub(crate) outputs: Receiver<Output>,
    /// The thread the scheduler runs on until it stops.
    pub(crate) thread: JoinHandle<()>,
}

/// Scheduler threads, generation bounds, live tuning snapshot, and serving numerics.
pub(crate) struct SchedulerPlane {
    /// One per data-parallel rank, in the order of the session's schedulers.
    pub(crate) threads: Vec<SchedulerThread>,
    /// Serving generation bounds (limits, capacities, ceilings, and scheduling graph limits).
    pub(crate) bounds: Bounds,
    /// The step values every scheduler reads from its next step on, which a `Tune` replaces.
    pub(crate) tuning: Arc<ArcSwap<Tuning>>,
    /// The requests every scheduler runs at once as it started: the deployment's
    /// `max_running_requests`, within the slots the groups' ranks hold.
    pub(crate) max_running_requests: usize,
    /// The generation batches are assembled for, which the schedulers read and a switch moves.
    pub(crate) served: Arc<Generations>,
    /// What the serving generation's kernels compute with, which every scheduler binds its keys
    /// to (`Message::Numerics`): another generation's from its commit on. A peer, which runs no
    /// scheduler, holds its own computation of them.
    pub(crate) numerics: Numerics,
    /// Storage Server TCP endpoint serving this epoch for cross-host streaming follow, if any.
    pub(crate) storage_endpoint: Option<String>,
}

impl SchedulerPlane {
    /// Each scheduler's inbox, in the order of the session's schedulers.
    pub(crate) fn inboxes(&self) -> Vec<Sender<Message>> {
        self.threads
            .iter()
            .map(|scheduler| scheduler.inbox.clone())
            .collect()
    }

    /// Populates `buf` with each scheduler's output receiver in order, reusing `buf`'s allocation.
    pub(crate) fn fill_outputs(&self, buf: &mut Vec<Receiver<Output>>) {
        buf.extend(
            self.threads
                .iter()
                .map(|scheduler| scheduler.outputs.clone()),
        );
    }

    /// Sends `Message::Shutdown` to every scheduler, drains remaining outputs into `forward`, and
    /// joins every scheduler thread.
    pub(crate) fn close(self, forward: &mut impl FnMut(usize, Output)) -> Result<()> {
        let mut result: Result<()> = Ok(());
        // A scheduler holds a sender to its own channel through its executor's waiters, so its
        // loop ends at `Shutdown`, not when this side's sender goes.
        for scheduler in &self.threads {
            let _ = scheduler.inbox.send(Message::Shutdown);
        }
        for (index, scheduler) in self.threads.into_iter().enumerate() {
            for output in &scheduler.outputs {
                forward(index, output);
            }
            if scheduler.thread.join().is_err() {
                result = result.and(Err(anyhow::anyhow!("scheduler {index} panicked")));
            }
        }
        result
    }
}

/// Local GPU workers, worker-group route, weight binding, and Storage Server session.
pub(crate) struct ExecutionPlane {
    /// The node's workers, one per rank, in rank order; empty for an engine of no rank.
    pub(crate) workers: Vec<Arc<Worker>>,
    /// The node's workers and peer links by worker group, which the schedulers' executors
    /// hand their jobs to.
    pub(crate) groups: Option<Arc<Route>>,
    /// The changes the engine makes to what its ranks hold; of no rank by default, so every
    /// operation acts on none.
    pub(crate) binding: Arc<WeightBinding>,
    /// The head of the session with the buffer pool, which grants and withdraws its segments.
    pub(crate) head: Option<StorageClient>,
    /// What ends the session with the buffer pool once the workers have stopped: the head's
    /// `Close`, or whatever stands for the buffer pool in its place.
    pub(crate) session: Box<dyn FnOnce() -> Result<()> + Send>,
}

/// Deferred storage-session and device-context teardown returned by
/// [`ExecutionPlane::close_workers`], executed only after peer links and GPU markers have dropped.
pub(crate) struct StorageTeardown {
    devices: bool,
    binding: Arc<WeightBinding>,
    head: Option<StorageClient>,
    session: Box<dyn FnOnce() -> Result<()> + Send>,
}

/// Summary returned by [`ExecutionPlane::begin_close_queues`] so shutdown detects asymmetric batch
/// cancellation when a sibling rank is still in flight inside a collective.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct CloseQueuesReport {
    /// Whether any local worker still had an active in-flight turn when queue closure began.
    pub(crate) any_in_flight: bool,
    /// Whether beginning closure cancelled at least one pending or parked batch execution turn.
    pub(crate) cancelled_execute: bool,
}

impl ExecutionPlane {
    /// Phase 1 of local queue shutdown: rejects new submissions, cancels pending/parked jobs, and
    /// atomically snapshots each worker's in-flight state while keeping idle worker threads parked
    /// inside `Queue::next()` so none can enter `Thread::retire()` / `ncclCommDestroy` before
    /// [`Self::abort_communicators`] runs.
    pub(crate) fn begin_close_queues(&self) -> CloseQueuesReport {
        let mut report = CloseQueuesReport::default();
        for worker in &self.workers {
            let closed = worker.begin_close_queue();
            report.any_in_flight |= closed.in_flight;
            report.cancelled_execute |= closed.cancelled_execute;
        }
        report
    }

    /// Phase 2 of local queue shutdown: wakes all worker threads out of `Queue::next()` so they
    /// enter `Thread::retire()` concurrently (after any required communicator aborts have run).
    pub(crate) fn finish_close_queues(&self) {
        for worker in &self.workers {
            worker.finish_close_queue();
        }
    }

    /// Aborts every NCCL communicator owned by this epoch's workers locally (`ncclCommAbort`)
    /// before joining worker threads, unblocking any rank stuck inside a collective with a lost
    /// or unresponsive peer.
    pub(crate) fn abort_communicators(&self, background: &Background) {
        for worker in &self.workers {
            worker.abort_communicators(background);
        }
    }

    /// Aborts every bound rank's `StorageClient` transport so background jobs parked on Storage
    /// Server allocations unwind before background threads join and [`Self::join_workers`] asserts
    /// unique ownership of every [`Worker`] and [`WeightBinding`].
    pub(crate) fn abort_rank_storage(&self) {
        self.binding.abort_rank_storage();
    }

    /// Drops the executor route, takes unique ownership of every worker via [`Arc::into_inner`],
    /// joins every worker thread, and returns `(worker_result, storage_teardown)` so peer links
    /// and GPU markers can close before the storage session and CUDA primary contexts are flushed
    /// or reset.
    ///
    /// Callers must stop all other [`Route`] and [`Worker`] holders (schedulers on the leader,
    /// [`Upstream`] on a peer, and all control-thread background jobs and trial bucket switchers)
    /// before invoking this method so [`ExecutionPlane`] is the sole strong owner of every
    /// [`Worker`].
    pub(crate) fn join_workers(self) -> (Result<()>, StorageTeardown) {
        let Self {
            workers,
            groups,
            binding,
            head,
            session,
        } = self;
        let mut result: Result<()> = Ok(());
        // A worker's thread holds its runners, and an expert union's runners reach the other
        // members' workers: every queue closes before any worker is joined.
        let devices = workers.iter().any(|worker| worker.device().is_some());
        for worker in &workers {
            worker.close_queue();
        }
        drop(groups);
        for worker in workers {
            let refs = Arc::strong_count(&worker);
            match Arc::into_inner(worker) {
                Some(worker) => {
                    if let Err(error) = worker.close() {
                        result = result.and(Err(error.into()));
                    }
                }
                None => {
                    tracing::error!(
                        strong_refs = refs,
                        "a worker is still strongly held after upstream and schedulers stopped; \
                         unique worker ownership invariant violated"
                    );
                    result = result.and(Err(anyhow::anyhow!(
                        "a worker could not be joined because {refs} strong references remained"
                    )));
                }
            }
        }
        (
            result,
            StorageTeardown {
                devices,
                binding,
                head,
                session,
            },
        )
    }
}

impl StorageTeardown {
    /// Releases weight bindings, flushes or discards deferred CUDA unmaps, closes the Storage
    /// Server session, and resets primary contexts on standalone (non-hosted) engines.
    pub(crate) fn finish(
        self,
        background: &Background,
        streams_released: bool,
        peer_hosts: Option<StorageClient>,
    ) -> Result<()> {
        let Self {
            devices,
            binding,
            head,
            session,
        } = self;
        let mut result: Result<()> = Ok(());
        // When running under a resident `Process` (an explicit `DeviceRuntime` bound to the
        // epoch's storage clients), sibling epochs may still own active device streams and pooled
        // slabs on the shared `DeviceRuntime`, so only standalone (non-hosted) engines enter
        // `begin_discard` or `PrimaryContext::reset_all` here. Under a resident `Process`, final
        // runtime shutdown and `reset_devices_on_exit` occur strictly when the last active epoch
        // exits.
        let hosted = head
            .as_ref()
            .is_some_and(|client| client.runtime().is_some())
            || peer_hosts
                .as_ref()
                .is_some_and(|client| client.runtime().is_some())
            || binding.has_runtime();
        if devices && !hosted {
            platform::reclaim::begin_discard();
        }
        // The weight binding holds the owners of every rank's device storage; a peer's
        // operations thread held it until its link closed.
        let binding_refs = Arc::strong_count(&binding);
        let binding_released = Arc::into_inner(binding).is_some();
        let released = binding_released && streams_released;
        // Under a resident `Process`, flush deferred CUDA unmaps (`WeightStore`, `KvStorage`,
        // `GraphPool`) synchronously before returning `Stopped` so retired GPU pages and Storage
        // Server reservations leave the device deterministically before the next epoch starts.
        if devices && hosted {
            let _ = platform::reclaim::flush(background);
        }

        result = result.and(session().context("ending the session with the buffer pool"));
        drop((head, peer_hosts));

        if devices && released && !hosted {
            // SAFETY: the engine's workers are joined and the owners of their devices' storage
            // released above; the main process makes no use of a device after its engine's close,
            // which is its last step, and no other thread of it issues on one.
            let reset = unsafe { platform::PrimaryContext::reset_all() };
            result = result.and(reset.map(drop).context("resetting the devices' contexts"));
        } else if devices && !released {
            tracing::warn!(
                hosted,
                binding_released,
                binding_refs,
                streams_released,
                "the weight binding or a stream is still held after the engine closed"
            );
        }
        result
    }
}

/// Multi-host cluster peer links, peer module staging, sanitizer member, and liveness.
pub(crate) struct PeerLinks {
    /// On a peer, its local Storage Server head connection (`open_hosts`), watched for
    /// unsolicited `Event::Reclaim` / `Event::LiftReclaim` signals on this host's GPUs.
    pub(crate) peer_hosts: Option<StorageClient>,
    /// On the scheduler node, the links to the epoch's other main processes.
    pub(crate) remotes: Vec<Arc<Remote>>,
    /// On a peer, its link to the scheduler node.
    pub(crate) upstream: Option<Upstream>,
    /// On a peer, synchronizes staged module loads with the scheduler node's batch boundary so
    /// `cuLibraryLoadData` / `cuKernelGetFunction` never run concurrently with active collectives.
    pub(crate) peer_modules: Option<Arc<generation::PeerModules>>,
    /// On a peer, its member of the scheduler node's sanitizer, which ends with the engine
    /// (`crate::process::sanitizer::SanitizerMember`).
    pub(crate) sanitizer_member: Option<Arc<SanitizerMember>>,
    /// Whether every peer link still serves, which ends the process when one is lost.
    pub(crate) liveness: Option<Arc<Liveness>>,
}

impl PeerLinks {
    /// Empty peer links for a single-host standalone engine.
    pub(crate) fn standalone() -> Self {
        Self {
            peer_hosts: None,
            remotes: Vec::new(),
            upstream: None,
            peer_modules: None,
            sanitizer_member: None,
            liveness: None,
        }
    }

    /// Whether this engine has no cross-host peer links (neither leader remotes nor peer upstream).
    pub(crate) fn is_standalone(&self) -> bool {
        self.remotes.is_empty() && self.upstream.is_none()
    }

    /// Ends and reaps any peer sanitizer member process before local workers close.
    pub(crate) fn close_sanitizer(&mut self) {
        if let Some(member) = self.sanitizer_member.take() {
            member.close();
        }
    }

    /// Phase 1 of two-phase orderly shutdown: notifies every peer in parallel to stop accepting
    /// new batches (`MainProcessRequest::Close`) and waits for every peer's Phase-1
    /// acknowledgement (`MainProcessResponse::CloseAck` or prior orderly `Closing`), bounded by
    /// `worker_config.join_timeout`.
    ///
    /// Returns `true` when any peer was lost abruptly or failed to acknowledge Phase 1 within the
    /// bound (signaling that local shutdown must abort communicators before joining workers).
    pub(crate) fn begin_close(&self) -> bool {
        let mut any_lost =
            self.liveness.as_ref().is_some_and(|liveness| {
                liveness.lost().is_some() && !liveness.peer_closed_in_order()
            }) || self.upstream.as_ref().is_some_and(Upstream::link_lost);
        if self.remotes.is_empty() {
            return any_lost;
        }
        let close_timeout = self
            .liveness
            .as_ref()
            .map_or(std::time::Duration::ZERO, |liveness| {
                liveness.close_timeout()
            });
        // Send Phase-1 `Close` to every peer first so all peers stop accepting batches and start
        // Phase-2 teardown concurrently.
        for remote in &self.remotes {
            remote.end_epoch(close_timeout);
        }
        for remote in &self.remotes {
            if remote.wait_close_ack() == crate::executor::peers::PeerCloseAck::Lost {
                any_lost = true;
            }
        }
        any_lost
    }

    /// Whether a peer sent an early orderly [`MainProcessResponse::Closing`] before the scheduler
    /// node closed its links (e.g. a lone peer `SIGTERM` while the leader was still serving).
    pub(crate) fn peer_closed_early(&self) -> bool {
        self.liveness
            .as_ref()
            .is_some_and(|liveness| liveness.peer_closed_in_order())
    }

    /// Whether this peer entered shutdown without receiving [`MainProcessRequest::Close`] from the
    /// scheduler node (e.g. peer-side `StopEpoch` or `SIGTERM` while a batch may be in flight).
    pub(crate) fn unrequested_peer_close(&self) -> bool {
        self.upstream.is_some()
            && !self
                .liveness
                .as_ref()
                .is_some_and(|liveness| liveness.closed())
    }

    /// Stops peer-side module staging and the [`Upstream`] link thread (without yet joining
    /// responder threads) and returns whether the upstream socket broke abruptly.
    pub(crate) fn stop_upstream_link(&self) -> bool {
        if let Some(peer_modules) = &self.peer_modules {
            peer_modules.close("the peer engine stopped its upstream link");
        }
        if let Some(upstream) = &self.upstream {
            upstream.stop_link();
            return upstream.link_lost();
        }
        false
    }

    /// Joins [`Upstream`] responder and operations threads after any needed communicator abort so
    /// `Upstream` releases every `Arc<Route>` and `Operate` closure while keeping the leader's
    /// held TCP connection open until Step 9 (`drop(upstream)`).
    pub(crate) fn join_upstream_responders(&self) {
        if let Some(upstream) = &self.upstream {
            upstream.join_responders();
        }
    }

    /// Finishes waiting for every peer's Phase-2 socket close, drops
    /// `remotes`/`liveness`/`peer_modules`, and returns `(peer_hosts, upstream)` so `peer_hosts`
    /// drops with the storage session and `upstream` closes strictly last.
    pub(crate) fn finish_close(self) -> (Option<StorageClient>, Option<Upstream>) {
        let Self {
            peer_hosts,
            remotes,
            upstream,
            peer_modules,
            sanitizer_member,
            liveness,
        } = self;
        if let Some(member) = sanitizer_member {
            member.close();
        }
        for remote in &remotes {
            remote.close();
        }
        if let Some(peer_modules) = &peer_modules {
            peer_modules.close("the peer engine closed");
        }
        if let Some(upstream) = &upstream {
            upstream.close();
        }
        drop((remotes, liveness, peer_modules));
        (peer_hosts, upstream)
    }
}

/// Epoch-update transition state shared with the predecessor during startup and promotion.
pub(crate) struct EpochTransition {
    /// On the scheduler node, whether the device regions the start opened map segments another
    /// epoch created (`Parked.shares_regions`). `None` on a peer or video deployments.
    pub(crate) shares_regions: Option<bool>,
    /// On the scheduler node of an epoch update's target, the predecessor epoch whose retirement
    /// triggers a catalogue relist (`Message::Relist`). `None` for every other start and on a peer.
    pub(crate) relist_predecessor: Option<u64>,
    /// On the scheduler node of an epoch update's target, the transfer session it holds from its
    /// start until its predecessor's storage is retired (`epoch::Transfers`).
    pub(crate) transfers: Arc<Mutex<Option<epoch::Transfers>>>,
    /// On single-host epoch update targets, the on-demand sanitizer handle and its precomputed
    /// cross-epoch [`crate::process::sanitizer::Succession`] overlapped with warmup.
    pub(crate) early_sanitizer: Option<(
        Arc<crate::process::sanitizer::Sanitizer>,
        crate::process::sanitizer::Succession,
    )>,
}

impl EpochTransition {
    /// Empty transition state for cold starts, peers, and tests.
    pub(crate) fn none() -> Self {
        Self {
            shares_regions: None,
            relist_predecessor: None,
            transfers: Arc::new(Mutex::new(None)),
            early_sanitizer: None,
        }
    }

    /// Closes any unconsumed overlapped early sanitizer handle.
    pub(crate) fn close(self) {
        if let Some((sanitizer, _)) = self.early_sanitizer {
            sanitizer.close();
        }
    }
}

/// Epoch-owned probes, GPU range markers, CUPTI counters/kernel records, and NVTX range switch.
pub(crate) struct Observability {
    /// CUPTI's always-on counters of the ranks' streams and of the threads that wait for the
    /// devices, for as long as the engine serves.
    pub(crate) counters: Arc<Mutex<Option<Counters>>>,
    /// The streams the counters record, by the name they state (`device`, `copy`).
    pub(crate) streams: Arc<Vec<(&'static str, platform::Stream)>>,
    /// Epoch-owned probe runtime for host and device probes.
    pub(crate) probing: Option<Arc<crate::probes::Probing>>,
    /// Epoch-owned GPU range-marker runtime.
    pub(crate) markers: Option<Arc<crate::profiling::markers::Markers>>,
    /// Epoch-owned CUPTI kernel-records controller updated on `Tune`.
    pub(crate) kernel_records: Arc<crate::profiling::kernel_records::KernelRecords>,
    /// Epoch-owned NVTX range switch read by workers and updated on `Tune`.
    pub(crate) nvtx_ranges: Arc<AtomicBool>,
    /// Shared-memory lock-free atomic counter pages mirrored by each scheduler thread (in
    /// scheduler index order; empty for peers or when `memfd_create` is unavailable).
    pub(crate) live_pages: Vec<Arc<service::AtomicPage>>,
}

impl Observability {
    /// Initializes observability state from `config` and an optional probe runtime.
    pub(crate) fn for_config(
        config: &EngineConfig,
        probing: Option<Arc<crate::probes::Probing>>,
    ) -> Self {
        Self {
            counters: Arc::new(Mutex::new(None)),
            streams: Arc::new(Vec::new()),
            probing,
            markers: None,
            kernel_records: Arc::new(crate::profiling::kernel_records::KernelRecords::new()),
            nvtx_ranges: Arc::new(AtomicBool::new(config.profiling.nvtx_ranges)),
            live_pages: Vec::new(),
        }
    }

    /// Applies a live `Tuning` snapshot to the epoch's NVTX and CUPTI kernel-record switches.
    pub(crate) fn apply_tuning(&self, tuning: &Tuning) {
        self.nvtx_ranges
            .store(tuning.nvtx_ranges, Ordering::Release);
        self.kernel_records.set(tuning.kernel_records.as_deref());
    }

    /// Stops CUPTI counters and drops the engine's recorded stream handles before workers close,
    /// returning `(streams_released, markers)` so GPU markers can drop after workers join.
    pub(crate) fn stop_counters(self) -> (bool, Option<Arc<crate::profiling::markers::Markers>>) {
        let Self {
            counters,
            streams,
            markers,
            probing: _,
            kernel_records: _,
            nvtx_ranges: _,
            live_pages: _,
        } = self;
        // The counters record the streams the workers issue on, and stop before they close. The
        // engine's handles of those streams go with them: each stream is destroyed with its last
        // handle, the rank's that issues on it, which the worker's close ends below.
        drop(service::lock(&counters).take());
        let streams_released = Arc::into_inner(streams).is_some();
        (streams_released, markers)
    }
}
