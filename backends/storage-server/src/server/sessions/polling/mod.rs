//! The buffer pool's thread: it serves every session's queue pairs.
//!
//! The buffer pools of the host's deployments, one per deployment, live on
//! one thread of their own, which serves their queue pairs.
//! The thread reads the submission queues
//! and the `completed` registers in shared memory and turns while any of
//! them gave it something; once a turn found nothing it sleeps on the
//! doorbells of its queue pairs (`storage::queue`), the wake of the main
//! loop's work and the earliest task deadline, having declared on each queue
//! pair that it waits for requests and `completed` words (and for room in
//! the completion queue while completions wait for it). An engine's step
//! therefore makes a system call for the thread only when the thread sleeps,
//! and the thread makes one for a scheduler only when that scheduler sleeps.
//! It moves no bytes and waits on nothing inside a handler.
//!
//! A buffer pool holds its blocks by `Rc` and is not `Send`: it is made,
//! used and dropped on this thread. The server's main loop (one `poll(2)`
//! thread) and this thread exchange closures, each run on the other's
//! thread with the other's state:
//!
//! - The main loop sends work ([`Thread::send`]) and waits for the result
//!   of what it responds to a client with at once ([`Thread::call`]): a session
//!   opened or closed, an engine found gone, a task's progress and end, a
//!   peer's holds, the pools' listing, and at a handover of the server the
//!   snapshot and the boundary. The thread takes work at the start of each turn, and
//!   a send fires the thread's wake, which ends its sleep.
//! - The thread sends notices ([`Thread::notices`]): a task to start, with
//!   what it copies, and a task to stop. A notice wakes the main loop
//!   through a pipe in its poll set; a task runs on a child process, which
//!   the main loop owns. The helpers that talk to other hosts' Storage
//!   Servers for a task send their notices the same way ([`Notifier`]).
//!
//! Each turn, for each deployment, the pool and its turn backend run as a machine and
//! its backend (`hlse_core::machine::run`): the backend reads each group's `completed`
//! register and gives the pool its value; takes the requests of each submission queue in order
//! (a record that cannot be read is responded to `Refused { cause: Request }` where its number
//! can be read, and dropped otherwise), each request that gives up blocks followed by a
//! `completed` word the pool holds, given again; tells the pool the host's monotonic clock; and
//! carries out every output the pool gives after each input: a completion is written to its
//! queue pair, one that finds no room staying pending in order (the scheduler keeps room for
//! everything outstanding, so that is the engine's fault and never a reason to wait), and the
//! tasks to start and to stop are sent once the turn ends.
//!
//! A block whose last reference a request drops (a `Detach`, a `Release` or an `Evict` of a block
//! no batch reads any more) gives its pages to the ledger of its arena, which returns their bytes
//! at its next `Advance` (`hlse_core::buffer_pool`). That `Advance` is a word the pool holds,
//! given again right after the request: a group whose last batch completed before the request
//! moves its word no more, and what follows the request would otherwise find the bytes held
//! until a batch completes: the next request of an arena one request fills waits for a batch
//! only its own placement can start, and a drain's shrink of the arena keeps them.
//!
//! The pool's questions to a queue pair's allocator and the moves it asks for leave as tokens:
//! each is written to its queue pair as a completion under request number 0 (`Completion::Upcall`,
//! `Completion::Move`) and held until the scheduler's reply (`Request::Reply`, `Request::Moved`)
//! consumes it into the pool's input. A reply that names nothing held for its queue pair is
//! dropped and counted with the values the pools' ledgers refused. Places an allocator learns are
//! free are written the same way (`Completion::Freed`). A session that closes leaves its
//! questions unanswered and ends its moves unfinished. A completion longer than a ring holds is
//! responded to with `Refused { cause: Request }`: only a `List` of a cache too large for the
//! ring comes to that, and it changed nothing. A queue pair whose indices the engine broke is
//! served no more.
//!
//! A two-process handover of the server carries the thread's pools to the successor while they
//! serve (`crate::buffer_pool::log`): the thread snapshots each pool and, from then on, sends the
//! inputs it acted on in batches as it goes idle ([`Pools::snapshot`]); the successor's thread
//! restores and replays them as they arrive ([`Pools::restore`], [`Pools::replay`]). The boundary
//! is placed in one call from the main loop once no task of any pool is outstanding
//! ([`Pools::boundary`]): the thread delivers its pools' completions, closes their logs and stops
//! serving, without a turn between the check and the stop. The successor replays the last
//! records, opens the queue pairs and serves from the indices the predecessor published
//! ([`Pools::take_over`]); requests submitted meanwhile wait in the rings. A successor that
//! refuses the boundary leaves the pools to the predecessor, whose thread serves them again
//! ([`Pools::resume_serving`]).

mod deployment;

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::io;
use std::os::fd::{AsFd, BorrowedFd, OwnedFd};
use std::path::PathBuf;
use std::sync::{Arc, mpsc};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use service::{Wake, Waker};
use storage::protocol::{BufferPoolListing, ErrorKind, RetainedWeights, Segment};
use storage::runtime::{Open, Opened, OwnerId, RequestId};

pub(in crate::server) use self::deployment::Boundary;
use self::deployment::Deployment;
use crate::buffer_pool::log::Held;
use crate::buffer_pool::{BufferPool, ClientId, LentBlocks, QueueId, Reserved, Revoke};
use crate::server::holders::Holders;
use crate::timer::monotonic;

pub(in crate::server) use self::deployment::Grant;
pub(super) use self::deployment::{Copy, HostPart, Notice, Transferred};
use crate::server::succession::{Message, Outbox};

/// Notices from off-main-loop cross-host helpers carrying stop-evidence metadata without modifying
/// the buffer-pool thread's own [`Notice`] enum.
pub(in crate::server::sessions) enum HelperNotice {
    /// One or more remote transfer or connector parts lost their connection or reported
    /// `TaskStatus::Lost`, carrying the remote part identities required to probe peer stop proof.
    PartsLost {
        number: u64,
        parts: Vec<super::LostRemotePart>,
    },
    /// A quarantine stop-proof probe completed for `(deployment, task)`, listing every submission
    /// token whose peer explicitly confirmed `Response::TaskStopped { stopped: true }`.
    QuarantineProbed {
        deployment: String,
        task: (QueueId, RequestId),
        confirmed: Vec<[u8; 16]>,
    },
}

/// Unified notice delivered to [`super::Sessions::prepare_notice`] from either the buffer-pool
/// thread or an off-main-loop cross-host helper.
pub(in crate::server::sessions) enum SessionNotice {
    Pool(Notice),
    Helper(HelperNotice),
}

/// Work the main loop sends the thread, run with the thread's state, tagged with the call-site
/// location for slow-job attribution.
pub(super) type Work = (
    &'static std::panic::Location<'static>,
    Box<dyn FnOnce(&mut Pools) + Send>,
);

/// What sends the main loop notices and wakes it: the buffer pool's
/// thread, and the helpers that talk to other hosts for its tasks.
#[derive(Clone)]
pub(in crate::server) struct Notifier {
    /// Single FIFO channel preserving strict ordering between buffer-pool notices and cross-host
    /// helper notices (`PartsLost`, `PagesMoved`, `TaskEnded`, `QuarantineProbed`).
    notices: mpsc::Sender<SessionNotice>,
    /// The write end of the main loop's wake pipe.
    wake: Arc<OwnedFd>,
}

impl Notifier {
    /// Sends the main loop a notice and wakes it.
    pub(super) fn send(&self, notice: Notice) {
        if self.notices.send(SessionNotice::Pool(notice)).is_ok() {
            let _ = rustix::io::write(&*self.wake, b"n");
        }
    }

    /// Sends the main loop a cross-host helper notice and wakes it on the shared wake pipe.
    pub(in crate::server::sessions) fn send_helper(&self, notice: HelperNotice) {
        if self.notices.send(SessionNotice::Helper(notice)).is_ok() {
            let _ = rustix::io::write(&*self.wake, b"h");
        }
    }

    /// Wakes the server's main loop `poll(2)` directly without enqueuing a notice (used when a
    /// switchover quiet-watch observes every deployment's buffer pool become quiet).
    pub(super) fn wake(&self) {
        let _ = rustix::io::write(&*self.wake, b"q");
    }

    /// Delivers the answer of a helper thread reading another host's retained weights.
    pub(in crate::server) fn peer_weights(
        &self,
        client: crate::ClientId,
        request: u64,
        result: Result<RetainedWeights, (ErrorKind, String)>,
    ) {
        self.send(Notice::PeerWeights {
            client,
            request,
            result,
        });
    }
}

/// The main loop's end of the thread.
pub(super) struct Thread {
    work: Option<mpsc::Sender<Work>>,
    /// Ends the thread's sleep once work was sent.
    awake: Wake,
    notices: mpsc::Receiver<SessionNotice>,
    /// The read end of the pipe a notice wakes the main loop through.
    wake: OwnedFd,
    notifier: Notifier,
    thread: Option<JoinHandle<()>>,
    /// The thread that plans imports' copy manifests, beside the buffer pool's thread and not on
    /// it: a manifest takes time in proportion to its import's pages, and the buffer pool's
    /// thread answers the serving engines' requests.
    planner: super::imports::Planner,
}

impl Thread {
    /// Starts the thread with no pool; a handover's successor gives it the predecessor's pools
    /// ([`Pools::restore`], [`Pools::take_over`]). `limits` is how long a transfer and a put to
    /// the remote store may take, in nanoseconds, and `maintenance_slice` bounds each turn's
    /// background maintenance and hot-flood sweep (`ServerSettings::transfer_chunk()`).
    ///
    /// # Errors
    ///
    /// Fails when the pipe or the thread cannot be made.
    pub(super) fn start(limits: (u64, u64), maintenance_slice: Duration) -> io::Result<Self> {
        use rustix::pipe::{PipeFlags, pipe_with};

        let (reader, writer) = pipe_with(PipeFlags::CLOEXEC | PipeFlags::NONBLOCK)?;
        let (work, jobs) = mpsc::channel::<Work>();
        let (notify, notices) = mpsc::channel::<SessionNotice>();
        let notifier = Notifier {
            notices: notify,
            wake: Arc::new(writer),
        };
        let thread_notifier = notifier.clone();
        let waker = Waker::new()?;
        let awake = waker.wake();
        let thread = std::thread::Builder::new()
            .name("buffer-pool".into())
            .spawn(move || {
                let pools = Pools {
                    deployments: BTreeMap::new(),
                    stopped: false,
                    carrying: None,
                    restoring: BTreeMap::new(),
                    limits,
                    maintenance_slice,
                    notifier: thread_notifier,
                    trace: None,
                    quiet_watch: None,
                    pending_cached_blocks: VecDeque::new(),
                };
                serve(&jobs, waker, pools);
            })?;
        let planner = super::imports::Planner::start(notifier.clone())?;
        Ok(Self {
            work: Some(work),
            awake,
            notices,
            wake: reader,
            notifier,
            thread: Some(thread),
            planner,
        })
    }

    /// Plans the copy manifest of the import `number` from `input` on the import planner's
    /// thread; the result arrives among the notices ([`Notice::ImportPlanned`]).
    pub(super) fn plan_import(&self, number: u64, input: super::imports::PlanInput) {
        self.planner.plan(number, input);
    }

    /// What a helper sends the main loop its notices with.
    pub(super) fn notifier(&self) -> Notifier {
        self.notifier.clone()
    }

    /// Runs `work` on the thread, at its next turn.
    #[track_caller]
    pub(super) fn send(&self, work: impl FnOnce(&mut Pools) + Send + 'static) {
        let caller = std::panic::Location::caller();
        if let Some(sender) = &self.work {
            let _ = sender.send((caller, Box::new(work)));
        }
        self.awake.wake();
    }

    /// Runs `work` on the thread at its next turn, returning an error if the thread has already
    /// ended so callers that track in-flight asynchronous replies never leak counts.
    #[track_caller]
    pub(super) fn try_send(
        &self,
        work: impl FnOnce(&mut Pools) + Send + 'static,
    ) -> io::Result<()> {
        let caller = std::panic::Location::caller();
        let Some(sender) = &self.work else {
            return Err(io::Error::other("the buffer pool's thread ended"));
        };
        sender
            .send((caller, Box::new(work)))
            .map_err(|_| io::Error::other("the buffer pool's thread ended"))?;
        self.awake.wake();
        Ok(())
    }

    /// Runs `work` on the thread and returns its result; `None` when the
    /// thread has ended. The thread responds within one of its turns.
    #[track_caller]
    pub(super) fn call<T: Send + 'static>(
        &self,
        work: impl FnOnce(&mut Pools) -> T + Send + 'static,
    ) -> io::Result<T> {
        let (sender, receiver) = mpsc::channel();
        self.send(move |pools| {
            let _ = sender.send(work(pools));
        });
        // The response's channel closes without a response only when the thread ended.
        receiver
            .recv()
            .map_err(|_| io::Error::other("the buffer pool's thread ended"))
    }

    /// The descriptor that is readable when notices wait.
    pub(super) fn wake(&self) -> BorrowedFd<'_> {
        self.wake.as_fd()
    }

    /// The notices that wait, in the order the thread and helpers sent them.
    pub(super) fn notices(&self) -> Vec<SessionNotice> {
        let mut buffer = [0_u8; 64];
        while matches!(rustix::io::read(&self.wake, &mut buffer), Ok(count) if count > 0) {}
        self.notices.try_iter().collect()
    }
}

impl Drop for Thread {
    fn drop(&mut self) {
        // The thread ends at its next turn once no work can arrive.
        self.work = None;
        self.awake.wake();
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

/// Each pool's boundary by its deployment, and every queue pair's descriptors in the order of the
/// pools and their queue pairs: what a handover's boundary takes of the pools' thread.
pub(in crate::server) type Boundaries = (Vec<(String, Boundary)>, Vec<OwnedFd>);

/// Identifies one transferred lend by deployment, lending session and lent owner.
pub(in crate::server) type TransferKey = (String, ClientId, u64);

/// The thread's loop: serves at most one main-loop job per ring turn (so bursts of concurrent
/// RPCs such as 4-GPU handover `cached_blocks` queries never starve live ring turns), turns every
/// pool, advances one `maintenance_slice`-bounded slice of any queued incremental `cached_blocks`
/// scan, and sleeps ([`Pools::sleep`]) only once no ring work, queued jobs, or incremental scans
/// remain. A thread stopped at a handover's boundary drains main-loop jobs and waits for work
/// alone.
fn serve(jobs: &mpsc::Receiver<Work>, mut waker: Waker, mut pools: Pools) {
    loop {
        let mut ran_job = false;
        loop {
            match jobs.try_recv() {
                Ok((caller, work)) => {
                    let wall_start = Instant::now();
                    let cpu_start = ::service::thread_cpu_us();
                    work(&mut pools);
                    let wall_us =
                        u64::try_from(wall_start.elapsed().as_micros()).unwrap_or(u64::MAX);
                    if wall_us >= ::service::loop_stall_threshold_us() {
                        let cpu_us = ::service::thread_cpu_us().saturating_sub(cpu_start);
                        ::service::warn_slow_loop(
                            "storage-server",
                            "buffer_pool.job",
                            wall_us,
                            cpu_us,
                            format_args!("caller={caller} deployments={}", pools.deployments.len()),
                        );
                    }
                    ran_job = true;
                    // Interleave every main-loop job with a live `pools.turn()` while serving so
                    // back-to-back control RPCs cannot starve hot `Grow`/`Commit`/`Release` rings.
                    if !pools.stopped {
                        break;
                    }
                }
                Err(mpsc::TryRecvError::Empty) => break,
                Err(mpsc::TryRecvError::Disconnected) => return,
            }
        }
        if pools.stopped {
            let mut descriptors = [waker.poll_fd()];
            let _ = ::service::wait_ready(&mut descriptors, None);
            waker.drain();
        } else {
            let wall_start = Instant::now();
            let cpu_start = ::service::thread_cpu_us();
            let busy = pools.turn();
            let wall_us = u64::try_from(wall_start.elapsed().as_micros()).unwrap_or(u64::MAX);
            if wall_us >= ::service::loop_stall_threshold_us() {
                let cpu_us = ::service::thread_cpu_us().saturating_sub(cpu_start);
                ::service::warn_slow_loop(
                    "storage-server",
                    "buffer_pool.turn",
                    wall_us,
                    cpu_us,
                    format_args!("deployments={} busy={busy}", pools.deployments.len()),
                );
            }
            let cached_busy = pools.step_cached_blocks();
            if !busy && !ran_job && !cached_busy {
                pools.sleep(&mut waker);
            }
        }
    }
}

/// A handover that carries the pools to a successor: where their images and logs go, the image
/// format the successor reads, and the pools whose image has not left because that format cannot
/// state the state they are in ([`Deployment::snapshot`]). Such a pool's image leaves at the
/// first turn that finds it in a state the format states, and the boundary waits for it.
struct Carrying {
    outbox: Outbox,
    format: u32,
    waiting: BTreeSet<String>,
    /// Why an image that waited could not be made, which refuses the boundary.
    failure: Option<String>,
}

/// An in-flight `Request::CachedBlocks` tail scan advanced in `maintenance_slice`-bounded slices
/// interleaved with [`Pools::turn`].
struct PendingCachedBlocks {
    deployment: String,
    session: ClientId,
    client: super::ClientId,
    request: u64,
    cursor: storage::protocol::TailPagesCursor,
    notifier: Notifier,
}

/// The thread's state: the buffer pool of each deployment with its queue
/// pairs.
pub(super) struct Pools {
    deployments: BTreeMap<String, Deployment>,
    /// The boundary of a handover was placed: the thread turns no more, so it makes no ring
    /// operation the successor does not see.
    stopped: bool,
    /// The handover that carries the pools to a successor, while one does.
    carrying: Option<Carrying>,
    /// In a handover's successor, each pool restored from the predecessor's snapshot and
    /// replayed up to the last batch of its log, with what the thread holds between its inputs.
    restoring: BTreeMap<String, (BufferPool, Held)>,
    /// How long a transfer and a put to the remote store may take.
    limits: (u64, u64),
    /// Configured sub-step time budget (`ServerSettings::transfer_chunk()`) bounding each
    /// deployment turn's maintenance sweep.
    maintenance_slice: Duration,
    notifier: Notifier,
    /// The directory of the pools' traces, while the server records them.
    trace: Option<PathBuf>,
    /// One-shot switchover quiet watch armed when [`Self::boundary`] returns `Ok(None)` because a
    /// deployment still has active work or maintenance: once every deployment becomes quiet under
    /// this quarantine set, [`Self::turn`] clears the watch and wakes the main loop's `poll(2)`
    /// via `notifier.wake()`.
    quiet_watch: Option<BTreeSet<(String, (QueueId, RequestId))>>,
    /// Queued incremental `cached_blocks` scans advanced in `maintenance_slice`-bounded quanta so
    /// multi-GPU handover tail queries never starve [`Self::turn`].
    pending_cached_blocks: VecDeque<PendingCachedBlocks>,
}

impl Pools {
    /// One turn over every deployment; returns whether the thread has work
    /// without sleeping.
    fn turn(&mut self) -> bool {
        let now = monotonic();
        let mut busy = false;
        let mut notices = Vec::new();
        for (deployment, hosted) in &mut self.deployments {
            let (working, sent) = hosted.turn(deployment, now);
            busy |= working;
            notices.extend(sent);
        }
        for notice in notices {
            self.notify(notice);
        }
        self.report_retired();
        self.send_waiting_images();
        if let Some(quarantined) = &self.quiet_watch
            && self.quiet(quarantined)
        {
            self.quiet_watch = None;
            self.notifier.wake();
        }
        // The logs leave in batches as the thread goes idle, so a turn that responds steps
        // sends nothing; the successor replays them as they arrive.
        if !busy {
            self.send_logs();
        }
        // A trace writes out as its buffers fill, and the rest once the thread has nothing to do,
        // so a turn that responds steps writes no more than a full buffer.
        if !busy {
            for (deployment, hosted) in &mut self.deployments {
                hosted.flush_watch(deployment);
            }
        }
        busy
    }

    /// Bounds the tasks every pool starts from now on by `limits` (`BufferPool::set_deadlines`),
    /// and updates the per-turn maintenance time slice (`ServerSettings::transfer_chunk()`).
    pub(super) fn limit(&mut self, limits: (u64, u64), maintenance_slice: Duration) {
        self.limits = limits;
        self.maintenance_slice = maintenance_slice;
        let (transfer, put) = (
            Duration::from_nanos(limits.0),
            Duration::from_nanos(limits.1),
        );
        for hosted in self.deployments.values_mut() {
            hosted.set_deadlines(transfer, put, maintenance_slice);
        }
    }

    /// From now on, records each pool's trace in `trace`; a pool's trace starts again from its
    /// image.
    pub(super) fn watch(&mut self, trace: Option<PathBuf>) {
        let mut notices = Vec::new();
        for (deployment, hosted) in &mut self.deployments {
            notices.extend(hosted.rewatch(deployment, trace.as_deref()));
        }
        for notice in notices {
            self.notify(notice);
        }
        self.trace = trace;
    }

    /// Sleeps after a turn that found nothing, until an engine publishes
    /// what the thread waits for on one of its queue pairs, the main loop
    /// sends work (`waker`), or the earliest task deadline of any pool
    /// passes.
    fn sleep(&mut self, waker: &mut Waker) {
        let armed = self.deployments.values().all(Deployment::arm_queues);

        if armed {
            let mut descriptors = vec![waker.poll_fd()];
            descriptors.extend(
                self.deployments
                    .values()
                    .flat_map(Deployment::doorbell_fds)
                    .map(::service::readable_fd),
            );
            // Until the earliest deadline; without one, until a wake or doorbell.
            let timeout = self
                .next_deadline()
                .map(|deadline| Duration::from_nanos(deadline.saturating_sub(monotonic())));
            let _ = ::service::wait_ready(&mut descriptors, timeout);
        }

        for hosted in self.deployments.values() {
            hosted.disarm_and_drain();
        }
        waker.drain();
    }

    /// The earliest deadline of a task of any pool, on the host's monotonic
    /// clock: when the next tick may stop one.
    fn next_deadline(&self) -> Option<u64> {
        self.deployments
            .values()
            .filter_map(Deployment::next_deadline)
            .min()
    }

    /// Sends the main loop a notice and wakes it.
    fn notify(&self, notice: Notice) {
        self.notifier.send(notice);
    }

    /// See [`Deployment::grant`], for the region `region` of the pool of `deployment`.
    pub(super) fn grant(
        &mut self,
        deployment: &str,
        region: &str,
        grant: Grant,
        holders: &Holders<'_>,
    ) -> Result<(), String> {
        let hosted = self
            .deployments
            .get_mut(deployment)
            .ok_or_else(|| format!("{deployment} has no buffer pool"))?;
        let notices = hosted.grant(deployment, region, grant, holders)?;
        for notice in notices {
            self.notify(notice);
        }
        Ok(())
    }

    /// See [`BufferPool::withdraw_segment`], for the region `region` of the
    /// pool of `deployment`.
    pub(super) fn withdraw(
        &mut self,
        deployment: &str,
        region: &str,
        segment: Segment,
        by_epoch: Option<u64>,
    ) -> Result<(), String> {
        let hosted = self
            .deployments
            .get_mut(deployment)
            .ok_or_else(|| format!("{deployment} has no buffer pool"))?;
        hosted.withdraw(deployment, region, segment, by_epoch)
    }

    /// See [`Deployment::segments`], for the region `region` of the pool of `deployment`.
    pub(super) fn segments(
        &self,
        deployment: &str,
        region: &str,
        caller: Option<ClientId>,
        caller_epoch: u64,
    ) -> Result<(::storage::runtime::Segments, Option<u32>, u32), String> {
        let hosted = self
            .deployments
            .get(deployment)
            .ok_or_else(|| format!("{deployment} has no buffer pool"))?;
        hosted.segments(deployment, region, caller, caller_epoch)
    }

    /// Enqueues a `Request::CachedBlocks` tail scan in O(1) so [`Self::step_cached_blocks`]
    /// resolves it across `maintenance_slice`-bounded turns interleaved with [`Self::turn`].
    pub(super) fn enqueue_cached_blocks(
        &mut self,
        deployment: String,
        session: ClientId,
        (client, request): (super::ClientId, u64),
        pages: storage::protocol::TailPages,
        notifier: Notifier,
    ) {
        if !self.deployments.contains_key(&deployment) {
            notifier.send(Notice::PoolReply {
                client,
                request,
                response: storage::protocol::Response::Error {
                    kind: ErrorKind::Invalid,
                    message: format!("{deployment} has no buffer pool"),
                },
            });
            return;
        }
        self.pending_cached_blocks.push_back(PendingCachedBlocks {
            deployment,
            session,
            client,
            request,
            cursor: pages.into_cursor(),
            notifier,
        });
    }

    /// Advances queued `cached_blocks` scans within one `self.maintenance_slice` budget, replying
    /// with [`Notice::PoolReply`] as each scan finishes. Returns `true` when more scan work
    /// remains for the next turn.
    fn step_cached_blocks(&mut self) -> bool {
        if self.pending_cached_blocks.is_empty() {
            return false;
        }
        let slice = self.maintenance_slice;
        let deadline = Instant::now() + slice;
        let mut quantum: usize = 1;
        while let Some(front) = self.pending_cached_blocks.front_mut() {
            let Some(hosted) = self.deployments.get(&front.deployment) else {
                if let Some(missing) = self.pending_cached_blocks.pop_front() {
                    missing.notifier.send(Notice::PoolReply {
                        client: missing.client,
                        request: missing.request,
                        response: storage::protocol::Response::Error {
                            kind: ErrorKind::Invalid,
                            message: format!("{} has no buffer pool", missing.deployment),
                        },
                    });
                }
                quantum = 1;
                if slice.is_zero() || Instant::now() >= deadline {
                    break;
                }
                continue;
            };
            let step_start = Instant::now();
            let done = hosted.step_cached_blocks(front.session, &mut front.cursor, quantum);
            let step_elapsed = step_start.elapsed();
            if done && let Some(finished) = self.pending_cached_blocks.pop_front() {
                finished.notifier.send(Notice::PoolReply {
                    client: finished.client,
                    request: finished.request,
                    response: storage::protocol::Response::Cached {
                        blocks: finished.cursor.finish(),
                    },
                });
            }
            let now = Instant::now();
            if slice.is_zero() || now >= deadline {
                break;
            }
            quantum = deployment::next_maintenance_quantum(
                quantum,
                step_elapsed,
                deadline.saturating_duration_since(now),
                done,
            );
        }
        !self.pending_cached_blocks.is_empty()
    }

    /// See [`Deployment::reclaim`], for the pool of `deployment`.
    pub(super) fn reclaim(&mut self, deployment: &str, holders: &Holders<'_>) {
        if let Some(hosted) = self.deployments.get_mut(deployment) {
            hosted.reclaim(deployment, holders);
        }
    }

    /// Opens an engine's session with the pool of `deployment`
    /// ([`BufferPool::admit`]), one of the sessions its epoch may have
    /// (an engine and its standby each open one), and a queue pair per
    /// scheduler, whose registers hold the `completed` word of each of its
    /// groups, in the order the scheduler lists them. Returns the session's number in the pool, the
    /// response and the queue pairs' descriptors (`storage::QueueDescriptors`), in
    /// order.
    ///
    /// # Errors
    ///
    /// Refuses, opening nothing, a layout the pool refuses, or queue pairs
    /// that cannot be made.
    pub(super) fn open(
        &mut self,
        deployment: &str,
        open: &Open,
    ) -> Result<(ClientId, Opened, Vec<OwnedFd>), String> {
        let (limits, slice, trace) = (self.limits, self.maintenance_slice, self.trace.as_deref());
        let created = !self.deployments.contains_key(deployment);
        let hosted = self
            .deployments
            .entry(deployment.to_owned())
            .or_insert_with(|| Deployment::new(deployment, limits, slice, trace));
        let opened = hosted.open(deployment, open)?;
        // A pool made while a handover carries the pools leaves as a snapshot of its own, from
        // which its log goes on.
        if created && let Some(carrying) = &mut self.carrying {
            carrying.waiting.insert(deployment.to_owned());
            self.send_waiting_images();
        }
        Ok(opened)
    }

    /// Ends the session `client` of the pool of `deployment` and drops its
    /// queue pairs ([`BufferPool::end`]). Returns whether it was open.
    pub(super) fn close(&mut self, deployment: &str, client: ClientId) -> bool {
        let Some((closed, notices)) = self
            .deployments
            .get_mut(deployment)
            .map(|hosted| hosted.close(deployment, client))
        else {
            return false;
        };
        for notice in notices {
            self.notify(notice);
        }
        closed
    }

    /// Transfers to the session of epoch `to` of `deployment` every lend of the session of epoch
    /// `from` that lies in host memory as a whole and that nothing reads yet
    /// ([`BufferPool::transfer_lend`]). Returns the lends transferred, as each stood before its
    /// transfer.
    pub(super) fn transfer_host_lends(
        &mut self,
        deployment: &str,
        from: u64,
        to: u64,
    ) -> Vec<Transferred> {
        self.deployments
            .get_mut(deployment)
            .map_or_else(Vec::new, |hosted| {
                hosted.transfer_host_lends(deployment, from, to)
            })
    }

    /// Retires the host region `region` of `deployment`'s pool, which no session names
    /// ([`BufferPool::retire_region`]): returns whether it is retired now, so that its memory may
    /// be released. One whose blocks are still held is reported by
    /// [`Notice::HostRegionRetired`] once nothing holds them, unless a session names it before.
    /// A region the pool does not name holds nothing: it is retired.
    pub(super) fn retire_region(&mut self, deployment: &str, region: &str) -> bool {
        let Some((retired, notices)) = self
            .deployments
            .get_mut(deployment)
            .map(|hosted| hosted.retire_region(deployment, region))
        else {
            return true;
        };
        for notice in notices {
            self.notify(notice);
        }
        retired
    }

    /// Attaches a temporary switch host region to open session `client` in `deployment`'s pool,
    /// returning `(region_number, active_units, pool_limit_units)`.
    pub(super) fn attach_host(
        &mut self,
        deployment: &str,
        client: ClientId,
        attach: &storage::runtime::HostAttachment,
    ) -> Result<(u8, u32, u32), String> {
        let Some(hosted) = self.deployments.get_mut(deployment) else {
            return Err(format!("deployment {deployment} has no open buffer pool"));
        };
        let (attached, notices) = hosted.attach_host(deployment, client, attach)?;
        for notice in notices {
            self.notify(notice);
        }
        Ok(attached)
    }

    /// Reserves `units` free units of host region `region` for open session `client` in
    /// `deployment`'s pool, growing the region by at most `grow` units for it
    /// ([`Hosted::reserve_host`]): the pool's answer and the region's active units after it.
    pub(super) fn reserve_host(
        &mut self,
        deployment: &str,
        client: ClientId,
        region: &str,
        (units, grow): (u32, u32),
    ) -> Result<(Reserved, u32), String> {
        let Some(hosted) = self.deployments.get_mut(deployment) else {
            return Err(format!("deployment {deployment} has no open buffer pool"));
        };
        let (reserved, notices) = hosted.reserve_host(deployment, client, region, (units, grow))?;
        for notice in notices {
            self.notify(notice);
        }
        Ok(reserved)
    }

    /// Ends reservation `reservation` of open session `client` in `deployment`'s pool, returning
    /// the units it still held.
    pub(super) fn end_reservation(
        &mut self,
        deployment: &str,
        client: ClientId,
        reservation: u64,
    ) -> Option<u32> {
        let (left, notices) =
            self.deployments
                .get_mut(deployment)?
                .end_reservation(deployment, client, reservation);
        for notice in notices {
            self.notify(notice);
        }
        left
    }

    /// Detaches host region `region` from open session `client` in `deployment`'s pool.
    /// Returns `(retired, unnamed)`.
    pub(super) fn detach_host(
        &mut self,
        deployment: &str,
        client: ClientId,
        region: &str,
    ) -> (bool, bool) {
        let Some((detached, notices)) = self
            .deployments
            .get_mut(deployment)
            .map(|hosted| hosted.detach_host(deployment, client, region))
        else {
            return (true, true);
        };
        for notice in notices {
            self.notify(notice);
        }
        detached
    }

    /// Reports, as [`Notice::HostRegionRetired`], each retiring host region that is retired: its
    /// pool states it retired, or numbers no region of its name, which only a retired region's
    /// number taken by another region leaves.
    fn report_retired(&mut self) {
        let mut retired = Vec::new();
        for (deployment, hosted) in &mut self.deployments {
            retired.extend(hosted.take_retired(deployment));
        }
        for notice in retired {
            self.notify(notice);
        }
    }

    /// Whether the host region `region` of `deployment`'s pool is retired: as
    /// [`Self::report_retired`] finds it, and false once a session named it again.
    pub(super) fn still_retired(&self, deployment: &str, region: &str) -> bool {
        self.deployments
            .get(deployment)
            .is_none_or(|hosted| hosted.still_retired(region))
    }

    /// The updates of epochs on trial are committed synchronously
    /// ([`BufferPool::commit_update`]), delivering any emitted outputs and notices.
    pub(super) fn commit_updates(&mut self, deployment: &str, epochs: &[u64]) {
        let Some(hosted) = self.deployments.get_mut(deployment) else {
            return;
        };
        let mut notices = Vec::new();
        for &epoch in epochs {
            notices.extend(hosted.commit_update(deployment, epoch));
        }
        for notice in notices {
            self.notify(notice);
        }
    }

    /// The update of an epoch on trial is rolled back, its session closed
    /// ([`BufferPool::roll_back`]).
    pub(super) fn roll_back(&mut self, deployment: &str, epoch: u64) {
        if let Some(hosted) = self.deployments.get_mut(deployment) {
            hosted.roll_back(deployment, epoch);
        }
    }

    /// The next key of a task is done ([`BufferPool::done`]).
    pub(super) fn done(&mut self, deployment: &str, task: (QueueId, RequestId), tokens: u16) {
        if let Some(hosted) = self.deployments.get_mut(deployment) {
            hosted.done(deployment, task, tokens);
        }
    }

    /// A task ended and touches its blocks no more ([`BufferPool::ended`]), immediately delivering
    /// and flushing any resulting completions and notices.
    pub(super) fn ended(&mut self, deployment: &str, task: (QueueId, RequestId), ok: bool) {
        let Some(notices) = self
            .deployments
            .get_mut(deployment)
            .map(|hosted| hosted.ended(deployment, task, ok))
        else {
            return;
        };
        for notice in notices {
            self.notify(notice);
        }
    }

    /// The executor of a task was lost before it reported the task's end: the task failed, and
    /// keeps its blocks until its end is reported ([`BufferPool::lost`]).
    pub(super) fn lost(&mut self, deployment: &str, task: (QueueId, RequestId)) {
        if let Some(hosted) = self.deployments.get_mut(deployment) {
            hosted.lost(deployment, task);
        }
    }

    /// The peer's connection closed: each of its borrows in every pool is held by its
    /// revocation from now on, which each returned [`Revoke`] asks for, by deployment
    /// ([`BufferPool::borrower_gone`]).
    pub(super) fn peer_gone(&mut self, peer: u64) -> Vec<(String, Revoke)> {
        let mut asked = Vec::new();
        for (deployment, hosted) in &mut self.deployments {
            asked.extend(hosted.peer_gone(deployment, peer));
        }
        asked
    }

    /// The revocation `revoke` of a borrow of `deployment`'s pool is done: nothing reads the
    /// borrowed blocks any more ([`BufferPool::revoked`]).
    pub(super) fn revoked(&mut self, deployment: &str, revoke: Revoke) {
        if let Some(hosted) = self.deployments.get_mut(deployment) {
            hosted.revoked(deployment, revoke);
        }
    }

    /// The blocks of the lend of `session`'s owner `owner` in `deployment`'s pool, held for
    /// `peer` ([`BufferPool::borrow`]).
    pub(super) fn borrow(
        &mut self,
        deployment: &str,
        peer: u64,
        session: ClientId,
        owner: OwnerId,
    ) -> Option<LentBlocks> {
        self.deployments
            .get_mut(deployment)?
            .borrow(deployment, peer, session, owner)
    }

    /// Opens a single-borrow streaming follow of running owner `owner` of `session` in
    /// `deployment`'s pool for `peer` ([`BufferPool::borrow_follow`]).
    pub(super) fn borrow_follow(
        &mut self,
        deployment: &str,
        peer: u64,
        session: ClientId,
        owner: OwnerId,
    ) -> Option<LentBlocks> {
        self.deployments
            .get_mut(deployment)?
            .borrow_follow(deployment, peer, session, owner)
    }

    /// Feeds the blocks a remote lender newly committed into a cross-host follow
    /// ([`BufferPool::follow_remote_batch`]): `(class, position, positions)`.
    pub(super) fn follow_remote_batch(
        &mut self,
        deployment: &str,
        task: (QueueId, RequestId),
        positions: Vec<(u8, u32, u32)>,
    ) {
        if let Some(hosted) = self.deployments.get_mut(deployment) {
            hosted.follow_remote_batch(deployment, task, positions);
        }
    }

    /// Notifies a cross-host follow that its remote lender ended
    /// ([`BufferPool::follow_remote_ended`]).
    pub(super) fn follow_remote_ended(&mut self, deployment: &str, task: (QueueId, RequestId)) {
        if let Some(hosted) = self.deployments.get_mut(deployment) {
            hosted.follow_remote_ended(deployment, task);
        }
    }

    /// Gracefully ends all active cross-host receiver-side follows across every deployment so
    /// a live switchover converges cleanly without orphaned remote follows.
    pub(super) fn close_remote_follows(&mut self) {
        for (deployment, hosted) in &mut self.deployments {
            hosted.close_remote_follows(deployment);
        }
    }

    /// `peer` returned its borrow of `lend` in `deployment`'s pool on its connection
    /// ([`BufferPool::release_borrows`]).
    pub(super) fn release_borrows(
        &mut self,
        deployment: &str,
        peer: u64,
        lend: (ClientId, OwnerId),
    ) {
        if let Some(hosted) = self.deployments.get_mut(deployment) {
            hosted.release_borrows(deployment, peer, lend);
        }
    }

    /// The lend of `session`'s owner `owner` in `deployment`'s pool ends
    /// ([`BufferPool::give_back`]).
    pub(super) fn give_back(&mut self, deployment: &str, session: ClientId, owner: OwnerId) {
        if let Some(hosted) = self.deployments.get_mut(deployment) {
            hosted.give_back(deployment, session, owner);
        }
    }

    /// Every pool as an operator's listing states it.
    pub(super) fn listing(&self) -> Vec<BufferPoolListing> {
        self.deployments
            .iter()
            .map(|(deployment, hosted)| hosted.listing(deployment))
            .collect()
    }

    /// Starts carrying the pools to a handover's successor through `outbox`, in image format
    /// `format`, which the successor reads: each pool's snapshot leaves now, or at the first turn
    /// that finds the pool in a state `format` states ([`Carrying`]), and its log in batches from
    /// then on ([`Self::send_logs`]).
    ///
    /// # Errors
    ///
    /// Fails when a pool has no image; no snapshot that left is then followed by a log.
    pub(super) fn snapshot(&mut self, outbox: Outbox, format: u32) -> io::Result<()> {
        self.carrying = Some(Carrying {
            outbox,
            format,
            waiting: self.deployments.keys().cloned().collect(),
            failure: None,
        });
        self.send_waiting_images();
        match self
            .carrying
            .as_mut()
            .and_then(|carrying| carrying.failure.take())
        {
            Some(failure) => {
                self.end_precopy();
                Err(io::Error::other(failure))
            }
            None => Ok(()),
        }
    }

    /// Sends the snapshot of each pool whose image waits, while a handover carries the pools,
    /// that is in a state the successor's format states ([`Deployment::snapshot`]); a pool
    /// still in a state it cannot state waits on.
    fn send_waiting_images(&mut self) {
        let Some(carrying) = &mut self.carrying else {
            return;
        };
        if carrying.failure.is_some() {
            return;
        }
        let waiting = std::mem::take(&mut carrying.waiting);
        let mut notices = Vec::new();
        for deployment in waiting {
            let Some(hosted) = self.deployments.get_mut(&deployment) else {
                continue;
            };
            match hosted.snapshot(&deployment, carrying.format, &mut notices) {
                Ok(Some(image)) => {
                    carrying
                        .outbox
                        .send(&Message::Pool { deployment, image }, Vec::new());
                }
                Ok(None) => {
                    carrying.waiting.insert(deployment);
                }
                Err(error) => {
                    carrying.failure = Some(format!(
                        "snapshotting the buffer pool of {deployment}: {error}"
                    ));
                    carrying.waiting.insert(deployment);
                }
            }
        }
        for notice in notices {
            self.notify(notice);
        }
    }

    /// Whether every pool is quiet but for the tasks of `quarantined` and, while a handover
    /// carries the pools, every pool's image left: the boundary may be placed.
    fn quiet(&self, quarantined: &BTreeSet<(String, (QueueId, RequestId))>) -> bool {
        self.carrying
            .as_ref()
            .is_none_or(|carrying| carrying.waiting.is_empty())
            && self
                .deployments
                .iter()
                .all(|(deployment, hosted)| hosted.is_quiet(deployment, quarantined))
    }

    /// Read-only summary of why the pools thread is not quiet for switchover.
    pub(super) fn busy_summary(
        &self,
        quarantined: &BTreeSet<(String, (QueueId, RequestId))>,
    ) -> Vec<String> {
        let mut busy = Vec::new();
        if let Some(carrying) = &self.carrying
            && !carrying.waiting.is_empty()
        {
            busy.push(format!("waiting_images={:?}", carrying.waiting));
        }
        for (deployment, hosted) in &self.deployments {
            if let Some(reason) = hosted.busy_reason(deployment, quarantined) {
                busy.push(reason);
            }
        }
        busy
    }

    /// Sends each pool's inputs logged since its last batch, while a handover carries the pools.
    fn send_logs(&mut self) {
        let Some(Carrying { outbox, .. }) = &self.carrying else {
            return;
        };
        for (deployment, hosted) in &mut self.deployments {
            let records = hosted.take_log();
            if !records.is_empty() {
                outbox.send(
                    &Message::Log {
                        deployment: deployment.clone(),
                        records,
                    },
                    Vec::new(),
                );
            }
        }
    }

    /// Places the boundary of a handover when no task of any pool is outstanding but those of
    /// `quarantined` (by deployment), whose end can no longer be heard: the thread stops
    /// serving at once, in this call, and returns what it holds beside each pool, with every
    /// queue pair's descriptors in their order, and the subset of `transferred` whose transfer
    /// still stands in its pool. `None` while a task is outstanding; the thread goes on serving
    /// then.
    ///
    /// # Errors
    ///
    /// Fails when a pool's log cannot be closed or a descriptor duplicated; the thread goes on
    /// serving, its logs closed, so no boundary is placed on this handover.
    pub(super) fn boundary(
        &mut self,
        quarantined: &BTreeSet<(String, (QueueId, RequestId))>,
        transferred: &[TransferKey],
    ) -> io::Result<Option<(Boundaries, BTreeSet<TransferKey>)>> {
        if let Some(failure) = self
            .carrying
            .as_ref()
            .and_then(|carrying| carrying.failure.clone())
        {
            return Err(io::Error::other(failure));
        }
        if !self.quiet(quarantined) {
            self.quiet_watch = Some(quarantined.clone());
            return Ok(None);
        }
        self.quiet_watch = None;
        // The last batches leave before the boundary, which carries only what the thread
        // logged since.
        self.send_logs();
        self.carrying = None;
        let standing: BTreeSet<TransferKey> = transferred
            .iter()
            .filter(|(deployment, session, owner)| {
                self.deployments
                    .get(deployment)
                    .is_some_and(|hosted| hosted.has_transfer(*session, OwnerId(*owner)))
            })
            .cloned()
            .collect();
        let mut descriptors = Vec::new();
        let mut boundaries = Vec::with_capacity(self.deployments.len());
        let mut notices = Vec::new();
        let built = (|| -> io::Result<()> {
            for (deployment, hosted) in &mut self.deployments {
                let boundary = hosted.boundary(deployment, &mut descriptors, &mut notices)?;
                boundaries.push((deployment.clone(), boundary));
            }
            Ok(())
        })();
        for notice in notices {
            self.notify(notice);
        }
        built?;
        self.stopped = true;
        Ok(Some(((boundaries, descriptors), standing)))
    }

    /// The successor refused the boundary: the thread serves its pools again, as it held them.
    pub(super) fn resume_serving(&mut self) {
        self.stopped = false;
        self.end_precopy();
    }

    /// The handover that carries the pools ended: their snapshots and logs leave no more.
    pub(super) fn end_precopy(&mut self) {
        self.carrying = None;
        self.quiet_watch = None;
        for hosted in self.deployments.values_mut() {
            hosted.drop_log();
        }
    }

    /// The successor serves the pools: the thread lets go of them without another ring
    /// operation, its queue pairs' mappings closing with them.
    pub(super) fn retire(&mut self) {
        self.quiet_watch = None;
        self.deployments.clear();
    }

    /// In a handover's successor, restores `deployment`'s pool from the predecessor's snapshot
    /// `image` of format `format`, replacing an earlier one
    /// ([`crate::buffer_pool::log::restore_format`]).
    ///
    /// # Errors
    ///
    /// Fails on an image that does not read as a pool's.
    pub(super) fn restore(
        &mut self,
        deployment: String,
        format: u32,
        image: &[u8],
    ) -> io::Result<()> {
        let (mut pool, mut held) =
            crate::buffer_pool::log::restore_format(image, format, self.limits).map_err(
                |error| {
                    io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("the snapshot of {deployment}'s buffer pool: {error}"),
                    )
                },
            )?;
        crate::buffer_pool::log::discard_effects(&mut pool, &mut held);
        self.restoring.insert(deployment, (pool, held));
        Ok(())
    }

    /// In a handover's successor, replays a batch of `deployment`'s log on its restored pool.
    ///
    /// # Errors
    ///
    /// Fails when no snapshot of the pool was restored or a record does not replay.
    pub(super) fn replay(&mut self, deployment: &str, records: &[u8]) -> io::Result<()> {
        let invalid = |what: String| io::Error::new(io::ErrorKind::InvalidData, what);
        let (pool, held) = self.restoring.get_mut(deployment).ok_or_else(|| {
            invalid(format!(
                "a log of {deployment}'s buffer pool came before its snapshot"
            ))
        })?;
        crate::buffer_pool::log::replay(pool, held, records)
            .map(drop)
            .map_err(|error| invalid(format!("the log of {deployment}'s buffer pool: {error}")))
    }

    /// In a handover's successor, takes over every pool at the boundary
    /// ([`Deployment::take_over`]), the queue pairs' descriptors in `descriptors` in their
    /// order, and serves them from now on. Every restored pool has its boundary.
    ///
    /// # Errors
    ///
    /// Fails when a pool's boundary or snapshot is missing or a pool cannot be taken over; the
    /// thread serves no pool then.
    pub(super) fn take_over(
        &mut self,
        boundaries: Vec<(String, Boundary)>,
        descriptors: Vec<OwnedFd>,
    ) -> io::Result<()> {
        let invalid = |what: String| io::Error::new(io::ErrorKind::InvalidData, what);
        let mut descriptors = descriptors.into_iter();
        let mut deployments = BTreeMap::new();
        for (deployment, boundary) in boundaries {
            let restored = self.restoring.remove(&deployment).ok_or_else(|| {
                invalid(format!("no snapshot of {deployment}'s buffer pool came"))
            })?;
            let hosted = Deployment::take_over(
                &deployment,
                restored,
                boundary,
                &mut descriptors,
                self.limits,
                self.maintenance_slice,
            )?;
            deployments.insert(deployment, hosted);
        }
        if let Some(deployment) = self.restoring.keys().next() {
            return Err(invalid(format!(
                "{deployment}'s buffer pool came without its boundary"
            )));
        }
        self.deployments = deployments;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use storage::protocol::{Response, TailPages};
    use storage::runtime::{Class, Context, GroupId, Medium, Region, Request};
    use storage::{QueueDescriptors, QueuePair};

    /// Regression for S7 `07:24:16` 288ms all-lane stall:
    /// 1. `enqueue_cached_blocks` registers a `Request::CachedBlocks` scan in O(1) and resolves
    ///    it incrementally across `maintenance_slice`-bounded `step_cached_blocks` turns
    ///    interleaved with live `Pools::turn` ring serving, preserving exact tail-first
    ///    deduplicated results.
    /// 2. `serve()` processes at most one main-loop job per ring turn so bursts of concurrent
    ///    control RPCs never starve hot ring requests.
    #[test]
    fn cached_blocks_resolves_in_bounded_slices_interleaved_with_ring_turns() {
        let thread = Thread::start((1_000_000_000, 1_000_000_000), Duration::ZERO)
            .expect("start buffer-pool thread");
        let open = Open {
            oldest: storage::runtime::VERSIONS.oldest(),
            newest: Some(storage::runtime::VERSIONS.newest()),
            epoch: 1,
            trial: false,
            regions: vec![
                Region {
                    name: "kv-0".to_owned(),
                    tier: Medium::Device,
                    space: "kv".to_owned(),
                    unit_bytes: 4096,
                    part_bytes: 4096,
                    reserved: 0,
                    units: 4,
                    limit: 4,
                    segments: Vec::new(),
                    memory: String::new(),
                },
                Region {
                    name: "slots".to_owned(),
                    tier: Medium::Device,
                    space: "slots".to_owned(),
                    unit_bytes: 256,
                    part_bytes: 256,
                    reserved: 0,
                    units: 4,
                    limit: 4,
                    segments: Vec::new(),
                    memory: String::new(),
                },
            ],
            classes: vec![Class {
                units: 1,
                host: None,
                tensors: [0; 32],
                encoding: [0; 32],
                context: Some(Context::Appended { positions: 16 }),
                pages: vec![(4096, 16)],
            }],
            trajectory: 0,
            groups: vec![storage::runtime::Group {
                id: GroupId(0),
                memory: "g0".to_owned(),
                slots: 1,
                regions: vec![vec![0]],
                receives: Vec::new(),
                parts: vec![vec![("host".to_owned(), 0)]],
            }],
            schedulers: vec![vec![GroupId(0)]],
        };
        let (session, _opened, fds) = thread
            .call(move |pools| pools.open("dep", &open))
            .expect("call open")
            .expect("open pool");
        let mut descriptors = fds.into_iter();
        let mut pair = QueuePair::open(
            QueueDescriptors::take(&mut descriptors).expect("queue descriptors"),
            true,
        )
        .expect("open engine queue pair");
        let mut scratch = Vec::new();
        while pair.next_completion(&mut scratch).expect("drain init") {}

        // Enqueue a 6-offset `TailPages` scan AND simultaneously verify that a hot `Request::Owners`
        // on the queue pair is served cleanly while `serve()` advances the incremental
        // `cached_blocks` scan across `Duration::ZERO` slices.
        let offsets: Vec<u64> = (0u64..6).map(|i| i * 4096).collect();
        let pages = TailPages {
            arena: 0,
            groups: vec![GroupId(0)],
            offsets,
        };
        let notifier = thread.notifier();
        thread
            .try_send(move |pools| {
                pools.enqueue_cached_blocks("dep".to_owned(), session, (7, 42), pages, notifier);
            })
            .expect("enqueue cached_blocks");

        // Submit a hot `Request::Owners` on the engine queue pair right alongside the scan.
        let mut rec = Vec::new();
        Request::Owners.encode(RequestId(99), &mut rec);
        assert!(pair.submit(&rec).expect("submit owners"));

        // Wait for both the hot queue completion and the sliced `Notice::PoolReply`.
        let deadline = Instant::now() + Duration::from_secs(5);
        let mut saw_owners = false;
        let mut saw_cached = false;
        while Instant::now() < deadline && !(saw_owners && saw_cached) {
            while pair.next_completion(&mut scratch).expect("poll pair") {
                let (id, _comp) =
                    storage::runtime::Completion::decode(&scratch).expect("decode completion");
                if id == RequestId(99) {
                    saw_owners = true;
                }
            }
            for notice in thread.notices() {
                if let SessionNotice::Pool(Notice::PoolReply {
                    client,
                    request,
                    response,
                }) = notice
                {
                    assert_eq!(client, 7);
                    assert_eq!(request, 42);
                    assert!(
                        matches!(response, Response::Cached { ref blocks } if blocks.is_empty()),
                        "expected empty Cached response, got {response:?}"
                    );
                    saw_cached = true;
                }
            }
            if !(saw_owners && saw_cached) {
                std::thread::sleep(Duration::from_millis(1));
            }
        }
        assert!(saw_owners, "hot queue request must complete cleanly");
        assert!(saw_cached, "sliced cached_blocks must emit PoolReply");

        // Also assert directly that `step_cached_blocks` advances strictly 1 offset per call
        // under `maintenance_slice == Duration::ZERO` (never scanning all offsets in one shot).
        let (done_tx, done_rx) = mpsc::channel();
        thread
            .try_send(move |pools| {
                let pages = TailPages {
                    arena: 0,
                    groups: vec![GroupId(0)],
                    offsets: vec![0, 4096, 8192],
                };
                let n = pools.notifier.clone();
                pools.enqueue_cached_blocks("dep".to_owned(), session, (8, 43), pages, n);
                let after_1 = pools.step_cached_blocks();
                let after_2 = pools.step_cached_blocks();
                let after_3 = pools.step_cached_blocks();
                let _ = done_tx.send((after_1, after_2, after_3));
            })
            .expect("send slice check");
        let (after_1, after_2, after_3) = done_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("receive slice progression");
        assert!(
            after_1 && after_2 && !after_3,
            "3-offset scan under ZERO maintenance_slice must take exactly 3 slices: ({after_1}, {after_2}, {after_3})"
        );
    }
}
