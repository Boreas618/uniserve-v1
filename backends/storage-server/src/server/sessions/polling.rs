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
//!   peer's holds, the pools' listing, and at an exec of the process the
//!   freeze and the handoff. The thread takes work at the start of each turn, and
//!   a send fires the thread's wake, which ends its sleep.
//! - The thread sends notices ([`Thread::notices`]): a task to start, with
//!   what it copies, and a task to stop. A notice wakes the main loop
//!   through a pipe in its poll set; a task runs on a child process, which
//!   the main loop owns. The helpers that talk to other hosts' Storage
//!   Servers for a task send their notices the same way ([`Notifier`]).
//!
//! Each turn, for each deployment: read each group's `completed` register
//! and advance the pool; take the requests of each submission queue in
//! order (a record that cannot be read is responded to `Refused { cause:
//! Request }` where its number can be read, and dropped otherwise); tell the
//! pool the host's monotonic clock; write the completions, a completion
//! that finds no room staying pending in order (the scheduler keeps room for
//! everything outstanding, so that is the engine's fault and never a reason
//! to wait); write each region's three capacity words for each queue pair
//! when they changed, ringing the scheduler's doorbell if it waits for them;
//! and send the tasks to start and to stop. A completion
//! longer than a ring holds is responded to with `Refused { cause: Request }`: only a
//! `List` of a cache too large for the ring comes to that, and it changed
//! nothing. A queue pair whose indices the engine broke is served no more.
//!
//! The thread acts on its inputs at one place per input, and there each
//! pool's [`Watch`] sees them: when the server's options say so, a trace of
//! every input and completion ([`Trace`], the architecture documentation), whose
//! replay checks the pool's tables after every input. Each pool's [`Ledger`] counts
//! its inputs and their host time, and the thread logs it every ten seconds.
//!
//! An exec of the process freezes the thread: it takes no request and reads
//! no `completed` word, so no work starts, while the tasks run to their end
//! and their completions are written. Once no task is outstanding, but those
//! whose end can no longer be heard (a task of another host whose helper's
//! connection failed, [`BufferPool::lost`]), the thread's whole state, every
//! pool's image with its queue pairs and the blocks such tasks hold, passes to
//! the process's next image ([`Pools::hand_over`], [`Thread::start`]); the
//! queue pairs keep their indices, and requests submitted meanwhile wait in
//! the rings.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::io;
use std::os::fd::{AsFd, AsRawFd, BorrowedFd, OwnedFd};
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;
use std::sync::{Arc, mpsc};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use service::{Wake, Waker};
use storage::protocol::{BufferPoolListing, Key, Lent, Segment};
use storage::runtime::{Cause, Completion, GroupId, Open, Opened, Registers, Request, RequestId};
use storage::{Interest, QueueDescriptors, QueuePair, Signals};

use super::{PoolTask, Session};
use crate::buffer_pool::trace::Input;
#[cfg(feature = "verification")]
use crate::buffer_pool::trace::Trace;
use crate::buffer_pool::{BufferPool, ClientId, ImportWork, QueueId, Revoke, Validity};
use crate::timer::monotonic;

/// The bytes of each ring of a queue pair. The largest record a ring takes
/// is a little less; a scheduler keeps room for everything outstanding.
///
/// Sized at 64 MiB (demand-paged `memfd`, so untouched pages consume no physical
/// RAM) so a warm multi-GPU KV cache `Completion::Listing` (hundreds of thousands
/// of cached blocks) fits in one completion record across engine hot updates.
const RING_BYTES: usize = 64 << 20;

/// Work the main loop sends the thread, run with the thread's state.
pub(super) type Work = Box<dyn FnOnce(&mut Pools) + Send>;

/// A typed notice sent from the buffer pool's thread or a remote helper thread to the main loop.
pub(super) enum Notice {
    StartTask {
        session: Session,
        task: PoolTask,
        copies: Vec<Copy>,
    },
    StartImport {
        session: Session,
        task: PoolTask,
        work: ImportWork,
    },
    StopTask {
        deployment: String,
        task: PoolTask,
    },
    TaskEnded {
        number: u64,
        ok: bool,
    },
    /// `parts` of the pool task `number` that run on another host were lost: their helper's
    /// connection to that host failed while they may still copy there, so their end is never
    /// heard here.
    PartsLost {
        number: u64,
        parts: usize,
    },
    PagesMoved {
        number: u64,
        parts: Vec<(Vec<usize>, Vec<bool>)>,
    },
    Borrowed {
        number: u64,
        endpoint: String,
        work: ImportWork,
        lent: Result<Lent, String>,
    },
    /// The helper of the import `number` returned its lend of another host, which that host
    /// acknowledged (`returned`), or could not: the borrow's connection failed meanwhile, so
    /// that host may have revoked the borrow and given the lent blocks again before the import
    /// read them.
    Returned {
        number: u64,
        returned: bool,
    },
}

/// A run of units as a task names it: its region's name, its first unit and
/// its count.
pub(super) type NamedRun = (String, u32, u32);

/// A host part as a task names it: the host, as the session's layout names
/// it (`storage::runtime::Group::parts`), and the part index.
pub(super) type HostPart = (String, u32);

/// Memories as a task names them: device memories and main processes'
/// memories by name, and host parts.
pub(super) type Memories = (Vec<String>, Vec<HostPart>);

/// One copy of a task, as the pool's thread hands it to the main loop, which runs it
/// ([`BufferPool::work`]). A copy of a slot row, whose units exist once, names no memory.
pub(super) struct Copy {
    /// The key it is for, if any.
    pub(super) key: Option<Key>,
    /// The runs it reads.
    pub(super) reads: Vec<NamedRun>,
    /// The runs it writes.
    pub(super) writes: Vec<NamedRun>,
    /// The memories that hold the content it reads.
    pub(super) from: Memories,
    /// The memories it writes into.
    pub(super) to: Memories,
}

/// The three capacity words of a region for a queue pair: `available`,
/// `retiring`, `evictable` ([`BufferPool::capacity`]).
type Capacity = (u32, u32, u32);

/// What sends the main loop notices and wakes it: the buffer pool's
/// thread, and the helpers that talk to other hosts for its tasks.
#[derive(Clone)]
pub(super) struct Notifier {
    notices: mpsc::Sender<Notice>,
    /// The write end of the main loop's wake pipe.
    wake: Arc<OwnedFd>,
}

impl Notifier {
    /// Sends the main loop a notice and wakes it.
    pub(super) fn send(&self, notice: Notice) {
        if self.notices.send(notice).is_ok() {
            let _ = rustix::io::write(&*self.wake, b"n");
        }
    }
}

/// The main loop's end of the thread.
pub(super) struct Thread {
    work: Option<mpsc::Sender<Work>>,
    /// Ends the thread's sleep once work was sent.
    awake: Wake,
    notices: mpsc::Receiver<Notice>,
    /// The read end of the pipe a notice wakes the main loop through.
    wake: OwnedFd,
    notifier: Notifier,
    thread: Option<JoinHandle<()>>,
}

impl Thread {
    /// Starts the thread: with no pool, or going on with the state a
    /// predecessor passed on (`image`, the bytes of [`Pools::hand_over`] in
    /// this build's image format, with the queue pairs' descriptors in its
    /// order). `limits` is how long a transfer and a put to the remote store
    /// may take, in nanoseconds.
    ///
    /// # Errors
    ///
    /// Fails when the pipe or the thread cannot be made, or the state
    /// passed on cannot be made again.
    pub(super) fn start(
        limits: (u64, u64),
        image: Option<(Vec<u8>, Vec<OwnedFd>)>,
    ) -> io::Result<Self> {
        use rustix::pipe::{PipeFlags, pipe_with};

        let (reader, writer) = pipe_with(PipeFlags::CLOEXEC | PipeFlags::NONBLOCK)?;
        let (work, jobs) = mpsc::channel::<Work>();
        let (notify, notices) = mpsc::channel::<Notice>();
        let notifier = Notifier {
            notices: notify,
            wake: Arc::new(writer),
        };
        let thread_notifier = notifier.clone();
        let waker = Waker::new()?;
        let awake = waker.wake();
        let (started, result) = mpsc::channel::<io::Result<()>>();
        let thread = std::thread::Builder::new()
            .name("buffer-pool".into())
            .spawn(move || {
                let pools = match image {
                    Some((bytes, descriptors)) => Pools::resume(&bytes, descriptors, limits),
                    None => Ok(BTreeMap::new()),
                };
                let deployments = match pools {
                    Ok(deployments) => {
                        let _ = started.send(Ok(()));
                        deployments
                    }
                    Err(error) => {
                        let _ = started.send(Err(error));
                        return;
                    }
                };
                let pools = Pools {
                    deployments,
                    frozen: false,
                    limits,
                    notifier: thread_notifier,
                    trace: None,
                };
                serve(&jobs, waker, pools);
            })?;
        result
            .recv()
            .map_err(|_| io::Error::other("the buffer pool's thread ended at its start"))??;
        Ok(Self {
            work: Some(work),
            awake,
            notices,
            wake: reader,
            notifier,
            thread: Some(thread),
        })
    }

    /// What a helper sends the main loop its notices with.
    pub(super) fn notifier(&self) -> Notifier {
        self.notifier.clone()
    }

    /// Runs `work` on the thread, at its next turn.
    pub(super) fn send(&self, work: impl FnOnce(&mut Pools) + Send + 'static) {
        if let Some(sender) = &self.work {
            let _ = sender.send(Box::new(work));
        }
        self.awake.wake();
    }

    /// Runs `work` on the thread and returns its result; `None` when the
    /// thread has ended. The thread responds within one of its turns.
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

    /// The notices that wait, in the order the thread sent them.
    pub(super) fn notices(&self) -> Vec<Notice> {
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

/// The thread's loop: work first, then a turn; after a turn that found
/// nothing, the sleep ([`Pools::sleep`]), which `waker` ends when the main
/// loop sends work.
fn serve(jobs: &mpsc::Receiver<Work>, mut waker: Waker, mut pools: Pools) {
    loop {
        loop {
            match jobs.try_recv() {
                Ok(work) => work(&mut pools),
                Err(mpsc::TryRecvError::Empty) => break,
                Err(mpsc::TryRecvError::Disconnected) => return,
            }
        }
        if !pools.turn() {
            pools.sleep(&mut waker);
        }
    }
}

/// The thread's state: the buffer pool of each deployment with its queue
/// pairs.
pub(super) struct Pools {
    deployments: BTreeMap<String, Deployment>,
    /// An exec of the process is under way: no request is taken and no
    /// `completed` word read.
    frozen: bool,
    /// How long a transfer and a put to the remote store may take.
    limits: (u64, u64),
    notifier: Notifier,
    /// The directory of the pools' traces, while the server records them.
    trace: Option<PathBuf>,
}

/// One deployment's buffer pool and the queue pairs of its sessions.
struct Deployment {
    pool: BufferPool,
    watch: Watch,
    queues: BTreeMap<QueueId, Queue>,
    /// The number the next session takes; numbers are never reused.
    next: ClientId,
    /// Whether the pool changed since its capacity words were written.
    dirty: bool,
    /// What the pool's inputs cost the thread since the account last reported.
    ledger: Ledger,
}

/// How often a pool's thread reports what its pool's inputs cost, while it takes any.
const LEDGER_PERIOD: Duration = Duration::from_secs(10);

/// The inputs a buffer pool took and the host time it spent on them, by kind, since its last
/// report: the cost of the memory ledger's operations, which the thread logs every
/// [`LEDGER_PERIOD`] in which the pool took any (`the buffer pool's ledger`). The account only
/// observes; each input is timed by two reads of the monotonic clock around the pool's call.
#[derive(Debug)]
struct Ledger {
    /// Requests taken from the submission queues (`BufferPool::take`).
    requests: u64,
    /// `completed` words acted on (`BufferPool::advance`).
    completed: u64,
    /// Clock ticks (`BufferPool::tick`), one a turn.
    ticks: u64,
    /// Host nanoseconds of the three, in the same order.
    nanos: [u64; 3],
    /// The start of the period the account covers.
    since: Instant,
}

impl Ledger {
    fn new() -> Self {
        Self {
            requests: 0,
            completed: 0,
            ticks: 0,
            nanos: [0; 3],
            since: Instant::now(),
        }
    }

    /// Adds the time since `started` to the input kind `kind` (0 request, 1 completed, 2 tick).
    fn add(&mut self, kind: usize, started: Instant) {
        let nanos = u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX);
        self.nanos[kind] = self.nanos[kind].saturating_add(nanos);
        match kind {
            0 => self.requests += 1,
            1 => self.completed += 1,
            _ => self.ticks += 1,
        }
    }

    /// Logs the period's account once it has lasted [`LEDGER_PERIOD`], and starts the next; a
    /// period in which the pool took no request or `completed` word is not logged.
    fn report(&mut self, deployment: &str) {
        let period = self.since.elapsed();
        if period < LEDGER_PERIOD {
            return;
        }
        if self.requests + self.completed > 0 {
            let micros = |nanos: u64| nanos / 1_000;
            tracing::info!(
                deployment,
                period_ms = u64::try_from(period.as_millis()).unwrap_or(u64::MAX),
                requests = self.requests,
                completed = self.completed,
                ticks = self.ticks,
                request_us = micros(self.nanos[0]),
                completed_us = micros(self.nanos[1]),
                tick_us = micros(self.nanos[2]),
                "the buffer pool's ledger"
            );
        }
        *self = Self::new();
    }
}

/// The buffer pool's end of one scheduler's queue pair.
struct Queue {
    pair: QueuePair,
    /// What the engine had published to this end when the last turn looked
    /// at the pair, which the sleep compares with ([`QueuePair::arm`]).
    seen: Signals,
    /// Per group of the scheduler, its id, the register of its `completed`
    /// word and the value last read there.
    completed: Vec<(GroupId, usize, u64)>,
    /// Per region the scheduler uses, its number, the register of its first
    /// capacity word and the words last written there.
    capacity: Vec<(u8, usize, Option<Capacity>)>,
    /// Completions that found no room, as records, in order.
    pending: VecDeque<Vec<u8>>,
    /// The engine broke the ring's indices: the queue is served no more.
    broken: bool,
}

/// The thread's state as it crosses an exec of the process: per deployment,
/// its pool `P` (borrowed to write it, owned to read it), the number of its
/// next session and its queue pairs; the queue pairs' descriptors
/// ([`QueueDescriptors`]) travel apart, in this order.
#[derive(Serialize, Deserialize)]
struct Handoff<P> {
    deployments: Vec<(String, P, ClientId, Vec<QueueHandoff>)>,
}

/// A queue pair's state as it crosses an exec of the process.
#[derive(Serialize, Deserialize)]
struct QueueHandoff {
    queue: QueueId,
    completed: Vec<(GroupId, u64)>,
    capacity: Vec<(u8, u64)>,
    pending: Vec<Vec<u8>>,
    broken: bool,
}

/// What sees one pool's inputs: its trace when built with the `verification` feature, or a
/// zero-sized no-op stub in production builds.
#[cfg(feature = "verification")]
struct Watch {
    trace: Option<Trace>,
}

#[cfg(feature = "verification")]
impl Watch {
    /// The watch of the pool of `deployment`: a trace in `trace`, from the
    /// pool's image on. A trace that cannot be started is logged and left out.
    fn new(deployment: &str, pool: &BufferPool, trace: Option<&Path>) -> Self {
        let trace = trace.and_then(|directory| match Trace::start(directory, deployment, pool) {
            Ok(trace) => Some(trace),
            Err(error) => {
                tracing::error!(deployment, %error, "the buffer pool's trace cannot be started");
                None
            }
        });
        Self { trace }
    }

    /// The pool's holdings were read for the cluster directory: the trace marks where, among
    /// its inputs, the node's report states the pool.
    fn reported(&mut self, deployment: &str) {
        let Some(trace) = &mut self.trace else {
            return;
        };
        if let Err(error) = trace.reported() {
            self.stop(deployment, &error);
        }
    }

    /// The pool acted on an input: the trace records it. `input` is made only while the pool is
    /// traced.
    fn acted(&mut self, deployment: &str, input: impl FnOnce() -> Input) {
        let Some(trace) = &mut self.trace else {
            return;
        };
        if let Err(error) = trace.record(&input()) {
            self.stop(deployment, &error);
        }
    }

    /// The pool was told the time: an input when a task passed its
    /// deadline, and otherwise the time the next input is recorded at.
    fn ticked(&mut self, deployment: &str, now: u64, late: bool) {
        if late {
            self.acted(deployment, || Input::Tick(now));
        } else if let Some(trace) = &mut self.trace {
            trace.clock(now);
        }
    }

    /// The trace keeps the completions the pool produced.
    fn completed(&mut self, deployment: &str, produced: &[(QueueId, RequestId, Completion)]) {
        let written = self.trace.as_mut().map(|trace| trace.completed(produced));
        if let Some(Err(error)) = written {
            self.stop(deployment, &error);
        }
    }

    /// The trace keeps a task the pool passed to whoever runs it.
    fn started(&mut self, deployment: &str, task: (QueueId, RequestId)) {
        if let Some(Err(error)) = self
            .trace
            .as_mut()
            .map(|trace| trace.record(&Input::Start(task)))
        {
            self.stop(deployment, &error);
        }
    }

    /// The trace writes out what it buffers.
    fn flush(&mut self, deployment: &str) {
        if let Some(Err(error)) = self.trace.as_mut().map(Trace::flush) {
            self.stop(deployment, &error);
        }
    }

    /// The trace failed: it records no more, and the pool goes on.
    fn stop(&mut self, deployment: &str, error: &io::Error) {
        tracing::error!(deployment, %error, "the buffer pool's trace failed; it records no more");
        self.trace = None;
    }
}

#[cfg(not(feature = "verification"))]
struct Watch;

#[cfg(not(feature = "verification"))]
impl Watch {
    fn new(deployment: &str, _pool: &BufferPool, trace: Option<&Path>) -> Self {
        if let Some(directory) = trace {
            tracing::warn!(
                deployment,
                path = %directory.display(),
                "buffer_pool_trace is configured, but this build omits the `verification` feature; trace recording is disabled"
            );
        }
        Self
    }

    #[inline(always)]
    fn reported(&mut self, _deployment: &str) {}

    #[inline(always)]
    fn acted(&mut self, _deployment: &str, _input: impl FnOnce() -> Input) {}

    #[inline(always)]
    fn ticked(&mut self, _deployment: &str, _now: u64, _late: bool) {}

    #[inline(always)]
    fn completed(&mut self, _deployment: &str, _produced: &[(QueueId, RequestId, Completion)]) {}

    #[inline(always)]
    fn started(&mut self, _deployment: &str, _task: (QueueId, RequestId)) {}

    #[inline(always)]
    fn flush(&mut self, _deployment: &str) {}
}

impl Deployment {
    /// A new pool of `deployment`, watched as `trace` and `check` say.
    fn new(deployment: &str, limits: (u64, u64), trace: Option<&Path>) -> Self {
        let pool = BufferPool::new(limits);
        Self {
            watch: Watch::new(deployment, &pool, trace),
            pool,
            queues: BTreeMap::new(),
            next: 1,
            dirty: true,
            ledger: Ledger::new(),
        }
    }

    /// Takes the completions the pool produced into their queue pairs'
    /// pending records, in order; the trace keeps them. Returns whether
    /// there were any.
    fn deliver(&mut self, deployment: &str) -> bool {
        let mut completions = Vec::new();
        while let Some(item) = self.pool.next_completion() {
            completions.push(item);
        }
        self.watch.completed(deployment, &completions);
        let any = !completions.is_empty();
        for (queue, request, completion) in completions {
            // A closed session's queue pair is gone, and its completions with it.
            let Some(served) = self.queues.get_mut(&queue) else {
                continue;
            };
            let mut record = Vec::new();
            completion.encode(request, &mut record);
            served.pending.push_back(record);
        }
        any
    }

    /// One turn for the deployment; returns whether the thread has work
    /// without sleeping: a request was taken or a `completed` word moved.
    /// Deferred work waits for an input that comes with a wake: a
    /// `completed` word, which rings the doorbell, or a task's end, which
    /// is work from the main loop.
    fn turn(&mut self, deployment: &str, frozen: bool, now: u64) -> (bool, Vec<Notice>) {
        // What the engines published before this look: a publication after
        // it keeps the sleep that follows from starting.
        for served in self.queues.values_mut() {
            served.seen = served.pair.signals();
        }
        let mut busy = false;
        if !frozen {
            for (queue, served) in &mut self.queues {
                if served.broken {
                    continue;
                }
                for (group, register, last) in &mut served.completed {
                    let completed = served.pair.register(*register).load(Ordering::Acquire);
                    if completed != *last {
                        *last = completed;
                        busy = true;
                        let started = Instant::now();
                        self.pool.advance(queue.0, *group, completed);
                        self.ledger.add(1, started);
                        let input = || Input::Completed(queue.0, *group, completed);
                        self.watch.acted(deployment, input);
                    }
                }
            }
            let mut record = Vec::new();
            for (queue, served) in &mut self.queues {
                while !served.broken {
                    match served.pair.next_request(&mut record) {
                        Ok(true) => {}
                        Ok(false) => break,
                        Err(error) => {
                            tracing::warn!(deployment, scheduler = queue.1, %error, "an engine broke its submission queue; it is served no more");
                            served.broken = true;
                            break;
                        }
                    }
                    busy = true;
                    match Request::decode(&record) {
                        Ok((id, request)) => {
                            let started = Instant::now();
                            self.pool.take(*queue, id, request);
                            self.ledger.add(0, started);
                        }
                        Err(error) => {
                            tracing::warn!(deployment, scheduler = queue.1, %error, "an engine submitted a record of no request");
                            if let Some(id) = storage::runtime::number(&record) {
                                let refused = Completion::Refused {
                                    cause: Cause::Request,
                                };
                                let mut response = Vec::new();
                                refused.encode(id, &mut response);
                                served.pending.push_back(response);
                            }
                        }
                    }
                    let input = || Input::Request(*queue, record.clone());
                    self.watch.acted(deployment, input);
                }
            }
        }
        let started = Instant::now();
        let late = self.pool.tick(now);
        self.ledger.add(2, started);
        self.ledger.report(deployment);
        self.watch.ticked(deployment, now, late);

        let delivered = self.deliver(deployment);
        // Expiring a lend in `tick` reclaims its slot and blocks without emitting a completion;
        // mark the deployment dirty so updated capacity words are published and waiting schedulers wake.
        self.dirty |= busy || delivered || late;
        for (queue, served) in &mut self.queues {
            served.flush(deployment, *queue);
        }
        if self.dirty {
            self.dirty = false;
            for (queue, served) in &mut self.queues {
                let mut written = false;
                for (region, register, last) in &mut served.capacity {
                    let words = self.pool.capacity(*queue, *region);
                    if *last != Some(words) {
                        let (available, retiring, evictable) = words;
                        for (offset, word) in
                            [available, retiring, evictable].into_iter().enumerate()
                        {
                            let register = served.pair.register(*register + offset);
                            register.store(u64::from(word), Ordering::Release);
                        }
                        *last = Some(words);
                        written = true;
                    }
                }
                // A scheduler asleep while a request waits for units wakes to
                // read them.
                if written {
                    served.pair.notify_registers();
                }
            }
        }

        let mut notices = Vec::new();
        while let Some(span) = self.pool.next_span() {
            match span {
                crate::buffer_pool::SpanEvent::Begin { trace, bytes } => {
                    service::span::bytes(service::span::Stage::Handoff, trace, bytes);
                    service::span::begin(service::span::Stage::Handoff, trace);
                }
                crate::buffer_pool::SpanEvent::End { trace } => {
                    service::span::end(service::span::Stage::Handoff, trace);
                }
            }
        }
        while let Some(task) = self.pool.next_started() {
            self.watch.started(deployment, task);
            notices.extend(self.start(deployment, task));
        }
        while let Some(task) = self.pool.next_stopped() {
            notices.push(Notice::StopTask {
                deployment: deployment.to_owned(),
                task,
            });
        }
        (busy, notices)
    }

    /// The notice that starts a task: the epoch of its session, what it
    /// copies, by the names of regions and memories. None for a task whose session closed before
    /// it started, which ended with it.
    fn start(&mut self, deployment: &str, task: (QueueId, RequestId)) -> Option<Notice> {
        let pool = &self.pool;
        let epoch = pool.epoch(task.0.0)?;
        if let Some(work) = pool.import_work(task) {
            return Some(Notice::StartImport {
                session: (deployment.to_owned(), epoch),
                task,
                work,
            });
        }
        let named = |runs: Vec<storage::runtime::Run>| -> Vec<NamedRun> {
            runs.into_iter()
                .map(|(region, first, count)| (pool.region_name(region).to_owned(), first, count))
                .collect()
        };
        // The memories and the host parts of a validity; none for a slot row, whose units exist
        // once.
        let memories = |valid: Validity| -> Memories {
            let (names, parts) = pool.memory_names(valid);
            (
                names.into_iter().map(str::to_owned).collect(),
                parts
                    .into_iter()
                    .map(|(host, part)| (host.to_owned(), part))
                    .collect(),
            )
        };
        let copies: Vec<Copy> = pool
            .work(task)
            .into_iter()
            .map(|(key, reads, writes, from, to)| Copy {
                key,
                reads: named(reads),
                writes: named(writes),
                from: memories(from),
                to: memories(Validity::In(to)),
            })
            .collect();
        Some(Notice::StartTask {
            session: (deployment.to_owned(), epoch),
            task,
            copies,
        })
    }
}

impl Queue {
    /// Writes the pending completions in order, as far as the completion
    /// queue has room.
    fn flush(&mut self, deployment: &str, queue: QueueId) {
        while let Some(record) = self.pending.front() {
            if self.broken {
                return;
            }
            if record.len() > self.pair.max_record() {
                tracing::warn!(
                    deployment,
                    scheduler = queue.1,
                    bytes = record.len(),
                    "a completion is longer than its ring holds; its request is refused"
                );
                let Some(id) = storage::runtime::number(record) else {
                    self.pending.pop_front();
                    continue;
                };
                let mut refused = Vec::new();
                Completion::Refused {
                    cause: Cause::Request,
                }
                .encode(id, &mut refused);
                self.pending[0] = refused;
                continue;
            }
            match self.pair.complete(record) {
                Ok(true) => {
                    self.pending.pop_front();
                }
                Ok(false) => return,
                Err(error) => {
                    tracing::warn!(deployment, scheduler = queue.1, %error, "an engine broke its completion queue; it is served no more");
                    self.broken = true;
                }
            }
        }
    }
}

impl Pools {
    /// One turn over every deployment; returns whether the thread has work
    /// without sleeping.
    fn turn(&mut self) -> bool {
        let now = monotonic();
        let mut busy = false;
        let mut notices = Vec::new();
        for (deployment, hosted) in &mut self.deployments {
            let (working, sent) = hosted.turn(deployment, self.frozen, now);
            busy |= working;
            notices.extend(sent);
        }
        for notice in notices {
            self.notify(notice);
        }
        // A trace writes out as its buffers fill, and the rest once the thread has nothing to do,
        // so a turn that responds steps writes no more than a full buffer.
        if !busy {
            for (deployment, hosted) in &mut self.deployments {
                hosted.watch.flush(deployment);
            }
        }
        busy
    }

    /// Bounds the tasks every pool starts from now on by `limits` (`BufferPool::set_deadlines`),
    /// asked while no trace records, which would hold the pools' limits only from an image.
    pub(super) fn limit(&mut self, limits: (u64, u64)) {
        self.limits = limits;
        let (transfer, put) = (
            Duration::from_nanos(limits.0),
            Duration::from_nanos(limits.1),
        );
        for hosted in self.deployments.values_mut() {
            hosted.pool.set_deadlines(transfer, put);
        }
    }

    /// From now on, records each pool's trace in `trace`; a pool's trace starts again from its
    /// image.
    pub(super) fn watch(&mut self, trace: Option<PathBuf>) {
        for (deployment, hosted) in &mut self.deployments {
            hosted.watch = Watch::new(deployment, &hosted.pool, trace.as_deref());
        }
        self.trace = trace;
    }

    /// Sleeps after a turn that found nothing, until an engine publishes
    /// what the thread waits for on one of its queue pairs, the main loop
    /// sends work (`waker`), or the earliest task deadline of any pool
    /// passes.
    ///
    /// On every queue pair it serves the thread declares that it waits for
    /// requests and `completed` words (none while frozen, when it takes
    /// neither) and, while completions wait for room, for the room the
    /// scheduler makes ([`QueuePair::arm`]). An engine that published such a
    /// thing since the turn looked keeps the thread from sleeping: the
    /// declarations are withdrawn and the thread turns again. Once awake the
    /// thread withdraws every declaration, so that an engine makes no system
    /// call for it while it is busy, and drains the doorbells.
    fn sleep(&mut self, waker: &mut Waker) {
        let frozen = self.frozen;
        let queues = || {
            self.deployments
                .values()
                .flat_map(|hosted| hosted.queues.values())
                .filter(|served| !served.broken)
        };

        let mut armed = true;
        for served in queues() {
            let mut interest = Interest::empty();
            if !frozen {
                interest |= Interest::RECORDS | Interest::REGISTERS;
            }
            if !served.pending.is_empty() {
                interest |= Interest::ROOM;
            }
            if !served.pair.arm(interest, served.seen) {
                armed = false;
                break;
            }
        }

        if armed {
            let mut descriptors = vec![waker.poll_fd()];
            descriptors.extend(queues().map(|served| libc::pollfd {
                fd: served.pair.doorbell().as_raw_fd(),
                events: libc::POLLIN,
                revents: 0,
            }));
            // Until the earliest deadline, rounded up to whole milliseconds so
            // the poll does not return before it; without one, until a wake.
            let timeout = self.next_deadline().map_or(-1, |deadline| {
                let left = deadline.saturating_sub(monotonic());
                libc::c_int::try_from(left.div_ceil(1_000_000)).unwrap_or(libc::c_int::MAX)
            });
            // SAFETY: poll borrows this live array only for the call. A
            // failure (a signal) ends the sleep like a wake: the next turn
            // looks at everything.
            unsafe {
                libc::poll(
                    descriptors.as_mut_ptr(),
                    descriptors.len() as libc::nfds_t,
                    timeout,
                )
            };
        }

        for served in queues() {
            served.pair.disarm();
            served.pair.drain();
        }
        waker.drain();
    }

    /// The earliest deadline of a task of any pool, on the host's monotonic
    /// clock: when the next tick may stop one.
    fn next_deadline(&self) -> Option<u64> {
        self.deployments
            .values()
            .filter_map(|hosted| hosted.pool.next_deadline())
            .min()
    }

    /// Sends the main loop a notice and wakes it.
    fn notify(&self, notice: Notice) {
        self.notifier.send(notice);
    }

    /// See [`BufferPool::grant_segment`], for the region `region` of the
    /// pool of `deployment`.
    pub(super) fn grant(
        &mut self,
        deployment: &str,
        region: &str,
        segment: Segment,
        first: u32,
        units: u32,
    ) -> Result<(), String> {
        let hosted = self
            .deployments
            .get_mut(deployment)
            .ok_or_else(|| format!("{deployment} has no buffer pool"))?;
        let number = hosted
            .pool
            .region_number(region)
            .ok_or_else(|| format!("no session of {deployment} stated a region {region}"))?;
        let granted = hosted.pool.grant_segment(number, segment, first, units);
        // The trace states the pool's response, which a replay holds its own to.
        let input = || Input::Grant(region.to_owned(), segment, first, units, granted.clone());
        hosted.watch.acted(deployment, input);
        granted
    }

    /// See [`BufferPool::withdraw_segment`], for the region `region` of the
    /// pool of `deployment`.
    pub(super) fn withdraw(
        &mut self,
        deployment: &str,
        region: &str,
        segment: Segment,
    ) -> Result<(), String> {
        let hosted = self
            .deployments
            .get_mut(deployment)
            .ok_or_else(|| format!("{deployment} has no buffer pool"))?;
        let number = hosted
            .pool
            .region_number(region)
            .ok_or_else(|| format!("no session of {deployment} stated a region {region}"))?;
        let withdrawn = hosted.pool.withdraw_segment(number, segment);
        let input = || Input::Withdraw(region.to_owned(), segment, withdrawn.clone());
        hosted.watch.acted(deployment, input);
        withdrawn
    }

    /// Opens an engine's session with the pool of `deployment`
    /// ([`BufferPool::admit`]), one of the sessions its epoch may have
    /// (an engine and its standby each open one), and a queue pair per
    /// scheduler, whose registers hold the `completed` word of each of its
    /// groups, in the order the scheduler lists them, then the three
    /// capacity words of each region its groups and its classes name, by the
    /// region's number. Returns the session's number in the pool, the
    /// response and the queue pairs' descriptors ([`QueueDescriptors`]), in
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
        let (limits, trace) = (self.limits, self.trace.as_deref());
        let hosted = self
            .deployments
            .entry(deployment.to_owned())
            .or_insert_with(|| Deployment::new(deployment, limits, trace));
        let client = hosted.next;
        let admitted = hosted.pool.admit(client, open);
        let response = admitted.as_ref().map(|_| ()).map_err(Clone::clone);
        let input = || Input::Open(client, open.clone(), response);
        hosted.watch.acted(deployment, input);
        let regions = admitted?;
        hosted.next += 1;
        hosted.dirty = true;

        // The regions every scheduler uses: its groups' and every class's host region.
        let number = |index: u8| regions.get(usize::from(index)).map(|(number, _)| *number);
        let hosts: BTreeSet<u8> = open
            .classes
            .iter()
            .filter_map(|class| class.host.and_then(|(region, _)| number(region)))
            .collect();
        let mut registers = Vec::with_capacity(open.schedulers.len());
        let mut descriptors = Vec::with_capacity(open.schedulers.len() * QueueDescriptors::COUNT);
        let mut queues = Vec::with_capacity(open.schedulers.len());
        for (index, groups) in open.schedulers.iter().enumerate() {
            let mut used = hosts.clone();
            for group in open
                .groups
                .iter()
                .filter(|group| groups.contains(&group.id))
            {
                let named = group.regions.iter().flatten().chain([&group.slots]);
                used.extend(named.filter_map(|region| number(*region)));
            }
            let completed: Vec<u32> = (0..groups.len() as u32).collect();
            let capacity: Vec<(u8, u32)> = used
                .iter()
                .enumerate()
                .map(|(order, region)| (*region, groups.len() as u32 + 3 * order as u32))
                .collect();
            let made =
                QueuePair::create(RING_BYTES, groups.len() + 3 * used.len()).and_then(|pair| {
                    let descriptors = pair.duplicate()?;
                    Ok((pair, descriptors))
                });
            let (pair, pair_descriptors) = match made {
                Ok(made) => made,
                Err(error) => {
                    hosted.pool.end(client);
                    hosted.watch.acted(deployment, || Input::Close(client));
                    return Err(format!("a queue pair cannot be made: {error}"));
                }
            };
            descriptors.extend(pair_descriptors.into_array());
            queues.push((
                (client, index as u16),
                Queue {
                    pair,
                    seen: Signals::default(),
                    completed: groups
                        .iter()
                        .zip(&completed)
                        .map(|(group, register)| (*group, *register as usize, 0))
                        .collect(),
                    capacity: capacity
                        .iter()
                        .map(|(region, register)| (*region, *register as usize, None))
                        .collect(),
                    pending: VecDeque::new(),
                    broken: false,
                },
            ));
            registers.push(Registers {
                completed,
                capacity,
            });
        }
        hosted.queues.extend(queues);
        let segments = regions
            .iter()
            .map(|(number, _)| hosted.pool.segments_of(*number))
            .collect();
        let limits = regions
            .iter()
            .map(|(number, _)| hosted.pool.limit_of(*number))
            .collect();
        tracing::info!(
            deployment,
            epoch = open.epoch,
            trial = open.trial,
            session = client,
            schedulers = open.schedulers.len(),
            "an engine opened its session with the buffer pool"
        );
        Ok((
            client,
            Opened {
                regions,
                segments,
                limits,
                registers,
                session: client,
                // `admit` refused a layout of no common version, so this is the agreement.
                version: open.agree(storage::runtime::VERSIONS).ok(),
            },
            descriptors,
        ))
    }

    /// Ends the session `client` of the pool of `deployment` and drops its
    /// queue pairs ([`BufferPool::end`]). Returns whether it was open.
    pub(super) fn close(&mut self, deployment: &str, client: ClientId) -> bool {
        let Some(hosted) = self.deployments.get_mut(deployment) else {
            return false;
        };
        let Some(epoch) = hosted.pool.epoch(client) else {
            return false;
        };
        // What the pool produced goes out first: the session's own
        // completions leave with its queue pairs, the others' are kept.
        hosted.deliver(deployment);
        hosted.pool.end(client);
        hosted.watch.acted(deployment, || Input::Close(client));
        hosted.queues.retain(|queue, _| queue.0 != client);
        hosted.dirty = true;
        tracing::info!(
            deployment,
            epoch,
            session = client,
            "a session with the buffer pool closed"
        );
        true
    }

    /// The update of an epoch on trial is committed
    /// ([`BufferPool::commit_update`]).
    pub(super) fn commit_update(&mut self, deployment: &str, epoch: u64) {
        if let Some(hosted) = self.deployments.get_mut(deployment) {
            hosted.pool.commit_update(epoch);
            hosted.watch.acted(deployment, || Input::Publish(epoch));
            hosted.dirty = true;
        }
    }

    /// The update of an epoch on trial is rolled back, its session closed
    /// ([`BufferPool::roll_back`]).
    pub(super) fn roll_back(&mut self, deployment: &str, epoch: u64) {
        if let Some(hosted) = self.deployments.get_mut(deployment) {
            hosted.pool.roll_back(epoch);
            hosted.watch.acted(deployment, || Input::RollBack(epoch));
            hosted.dirty = true;
        }
    }

    /// The next key of a task is done ([`BufferPool::done`]).
    pub(super) fn done(&mut self, deployment: &str, task: (QueueId, RequestId), tokens: u16) {
        if let Some(hosted) = self.deployments.get_mut(deployment) {
            hosted.pool.done(task, tokens);
            hosted.watch.acted(deployment, || Input::Done(task, tokens));
            hosted.dirty = true;
        }
    }

    /// A task ended and touches its blocks no more ([`BufferPool::ended`]).
    pub(super) fn ended(&mut self, deployment: &str, task: (QueueId, RequestId), ok: bool) {
        if let Some(hosted) = self.deployments.get_mut(deployment) {
            hosted.pool.ended(task, ok);
            hosted.watch.acted(deployment, || Input::Ended(task, ok));
            hosted.dirty = true;
        }
    }

    /// The executor of a task was lost before it reported the task's end: the task failed, and
    /// keeps its blocks until its end is reported ([`BufferPool::lost`]).
    pub(super) fn lost(&mut self, deployment: &str, task: (QueueId, RequestId)) {
        if let Some(hosted) = self.deployments.get_mut(deployment) {
            hosted.pool.lost(task);
            hosted.watch.acted(deployment, || Input::Lost(task));
            hosted.dirty = true;
        }
    }

    /// The peer's connection closed: each of its borrows in every pool is held by its
    /// revocation from now on, which each returned [`Revoke`] asks for, by deployment
    /// ([`BufferPool::borrower_gone`]).
    pub(super) fn peer_gone(&mut self, peer: u64) -> Vec<(String, Revoke)> {
        let mut asked = Vec::new();
        for (deployment, hosted) in &mut self.deployments {
            let revocations = hosted.pool.borrower_gone(peer);
            hosted.dirty |= !revocations.is_empty();
            hosted.watch.acted(deployment, || Input::BorrowerGone(peer));
            asked.extend(
                revocations
                    .into_iter()
                    .map(|revoke| (deployment.clone(), revoke)),
            );
        }
        asked
    }

    /// The revocation `revoke` of a borrow of `deployment`'s pool is done: nothing reads the
    /// borrowed blocks any more ([`BufferPool::revoked`]).
    pub(super) fn revoked(&mut self, deployment: &str, revoke: Revoke) {
        if let Some(hosted) = self.deployments.get_mut(deployment) {
            let (peer, lend) = (revoke.peer(), revoke.lend());
            hosted.dirty |= hosted.pool.revoked(revoke.revoked());
            hosted
                .watch
                .acted(deployment, || Input::Revoked(peer, lend));
        }
    }

    /// The blocks of the lend of `session`'s owner `owner` in `deployment`'s pool, held for
    /// `peer` ([`BufferPool::borrow`]).
    pub(super) fn borrow(
        &mut self,
        deployment: &str,
        peer: u64,
        session: ClientId,
        owner: storage::runtime::OwnerId,
    ) -> Option<crate::buffer_pool::LentBlocks> {
        let hosted = self.deployments.get_mut(deployment)?;
        hosted.dirty = true;
        let lent = hosted.pool.borrow(peer, session, owner);
        hosted
            .watch
            .acted(deployment, || Input::Borrow(peer, session, owner));
        lent
    }

    /// `peer` returned its borrow of `lend` in `deployment`'s pool on its connection
    /// ([`BufferPool::release_borrows`]).
    pub(super) fn release_borrows(
        &mut self,
        deployment: &str,
        peer: u64,
        lend: (ClientId, storage::runtime::OwnerId),
    ) {
        if let Some(hosted) = self.deployments.get_mut(deployment) {
            hosted.dirty |= hosted.pool.release_borrows(peer, lend);
            hosted
                .watch
                .acted(deployment, || Input::ReleaseBorrows(peer, lend));
        }
    }

    /// The lend of `session`'s owner `owner` in `deployment`'s pool ends
    /// ([`BufferPool::give_back`]).
    pub(super) fn give_back(
        &mut self,
        deployment: &str,
        session: ClientId,
        owner: storage::runtime::OwnerId,
    ) {
        if let Some(hosted) = self.deployments.get_mut(deployment) {
            hosted.dirty |= hosted.pool.give_back(session, owner);
            hosted
                .watch
                .acted(deployment, || Input::GiveBack(session, owner));
        }
    }

    /// What every deployment's pool holds on each tier ([`BufferPool::holdings`]), as this
    /// node reports it to the cluster directory.
    pub(super) fn holdings(&mut self) -> Vec<(String, Vec<storage::protocol::Holding>)> {
        self.deployments
            .iter_mut()
            .map(|(deployment, hosted)| {
                hosted.watch.reported(deployment);
                let tiers = hosted
                    .pool
                    .holdings()
                    .into_iter()
                    .map(|(tier, keys, capacity)| storage::protocol::Holding {
                        tier,
                        keys,
                        capacity,
                    })
                    .collect();
                (deployment.clone(), tiers)
            })
            .collect()
    }

    /// Every pool as an operator's listing states it.
    pub(super) fn listing(&self) -> Vec<BufferPoolListing> {
        let listed = |(deployment, hosted): (&String, &Deployment)| BufferPoolListing {
            ..hosted.pool.listing(deployment)
        };
        self.deployments.iter().map(listed).collect()
    }

    /// An exec of the process is under way: no request is taken and no
    /// `completed` word read from now on.
    pub(super) fn freeze(&mut self) {
        self.frozen = true;
    }

    /// Whether the thread is frozen and no task of any pool is outstanding but those of
    /// `quarantined` (by deployment), whose end can no longer be heard: its state may pass to
    /// the process's next image, which keeps the blocks those tasks hold.
    pub(super) fn quiet(&self, quarantined: &BTreeSet<(String, (QueueId, RequestId))>) -> bool {
        self.frozen
            && self.deployments.iter().all(|(deployment, hosted)| {
                let beside: Vec<(QueueId, RequestId)> = quarantined
                    .iter()
                    .filter(|(of, _)| of == deployment)
                    .map(|(_, task)| *task)
                    .collect();
                !hosted.pool.tasks(&beside)
            })
    }

    /// The thread's whole state for the process's next image: the bytes of every
    /// pool's image with its queue pairs, and the queue pairs' descriptors in
    /// their order. The thread is frozen first, and holds nothing afterwards, so
    /// that it writes nothing the next image writes again.
    ///
    /// # Errors
    ///
    /// Fails when a pool cannot be written or a descriptor duplicated.
    pub(super) fn hand_over(&mut self) -> io::Result<(Vec<u8>, Vec<OwnedFd>)> {
        self.frozen = true;
        // The completions the pools produced go into the queue pairs'
        // pending records, which travel in order, and the traces keep them.
        for (deployment, hosted) in &mut self.deployments {
            hosted.deliver(deployment);
        }
        let mut descriptors = Vec::new();
        let mut deployments = Vec::with_capacity(self.deployments.len());
        for (deployment, hosted) in &self.deployments {
            let mut queues = Vec::with_capacity(hosted.queues.len());
            for (queue, served) in &hosted.queues {
                let pair = served.pair.duplicate().map_err(io::Error::other)?;
                descriptors.extend(pair.into_array());
                queues.push(QueueHandoff {
                    queue: *queue,
                    completed: served
                        .completed
                        .iter()
                        .map(|(group, register, _)| (*group, *register as u64))
                        .collect(),
                    capacity: served
                        .capacity
                        .iter()
                        .map(|(region, register, _)| (*region, *register as u64))
                        .collect(),
                    pending: served.pending.iter().cloned().collect(),
                    broken: served.broken,
                });
            }
            deployments.push((
                deployment.clone(),
                crate::buffer_pool::serde_image::PoolRef(&hosted.pool),
                hosted.next,
                queues,
            ));
        }
        let bytes = rmp_serde::to_vec(&Handoff { deployments }).map_err(io::Error::other)?;
        self.deployments.clear();
        Ok((bytes, descriptors))
    }

    /// The pools a predecessor passed on in this build's image format,
    /// each checked, with their queue pairs, which go on from the indices
    /// the predecessor published.
    fn resume(
        bytes: &[u8],
        descriptors: Vec<OwnedFd>,
        limits: (u64, u64),
    ) -> io::Result<BTreeMap<String, Deployment>> {
        let handoff: Handoff<crate::buffer_pool::serde_image::PoolOwned> =
            rmp_serde::from_slice(bytes).map_err(io::Error::other)?;
        let mut descriptors = descriptors.into_iter();
        let mut deployments = BTreeMap::new();
        for (deployment, pool_owned, next, queues) in handoff.deployments {
            let mut pool = pool_owned.0;
            pool.check().map_err(|inconsistency| {
                io::Error::other(format!(
                    "the buffer pool of {deployment} passed on is inconsistent: {inconsistency}"
                ))
            })?;
            // The settings the server serves with after the exec bound the tasks that start from
            // now on, and the trace its options start once it runs records them in the pool's
            // image.
            pool.set_deadlines(
                Duration::from_nanos(limits.0),
                Duration::from_nanos(limits.1),
            );
            // The server's options start a watch of the pool once it runs.
            let mut hosted = Deployment::new(&deployment, limits, None);
            hosted.pool = pool;
            hosted.next = next;
            for queue in queues {
                let descriptors_of_queue =
                    QueueDescriptors::take(&mut descriptors).ok_or_else(|| {
                        io::Error::new(
                            io::ErrorKind::InvalidData,
                            "a queue pair's descriptors are missing",
                        )
                    })?;
                let pair =
                    QueuePair::open(descriptors_of_queue, false).map_err(io::Error::other)?;
                hosted.queues.insert(
                    queue.queue,
                    Queue {
                        pair,
                        seen: Signals::default(),
                        completed: queue
                            .completed
                            .into_iter()
                            .map(|(group, register)| (group, register as usize, 0))
                            .collect(),
                        capacity: queue
                            .capacity
                            .into_iter()
                            .map(|(region, register)| (region, register as usize, None))
                            .collect(),
                        pending: queue.pending.into(),
                        broken: queue.broken,
                    },
                );
            }
            deployments.insert(deployment, hosted);
        }
        Ok(deployments)
    }
}
