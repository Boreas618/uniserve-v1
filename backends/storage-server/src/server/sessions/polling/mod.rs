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
//! An exec of the process freezes the thread: it takes no request and reads
//! no `completed` word, so no work starts, while the tasks run to their end
//! and their completions are written. Once no task is outstanding, but those
//! whose end can no longer be heard (a task of another host whose helper's
//! connection failed, [`BufferPool::lost`]), the thread's whole state, every
//! pool's image with its queue pairs and the blocks such tasks hold, passes to
//! the process's next image ([`Pools::hand_over`], [`Thread::start`]); the
//! queue pairs keep their indices, and requests submitted meanwhile wait in
//! the rings.

mod deployment;

use std::collections::{BTreeMap, BTreeSet};
use std::io;
use std::os::fd::{AsFd, BorrowedFd, OwnedFd};
use std::path::PathBuf;
use std::sync::{Arc, mpsc};
use std::thread::JoinHandle;
use std::time::Duration;

use serde::{Deserialize, Serialize};
use service::{Wake, Waker};
use storage::protocol::{BufferPoolListing, ErrorKind, Holding, RetainedWeights, Segment};
use storage::runtime::{Open, Opened, OwnerId, RequestId};

use self::deployment::{Deployment, QueueHandoff};
#[cfg(doc)]
use crate::buffer_pool::BufferPool;
use crate::buffer_pool::serde_image::{PoolOwned, PoolOwnedFormat13};
use crate::buffer_pool::{ClientId, FORMATS, LentBlocks, QueueId, Revoke};
use crate::server::holders::Holders;
use crate::timer::monotonic;

pub(in crate::server) use self::deployment::Grant;
pub(super) use self::deployment::{Copy, Granters, HostPart, Notice, Seen};

/// Work the main loop sends the thread, run with the thread's state.
pub(super) type Work = Box<dyn FnOnce(&mut Pools) + Send>;

/// The thread's state as it crosses an exec of the process: per deployment,
/// its pool `P` (borrowed to write it, owned to read it), the number of its
/// next session and its queue pairs; the queue pairs' descriptors
/// (`storage::QueueDescriptors`) travel apart, in this order.
#[derive(Serialize, Deserialize)]
struct Handoff<P> {
    deployments: Vec<(String, P, ClientId, Vec<QueueHandoff>)>,
}

/// What sends the main loop notices and wakes it: the buffer pool's
/// thread, and the helpers that talk to other hosts for its tasks.
#[derive(Clone)]
pub(in crate::server) struct Notifier {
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
    notices: mpsc::Receiver<Notice>,
    /// The read end of the pipe a notice wakes the main loop through.
    wake: OwnedFd,
    notifier: Notifier,
    thread: Option<JoinHandle<()>>,
}

impl Thread {
    /// Starts the thread: with no pool, or going on with the state a
    /// predecessor passed on (`image`, the bytes of [`Pools::hand_over`] in
    /// an image format this build reads, that format, and the queue pairs'
    /// descriptors in its order). `limits` is how long a transfer and a put to the remote store
    /// may take, in nanoseconds.
    ///
    /// # Errors
    ///
    /// Fails when the pipe or the thread cannot be made, or the state
    /// passed on cannot be made again.
    pub(super) fn start(
        limits: (u64, u64),
        image: Option<(Vec<u8>, u32, Vec<OwnedFd>)>,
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
                    Some((bytes, format, descriptors)) => {
                        Pools::resume(&bytes, format, descriptors, limits)
                    }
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
        self.report_retired();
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
    /// asked while no trace records, which would hold the pools' limits only from an image.
    pub(super) fn limit(&mut self, limits: (u64, u64)) {
        self.limits = limits;
        let (transfer, put) = (
            Duration::from_nanos(limits.0),
            Duration::from_nanos(limits.1),
        );
        for hosted in self.deployments.values_mut() {
            hosted.set_deadlines(transfer, put);
        }
    }

    /// From now on, records each pool's trace in `trace`; a pool's trace starts again from its
    /// image.
    pub(super) fn watch(&mut self, trace: Option<PathBuf>) {
        for (deployment, hosted) in &mut self.deployments {
            hosted.rewatch(deployment, trace.as_deref());
        }
        self.trace = trace;
    }

    /// Sleeps after a turn that found nothing, until an engine publishes
    /// what the thread waits for on one of its queue pairs, the main loop
    /// sends work (`waker`), or the earliest task deadline of any pool
    /// passes.
    fn sleep(&mut self, waker: &mut Waker) {
        let frozen = self.frozen;
        let armed = self
            .deployments
            .values()
            .all(|hosted| hosted.arm_queues(frozen));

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
        hosted.grant(deployment, region, grant, holders)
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
        hosted.withdraw(deployment, region, segment)
    }

    /// The granter of each entry of every deployment's pool tables ([`Deployment::granters`]),
    /// which an exec passes on beside the pools' images.
    pub(super) fn granters(&self) -> Vec<(String, Granters)> {
        self.deployments
            .iter()
            .map(|(deployment, hosted)| (deployment.clone(), hosted.granters()))
            .collect()
    }

    /// Takes the granters a predecessor image passed on ([`Self::granters`]). A pool's entry
    /// passed on without one has no granter: no live epoch granted it.
    pub(super) fn resume_granters(&mut self, granters: Vec<(String, Granters)>) {
        for (deployment, granted) in granters {
            if let Some(hosted) = self.deployments.get_mut(&deployment) {
                hosted.resume_granters(granted);
            }
        }
    }

    /// The entries of every deployment's pool tables whose storage this host's ledger held at
    /// their grant ([`Deployment::seen`]), which an exec passes on beside the pools' images.
    pub(super) fn seen(&self) -> Vec<(String, Seen)> {
        self.deployments
            .iter()
            .map(|(deployment, hosted)| (deployment.clone(), hosted.seen()))
            .collect()
    }

    /// Takes the entries a predecessor image passed on as seen at their grant
    /// ([`Self::seen`]). An entry passed on without that record is judged by whether this host
    /// sees its region's storage.
    pub(super) fn resume_seen(&mut self, seen: Vec<(String, Seen)>) {
        for (deployment, entries) in seen {
            if let Some(hosted) = self.deployments.get_mut(&deployment) {
                hosted.resume_seen(entries);
            }
        }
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
        let (limits, trace) = (self.limits, self.trace.as_deref());
        let hosted = self
            .deployments
            .entry(deployment.to_owned())
            .or_insert_with(|| Deployment::new(deployment, limits, trace));
        hosted.open(deployment, open)
    }

    /// Ends the session `client` of the pool of `deployment` and drops its
    /// queue pairs ([`BufferPool::end`]). Returns whether it was open.
    pub(super) fn close(&mut self, deployment: &str, client: ClientId) -> bool {
        self.deployments
            .get_mut(deployment)
            .is_some_and(|hosted| hosted.close(deployment, client))
    }

    /// Retires the host region `region` of `deployment`'s pool, which no session names
    /// ([`BufferPool::retire_region`]): returns whether it is retired now, so that its memory may
    /// be released. One whose blocks are still held is reported by
    /// [`Notice::HostRegionRetired`] once nothing holds them, unless a session names it before.
    /// A region the pool does not name holds nothing: it is retired.
    pub(super) fn retire_region(&mut self, deployment: &str, region: &str) -> bool {
        self.deployments
            .get_mut(deployment)
            .is_none_or(|hosted| hosted.retire_region(deployment, region))
    }

    /// Attaches a temporary switch host region to open session `client` in `deployment`'s pool.
    pub(super) fn attach_host(
        &mut self,
        deployment: &str,
        client: ClientId,
        attach: &storage::runtime::HostAttachment,
    ) -> Result<(u8, u32), String> {
        let Some(hosted) = self.deployments.get_mut(deployment) else {
            return Err(format!("deployment {deployment} has no open buffer pool"));
        };
        hosted.attach_host(deployment, client, attach)
    }

    /// Detaches host region `region` from open session `client` in `deployment`'s pool.
    /// Returns `(retired, unnamed)`.
    pub(super) fn detach_host(
        &mut self,
        deployment: &str,
        client: ClientId,
        region: &str,
    ) -> (bool, bool) {
        self.deployments
            .get_mut(deployment)
            .map_or((true, true), |hosted| {
                hosted.detach_host(deployment, client, region)
            })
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

    /// Goes on waiting for the host region `region` of `deployment`'s pool to retire, as a
    /// predecessor of this process asked ([`Self::retire_region`]).
    pub(super) fn watch_retiring(&mut self, deployment: &str, region: &str) {
        if let Some(hosted) = self.deployments.get_mut(deployment) {
            hosted.watch_retiring(region);
        }
    }

    /// The update of an epoch on trial is committed
    /// ([`BufferPool::commit_update`]).
    pub(super) fn commit_update(&mut self, deployment: &str, epoch: u64) {
        if let Some(hosted) = self.deployments.get_mut(deployment) {
            hosted.commit_update(deployment, epoch);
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

    /// A task ended and touches its blocks no more ([`BufferPool::ended`]).
    pub(super) fn ended(&mut self, deployment: &str, task: (QueueId, RequestId), ok: bool) {
        if let Some(hosted) = self.deployments.get_mut(deployment) {
            hosted.ended(deployment, task, ok);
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

    /// What every deployment's pool holds on each tier ([`BufferPool::holdings`]), as this
    /// node reports it to the cluster directory.
    pub(super) fn holdings(&mut self) -> Vec<(String, Vec<Holding>)> {
        self.deployments
            .iter_mut()
            .map(|(deployment, hosted)| (deployment.clone(), hosted.holdings(deployment)))
            .collect()
    }

    /// Every pool as an operator's listing states it.
    pub(super) fn listing(&self) -> Vec<BufferPoolListing> {
        self.deployments
            .iter()
            .map(|(deployment, hosted)| hosted.listing(deployment))
            .collect()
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
            && self
                .deployments
                .iter()
                .all(|(deployment, hosted)| hosted.is_quiet(deployment, quarantined))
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
            deployments.push(hosted.hand_over(deployment, &mut descriptors)?);
        }
        let bytes = rmp_serde::to_vec(&Handoff { deployments }).map_err(io::Error::other)?;
        self.deployments.clear();
        Ok((bytes, descriptors))
    }

    /// The pools a predecessor passed on in image format `format`, which
    /// this build reads ([`FORMATS`]: the state's reader checked it), each
    /// checked, with their queue pairs, which go on from the indices the
    /// predecessor published.
    fn resume(
        bytes: &[u8],
        format: u32,
        descriptors: Vec<OwnedFd>,
        limits: (u64, u64),
    ) -> io::Result<BTreeMap<String, Deployment>> {
        let passed: Vec<(String, PoolOwned, ClientId, Vec<QueueHandoff>)> = match format {
            13 => {
                let handoff: Handoff<PoolOwnedFormat13> =
                    rmp_serde::from_slice(bytes).map_err(io::Error::other)?;
                handoff
                    .deployments
                    .into_iter()
                    .map(|(deployment, PoolOwnedFormat13(pool), next, queues)| {
                        (deployment, pool, next, queues)
                    })
                    .collect()
            }
            newest if newest == FORMATS.newest() => {
                let handoff: Handoff<PoolOwned> =
                    rmp_serde::from_slice(bytes).map_err(io::Error::other)?;
                handoff.deployments
            }
            other => {
                return Err(io::Error::other(format!(
                    "the buffer pools' image is of format {other}; this build reads formats {FORMATS}"
                )));
            }
        };
        let mut descriptors = descriptors.into_iter();
        let mut deployments = BTreeMap::new();
        for (deployment, pool_owned, next, queues) in passed {
            let hosted = Deployment::resume(
                &deployment,
                pool_owned,
                next,
                queues,
                &mut descriptors,
                limits,
            )?;
            deployments.insert(deployment, hosted);
        }
        Ok(deployments)
    }
}
