//! The chain values and block digests of waiting requests' prompts, hashed on threads beside the
//! scheduler's.
//!
//! Registering a request in the serving machine names every block of its prompt by the SHA-256
//! chain of the blocks before it, and its admission looks each appended context's blocks up by
//! their digests (`hlse_core::contexts::Chained`): about 3 ms of host time for the chain of
//! a 129K-token prompt in 64-token blocks and about 2 ms for the digests of each appended
//! context, which on the scheduler's thread delay every request behind it. A request's chain and
//! digests are hashed here as it is queued, and the arrival carries them to the machine, which
//! takes them only when they are of the record it registers and of its current declaration and
//! hashes the record itself otherwise. A request admitted before its hashing ends waits for it:
//! the hashing is under way, and computing it again would only add to the wait.

use std::collections::HashMap;
use std::num::NonZeroUsize;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, mpsc};
use std::thread::JoinHandle;

use hlse_core::contexts::{Chained, ContextDecl};
use hlse_core::key::Key;
use proto::request::RequestId;

/// A prompt to hash, the declaration its digests are keyed by, and where its chain goes.
struct Job {
    salt: Vec<u8>,
    prompt: Vec<u32>,
    block_size: usize,
    /// The machine's computation identity and its contexts.
    computation: Key,
    decls: Arc<[ContextDecl]>,
    cancelled: Arc<AtomicBool>,
    done: mpsc::SyncSender<Option<Chained>>,
}

enum Entry {
    InFlight {
        cancelled: Arc<AtomicBool>,
        rx: mpsc::Receiver<Option<Chained>>,
    },
    Ready(Option<Chained>),
}

/// Immutable prompt-hashing inputs passed to [`Chains::hash`].
pub(super) struct HashJob {
    pub(super) id: RequestId,
    pub(super) salt: Vec<u8>,
    pub(super) prompt: Vec<u32>,
    pub(super) block_size: usize,
    pub(super) computation: Key,
    pub(super) decls: Arc<[ContextDecl]>,
}

/// Unit of background work executed on the [`Chains`] hashing thread pool.
enum QueueItem {
    Prompt(Job),
    Task(Box<dyn FnOnce() + Send + 'static>),
}

/// The chains of the waiting requests, hashed or under way.
pub(super) struct Chains {
    jobs: Option<crossbeam_channel::Sender<QueueItem>>,
    threads: Vec<JoinHandle<()>>,
    /// Coalescing wakeup pinged whenever any background hash completes so the scheduler loop
    /// never blocks waiting on `recv()`.
    ready_tx: crossbeam_channel::Sender<()>,
    ready_rx: crossbeam_channel::Receiver<()>,
    pending: HashMap<RequestId, Entry>,
}

impl Chains {
    /// No hashing thread: no job is accepted, and every arrival hashes its record itself until
    /// the scheduler's owner starts its threads ([`Self::start`]).
    pub(super) fn new() -> Self {
        let (ready_tx, ready_rx) = crossbeam_channel::bounded(1);
        Self {
            jobs: None,
            threads: Vec::new(),
            ready_tx,
            ready_rx,
            pending: HashMap::new(),
        }
    }

    /// Coalescing notification channel pinged whenever any prompt chain finishes hashing.
    pub(super) fn ready(&self) -> &crossbeam_channel::Receiver<()> {
        &self.ready_rx
    }

    /// Stops and joins any running hashing threads, cancelling queued jobs first.
    fn stop(&mut self) {
        for (_, entry) in self.pending.drain() {
            if let Entry::InFlight { cancelled, .. } = entry {
                cancelled.store(true, Ordering::Relaxed);
            }
        }
        self.jobs.take();
        for handle in self.threads.drain(..) {
            let _ = handle.join();
        }
    }

    /// Starts `threads` hashing threads, which end and are joined once the scheduler drops this:
    /// a burst of long prompts arriving together is hashed that many at a time while the
    /// scheduler's thread admits the ones already hashed. The process sizes them by the CPUs its
    /// other threads leave ([`threads`]).
    pub(super) fn start(&mut self, threads: NonZeroUsize) {
        self.stop();
        let (jobs, queue) = crossbeam_channel::unbounded::<QueueItem>();
        let mut handles = Vec::with_capacity(threads.get());
        for index in 0..threads.get() {
            let queue = queue.clone();
            let ready = self.ready_tx.clone();
            let started = std::thread::Builder::new()
                .name(format!("chains-{index}"))
                .spawn(move || {
                    for item in queue {
                        match item {
                            QueueItem::Prompt(job) => {
                                if job.cancelled.load(Ordering::Relaxed) {
                                    continue;
                                }
                                let chain = Chained::new(
                                    job.salt,
                                    job.prompt,
                                    Vec::new(),
                                    job.block_size,
                                    job.computation,
                                    &job.decls,
                                );
                                // A request that ended before its admission left no receiver.
                                if job.done.send(chain).is_ok() {
                                    let _ = ready.try_send(());
                                }
                            }
                            QueueItem::Task(work) => {
                                work();
                                let _ = ready.try_send(());
                            }
                        }
                    }
                });
            match started {
                Ok(handle) => handles.push(handle),
                Err(error) => {
                    tracing::warn!(%error, "a thread hashing prompt chains could not start");
                }
            }
        }
        if !handles.is_empty() {
            self.jobs = Some(jobs);
            self.threads = handles;
        }
    }

    /// Hashes the prompt chain described by `request` on the background pool.
    ///
    /// Ended requests cancel their pending entries in O(1) via [`Self::cancel`] on removal,
    /// avoiding a full-table scan on every arrival. The `_held` parameter is retained only for
    /// call-site compatibility with the arrival caller until its signature is updated in tandem.
    pub(super) fn hash(&mut self, request: HashJob, _held: impl Fn(&RequestId) -> bool) {
        let HashJob {
            id,
            salt,
            prompt,
            block_size,
            computation,
            decls,
        } = request;
        let Some(jobs) = &self.jobs else {
            return;
        };
        let (done, rx) = mpsc::sync_channel(1);
        let cancelled = Arc::new(AtomicBool::new(false));
        let job = Job {
            salt,
            prompt,
            block_size,
            computation,
            decls,
            cancelled: Arc::clone(&cancelled),
            done,
        };
        // Threads that ended leave the arrival to hash its record itself.
        if jobs.send(QueueItem::Prompt(job)).is_ok()
            && let Some(Entry::InFlight { cancelled: old, .. }) =
                self.pending.insert(id, Entry::InFlight { cancelled, rx })
        {
            old.store(true, Ordering::Relaxed);
        }
    }

    /// Executes `work` on the background hashing pool when worker threads are running, or runs it
    /// synchronously before returning when no threads were started (single-threaded unit tests).
    /// Returns a single-shot receiver whose value is immediately ready when executed inline.
    pub(super) fn run_task<T: Send + 'static>(
        &self,
        work: impl FnOnce() -> T + Send + 'static,
    ) -> mpsc::Receiver<T> {
        let (tx, rx) = mpsc::sync_channel(1);
        let task: Box<dyn FnOnce() + Send + 'static> = Box::new(move || {
            let _ = tx.send(work());
        });
        if let Some(jobs) = &self.jobs {
            if let Err(crossbeam_channel::SendError(QueueItem::Task(fallback))) =
                jobs.send(QueueItem::Task(task))
            {
                fallback();
            }
        } else {
            task();
        }
        rx
    }

    /// Cancels any pending background hash for `id`.
    pub(super) fn cancel(&mut self, id: RequestId) {
        if let Some(Entry::InFlight { cancelled, .. }) = self.pending.remove(&id) {
            cancelled.store(true, Ordering::Relaxed);
        }
    }

    /// Polls `id`'s background hash without blocking, transitioning completed entries to `Ready`.
    /// Returns `true` while a background thread is still actively hashing `id`.
    pub(super) fn is_hashing(&mut self, id: RequestId) -> bool {
        let state = match self.pending.get(&id) {
            Some(Entry::InFlight { rx, .. }) => match rx.try_recv() {
                Ok(chain) => Some(Some(chain)),
                Err(mpsc::TryRecvError::Disconnected) => Some(None),
                Err(mpsc::TryRecvError::Empty) => return true,
            },
            Some(Entry::Ready(_)) | None => return false,
        };
        match state {
            Some(Some(chain)) => {
                self.pending.insert(id, Entry::Ready(chain));
            }
            Some(None) => {
                self.pending.remove(&id);
            }
            None => {}
        }
        false
    }

    /// Takes the already-finished chain of request `id` without ever blocking the scheduler
    /// thread; returns `None` if `id` was not hashed or is still in flight.
    pub(super) fn try_take(&mut self, id: RequestId) -> Option<Chained> {
        if self.is_hashing(id) {
            return None;
        }
        match self.pending.remove(&id) {
            Some(Entry::Ready(chain)) => chain,
            Some(Entry::InFlight { cancelled, .. }) => {
                cancelled.store(true, Ordering::Relaxed);
                None
            }
            None => None,
        }
    }
}

impl Drop for Chains {
    fn drop(&mut self) {
        self.stop();
    }
}

/// The hashing threads of each of a process's `schedulers` schedulers, out of the `cpus` the
/// process may run on (`std::thread::available_parallelism`): what the process's dedicated
/// threads leave, shared evenly among the schedulers, at least one each. The dedicated threads
/// are the host work pool's `host` threads (half the CPUs unless the deployment states its own,
/// `ModelRunner::host_threads`), one worker thread for each of the process's `ranks`, and the
/// schedulers' own threads. A burst of arrivals then hashes on CPUs no serving thread holds, and
/// a host of few CPUs still hashes beside each scheduler on one thread.
pub(crate) fn threads(cpus: usize, host: usize, ranks: usize, schedulers: usize) -> NonZeroUsize {
    let free = cpus.saturating_sub(host + ranks + schedulers);
    NonZeroUsize::new(free / schedulers.max(1)).unwrap_or(NonZeroUsize::MIN)
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroUsize;
    use std::sync::Arc;
    use std::time::Duration;

    use hlse_core::contexts::{ContextDecl, Kind};
    use proto::request::RequestId;

    use super::{Chains, HashJob, threads};

    #[test]
    fn hashing_takes_the_cpus_the_dedicated_threads_leave_shared_among_the_schedulers() {
        // 144 CPUs: 72 host threads, 4 ranks and 2 schedulers leave 66, 33 per scheduler.
        assert_eq!(threads(144, 72, 4, 2).get(), 33);
        // A host the dedicated threads fill still hashes on one thread a scheduler.
        assert_eq!(threads(8, 4, 4, 1).get(), 1);
    }

    #[test]
    fn try_take_never_blocks_cancels_and_joins_threads_on_drop() {
        let mut chains = Chains::new();
        chains.start(NonZeroUsize::new(1).unwrap());
        let decls: Arc<[ContextDecl]> = vec![ContextDecl::new("kv", Kind::Append, 0, true)].into();
        let req = RequestId(7);
        chains.hash(
            HashJob {
                id: req,
                salt: vec![1, 2, 3],
                prompt: vec![10, 20, 30, 40],
                block_size: 2,
                computation: super::Key([1; 32]),
                decls: Arc::clone(&decls),
            },
            |_| true,
        );

        // Wait on the coalescing ready channel (never blocking in try_take).
        chains
            .ready()
            .recv_timeout(Duration::from_secs(5))
            .expect("ready channel should fire once hash finishes");
        assert!(!chains.is_hashing(req));
        let chained = chains.try_take(req);
        assert!(chained.is_some());
        assert!(chains.try_take(req).is_none());

        // Cancel drops the pending entry cleanly; Drop joins worker threads.
        let cancelled = RequestId(8);
        chains.hash(
            HashJob {
                id: cancelled,
                salt: vec![4, 5, 6],
                prompt: vec![1; 64],
                block_size: 2,
                computation: super::Key([1; 32]),
                decls,
            },
            |_| true,
        );
        chains.cancel(cancelled);
        assert!(!chains.is_hashing(cancelled));
        assert!(chains.try_take(cancelled).is_none());
        drop(chains);
    }
}
