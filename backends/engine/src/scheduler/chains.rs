//! The chain values and block digests of waiting requests' prompts, hashed on threads beside the
//! scheduler's.
//!
//! Registering a request in the serving machine names every block of its prompt by the SHA-256
//! chain of the blocks before it, and its admission looks each appended context's blocks up by
//! their digests (`evoserve_core::contexts::Chained`): about 3 ms of host time for the chain of
//! a 129K-token prompt in 64-token blocks and about 2 ms for the digests of each appended
//! context, which on the scheduler's thread delay every request behind it. A request's chain and
//! digests are hashed here as it is queued, and the arrival carries them to the machine, which
//! takes them only when they are of the record it registers and of its current declaration and
//! hashes the record itself otherwise. A request admitted before its hashing ends waits for it:
//! the hashing is under way, and computing it again would only add to the wait.

use std::collections::HashMap;
use std::num::NonZeroUsize;
use std::sync::{Arc, mpsc};

use evoserve_core::contexts::{Chained, ContextDecl};
use proto::request::RequestId;

/// A prompt to hash, the declaration its digests are keyed by, and where its chain goes.
struct Job {
    salt: Vec<u8>,
    prompt: Vec<u32>,
    block_size: usize,
    /// The machine's declaration version and its contexts.
    version: usize,
    decls: Arc<[ContextDecl]>,
    done: mpsc::SyncSender<Option<Chained>>,
}

/// The chains of the waiting requests, hashed or under way.
pub(super) struct Chains {
    jobs: crossbeam_channel::Sender<Job>,
    pending: HashMap<RequestId, mpsc::Receiver<Option<Chained>>>,
}

impl Chains {
    /// No hashing thread: no job is accepted, and every arrival hashes its record itself until
    /// the scheduler's owner starts its threads ([`Self::start`]).
    pub(super) fn new() -> Self {
        let (jobs, _) = crossbeam_channel::unbounded::<Job>();
        Self {
            jobs,
            pending: HashMap::new(),
        }
    }

    /// Starts `threads` hashing threads, which end once the scheduler drops this: a burst of long
    /// prompts arriving together is hashed that many at a time while the scheduler's thread admits
    /// the ones already hashed. The process sizes them by the CPUs its other threads leave
    /// ([`threads`]).
    pub(super) fn start(&mut self, threads: NonZeroUsize) {
        let (jobs, queue) = crossbeam_channel::unbounded::<Job>();
        for index in 0..threads.get() {
            let queue = queue.clone();
            let started = std::thread::Builder::new()
                .name(format!("chains-{index}"))
                .spawn(move || {
                    for job in queue {
                        let chain = Chained::new(
                            job.salt,
                            job.prompt,
                            Vec::new(),
                            job.block_size,
                            job.version,
                            &job.decls,
                        );
                        // A request that ended before its admission left no receiver.
                        let _ = job.done.send(chain);
                    }
                });
            if let Err(error) = started {
                tracing::warn!(%error, "a thread hashing prompt chains could not start");
            }
        }
        self.jobs = jobs;
    }

    /// Hashes the chain of request `id`'s prompt `prompt` (with no input) under `salt`, in
    /// blocks of `block_size` positions, and the digests of its blocks in each context of
    /// `decls` that appends, as the machine's declaration `version` keys them. The chains of
    /// requests `held` no longer names are dropped first, so a request that ended before its
    /// admission leaves nothing behind.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn hash(
        &mut self,
        id: RequestId,
        salt: Vec<u8>,
        prompt: Vec<u32>,
        block_size: usize,
        version: usize,
        decls: Arc<[ContextDecl]>,
        held: impl Fn(&RequestId) -> bool,
    ) {
        self.pending.retain(|id, _| held(id));
        let (done, chain) = mpsc::sync_channel(1);
        let job = Job {
            salt,
            prompt,
            block_size,
            version,
            decls,
            done,
        };
        // Threads that ended leave the arrival to hash its record itself.
        if self.jobs.send(job).is_ok() {
            self.pending.insert(id, chain);
        }
    }

    /// The chain of request `id`, waiting for its hashing to end; `None` for a request whose
    /// chain was not asked.
    pub(super) fn take(&mut self, id: RequestId) -> Option<Chained> {
        self.pending.remove(&id)?.recv().ok().flatten()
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
    use super::threads;

    #[test]
    fn hashing_takes_the_cpus_the_dedicated_threads_leave_shared_among_the_schedulers() {
        // 144 CPUs: 72 host threads, 4 ranks and 2 schedulers leave 66, 33 per scheduler.
        assert_eq!(threads(144, 72, 4, 2).get(), 33);
        // A host the dedicated threads fill still hashes on one thread a scheduler.
        assert_eq!(threads(8, 4, 4, 1).get(), 1);
    }
}
