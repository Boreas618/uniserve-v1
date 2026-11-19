//! The compile queue (design section 6.2).
//!
//! One module path is one build. A `resolve` that misses its module submits a
//! build; when a build is already queued or running for the same path, the
//! later request shares it.
//!
//! The queue is ordered by arrival. A build starts only when two limits allow
//! it: [`Limits::max_jobs`] builds at once, and the host has
//! [`Limits::host_reserve`] bytes of memory left after the peak one build
//! declares ([`Limits::peak_memory`]) would be spent. A build that cannot start
//! waits in the queue, in its place; the only resource the Build Server
//! rations is host memory.
//!
//! A build's state is `Queued`, `Building`, `Committed` or `Failed` with the
//! build's log; its waiters are told when it ends.

use std::collections::VecDeque;
use std::path::PathBuf;

use crate::store::ModulePath;

/// How many builds may run at once, how much host memory must stay free, and
/// how much each build reserves. Each is a declared option of the Build Server
/// (`--max-jobs`, `--host-reserve`, `--peak-memory`) with the documented
/// default [`Limits::default`] states.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Limits {
    /// The number of builds that may run at the same time, which is also the
    /// number of compiler processes each build may run: a compile request's
    /// job limit and cargo's `--jobs`. 4 unless stated.
    pub max_jobs: usize,
    /// The host memory that must remain available before a build starts, in
    /// bytes. 8 GiB unless stated.
    pub host_reserve: u64,
    /// The peak host memory one build reserves, in bytes
    /// ([`Limits::peak_memory_for`] unless stated).
    pub peak_memory: u64,
}

impl Limits {
    /// The peak host memory of one build of `jobs` compiler processes: cargo
    /// runs `jobs` rustc processes of up to 2 GiB each, so the larger of
    /// `jobs` × 2 GiB and 16 GiB.
    pub fn peak_memory_for(jobs: usize) -> u64 {
        const GIB: u64 = 1 << 30;
        (jobs as u64 * 2 * GIB).max(16 * GIB)
    }
}

impl Default for Limits {
    fn default() -> Self {
        let max_jobs = 4;
        Self {
            max_jobs,
            host_reserve: 8 << 30,
            peak_memory: Self::peak_memory_for(max_jobs),
        }
    }
}

/// The state of one build.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BuildState {
    Queued,
    Building,
    Committed,
    Failed(String),
}

/// One build: one module path, its state and who waits for it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Build {
    pub path: ModulePath,
    pub state: BuildState,
    /// The waiters' identities, which the server uses to wake a `resolve`.
    pub waiters: Vec<u64>,
}

impl Build {
    /// The directory this build publishes to, as the queue keys it.
    pub fn key(&self) -> PathBuf {
        self.path.relative()
    }
}

/// The queue of builds.
#[derive(Debug, Default)]
pub struct Builder {
    /// Queued builds, by arrival.
    queued: VecDeque<Build>,
    /// Builds that have started.
    running: Vec<Build>,
    /// Completed builds, kept until their waiters collected the state.
    finished: Vec<Build>,
    limits: Limits,
}

impl Builder {
    pub fn new(limits: Limits) -> Self {
        Self {
            queued: VecDeque::new(),
            running: Vec::new(),
            finished: Vec::new(),
            limits,
        }
    }

    /// Submits a build for a module path on behalf of `waiter`, or joins the
    /// build already queued or running for it. The build carries the waiter
    /// until it ends ([`Self::finish`]).
    pub fn submit(&mut self, path: &ModulePath, waiter: u64) {
        let key = path.relative();
        if let Some(build) = self
            .queued
            .iter_mut()
            .chain(self.running.iter_mut())
            .find(|build| build.key() == key)
        {
            build.waiters.push(waiter);
            return;
        }

        // A path the queue knew as ended is submitted again only when its
        // module left the store; the new build replaces what the queue knew.
        self.finished.retain(|build| build.key() != key);
        self.queued.push_back(Build {
            path: path.clone(),
            state: BuildState::Queued,
            waiters: vec![waiter],
        });
    }

    /// The builds that may start now, in arrival order, given the host's
    /// available memory and the peak each build reserves
    /// ([`Limits::peak_memory`]).
    pub fn start(&mut self, available_host_bytes: u64) -> Vec<ModulePath> {
        let mut started = Vec::new();
        let mut free = available_host_bytes.saturating_sub(self.limits.host_reserve);
        while self.running.len() < self.limits.max_jobs && self.limits.peak_memory <= free {
            let Some(mut build) = self.queued.pop_front() else {
                break;
            };
            build.state = BuildState::Building;
            free -= self.limits.peak_memory;
            started.push(build.path.clone());
            self.running.push(build);
        }
        started
    }

    /// Records that a running build ended, and returns the builds whose
    /// waiters must be told.
    pub fn finish(&mut self, path: &ModulePath, result: Result<(), String>) -> Option<Build> {
        let position = self.running.iter().position(|build| &build.path == path)?;
        let mut build = self.running.remove(position);
        build.state = match result {
            Ok(()) => BuildState::Committed,
            Err(log) => BuildState::Failed(log),
        };
        self.finished.push(build.clone());
        Some(build)
    }

    /// The state of a build that was submitted, once it is known.
    pub fn state(&self, path: &ModulePath) -> Option<BuildState> {
        self.running
            .iter()
            .chain(self.queued.iter())
            .chain(self.finished.iter())
            .find(|build| &build.path == path)
            .map(|build| build.state.clone())
    }

    /// The number of queued and running builds.
    pub fn pending(&self) -> usize {
        self.queued.len() + self.running.len()
    }

    /// The number of running builds.
    pub fn running(&self) -> usize {
        self.running.len()
    }

    /// Fails every queued build with `message`, and returns them: what the
    /// queue does when the host's memory cannot be read, since a build is
    /// started only against it.
    pub fn fail_queued(&mut self, message: &str) -> Vec<Build> {
        let failed: Vec<Build> = self
            .queued
            .drain(..)
            .map(|mut build| {
                build.state = BuildState::Failed(message.to_owned());
                build
            })
            .collect();
        self.finished.extend(failed.iter().cloned());
        failed
    }
}
