//! The server's side of the KV storage (L3), which its Mooncake connector
//! serves.
//!
//! The server runs the connector ([`crate::mooncake`]) as a child process
//! and starts it again when it ends. The connector says hello on its channel as
//! [`Role::Connector`](::storage::protocol::Role::Connector); the server
//! sends it every part of a buffer pool's host region as a pool of pages
//! and its tasks as events, and the connector reports each task's results
//! with [`Request::Finished`](::storage::protocol::Request::Finished).
//!
//! While no connector is connected, L3 holds nothing: a task fails at once.
//! A connector that ends loses its tasks in flight.
//!
//! A task is the buffer pool's own, or a head's of another host
//! ([`Request::Pages`](::storage::protocol::Request::Pages)), which runs a
//! task of its buffer pool that touches the part of a rank of this host and
//! receives the results as an event.

use std::collections::{BTreeSet, HashMap};
use std::os::fd::{BorrowedFd, OwnedFd};
use std::sync::Arc;

use ::storage::protocol::{Child, ChildListing, Event, Key};
use service::Connection;

use super::succession::{EmptyWitness, MustBeEmpty};
use crate::ClientId;
use crate::child::{Process, ProcessSnapshot, Program};

/// A task the connector runs for the server: pages of one part of a host
/// region, the connector's pool `pool`, written to the KV storage when
/// `upload` and read from it otherwise, for `owner`.
pub(super) struct Task {
    pub(super) owner: Owner,
    pub(super) pool: u64,
    pub(super) pages: Vec<(Key, u32)>,
    pub(super) upload: bool,
    /// Deployment and optional 128-bit submission token for remote head `Request::Pages` tasks,
    /// used by `Request::ConfirmStopped` to verify stop proof.
    pub(super) deployment: Option<String>,
    pub(super) token: Option<[u8; 16]>,
}

/// Whom a connector task runs for.
pub(super) enum Owner {
    /// The buffer pool task the server numbered `number`
    /// ([`super::sessions`]); `keys` names, for each page, the copy of the
    /// task it is part of.
    Pool { number: u64, keys: Vec<usize> },
    /// A head of another host, which receives the results under the
    /// connector task's number.
    Client(ClientId),
}

/// The tasks of a connector that disconnected before its process exited.
pub(super) struct DisconnectedTasks {
    pub(super) pool: Vec<(u64, Option<u32>)>,
    pub(super) clients: Vec<(ClientId, u64, usize)>,
}

/// A remote-head connector task whose connector disconnected before exiting.
struct LostClientTask {
    pid: u32,
    client: ClientId,
    task: u64,
    pages: usize,
    deployment: Option<String>,
    token: Option<[u8; 16]>,
}

/// Persistent connector state serialized whole-struct across live switchover.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub(in crate::server) struct KvStorageState {
    client: Option<ClientId>,
    next: u64,
    /// The pools the connected connector was given.
    offered: BTreeSet<u64>,
    /// The pools of released host parts the connector still runs a task on: each is unmapped
    /// once its last task ended ([`KvStorage::release_due`]).
    releasing: BTreeSet<u64>,
}

impl Default for KvStorageState {
    fn default() -> Self {
        Self {
            client: None,
            next: 1,
            offered: BTreeSet::new(),
            releasing: BTreeSet::new(),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::os::fd::AsFd;
    use std::path::Path;
    use std::time::Duration;

    use super::*;
    use crate::child::{Backoff, tests};

    #[test]
    fn a_disconnected_connector_cannot_confirm_a_copy_stopped_before_its_process_exits() {
        let _shell = tests::shell();
        let backoff = Backoff::of(&::storage::ServerSettings::default());
        let mut storage =
            KvStorage::new(Process::new(Some(tests::test_launch()), backoff).unwrap());
        // Keep a real child alive after its channel is lost. Its pidfd, not the
        // channel, tells the server when the destination is safe to reuse.
        let program = Program::open(
            Path::new("/bin/sh"),
            vec!["-c".into(), "exec sleep infinity".into()],
        )
        .unwrap();
        let timeout = Some(Duration::from_secs(5));
        assert!(service::poll_readable(storage.restart_timer().unwrap(), timeout).unwrap());
        let (_, connection, _, pidfd) = storage.start_due(&program).unwrap();
        storage.connect(1);
        let token = [0x42; 16];
        let (task, _, _) = storage
            .assign(Task {
                owner: Owner::Client(2),
                pool: 1,
                pages: vec![(Key([1; 32]), 0)],
                upload: false,
                deployment: Some("model".into()),
                token: Some(token),
            })
            .ok()
            .unwrap();
        assert!(!storage.confirm_stopped("model", Some(task), None));
        drop(connection);
        storage.disconnect();
        assert!(!storage.confirm_stopped("model", None, Some(token)));
        assert!(!storage.confirm_stopped("model", Some(task), None));

        storage.process.kill();
        assert!(service::poll_readable(pidfd.as_fd(), timeout).unwrap());
        storage.reap();
        assert_eq!(storage.take_settled_lost(), vec![(2, task, 1)]);
        assert!(storage.confirm_stopped("model", None, Some(token)));
    }
}

/// Whole-struct switchover boundary payload for [`KvStorage`].
#[derive(serde::Serialize, serde::Deserialize)]
pub(in crate::server) struct KvStorageBoundary {
    pub(in crate::server) process: ProcessSnapshot,
    pub(in crate::server) state: KvStorageState,
}

/// Transient in-flight connector work that must be completely empty at a switchover boundary.
#[derive(Default)]
pub(in crate::server) struct KvStorageInFlight {
    tasks: HashMap<u64, Task>,
    lost: Vec<LostClientTask>,
}

impl MustBeEmpty for KvStorageInFlight {
    fn is_empty(&self) -> bool {
        let Self { tasks, lost } = self;
        tasks.is_empty() && lost.is_empty()
    }
}

pub(super) struct KvStorage {
    process: Process,
    persistent: KvStorageState,
    in_flight: KvStorageInFlight,
}

impl KvStorage {
    pub(super) fn new(process: Process) -> Self {
        Self {
            process,
            persistent: KvStorageState::default(),
            in_flight: KvStorageInFlight::default(),
        }
    }

    /// Applies updated restart backoff settings to the connector's supervisor.
    pub(super) fn configure(&mut self, settings: &::storage::ServerSettings) {
        self.process.configure(settings);
    }

    /// Suppresses future restarts of the connector child once the owning daemon enters shutdown.
    pub(super) fn suppress_restarts(&mut self) {
        self.process.suppress_restarts();
    }

    /// The successor serves the connector: this server lets go of its process.
    pub(super) fn let_go(&mut self) {
        self.process.let_go();
    }

    /// Proves that no connector task is active or awaiting lost-process exit.
    pub(super) fn prove_empty(&self) -> Option<EmptyWitness<KvStorageInFlight>> {
        self.in_flight.prove_empty()
    }

    /// Captures the whole-struct [`KvStorageBoundary`] once [`KvStorageInFlight`] is proved empty.
    pub(super) fn checkpoint_boundary(
        &self,
        _empty: &EmptyWitness<KvStorageInFlight>,
        pidfd: impl FnOnce(&Arc<OwnedFd>) -> usize,
    ) -> KvStorageBoundary {
        let Self {
            process,
            persistent,
            in_flight: _,
        } = self;
        KvStorageBoundary {
            process: process.checkpoint_ref(pidfd),
            state: persistent.clone(),
        }
    }

    /// Restores [`KvStorage`] across a switchover boundary from a whole-struct
    /// [`KvStorageBoundary`], reattaching the running connector's pidfd.
    ///
    /// # Errors
    ///
    /// Fails as [`Process::restore`] does.
    pub(super) fn restore(
        boundary: KvStorageBoundary,
        restart_after: crate::child::Backoff,
        pidfd: impl FnOnce(usize) -> std::io::Result<Arc<OwnedFd>>,
    ) -> std::io::Result<Self> {
        let KvStorageBoundary { process, state } = boundary;
        Ok(Self {
            process: Process::restore(process, restart_after, pidfd)?,
            persistent: state,
            in_flight: KvStorageInFlight::default(),
        })
    }

    /// Reaps the connector child process if it has exited.
    pub(super) fn reap(&mut self) {
        self.process.reap();
    }

    /// The running connector child's pid, if any.
    pub(super) fn pid(&self) -> Option<u32> {
        self.process.pid()
    }

    /// The running connector child's pidfd, if any.
    pub(super) fn pidfd(&self) -> Option<&Arc<OwnedFd>> {
        self.process.pidfd()
    }

    /// The restart timer descriptor when a connector restart is pending.
    pub(super) fn restart_timer(&self) -> Option<BorrowedFd<'_>> {
        self.process.restart_timer()
    }

    /// Starts the connector child if a restart is due, returning its role, channel, pid, and pidfd.
    pub(super) fn start_due(
        &mut self,
        program: &Program,
    ) -> Option<(Child, Connection, u32, Arc<OwnedFd>)> {
        let child = self.process.child()?;
        let connection = self.process.start_due(program)?;
        let pid = self.process.pid()?;
        let pidfd = Arc::clone(self.process.pidfd()?);
        Some((child, connection, pid, pidfd))
    }

    /// The connector child's operator listing, when enabled.
    pub(super) fn listed(&self) -> Option<ChildListing> {
        self.process.listed()
    }

    /// The client id of the connected connector, if any.
    pub(super) fn client(&self) -> Option<ClientId> {
        self.persistent.client
    }

    /// Whether a connector is currently connected.
    pub(super) fn is_connected(&self) -> bool {
        self.persistent.client.is_some()
    }

    /// Checks whether a remote connector pages task identified by `(task, token)` for `deployment`
    /// has provably stopped (`Request::ConfirmStopped`). Returns `false` while active or awaiting
    /// lost connector process exit.
    pub(super) fn confirm_stopped(
        &mut self,
        deployment: &str,
        task: Option<u64>,
        token: Option<[u8; 16]>,
    ) -> bool {
        if task.is_none() && token.is_none() {
            return false;
        }
        let active = self.in_flight.tasks.iter().any(|(&id, entry)| {
            entry.deployment.as_deref() == Some(deployment)
                && (task == Some(id) || (token.is_some() && entry.token == token))
        });
        if active {
            return false;
        }
        let lost = self.in_flight.lost.iter().any(|entry| {
            entry.deployment.as_deref() == Some(deployment)
                && (task == Some(entry.task) || (token.is_some() && entry.token == token))
        });
        if lost {
            return false;
        }
        true
    }

    /// Records the connector's connected client and resets its restart backoff.
    pub(super) fn connect(&mut self, id: ClientId) {
        self.persistent.client = Some(id);
        self.process.connected();
    }

    /// Records that `pool` has been offered to the currently connected connector; returns `true`
    /// if it was not yet offered.
    pub(super) fn mark_offered(&mut self, pool: u64) -> bool {
        self.persistent.offered.insert(pool)
    }

    /// Numbers `task` and, when a connector is connected, tracks it and builds its wire event;
    /// otherwise returns the task back so the caller can fail it immediately.
    pub(super) fn assign(&mut self, task: Task) -> Result<(u64, ClientId, Event), (u64, Task)> {
        let id = self.persistent.next;
        self.persistent.next += 1;
        let Some(connector) = self.persistent.client else {
            return Err((id, task));
        };
        let pool = task.pool;
        let pages: Vec<(Key, u64)> = task
            .pages
            .iter()
            .map(|(key, slot)| (*key, u64::from(*slot)))
            .collect();
        let event = if task.upload {
            Event::Upload {
                task: id,
                pool,
                pages,
            }
        } else {
            Event::Download {
                task: id,
                pool,
                pages,
            }
        };
        self.in_flight.tasks.insert(id, task);
        Ok((id, connector, event))
    }

    /// The host part the connector maps as pool `pool` is released: the event that has the
    /// connected connector unmap it, now when it runs no task on it; later, from
    /// [`Self::release_due`], when it does. None for a pool it was never given.
    pub(super) fn release(&mut self, pool: u64) -> Option<(ClientId, Event)> {
        if !self.persistent.offered.remove(&pool) {
            return None;
        }
        self.persistent.releasing.insert(pool);
        self.release_due(pool)
    }

    /// The event that has the connector unmap the released pool `pool` once it runs no task on
    /// it ([`Self::release`]).
    pub(super) fn release_due(&mut self, pool: u64) -> Option<(ClientId, Event)> {
        let busy = self.in_flight.tasks.values().any(|task| task.pool == pool);
        if busy || !self.persistent.releasing.contains(&pool) {
            return None;
        }
        self.persistent.releasing.remove(&pool);
        let connector = self.persistent.client?;
        Some((connector, Event::PoolReleased { pool }))
    }

    /// Removes and returns an in-flight task reported finished by the connector.
    pub(super) fn finish(&mut self, task: u64) -> Option<Task> {
        self.in_flight.tasks.remove(&task)
    }

    /// Clears the disconnected connector's connection state and classifies its in-flight tasks:
    /// tasks whose connector process is still running wait for it to exit; tasks whose process
    /// already exited, along with all pool tasks, are returned to the caller to fail or track.
    pub(super) fn disconnect(&mut self) -> DisconnectedTasks {
        self.persistent.client = None;
        self.persistent.offered.clear();
        // A connector that starts again is given only the parts that are not released.
        self.persistent.releasing.clear();
        let pid = self.process.pid();
        let mut pool = Vec::new();
        let mut clients = Vec::new();
        for (id, task) in self.in_flight.tasks.drain() {
            match (task.owner, pid) {
                (Owner::Pool { number, .. }, _) => pool.push((number, pid)),
                (Owner::Client(client), Some(pid)) => {
                    self.in_flight.lost.push(LostClientTask {
                        pid,
                        client,
                        task: id,
                        pages: task.pages.len(),
                        deployment: task.deployment,
                        token: task.token,
                    });
                }
                (Owner::Client(client), None) => {
                    clients.push((client, id, task.pages.len()));
                }
            }
        }
        DisconnectedTasks { pool, clients }
    }

    /// Takes lost client tasks whose connector process has since exited.
    pub(super) fn take_settled_lost(&mut self) -> Vec<(ClientId, u64, usize)> {
        let connector = self.process.pid();
        let (still, out): (Vec<_>, Vec<_>) = std::mem::take(&mut self.in_flight.lost)
            .into_iter()
            .partition(|entry| connector == Some(entry.pid));
        self.in_flight.lost = still;
        out.into_iter()
            .map(|entry| (entry.client, entry.task, entry.pages))
            .collect()
    }
}
