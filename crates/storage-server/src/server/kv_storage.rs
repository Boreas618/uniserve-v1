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

use crate::ClientId;
use crate::child::{Process, Program};

/// A task the connector runs for the server: pages of one part of a host
/// region, the connector's pool `pool`, written to the KV storage when
/// `upload` and read from it otherwise, for `owner`.
pub(super) struct Task {
    pub(super) owner: Owner,
    pub(super) pool: u64,
    pub(super) pages: Vec<(Key, u32)>,
    pub(super) upload: bool,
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
    /// A move of a deployment's KV program ([`crate::programs`]): the
    /// pages of host copies its pool holds for `holder` until every task of
    /// the move ended.
    Program { holder: u64 },
}

/// The tasks of a connector that disconnected before its process exited.
pub(super) struct DisconnectedTasks {
    pub(super) pool: Vec<(u64, Option<u32>)>,
    pub(super) clients: Vec<(ClientId, u64, usize)>,
    pub(super) programs: Vec<(u64, Vec<Key>)>,
}

/// Lost client tasks and program moves whose connector process has exited.
pub(super) type SettledLost = (Vec<(ClientId, u64, usize)>, Vec<(u64, Vec<Key>)>);

/// The connector process and its connection.
pub(super) struct KvStorage {
    process: Process,
    /// The connected connector's client.
    client: Option<ClientId>,
    tasks: HashMap<u64, Task>,
    next: u64,
    /// The pools the connected connector was given.
    offered: BTreeSet<u64>,
    /// The tasks of heads of other hosts that a connector lost, each with
    /// that connector's process, the head and the task's pages: each fails
    /// once the process has exited, since until then it may move pages.
    lost: Vec<(u32, ClientId, u64, usize)>,
    /// The KV program's tasks a connector lost, each with that connector's
    /// process, the move's holder and the task's pages: each ends once the
    /// process has exited, since until then it may read the held copies.
    lost_moves: Vec<(u32, u64, Vec<Key>)>,
}

impl KvStorage {
    pub(super) fn new(process: Process) -> Self {
        Self {
            process,
            client: None,
            tasks: HashMap::new(),
            next: 1,
            offered: BTreeSet::new(),
            lost: Vec::new(),
            lost_moves: Vec::new(),
        }
    }

    /// Applies updated restart backoff settings to the connector's supervisor.
    pub(super) fn configure(&mut self, settings: &::storage::ServerSettings) {
        self.process.configure(settings);
    }

    /// Stops the connector process before an exec handover.
    pub(super) fn stop(&mut self) {
        self.process.stop();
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
        self.client
    }

    /// Whether a connector is currently connected.
    pub(super) fn is_connected(&self) -> bool {
        self.client.is_some()
    }

    /// Whether no connector task is in flight and no lost remote-head task awaits exit.
    pub(super) fn is_quiescent(&self) -> bool {
        self.tasks.is_empty() && self.lost.is_empty()
    }

    /// Records the connector's connected client and resets its restart backoff.
    pub(super) fn connect(&mut self, id: ClientId) {
        self.client = Some(id);
        self.process.connected();
    }

    /// Records that `pool` has been offered to the currently connected connector; returns `true`
    /// if it was not yet offered.
    pub(super) fn mark_offered(&mut self, pool: u64) -> bool {
        self.offered.insert(pool)
    }

    /// Numbers `task` and, when a connector is connected, tracks it and builds its wire event;
    /// otherwise returns the task back so the caller can fail it immediately.
    pub(super) fn assign(&mut self, task: Task) -> Result<(u64, ClientId, Event), (u64, Task)> {
        let id = self.next;
        self.next += 1;
        let Some(connector) = self.client else {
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
        self.tasks.insert(id, task);
        Ok((id, connector, event))
    }

    /// Removes and returns an in-flight task reported finished by the connector.
    pub(super) fn finish(&mut self, task: u64) -> Option<Task> {
        self.tasks.remove(&task)
    }

    /// Clears the disconnected connector's connection state and classifies its in-flight tasks:
    /// tasks whose connector process is still running wait for it to exit; tasks whose process
    /// already exited, along with all pool tasks, are returned to the caller to fail or track.
    pub(super) fn disconnect(&mut self) -> DisconnectedTasks {
        self.client = None;
        self.offered.clear();
        let pid = self.process.pid();
        let mut pool = Vec::new();
        let mut clients = Vec::new();
        let mut programs = Vec::new();
        for (id, task) in self.tasks.drain() {
            match (task.owner, pid) {
                (Owner::Pool { number, .. }, _) => pool.push((number, pid)),
                (Owner::Client(client), Some(pid)) => {
                    self.lost.push((pid, client, id, task.pages.len()));
                }
                (Owner::Client(client), None) => {
                    clients.push((client, id, task.pages.len()));
                }
                (Owner::Program { holder }, Some(pid)) => {
                    let pages = task.pages.iter().map(|(key, _)| *key).collect();
                    self.lost_moves.push((pid, holder, pages));
                }
                (Owner::Program { holder }, None) => {
                    let pages = task.pages.iter().map(|(key, _)| *key).collect();
                    programs.push((holder, pages));
                }
            }
        }
        DisconnectedTasks {
            pool,
            clients,
            programs,
        }
    }

    /// Takes lost client tasks and program moves whose connector process has since exited.
    pub(super) fn take_settled_lost(&mut self) -> SettledLost {
        let connector = self.process.pid();
        let (still, out): (Vec<_>, Vec<_>) = std::mem::take(&mut self.lost)
            .into_iter()
            .partition(|(pid, ..)| connector == Some(*pid));
        self.lost = still;
        let clients = out
            .into_iter()
            .map(|(_, client, task, pages)| (client, task, pages))
            .collect();

        let (still, out): (Vec<_>, Vec<_>) = std::mem::take(&mut self.lost_moves)
            .into_iter()
            .partition(|(pid, ..)| connector == Some(*pid));
        self.lost_moves = still;
        let programs = out
            .into_iter()
            .map(|(_, holder, pages)| (holder, pages))
            .collect();

        (clients, programs)
    }
}
