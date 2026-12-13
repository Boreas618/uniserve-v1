//! Daemon connection transport, front windowing, egress relay, pending handler fetches, and reader
//! thread lifecycle owned by [`EpochLoop`](super::EpochLoop).

use std::collections::{BTreeSet, HashMap};
use std::num::NonZeroU32;
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;

use anyhow::{Context as _, Result};
use crossbeam_channel::Sender;
use proto::request::ArtifactMedia;
use proto::request::wire::{self, from_engine};
use service::Connection;

use super::{Input, daemon};
use crate::process::ingress::{IngressAnswer, egress};

/// Waiting handler's `(front_index, answer_channel)` registered under a daemon fetch command id.
pub(in crate::process) type FetchWaiter = (usize, Sender<IngressAnswer>);

/// Daemon request fronts, active process interface link, outbound egress relay, pending handler
/// fetches, and socket reader threads owned by the control loop.
pub(in crate::process) struct ControlLinks {
    /// The write half of each daemon front's request connection, by front: the launching
    /// daemon's first, then each that attached; `None` once it closed.
    pub(in crate::process) fronts: Vec<Option<Connection>>,
    /// The event window each front stated in its welcome, by front: a request it submits is sent
    /// no more events ahead of its consumption reports.
    pub(in crate::process) windows: Vec<NonZeroU32>,
    /// The version of the engine interface this process speaks on every link: the one its
    /// request link agreed on, which every daemon it attaches to serves it in.
    pub(in crate::process) agreed: proto::Version,
    /// The write half of the process interface, shared with the packages' outbound connection
    /// asks ([`egress::Relay`]); `None` once the daemon closed it.
    pub(in crate::process) process: egress::DaemonLink,
    /// Generation id of the active process interface reader, incremented when a leader handover
    /// attaches a new process link so closing the superseded link does not clear `process`.
    pub(in crate::process) process_link: u64,
    /// Outbound egress relay shared with every process-link command reader.
    pub(in crate::process) egress_relay: Arc<egress::Relay>,
    /// Cluster-wide GPU collective execution lease client (active when `agreed >=
    /// proto::COLLECTIVE_LEASE`).
    pub(in crate::process) collective_lease:
        Option<Arc<super::collective_lease::CollectiveLeaseClient>>,
    /// Reader threads owned by this process (request fronts and process links), joined on clean
    /// exit after their sockets are shut down.
    pub(in crate::process) readers: Vec<JoinHandle<()>>,
    /// What the engine last announced it serves, which an attaching daemon is told.
    pub(in crate::process) announced: Option<wire::EngineInfo>,
    /// Handlers waiting for what they asked the daemon (`wire::Fetch` / `wire::FetchMedia`),
    /// keyed by command id.
    pub(in crate::process) fetches: Arc<Mutex<HashMap<u64, FetchWaiter>>>,
    /// In-flight `(front, command_id)` engine operations awaiting a `wire::Operated` reply.
    /// Tracked so shutdown can refuse all pending RPCs immediately before multi-second GPU
    /// teardown begins.
    pending_operated: BTreeSet<(usize, u64)>,
}

impl ControlLinks {
    /// Starts the launching daemon's request and process reader threads and initializes the
    /// outbound egress relay.
    pub(in crate::process) fn new(
        requests: Connection,
        window: NonZeroU32,
        agreed: proto::Version,
        process: Connection,
        inbox: Sender<Input>,
    ) -> Result<Self> {
        let front = requests
            .writer()
            .context("a write half of the request connection")?;
        let writer = process
            .writer()
            .context("a write half of the process interface")?;
        let writer = egress::DaemonLink::new(writer)
            .context("starting the process interface writer thread")?;
        let relay = Arc::new(egress::Relay::new(writer.clone()));
        let collective_lease = (agreed.0 >= proto::COLLECTIVE_LEASE)
            .then(|| super::collective_lease::CollectiveLeaseClient::new(Arc::new(writer.clone())));
        let readers = vec![
            daemon::read_requests(0, requests, inbox.clone())?,
            daemon::read_commands(
                0,
                process,
                inbox,
                Arc::clone(&relay),
                collective_lease.clone(),
            )?,
        ];
        Ok(Self {
            fronts: vec![Some(front)],
            windows: vec![window],
            agreed,
            process: writer,
            process_link: 0,
            egress_relay: relay,
            collective_lease,
            readers,
            announced: None,
            fetches: Arc::default(),
            pending_operated: BTreeSet::new(),
        })
    }

    /// Returns the cluster-wide GPU collective execution lease client when supported by the
    /// negotiated engine interface version.
    pub(in crate::process) fn collective_lease_client(
        &self,
    ) -> Option<Arc<super::collective_lease::CollectiveLeaseClient>> {
        self.collective_lease.clone()
    }

    /// Wakes every collective lease waiter once the active process link closes permanently.
    pub(in crate::process) fn disconnect_collective_lease(&self) {
        if let Some(client) = &self.collective_lease {
            client.on_disconnect();
        }
    }

    /// Returns the shared outbound egress interface passed to Wasm runtimes.
    pub(in crate::process) fn egress(&self) -> Arc<dyn registry::Egress> {
        Arc::clone(&self.egress_relay) as Arc<dyn registry::Egress>
    }

    /// Writes one frame to front `front`, with optional artifact media.
    pub(in crate::process) fn send(
        &mut self,
        front: usize,
        kind: from_engine::Kind,
        media: Option<&Arc<dyn ArtifactMedia>>,
    ) {
        let Some(Some(connection)) = self.fronts.get_mut(front) else {
            return;
        };
        if let Err(error) = daemon::send(connection, kind, media) {
            tracing::warn!(%error, front, "writing to a daemon front failed");
        }
    }

    /// Queues one frame for front `front` without blocking to flush the whole write buffer.
    pub(in crate::process) fn queue(
        &mut self,
        front: usize,
        kind: from_engine::Kind,
        media: Option<&Arc<dyn ArtifactMedia>>,
    ) {
        let Some(Some(connection)) = self.fronts.get_mut(front) else {
            return;
        };
        if let Err(error) = daemon::queue(connection, kind, media) {
            tracing::warn!(%error, front, "writing to a daemon front failed");
        }
    }

    /// Flushes every queued frame on front `front`.
    pub(in crate::process) fn flush_front(&mut self, front: usize) {
        let Some(Some(connection)) = self.fronts.get_mut(front) else {
            return;
        };
        if let Err(error) = connection.flush() {
            tracing::warn!(%error, front, "writing to a daemon front failed");
        }
    }

    /// Sends one frame to front `front`, attaching `descriptors` on local Unix sockets.
    pub(in crate::process) fn send_with_descriptors(
        &mut self,
        front: usize,
        kind: from_engine::Kind,
        descriptors: &[std::os::fd::BorrowedFd<'_>],
    ) {
        let Some(Some(connection)) = self.fronts.get_mut(front) else {
            return;
        };
        if let Err(error) = daemon::send_with_descriptors(connection, kind, descriptors) {
            tracing::warn!(%error, front, "writing to a daemon front failed");
        }
    }

    /// Sends one frame to every live front.
    pub(in crate::process) fn broadcast(&mut self, kind: &from_engine::Kind) {
        for front in 0..self.fronts.len() {
            self.send(front, kind.clone(), None);
        }
    }

    /// Sends one frame to every live front, attaching `descriptors` on local Unix sockets.
    pub(in crate::process) fn broadcast_with_descriptors(
        &mut self,
        kind: &from_engine::Kind,
        descriptors: &[std::os::fd::BorrowedFd<'_>],
    ) {
        for front in 0..self.fronts.len() {
            self.send_with_descriptors(front, kind.clone(), descriptors);
        }
    }

    /// Records an in-flight engine operation `(front, id)` that expects a `wire::Operated` reply.
    pub(in crate::process) fn track_operated(&mut self, front: usize, id: u64) {
        self.pending_operated.insert((front, id));
    }

    /// Sends an `Operated` response on `front`, turning `InvalidInput` (oversized message) into a
    /// structured refusal frame so the daemon never hangs waiting for a reply.
    pub(in crate::process) fn send_operated(
        &mut self,
        front: usize,
        id: u64,
        operated: wire::Operated,
    ) {
        self.pending_operated.remove(&(front, id));
        let Some(Some(connection)) = self.fronts.get_mut(front) else {
            return;
        };
        let sent = daemon::send(connection, from_engine::Kind::Operated(operated), None);
        let refused = match sent {
            Ok(()) => return,
            Err(error) if error.kind() == std::io::ErrorKind::InvalidInput => error,
            Err(error) => {
                tracing::warn!(%error, front, "writing to a daemon front failed");
                return;
            }
        };
        let operated = wire::Operated {
            id,
            error: format!("the response cannot be sent: {refused}"),
            reports: None,
        };
        self.send(front, from_engine::Kind::Operated(operated), None);
    }

    /// Immediately refuses every in-flight `Operated` RPC still awaiting a worker-pool completion
    /// once the control loop exits into shutdown, so daemon callers (such as `FormatEvents`,
    /// `HandleBytes`, or `Route`) fail over to a live engine immediately rather than blocking until
    /// GPU teardown closes the request sockets.
    pub(in crate::process) fn fail_pending_operated(&mut self, reason: &str) {
        let pending: Vec<(usize, u64)> = std::mem::take(&mut self.pending_operated)
            .into_iter()
            .collect();
        for (front, id) in pending {
            let operated = wire::Operated {
                id,
                error: reason.to_owned(),
                reports: None,
            };
            self.send_operated(front, id, operated);
        }
    }

    /// Closes front `front`'s connection and drops any pending handler fetch waiting on it.
    pub(in crate::process) fn close_front(&mut self, front: usize) {
        self.pending_operated.retain(|&(f, _)| f != front);
        if let Some(slot) = self.fronts.get_mut(front)
            && let Some(connection) = slot.take()
        {
            connection.shutdown();
        }
        // A handler waiting for rows from this front fails its fetch: none will come.
        service::lock(&self.fetches).retain(|_, (from, _)| *from != front);
    }

    /// Whether every daemon request front has closed.
    pub(in crate::process) fn all_fronts_closed(&self) -> bool {
        self.fronts.iter().all(Option::is_none)
    }

    /// Whether neither the process link nor any request front remains connected.
    pub(in crate::process) fn is_unserved(&self) -> bool {
        !self.process.is_connected() && self.all_fronts_closed()
    }

    /// Replaces the active process interface link with `connection` (cross-host leader handover).
    pub(in crate::process) fn attach_process(
        &mut self,
        connection: Connection,
        inbox: Sender<Input>,
    ) -> Result<u64> {
        let next_link = self.process_link + 1;
        let writer = connection.writer()?;
        let reader = daemon::read_commands(
            next_link,
            connection,
            inbox,
            Arc::clone(&self.egress_relay),
            self.collective_lease.clone(),
        )?;
        self.process_link = next_link;
        self.readers.push(reader);
        self.process.replace(writer);
        if let Some(client) = &self.collective_lease {
            client.on_reconnect();
        }
        Ok(next_link)
    }

    /// Registers an additional daemon request front and spawns its reader thread.
    pub(in crate::process) fn attach_front(
        &mut self,
        connection: Connection,
        window: NonZeroU32,
        inbox: Sender<Input>,
    ) -> Result<usize> {
        let front = self.fronts.len();
        let writer = connection.writer()?;
        let reader = daemon::read_requests(front, connection, inbox)?;
        self.readers.push(reader);
        self.fronts.push(Some(writer));
        self.windows.push(window);
        Ok(front)
    }

    /// Non-blocking fault shutdown: shuts down every live request front and the process link
    /// without waiting on reader joins.
    pub(in crate::process) fn shutdown_fault(&self) {
        self.disconnect_collective_lease();
        for connection in self.fronts.iter().flatten() {
            connection.shutdown();
        }
        self.process.shutdown();
    }

    /// Orderly shutdown: shuts down every live front and the process link, then joins all reader
    /// threads.
    pub(in crate::process) fn shutdown_orderly(&mut self) {
        self.disconnect_collective_lease();
        for connection in self.fronts.iter().flatten() {
            connection.shutdown();
        }
        self.process.shutdown();
        for reader in self.readers.drain(..) {
            let _ = reader.join();
        }
    }
}
