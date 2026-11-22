//! The storage server across an `exec` of the state-holding process (the architecture documentation,
//! §11): the server stops between two rounds once nothing is in flight, and its whole state
//! travels with the process's descriptors into the image the process executes next, which goes
//! on serving every connection, tensor and buffer pool. No client sees a connection close: the
//! listening sockets, every client's connection and pidfd, every storage's descriptor and every
//! queue pair's memfd and doorbells stay open across the `exec`.
//!
//! The process's owner asks for the exec ([`crate::serve::Storage::freeze`]). From then on the
//! buffer pools' thread takes no request and reads no `completed` word, so no work starts there
//! while the tasks end; an engine's requests wait in its queue pairs meanwhile. Once nothing is
//! in flight (no request waits, no shoot-down runs, neither the connector nor the Transfer
//! Server runs a task, the buffer pools have no task outstanding, and every reply was written),
//! the server stops both children and writes its state ([`Handoff`]): the listening sockets and
//! their lock, the socket's path and the settings it serves with next, each client's connection
//! and pidfd, each storage's descriptor and each queue pair's memfd and doorbells. The buffer
//! pools travel as images, with the sessions, the parts of the host regions and where the units
//! lie, and the queue pairs keep their indices.
//!
//! The image that reads the state ([`Server::thaw`]) may be of another build: it goes on with
//! the state when its windows hold every version in use (the protocol version each client's
//! connection agreed on, the runtime version each session agreed on, and the format of the
//! buffer pools' image: `storage::protocol::VERSIONS`, `storage::runtime::VERSIONS`,
//! [`FORMATS`]), and refuses it, naming the version, otherwise; the state-holding process then
//! executes the image it ran before, which reads the same state. The server starts its own
//! connector and Transfer Server once it goes on. A client's request sent meanwhile waits in its
//! connection until the server reads it.

use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::io;
use std::os::fd::{AsFd as _, OwnedFd};
use std::os::unix::net::UnixListener;
use std::path::PathBuf;
use std::sync::Arc;

use ::storage::protocol::{Sharing, Claim, Key, Location, Role, Scope, StorageRecord, VERSIONS};
use ::storage::runtime;
use serde::{Deserialize, Serialize};
use service::host::SocketLock;
use service::{Connection, SocketHandoff};

use super::kv_storage::KvStorage;
use super::moves::Moves;
use super::quota::Quotas;
use super::sessions::{Sessions, SessionsHandoff};
use super::shoot::ShootDowns;
use super::trace::Trace;
use super::transfers::Transfers;
use super::{Client, Deployment, Holder, Server, StorageEntry, TensorEntry};
use crate::ClientId;
use crate::buffer_pool::FORMATS;
use crate::child::Program;
use ::storage::protocol::Retainer;

/// The server's state as it crosses an exec, its descriptors travelling apart
/// ([`Handoff::descriptors`], in the order [`State`] names them).
pub struct Handoff {
    /// The encoded [`Image`].
    pub state: Vec<u8>,
    /// Every descriptor the state names, in its order.
    pub descriptors: Vec<OwnedFd>,
}

impl Handoff {
    /// Whether this build goes on with the server state `state` states: it speaks every version
    /// the state's connections and sessions agreed on and reads its pools' image; the reason it
    /// does not otherwise. Reads the state alone, changing nothing.
    ///
    /// # Errors
    ///
    /// Why this build does not go on with the state.
    pub fn speaks(state: &[u8]) -> Result<(), String> {
        // Decode only the version header, skipping the full tensor and session tables so the
        // pre-exec compatibility probe never allocates or copies tens of thousands of entries.
        let image: ImageHeader = ::storage::protocol::decode(state)
            .map_err(|error| format!("the storage server's state does not read: {error}"))?;
        speaks(&image.protocol, &image.runtime, image.format)
    }
}

/// Version-only prefix of [`Image`] decoded by [`Handoff::speaks`] without materializing `State`.
#[derive(Debug, Deserialize)]
struct ImageHeader {
    protocol: Vec<u32>,
    runtime: Vec<u32>,
    format: u32,
    #[serde(default)]
    _handoff: serde::de::IgnoredAny,
}

/// The versions the server's state is written in, beside the state: the image that reads it
/// checks them before anything else.
#[derive(Debug, Serialize, Deserialize)]
struct Image {
    /// The protocol versions the clients' connections agreed on.
    protocol: Vec<u32>,
    /// The runtime versions the sessions agreed on.
    runtime: Vec<u32>,
    /// The format of the buffer pools' images.
    format: u32,
    handoff: State,
}

/// A server's state, its descriptors travelling apart: first the listener
/// and its lock, then the TCP listener when there is one, then every pidfd
/// of [`State::pidfds`], every client's connection, every storage's
/// storage and every queue pair's memfd and doorbells.
#[derive(Debug, Serialize, Deserialize)]
struct State {
    /// The path the listening socket is bound to.
    socket: PathBuf,
    /// What the server serves with.
    settings: ::storage::Settings,
    /// The address the TCP listener for other hosts is bound to, whose descriptor travels.
    tcp: Option<std::net::SocketAddr>,
    /// How many pidfds travel; holders and clients name theirs by index.
    pidfds: usize,
    clients: Vec<ClientHandoff>,
    next_client: ClientId,
    /// Each storage, its tensors and whether it is a host region's part.
    storages: Vec<(u64, StorageRecord, usize, bool)>,
    /// The host copies of epochs' weights, with the GPU each left
    /// ([`crate::moves`]).
    moved: Vec<(u64, [u8; 16])>,
    next_storage: u64,
    tensors: Vec<(Key, TensorHandoff)>,
    /// Each deployment's claim, its head and its epochs.
    deployments: Vec<(String, Deployment)>,
    /// The pidfds of the processes shot down that left every GPU, and of
    /// those that did not leave one in time.
    shot_finished: Vec<usize>,
    shot_failed: Vec<usize>,
    /// The GPUs' totals, the epochs' limits and the reservations of the
    /// clients the handoff carries.
    quotas: Quotas,
    /// What each deployment's tasks copied, by priority.
    task_totals: Vec<(String, Vec<::storage::protocol::TaskTotal>)>,
    /// The sessions with the buffer pools and the pools' images.
    sessions: SessionsHandoff,
    /// The processes followed for a session whose engine is gone: each
    /// process's id, its pidfd's index and the GPUs it must leave.
    followed: Vec<(i32, usize, Vec<[u8; 16]>)>,
}

#[derive(Debug, Serialize, Deserialize)]
struct ClientHandoff {
    id: ClientId,
    unix: bool,
    pid: i32,
    pidfd: Option<usize>,
    role: Option<Role>,
    /// The version of the protocol the connection agreed on at its hello, which the server
    /// goes on speaking on it after the exec.
    version: u32,
    /// Bytes received and not yet taken as frames.
    received: Vec<u8>,
}

/// Whether this build speaks every protocol version `protocol` the connections agreed on and
/// every runtime version `sessions` the sessions agreed on, and reads the buffer pools' image of
/// format `format`; the reason it does not otherwise.
fn speaks(protocol: &[u32], sessions: &[u32], format: u32) -> Result<(), String> {
    if let Some(version) = protocol.iter().find(|version| !VERSIONS.speaks(**version)) {
        return Err(format!(
            "a connection speaks protocol {version}; this build speaks protocol versions {VERSIONS}"
        ));
    }
    if let Some(version) = sessions
        .iter()
        .find(|version| !runtime::VERSIONS.speaks(**version))
    {
        return Err(format!(
            "a session speaks version {version} of the buffer pool's interface; this build \
             speaks versions {}",
            runtime::VERSIONS
        ));
    }
    if !FORMATS.speaks(format) {
        return Err(format!(
            "the buffer pools' image is of format {format}; this build reads formats {FORMATS}"
        ));
    }
    Ok(())
}

#[derive(Debug, Serialize, Deserialize)]
struct TensorHandoff {
    name: String,
    storage: u64,
    offset: u64,
    dtype: String,
    shape: Vec<u64>,
    strides: Vec<u64>,
    access: Sharing,
    retainers: BTreeSet<Retainer>,
    /// The deployment and epoch that published the tensor.
    publisher: (String, u64),
    writer: Option<HolderHandoff>,
    standby: Vec<HolderHandoff>,
}

#[derive(Debug, Serialize, Deserialize)]
struct HolderHandoff {
    client: Option<ClientId>,
    pid: i32,
    pidfd: usize,
    scope: Scope,
    generation: u64,
    claim: Claim,
    epoch: u64,
}

/// The pidfds a handoff names, each once.
#[derive(Default)]
struct Pidfds {
    descriptors: Vec<Arc<OwnedFd>>,
}

impl Pidfds {
    fn index(&mut self, pidfd: &Arc<OwnedFd>) -> usize {
        if let Some(index) = self
            .descriptors
            .iter()
            .position(|known| Arc::ptr_eq(known, pidfd))
        {
            return index;
        }
        self.descriptors.push(Arc::clone(pidfd));
        self.descriptors.len() - 1
    }

    fn holder(&mut self, holder: &Holder) -> HolderHandoff {
        HolderHandoff {
            client: holder.client,
            pid: holder.pid,
            pidfd: self.index(&holder.pidfd),
            scope: holder.scope.clone(),
            generation: holder.generation,
            claim: holder.claim,
            epoch: holder.epoch,
        }
    }
}

impl Server {
    /// Starts the exec the process's owner asked for: the buffer pools start no work from now
    /// on, and their tasks end; the server passes itself on with `settings`, or its own when
    /// unset, once nothing is in flight ([`Self::ready_to_hand_over`]). A second request while
    /// one is under way changes nothing.
    pub(crate) fn begin_exec(&mut self, settings: Option<::storage::Settings>) {
        if self.exec.is_some() {
            return;
        }
        // The device storage model's restart in place: its request, and its successor's
        // agreement, which an exec's next image gives by reading the state.
        let settings = settings.unwrap_or_else(|| self.settings.clone());
        self.sessions.freeze();
        // The exec is agreed on as soon as it is asked, as the model's restart is once its
        // successor responded: the next image states a refusal by executing the image the process
        // ran before.
        self.exec = Some(settings);
        self.traced(|_| {
            serde_json::json!({
                "kind": "request", "client": "exec", "role": "other", "request": "restart",
                "status": "ok",
            })
        });
        self.traced(|_| serde_json::json!({ "kind": "restart_agreed" }));
        tracing::info!(
            "the storage server passes itself on to the next image once nothing is in flight"
        );
    }

    /// The protocol versions the clients' connections agreed on, except the server's children's,
    /// which end with the exec, and the runtime versions the sessions agreed on.
    fn versions_in_use(&self) -> (Vec<u32>, Vec<u32>) {
        let protocol: BTreeSet<u32> = self
            .clients
            .values()
            .filter(|client| client.child.is_none() && client.role.is_some())
            .map(|client| client.version)
            .collect();
        let sessions = self.sessions.versions();
        (
            protocol.into_iter().collect(),
            sessions.into_iter().collect(),
        )
    }

    /// Whether the exec under way may pass the server on now: nothing is in flight.
    ///
    /// # Errors
    ///
    /// The buffer pools' thread ended ([`Self::quiescent`]).
    pub(crate) fn ready_to_hand_over(&mut self) -> io::Result<bool> {
        if self.exec.is_none() {
            return Ok(false);
        }
        self.quiescent()
    }

    /// Whether nothing is in flight: no request waits or is held, no
    /// shoot-down runs, neither the connector nor the Transfer Server runs a
    /// task (nor a lost connector may still run one), the buffer pools have
    /// no task outstanding, and every reply was
    /// written. The processes followed for a session pass over.
    ///
    /// # Errors
    ///
    /// The buffer pools' thread ended, which leaves nothing to hand over.
    pub(crate) fn quiescent(&self) -> io::Result<bool> {
        Ok(!self.shootdowns.killing()
            && self.kv_storage.is_quiescent()
            && self.transfers.tasks.is_empty()
            && self.events.is_empty()
            && self.clients.values().all(|client| {
                !client.held && client.queue.is_empty() && !client.connection.wants_write()
            })
            && self.sessions.quiet()?)
    }

    /// Writes everything the server holds for the next image of the process: its state and
    /// every descriptor it names. `lock` is the listening socket's lock, which the next image
    /// holds from then on. The server holds nothing afterwards.
    ///
    /// # Errors
    ///
    /// Fails when a descriptor cannot be duplicated or the state cannot be encoded; the
    /// server's state is gone either way.
    pub fn freeze(mut self, settings: ::storage::Settings, lock: OwnedFd) -> io::Result<Handoff> {
        self.traced(|_| serde_json::json!({ "kind": "handover", "successor": std::process::id() }));
        // The next image starts a connector and a Transfer Server of its own; the channels of
        // these end with them.
        self.kv_storage.stop();
        if self.transfers.process.stop() {
            // What its process held ended with it: the copies it lost and its exposures'
            // registrations, which the buffer pools' lost parts and the revocations of borrows
            // wait for. Those of a process that did not exit stay held in the successor.
            self.settle_lost_tasks();
            self.settle_lost();
        }
        self.clients.retain(|_, client| client.child.is_none());
        // The quotas carry the reservations of the clients the state carries: the children's
        // end with their connections, and the next image's Transfer Server reserves its own
        // (`tools/verification/device-storage`, S3).
        let clients = &self.clients;
        self.quotas.keep_clients(|id| clients.contains_key(&id));
        let (protocol, runtime) = self.versions_in_use();
        let socket = self.socket()?;
        let mut pidfds = Pidfds::default();
        let mut clients = Vec::with_capacity(self.clients.len());
        let mut client_descriptors = Vec::with_capacity(self.clients.len());
        for (id, client) in std::mem::take(&mut self.clients) {
            let pidfd = client.pidfd.as_ref().map(|pidfd| pidfds.index(pidfd));
            let SocketHandoff {
                descriptor,
                unix,
                received,
            } = client.connection.hand_over()?;
            client_descriptors.push(descriptor);
            clients.push(ClientHandoff {
                id,
                unix,
                pid: client.pid,
                pidfd,
                role: client.role,
                version: client.version,
                received,
            });
        }
        let mut tensors = Vec::with_capacity(self.tensors.len());
        self.copies.clear();
        for ((key, _), tensor) in std::mem::take(&mut self.tensors) {
            tensors.push((
                key,
                TensorHandoff {
                    name: tensor.name,
                    storage: tensor.storage,
                    offset: tensor.offset,
                    dtype: tensor.dtype,
                    shape: tensor.shape,
                    strides: tensor.strides,
                    access: tensor.access,
                    retainers: tensor.retainers,
                    publisher: tensor.publisher,
                    writer: tensor.writer.as_ref().map(|holder| pidfds.holder(holder)),
                    standby: tensor
                        .standby
                        .iter()
                        .map(|holder| pidfds.holder(holder))
                        .collect(),
                },
            ));
        }
        let (shot_finished, shot_failed, followed) = self
            .shootdowns
            .freeze_pidfds(&mut |pidfd| pidfds.index(pidfd));
        let mut storages = Vec::with_capacity(self.storages.len());
        let mut storage_descriptors = Vec::with_capacity(self.storages.len());
        let mut moved = Vec::new();
        for (id, storage) in std::mem::take(&mut self.storages) {
            storages.push((id, storage.record, storage.tensors, storage.part));
            moved.extend(storage.moved_from.map(|gpu| (id, gpu)));
            storage_descriptors.push(storage._descriptor);
        }
        let (sessions, queue_descriptors) = self.sessions.hand_over(|pidfd| pidfds.index(pidfd))?;

        // A listener for other hosts the next settings state otherwise is bound after the exec;
        // this one closes with this server.
        let tcp = self
            .tcp
            .take()
            .filter(|_| settings.server.tcp == self.settings.server.tcp);
        let mut descriptors: Vec<OwnedFd> = vec![OwnedFd::from(self.listener.try_clone()?), lock];
        if let Some((listener, _)) = &tcp {
            descriptors.push(OwnedFd::from(listener.try_clone()?));
        }
        for pidfd in &pidfds.descriptors {
            descriptors.push(pidfd.as_fd().try_clone_to_owned()?);
        }
        descriptors.extend(client_descriptors);
        descriptors.extend(storage_descriptors);
        descriptors.extend(queue_descriptors);
        let handoff = State {
            socket,
            settings: settings.clone(),
            tcp: tcp.map(|(_, address)| address),
            pidfds: pidfds.descriptors.len(),
            clients,
            next_client: self.next_client,
            storages,
            moved,
            next_storage: self.next_storage,
            tensors,
            deployments: self.deployments.drain().collect(),
            shot_finished,
            shot_failed,
            quotas: std::mem::take(&mut self.quotas),
            task_totals: self.transfers.task_totals(),
            sessions,
            followed,
        };

        let image = Image {
            protocol,
            runtime,
            format: FORMATS.newest(),
            handoff,
        };
        Ok(Handoff {
            state: ::storage::protocol::encode(&image)?,
            descriptors,
        })
    }

    /// Goes on with the server `handoff` states, running its children from `program` with the
    /// settings the state names, holding the listening socket's lock the state carries.
    ///
    /// # Errors
    ///
    /// Fails when this build does not speak a version the state was written in, naming it, or
    /// the state does not read; the descriptors close with the error.
    pub fn thaw(handoff: Handoff, program: Option<Program>) -> io::Result<(Self, SocketLock)> {
        let image: Image = ::storage::protocol::decode(&handoff.state)?;
        speaks(&image.protocol, &image.runtime, image.format).map_err(io::Error::other)?;
        Self::rebuild(image.handoff, handoff.descriptors, program)
    }

    fn rebuild(
        handoff: State,
        descriptors: Vec<OwnedFd>,
        program: Option<Program>,
    ) -> io::Result<(Self, SocketLock)> {
        let mut descriptors = descriptors.into_iter();
        let mut next = || {
            descriptors.next().ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    "the takeover lacks a descriptor",
                )
            })
        };
        let listener = UnixListener::from(next()?);
        listener.set_nonblocking(true)?;
        let lock = next()?;
        let tcp = match (handoff.tcp, &handoff.settings.server.tcp) {
            (Some(address), _) => {
                let listener = std::net::TcpListener::from(next()?);
                listener.set_nonblocking(true)?;
                Some((listener, address))
            }
            // The server accepted other hosts elsewhere or not at all before the exec: it binds
            // the endpoint its settings state now.
            (None, Some(endpoint)) => {
                let listener = super::bind_tcp(endpoint)?;
                listener.set_nonblocking(true)?;
                let address = listener.local_addr()?;
                tracing::info!(%address, "accepting other hosts' connections");
                Some((listener, address))
            }
            (None, None) => None,
        };
        let pidfds: Vec<Arc<OwnedFd>> = (0..handoff.pidfds)
            .map(|_| next().map(Arc::new))
            .collect::<io::Result<_>>()?;
        let pidfd = |index: usize| {
            pidfds.get(index).cloned().ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidData, "a pidfd index is out of range")
            })
        };
        let mut clients = BTreeMap::new();
        for client in handoff.clients {
            let connection = Connection::resume(SocketHandoff {
                descriptor: next()?,
                unix: client.unix,
                received: client.received,
            })?;
            clients.insert(
                client.id,
                Client {
                    connection,
                    pid: client.pid,
                    pidfd: client.pidfd.map(pidfd).transpose()?,
                    role: client.role,
                    version: client.version,
                    child: None,
                    queue: VecDeque::new(),
                    held: false,
                    challenge: None,
                },
            );
        }
        let holder = |holder: HolderHandoff| -> io::Result<Holder> {
            Ok(Holder {
                client: holder.client,
                pid: holder.pid,
                pidfd: pidfd(holder.pidfd)?,
                scope: holder.scope,
                generation: holder.generation,
                claim: holder.claim,
                epoch: holder.epoch,
            })
        };
        // A tensor lies where its storage lies.
        let locations: HashMap<u64, Location> = handoff
            .storages
            .iter()
            .map(|(id, record, _, _)| (*id, record.location))
            .collect();
        let mut tensors = HashMap::with_capacity(handoff.tensors.len());
        let mut copies: HashMap<Key, Vec<Location>> = HashMap::new();
        let mut exclusive_by_storage: HashMap<u64, usize> = HashMap::new();
        for (key, tensor) in handoff.tensors {
            let location = *locations.get(&tensor.storage).ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("the handoff's tensor {} names no storage", tensor.name),
                )
            })?;
            if tensor.access == ::storage::protocol::Sharing::Private {
                *exclusive_by_storage.entry(tensor.storage).or_default() += 1;
            }
            copies.entry(key).or_default().push(location);
            tensors.insert(
                (key, location),
                TensorEntry {
                    name: tensor.name,
                    storage: tensor.storage,
                    offset: tensor.offset,
                    dtype: tensor.dtype,
                    shape: tensor.shape,
                    strides: tensor.strides,
                    access: tensor.access,
                    retainers: tensor.retainers,
                    publisher: tensor.publisher,
                    writer: tensor.writer.map(holder).transpose()?,
                    standby: tensor
                        .standby
                        .into_iter()
                        .map(holder)
                        .collect::<io::Result<_>>()?,
                },
            );
        }
        let moved: HashMap<u64, [u8; 16]> = handoff.moved.into_iter().collect();
        let mut storages = HashMap::with_capacity(handoff.storages.len());
        for (id, record, count, part) in handoff.storages {
            storages.insert(
                id,
                StorageEntry {
                    record,
                    _descriptor: next()?,
                    tensors: count,
                    exclusive_tensors: exclusive_by_storage.remove(&id).unwrap_or(0),
                    moved_from: moved.get(&id).copied(),
                    moving: false,
                    part,
                },
            );
        }
        let queues = (0..handoff.sessions.queues)
            .map(|_| next())
            .collect::<io::Result<Vec<_>>>()?;
        let sessions = Sessions::resume(handoff.sessions, queues, pidfd, &handoff.settings.server)?;
        let mut shootdowns = ShootDowns::new(handoff.settings.server.shoot_down())?;
        for index in handoff.shot_finished {
            shootdowns.note_finished(pidfd(index)?);
        }
        for index in handoff.shot_failed {
            shootdowns.note_failed(pidfd(index)?);
        }
        for (pid, index, gpus) in handoff.followed {
            shootdowns.follow(pid, pidfd(index)?, gpus);
        }
        let children = program
            .map(|program| crate::Children::of(program, &handoff.settings))
            .transpose()
            .map_err(io::Error::other)?;
        let (program, connector, transfer) =
            crate::child::supervisors(children, &handoff.settings.server)?;
        let mut server = Self {
            listener,
            tcp,
            clients,
            next_client: handoff.next_client,
            storages,
            next_storage: handoff.next_storage,
            tensors,
            copies,
            deployments: handoff.deployments.into_iter().collect(),
            shootdowns,
            quotas: handoff.quotas,
            kv_storage: KvStorage::new(connector),
            transfers: {
                let mut transfers = Transfers::new(transfer);
                transfers.resume_totals(handoff.task_totals);
                transfers
            },
            program,
            moves: Moves::default(),
            events: Vec::new(),
            exec: None,
            trace: Trace::default(),
            sessions,
            readiness: None,
            // The directory is not passed on: every node, this one among them, states its
            // pages again with its next report, on the connections the server goes on with.
            directory: crate::directory::Directory::new(crate::host_name()?, &handoff.settings)?,
            settings: handoff.settings.clone(),
        };
        server.watch_pools(handoff.settings.server.buffer_pool_trace.clone());
        // The trace goes on in a new file: its holders are named after the clients that
        // connected them, and its first record is the state the server resumed with.
        server.trace = Trace::open(handoff.settings.server.server_trace.as_deref());
        let named: Vec<(Arc<OwnedFd>, ClientId)> = server
            .tensors
            .values()
            .flat_map(|tensor| tensor.writer.iter().chain(&tensor.standby))
            .filter_map(|holder| holder.client.map(|id| (Arc::clone(&holder.pidfd), id)))
            .chain(server.clients.iter().filter_map(|(id, client)| {
                client.pidfd.as_ref().map(|pidfd| (Arc::clone(pidfd), *id))
            }))
            .collect();
        for (pidfd, id) in named {
            server.trace.name(&pidfd, id);
        }
        server.traced(|_| serde_json::json!({ "kind": "resumed" }));
        tracing::info!(
            clients = server.clients.len(),
            tensors = server.tensors.len(),
            "the storage server goes on after the exec"
        );
        Ok((server, SocketLock::resume(lock, handoff.socket)))
    }
}

#[cfg(test)]
mod tests {
    use std::io::Write as _;
    use std::sync::atomic::Ordering;
    use std::time::{Duration, Instant};

    use ::storage::protocol::{Item, Location, Mode, TensorRecord};
    use ::storage::{Claimant, Client};

    use super::super::{Control, quota, readiness};
    use super::*;

    /// Runs `server` on a thread of its own under `control`: the server and the exec under way
    /// once one may pass it on, or nothing once stopped.
    fn running(
        mut server: Server,
        control: Arc<Control>,
    ) -> std::thread::JoinHandle<Option<(Server, ::storage::Settings)>> {
        std::thread::spawn(move || {
            let settings = server.run(&control).unwrap();
            settings.map(|settings| (server, settings))
        })
    }

    /// A server of no children on `listener` that leaves the host's storage to no other process.
    fn server_on(listener: UnixListener) -> Server {
        let settings = ::storage::Settings {
            server: ::storage::ServerSettings {
                host_reserve_gib: 0,
                ..::storage::ServerSettings::default()
            },
            connector: None,
        };
        Server::new(listener, settings, None).unwrap()
    }

    /// A server passed on across an exec goes on serving its clients' connections, the tensors
    /// they put and its listening socket, as a thread of this process that stands for the
    /// process's next image.
    #[test]
    fn the_next_image_serves_what_the_server_held() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("storage.sock");
        let (listener, starting) = service::host::bind::<::storage::Settings>(&path)
            .unwrap()
            .owned(&path)
            .unwrap();
        let lock = starting
            .finish(&readiness(&path, None, &::storage::Settings::default()))
            .unwrap();
        let server = server_on(listener);
        let control = Arc::new(Control::new().unwrap());
        let thread = running(server, Arc::clone(&control));

        let scope = Scope {
            deployment: "model".into(),
            group: "text".into(),
            rank: 0,
        };
        let mut head = Client::connect(
            &path,
            Role::Head {
                deployment: "model".into(),
                epoch: 0,
                generation: 0,
                claim: None,
            },
        )
        .unwrap();
        let claim = head
            .claim(Claimant::Head, 0, vec![scope.clone()], Vec::new())
            .unwrap();
        head.publish(vec![0]).unwrap();
        let mut worker = Client::connect(
            &path,
            Role::Worker {
                scope: scope.clone(),
                generation: 1,
                claim,
                epoch: 0,
            },
        )
        .unwrap();
        let mut file = tempfile::tempfile().unwrap();
        file.write_all(b"abcd").unwrap();
        worker
            .put(
                vec![TensorRecord {
                    key: Key([1; 32]),
                    name: "weight".into(),
                    storage: 0,
                    offset: 0,
                    dtype: "uint8".into(),
                    shape: vec![4],
                    strides: vec![1],
                    access: Sharing::Shared,
                }],
                &[(
                    StorageRecord {
                        location: Location::Host { numa_node: None },
                        bytes: 4,
                        segment: None,
                        fabric: None,
                    },
                    file.as_fd(),
                )],
            )
            .unwrap();
        // The worker reserves its process storage on a GPU under a quota.
        let gpu = [9; 16];
        worker
            .reserve(gpu, 1000, Some(700), vec![(Item::Process, 300)])
            .unwrap();

        // Committed replicas share their outputs; a candidate's output is
        // still private when both kinds cross the exec.
        for epoch in [2, 3] {
            head.claim(Claimant::Head, epoch, vec![scope.clone()], Vec::new())
                .unwrap();
            let mut replica = Client::connect(
                &path,
                Role::Worker {
                    scope: scope.clone(),
                    generation: 1,
                    claim,
                    epoch,
                },
            )
            .unwrap();
            replica
                .put(
                    vec![TensorRecord {
                        key: Key([epoch as u8; 32]),
                        name: "replica_weight".into(),
                        storage: 0,
                        offset: 0,
                        dtype: "uint8".into(),
                        shape: vec![4],
                        strides: vec![1],
                        access: Sharing::Shared,
                    }],
                    &[(
                        StorageRecord {
                            location: Location::Host { numa_node: None },
                            bytes: 4,
                            segment: None,
                            fabric: None,
                        },
                        file.as_fd(),
                    )],
                )
                .unwrap();
        }
        head.publish(vec![2]).unwrap();

        // The exec: the server passes itself on between two rounds once nothing is in flight. A
        // reservation of a client the state does not carry, as the Transfer Server's that ends
        // with the exec, is not carried either.
        control.ask_exec(None);
        let (mut server, settings) = thread.join().unwrap().unwrap();
        let child = server.next_client + 1;
        server.quotas.reserve(
            child,
            quota::Reserver::Transfer,
            gpu,
            1000,
            None,
            &[(Item::TransferContext, 200)],
        );
        let handoff = server.freeze(settings, lock.hand_over()).unwrap();
        let (server, _lock) = Server::thaw(handoff, None).unwrap();
        assert_eq!(server.socket().unwrap(), path);
        let control = Arc::new(Control::new().unwrap());
        let thread = running(server, Arc::clone(&control));

        // The same connections go on: the worker finds its tensor, the head
        // still holds the claim, and a new client reaches the socket.
        let (got, _) = worker
            .get(vec![Key([1; 32])], Mode::Read, Vec::new())
            .unwrap();
        assert!(got.missing.is_empty());
        assert_eq!(head.list().unwrap().deployments.len(), 1);
        let mut operator = Client::connect(&path, Role::Operator).unwrap();
        let listing = operator.list().unwrap();
        assert_eq!(listing.tensors.len(), 3);
        assert_eq!(listing.deployments.len(), 1);
        let (got, _) = worker
            .get(vec![Key([2; 32]), Key([3; 32])], Mode::Read, Vec::new())
            .unwrap();
        assert_eq!(got.missing, vec![Key([3; 32])]);
        head.publish(vec![3]).unwrap();
        assert!(
            worker
                .get(vec![Key([3; 32])], Mode::Read, Vec::new())
                .unwrap()
                .0
                .missing
                .is_empty()
        );
        // The quota goes on too: its quota and the worker's reservation, which
        // the successor holds against a reservation past the quota.
        let quotas = worker.usage(vec![gpu]).unwrap().quotas;
        assert_eq!(quotas.len(), 1);
        assert_eq!((quotas[0].limit, quotas[0].usage()), (Some(700), 300));
        let refused = worker.reserve(gpu, 1000, None, vec![(Item::Staging, 401)]);
        assert!(
            matches!(
                refused,
                Err(::storage::Error::Server {
                    kind: ::storage::protocol::ErrorKind::Quota,
                    ..
                })
            ),
            "{refused:?}"
        );

        control.stop();
        assert!(thread.join().unwrap().is_none());
    }

    /// The next completion on the engine's end of a queue pair, within ten
    /// seconds.
    fn completion(
        pair: &mut ::storage::QueuePair,
    ) -> (
        ::storage::runtime::RequestId,
        ::storage::runtime::Completion,
    ) {
        let deadline = Instant::now() + Duration::from_secs(10);
        let mut record = Vec::new();
        loop {
            let seen = pair.signals();
            if pair.next_completion(&mut record).unwrap() {
                return ::storage::runtime::Completion::decode(&record).unwrap();
            }
            let remaining = deadline.saturating_duration_since(Instant::now());
            let woken = pair.wait(::storage::Interest::RECORDS, seen, Some(remaining));
            assert!(woken.unwrap(), "no completion arrived");
        }
    }

    /// An engine's session goes on across an exec: its queue pair keeps its indices, a commit
    /// taken before the exec takes effect after it when its stamp is reached, and the allocator's
    /// answer to a question asked before the exec places its page after it, while an answer to
    /// a question never asked is dropped.
    #[test]
    fn a_session_survives_an_exec_with_a_request_deferred_across_it() {
        use ::storage::runtime::{
            Class, Completion, Group, GroupId, Open, OwnerId, Region, Request, RequestId, Medium,
            VERSIONS,
        };

        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("storage.sock");
        let (listener, starting) = service::host::bind::<::storage::Settings>(&path)
            .unwrap()
            .owned(&path)
            .unwrap();
        let lock = starting
            .finish(&readiness(&path, None, &::storage::Settings::default()))
            .unwrap();
        let server = server_on(listener);
        let control = Arc::new(Control::new().unwrap());
        let thread = running(server, Arc::clone(&control));

        let region = |name: &str, units| Region {
            name: name.into(),
            tier: Medium::Device,
            space: name.into(),
            unit_bytes: 64,
            part_bytes: 64,
            reserved: 1,
            units,
            limit: units + 1,
            segments: Vec::new(),
            memory: String::new(),
        };
        let mut open = Open {
            oldest: VERSIONS.oldest(),
            newest: Some(VERSIONS.newest()),
            epoch: 0,
            trial: false,
            regions: vec![region("units", 4), region("rows", 2)],
            classes: vec![Class {
                units: 1,
                host: None,
                tensors: [0; 32],
                encoding: [0; 32],
                context: Some(::storage::runtime::Context::Appended { positions: 64 }),
                pages: vec![(64, 64)],
            }],
            trajectory: 0,
            groups: vec![Group {
                id: GroupId(0),
                memory: "gpu0".into(),
                slots: 1,
                regions: vec![vec![0]],
                receives: Vec::new(),
                parts: Vec::new(),
            }],
            schedulers: vec![vec![GroupId(0)]],
        };
        // The KV arena numbers its pages from its first byte: it reserves no unit.
        open.regions[0].reserved = 0;
        // The daemon's claim, under which the engine's main process opens its session.
        let mut daemon = Client::connect(
            &path,
            Role::Head {
                deployment: "model".into(),
                epoch: 0,
                generation: 0,
                claim: None,
            },
        )
        .unwrap();
        let claim = daemon
            .claim(Claimant::Head, 0, Vec::new(), Vec::new())
            .unwrap();
        let mut engine = Client::connect(
            &path,
            Role::Head {
                deployment: "model".into(),
                epoch: 0,
                generation: 0,
                claim: Some(claim),
            },
        )
        .unwrap();
        let (opened, descriptors) = engine.open_pool(open).unwrap();
        let mut pair =
            ::storage::QueuePair::open(descriptors.into_iter().next().unwrap(), true).unwrap();
        let completed = opened.registers[0].completed[0] as usize;
        let submit = |pair: &mut ::storage::QueuePair, number, request: Request| {
            let mut record = Vec::new();
            request.encode(RequestId(number), &mut record);
            assert!(pair.submit(&record).unwrap());
        };
        // The allocator's answer to the question `question` of the pool: `offset` for its one page.
        let answer = |question, offset| Request::Answer {
            question,
            offsets: vec![Some(offset)],
            moves: Vec::new(),
        };
        // The pool's question to the queue pair's allocator, under request number 0: its number,
        // and what it states the arena holds when the allocator answers its first.
        let asked = |pair: &mut ::storage::QueuePair| {
            let (number, question) = completion(pair);
            assert_eq!(number, RequestId(0));
            let Completion::Ask {
                question,
                migrate: false,
                demands,
                held,
            } = question
            else {
                panic!("the pool asked {question:?}");
            };
            assert_eq!(demands.len(), 1);
            (question, held)
        };
        let arena = u32::from(opened.regions[0].0);
        let page = |offset| ::storage::runtime::Page {
            arena,
            offset,
            bytes: 64,
        };

        submit(
            &mut pair,
            1,
            Request::Attach {
                owner: OwnerId(1),
                group: GroupId(0),
            },
        );
        submit(
            &mut pair,
            2,
            Request::Grow {
                group: GroupId(0),
                stamp: 1,
                items: vec![(OwnerId(1), 64)],
            },
        );
        assert_eq!(
            completion(&mut pair),
            (RequestId(1), Completion::Attached { slot: 1 })
        );
        let (first, held) = asked(&mut pair);
        assert_eq!(held, Some(Vec::new()));
        submit(&mut pair, 3, answer(first, 0));
        assert_eq!(
            completion(&mut pair),
            (
                RequestId(2),
                Completion::Place {
                    owner: OwnerId(1),
                    through: 64,
                    blocks: vec![(0, 0, vec![page(0)])],
                }
            )
        );
        submit(
            &mut pair,
            4,
            Request::Commit {
                owner: OwnerId(1),
                class: 0,
                at: 0,
                key: Key([7; 32]),
                tokens: 64,
                after: vec![(GroupId(0), 2)],
            },
        );
        // The owner's next page is asked, and the question left unanswered.
        submit(
            &mut pair,
            5,
            Request::Grow {
                group: GroupId(0),
                stamp: 2,
                items: vec![(OwnerId(1), 128)],
            },
        );
        let (second, held) = asked(&mut pair);
        assert_eq!(held, None);

        // The exec: the question stays unanswered and the commit waits for batch 2, in the pool
        // the state carries.
        control.ask_exec(None);
        let (server, settings) = thread.join().unwrap().unwrap();
        let handoff = server.freeze(settings, lock.hand_over()).unwrap();
        let (server, _lock) = Server::thaw(handoff, None).unwrap();
        assert_eq!(server.socket().unwrap(), path);
        let control = Arc::new(Control::new().unwrap());
        let thread = running(server, Arc::clone(&control));

        // An answer to a question the pool never asked is dropped; the allocator's answer to the
        // one it asked before the exec places the page.
        submit(&mut pair, 6, answer(second + 1_000, 128));
        submit(&mut pair, 7, answer(second, 64));
        assert_eq!(
            completion(&mut pair),
            (
                RequestId(5),
                Completion::Place {
                    owner: OwnerId(1),
                    through: 128,
                    blocks: vec![(0, 1, vec![page(64)])],
                }
            )
        );

        // The workers complete batch 2 after the exec, and submit more.
        pair.register(completed).store(2, Ordering::Release);
        pair.notify_registers();
        assert_eq!(completion(&mut pair), (RequestId(4), Completion::Committed));
        // At the step's end the allocator is asked for the moves it wants on its own; it wants
        // none.
        let (number, migrate) = completion(&mut pair);
        let Completion::Ask {
            question,
            migrate: true,
            demands,
            held: None,
        } = migrate
        else {
            panic!("the pool asked {migrate:?}");
        };
        assert_eq!((number, demands.len()), (RequestId(0), 0));
        submit(
            &mut pair,
            8,
            Request::Answer {
                question,
                offsets: Vec::new(),
                moves: Vec::new(),
            },
        );
        submit(&mut pair, 9, Request::List);
        let listing = Completion::Listing {
            keys: vec![(Key([7; 32]), 0, 64, 0b001, 0b01, 0)],
        };
        assert_eq!(completion(&mut pair), (RequestId(9), listing));
        submit(
            &mut pair,
            10,
            Request::Detach {
                owner: OwnerId(1),
                after: Vec::new(),
            },
        );
        assert_eq!(completion(&mut pair), (RequestId(10), Completion::Done));
        let listing = engine.list().unwrap();
        let groups = listing.buffer_pools.iter().flat_map(|pool| &pool.groups);
        assert_eq!(groups.map(|group| group.completed).collect::<Vec<_>>(), [2]);
        engine.close_pool().unwrap();

        control.stop();
        assert!(thread.join().unwrap().is_none());
    }

    /// The next image goes on with the state when it speaks every version the connections and
    /// the sessions agreed on and reads the pools' image format, and refuses it naming the
    /// version otherwise.
    #[test]
    fn the_next_image_goes_on_with_the_versions_its_windows_hold() {
        let protocol = VERSIONS.newest();
        let sessions = runtime::VERSIONS.newest();
        assert_eq!(speaks(&[protocol], &[sessions], FORMATS.newest()), Ok(()));

        let reason = speaks(&[protocol, protocol + 1], &[sessions], FORMATS.newest()).unwrap_err();
        assert!(
            reason.contains(&format!("protocol {}", protocol + 1)),
            "{reason}"
        );
        let older = runtime::VERSIONS.oldest() - 1;
        let reason = speaks(&[protocol], &[older], FORMATS.newest()).unwrap_err();
        assert!(reason.contains(&format!("version {older}")), "{reason}");
        let reason = speaks(&[protocol], &[sessions], FORMATS.newest() + 1).unwrap_err();
        assert!(
            reason.contains(&format!("format {}", FORMATS.newest() + 1)),
            "{reason}"
        );
    }
}
