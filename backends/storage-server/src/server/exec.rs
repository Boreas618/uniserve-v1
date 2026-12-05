//! The storage server across an `exec` of the state-holding process: the server stops between two
//! rounds once nothing is in flight, and its whole state travels with the process's descriptors
//! into the image the process executes next, which goes on serving every connection, tensor and
//! buffer pool. No client sees a connection close: the listening sockets, every client's connection
//! and pidfd, every storage's descriptor and every queue pair's memfd and doorbells stay open
//! across the `exec`.
//!
//! The process's owner asks for the exec ([`crate::serve::Storage::freeze`]). From then on the
//! buffer pools' thread takes no request and reads no `completed` word, so no work starts there
//! while the tasks end; an engine's requests wait in its queue pairs meanwhile. Once nothing is
//! in flight (no request waits, every output of the server's ledger was answered: no fence, no
//! follow of a session's engine, no allocation and no weight move runs; neither the connector
//! nor the Transfer Server runs a task, the buffer pools have no task outstanding, and every
//! reply was written), the server stops both children and writes its state ([`Handoff`]): the
//! listening sockets and their lock, the socket's path and the settings it serves with next, the
//! ledger's image ([`DeviceStorage::image`]) and what its numbers stand for, each client's
//! connection and pidfd, each storage's descriptor and each queue pair's memfd and doorbells.
//! The buffer pools travel as images, with the sessions, the parts of the host regions and where
//! the units lie, and the queue pairs keep their indices. The next image restores the ledger
//! from its image only once the image holds the ledger's invariant ([`DeviceStorage::restore`]).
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

use ::storage::protocol::{Role, StorageRecord, VERSIONS};
use ::storage::runtime;
use hlse_core::device_storage::{DeviceStorage, Image as LedgerImage};
use serde::{Deserialize, Serialize};
use service::host::SocketLock;
use service::{Connection, SocketHandoff};

use super::kv_storage::KvStorage;
use super::ledger::{Backing, Input, Names};
use super::moves::Moves;
use super::sessions::{Sessions, SessionsHandoff};
use super::shoot::ShootDowns;
use super::trace::Trace;
use super::transfers::Transfers;
use super::{Client, Server};
use crate::ClientId;
use crate::buffer_pool::FORMATS;
use crate::child::Program;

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
        let header = ImageHeader::read(state)
            .map_err(|error| format!("the storage server's state does not read: {error}"))?;
        speaks(&header.protocol, &header.runtime, header.format)
    }

    /// The highest epoch number recorded in `state` for `deployment` across its claimed,
    /// published, discarded, and tensor-publisher epochs, or `None` when `state` cannot be
    /// decoded or names no epoch for `deployment`. Reads `state` alone, changing nothing.
    pub fn highest_epoch(state: &[u8], deployment: &str) -> Option<u64> {
        let image: Image = ::storage::protocol::decode(state).ok()?;
        let dep_id = image.handoff.names.find_deployment(deployment)?;
        let dep_max = image
            .handoff
            .ledger
            .deployments
            .iter()
            .find(|(id, _)| *id == dep_id)
            .into_iter()
            .flat_map(|(_, dep)| {
                dep.epochs
                    .iter()
                    .chain(dep.published.iter())
                    .chain(dep.discarded.iter())
                    .copied()
            });
        let tensor_max = image
            .handoff
            .ledger
            .tensors
            .iter()
            .filter(|(_, tensor)| tensor.publisher.0 == dep_id)
            .map(|(_, tensor)| tensor.publisher.1);
        dep_max.chain(tensor_max).max()
    }
}

/// The versions an [`Image`] leads with, which [`Handoff::speaks`] checks.
struct ImageHeader {
    protocol: Vec<u32>,
    runtime: Vec<u32>,
    format: u32,
}

impl ImageHeader {
    /// Reads the versions at the head of the encoded [`Image`] `state`, in time independent of
    /// the state's size: the image is a map with named fields written in declaration order, so
    /// its first three entries are `protocol`, `runtime` and `format`, and the reader stops
    /// there without walking the ledger, the storages and the pools' images behind them.
    fn read(mut state: &[u8]) -> Result<Self, String> {
        let entries = rmp::decode::read_map_len(&mut state).map_err(|error| error.to_string())?;
        if entries < 3 {
            return Err(format!(
                "the image has {entries} fields, fewer than its versions"
            ));
        }
        let mut key = [0_u8; 16];
        let mut versions = |state: &mut &[u8], name: &str| -> Result<Vec<u32>, String> {
            let read = rmp::decode::read_str(state, &mut key).map_err(|error| error.to_string())?;
            if read != name {
                return Err(format!(
                    "the image leads with {read:?} where {name:?} stands"
                ));
            }
            let count = rmp::decode::read_array_len(state).map_err(|error| error.to_string())?;
            (0..count)
                .map(|_| rmp::decode::read_int(state).map_err(|error| error.to_string()))
                .collect()
        };
        let protocol = versions(&mut state, "protocol")?;
        let runtime = versions(&mut state, "runtime")?;
        let read =
            rmp::decode::read_str(&mut state, &mut key).map_err(|error| error.to_string())?;
        if read != "format" {
            return Err(format!(
                "the image leads with {read:?} where \"format\" stands"
            ));
        }
        let format = rmp::decode::read_int(&mut state).map_err(|error| error.to_string())?;
        Ok(Self {
            protocol,
            runtime,
            format,
        })
    }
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
    /// How many pidfds travel; clients and peers name theirs by index.
    pidfds: usize,
    clients: Vec<ClientHandoff>,
    next_client: ClientId,
    /// The ledger, every output of which was carried out and answered.
    ledger: LedgerImage,
    /// What the ledger's numbers stand for.
    names: Names,
    /// The process behind each worker and head the ledger may name: its pid and its pidfd's
    /// index.
    peers: Vec<(ClientId, i32, usize)>,
    /// Each storage's number and record, its descriptor travelling apart.
    storages: Vec<(u64, StorageRecord)>,
    /// The number the next part of a host region takes.
    next_part: u64,
    /// Each GPU's total storage, as the processes that reserved on it stated it.
    totals: Vec<([u8; 16], u64)>,
    /// What each deployment's tasks copied, by priority.
    task_totals: Vec<(String, Vec<::storage::protocol::TaskTotal>)>,
    /// The sessions with the buffer pools and the pools' images.
    sessions: SessionsHandoff,
    /// The calibration the Transfer Server copies by: the next image reads the host's own record
    /// when one is written, records it when the host's paths are quiet, and otherwise copies by
    /// this one rather than measuring the host again while deployments serve on it, unless the
    /// settings name a record or the deployment copies over a path from another host it does not
    /// time ([`crate::Children::of`]).
    #[serde(default)]
    transfer_calibration: Option<crate::transfer::Calibration>,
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
        let settings = settings.unwrap_or_else(|| self.settings.clone());
        self.sessions.freeze();
        // The exec is agreed on as soon as it is asked: the next image states a refusal by
        // executing the image the process ran before.
        self.exec = Some(settings);
        self.traced(|_| serde_json::json!({ "kind": "exec_agreed" }));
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

    /// Whether nothing is in flight: no request waits or is held, the ledger has no output out
    /// (no fence, no follow of a session's engine, no allocation, no move and no derivation
    /// runs), neither the
    /// connector nor the Transfer Server runs a task (nor a lost connector may still run one),
    /// the buffer pools have no task outstanding, and every reply was written. The ledger's
    /// image crosses the exec, and an output it gave cannot: the image is taken once every
    /// output was answered.
    ///
    /// # Errors
    ///
    /// The buffer pools' thread ended, which leaves nothing to hand over.
    pub(crate) fn quiescent(&self) -> io::Result<bool> {
        Ok(self.shootdowns.is_empty()
            && self.allocating.is_empty()
            && self.moves.is_empty()
            && self.derives.is_empty()
            && self.peer_weights == 0
            && self.kv_storage.is_quiescent()
            && self.transfers.tasks.is_empty()
            && self.transfers.pending_pool_transfers.is_empty()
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
        // these end with them, and the Transfer Server's reservations with its connection.
        self.kv_storage.stop();
        // The calibration the stopped Transfer Server copied by, which the next image's copies
        // by (`State::transfer_calibration`); stopping the supervisor forgets its launch.
        let transfer_calibration = self.transfers.process.calibration().cloned();
        if self.transfers.process.stop() {
            // What its process held ended with it: the copies it lost and its exposures'
            // registrations, which the buffer pools' lost parts and the revocations of borrows
            // wait for. Those of a process that did not exit stay held in the successor.
            self.settle_lost_tasks();
            self.settle_lost();
        }
        // The stopped Transfer Server's fabric handles end with it: the image's records name
        // none of them.
        self.fabric_handles_ended();
        self.clients.retain(|_, client| client.child.is_none());
        self.report(Input::TransferServerReset);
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
        let peers = self
            .peers
            .iter()
            .map(|(id, (pid, pidfd))| (*id, *pid, pidfds.index(pidfd)))
            .collect();
        let mut storages = Vec::with_capacity(self.storages.len());
        let mut storage_descriptors = Vec::with_capacity(self.storages.len());
        for (id, backing) in std::mem::take(&mut self.storages) {
            storages.push((id, backing.record));
            storage_descriptors.push(backing.descriptor);
        }
        let (sessions, queue_descriptors) = self.sessions.hand_over()?;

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
            ledger: self.ledger.image(),
            names: std::mem::take(&mut self.names),
            peers,
            storages,
            next_part: self.next_part,
            totals: self
                .totals
                .iter()
                .map(|(gpu, bytes)| (*gpu, *bytes))
                .collect(),
            task_totals: self.transfers.task_totals(),
            sessions,
            transfer_calibration,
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
    pub fn thaw(
        handoff: Handoff,
        node: String,
        program: Option<Program>,
    ) -> io::Result<(Self, SocketLock)> {
        let image: Image = ::storage::protocol::decode(&handoff.state)?;
        speaks(&image.protocol, &image.runtime, image.format).map_err(io::Error::other)?;
        Self::rebuild(
            image.handoff,
            image.format,
            handoff.descriptors,
            node,
            program,
        )
    }

    /// Goes on with the server state `handoff`, whose buffer pools' image is of format `format`.
    fn rebuild(
        mut handoff: State,
        format: u32,
        descriptors: Vec<OwnedFd>,
        node: String,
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
        let mut peers = HashMap::with_capacity(handoff.peers.len());
        for (id, pid, index) in handoff.peers {
            peers.insert(id, (pid, pidfd(index)?));
        }
        let mut storages = HashMap::with_capacity(handoff.storages.len());
        for (id, record) in handoff.storages {
            storages.insert(
                id,
                Backing {
                    record,
                    descriptor: next()?,
                },
            );
        }
        // An image may name an epoch both serving and discarded: one a daemon exec reused after
        // rolling it back, which `discarded` would otherwise keep private for good. Serving wins,
        // so the epoch is removed from `discarded`; an image that upholds
        // `epochs ∩ discarded = ∅` is unchanged.
        for (dep_id, dep) in &mut handoff.ledger.deployments {
            let overlap: Vec<u64> = dep
                .discarded
                .iter()
                .copied()
                .filter(|epoch| dep.epochs.contains(epoch))
                .collect();
            if !overlap.is_empty() {
                dep.discarded.retain(|epoch| !dep.epochs.contains(epoch));
                tracing::warn!(
                    deployment = handoff.names.deployment(*dep_id),
                    healed_epochs = ?overlap,
                    "cleared serving epoch(s) from the discarded set of a ledger handoff"
                );
            }
        }
        // The image is checked against the ledger's invariant before the ledger is rebuilt
        // from it: a state that does not hold it is not gone on with.
        let ledger = DeviceStorage::restore(handoff.ledger).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                "the handoff's ledger does not hold the ledger's invariant",
            )
        })?;
        let queues = (0..handoff.sessions.queues)
            .map(|_| next())
            .collect::<io::Result<Vec<_>>>()?;
        let sessions =
            Sessions::resume(handoff.sessions, format, queues, &handoff.settings.server)?;
        let shootdowns = ShootDowns::new(handoff.settings.server.shoot_down())?;
        let children = program
            .map(|program| {
                let host_record = crate::transfer::Calibration::host_record();
                crate::Children::of(
                    program,
                    &node,
                    &handoff.settings,
                    host_record.as_deref(),
                    handoff.transfer_calibration.take(),
                )
            })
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
            next_part: handoff.next_part,
            ledger,
            names: handoff.names,
            tally: super::quota::Tally::default(),
            peers,
            allocating: BTreeMap::new(),
            totals: handoff.totals.into_iter().collect(),
            shootdowns,
            kv_storage: KvStorage::new(connector),
            transfers: {
                let mut transfers = Transfers::new(transfer);
                transfers.resume_totals(handoff.task_totals);
                transfers
            },
            program,
            moves: Moves::default(),
            derives: super::derives::Derives::default(),
            peer_weights: 0,
            events: Vec::new(),
            exec: None,
            trace: Trace::default(),
            sessions,
            readiness: None,
            // The directory is not passed on: every node, this one among them, states its
            // pages again with its next report, on the connections the server goes on with.
            directory: crate::directory::Directory::new(node.clone(), &handoff.settings)?,
            settings: handoff.settings.clone(),
            node,
        };
        // The quotas' storages are counted from the restored ledger, whose changes are noted
        // from here on.
        server.count_all();
        server.watch_pools(handoff.settings.server.buffer_pool_trace.clone());
        // The trace goes on in a new file, whose first record is the state the server resumed
        // with.
        server.trace = Trace::open(handoff.settings.server.server_trace.as_deref());
        server.traced(|_| serde_json::json!({ "kind": "resumed" }));
        tracing::info!(
            clients = server.clients.len(),
            tensors = server.ledger.list_tensors().count(),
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

    use ::storage::protocol::{Item, Key, Location, Mode, Scope, Sharing, TensorRecord};
    use ::storage::{Claimant, Client};

    use super::super::{Control, readiness};
    use super::*;

    /// Has `worker` put the read-only tensor `key`, four bytes, in host storage the server
    /// created for it.
    fn publish(worker: &mut Client, key: Key, name: &str) {
        let (storage, _, descriptor) = worker
            .allocate(Location::Host { numa_node: None }, 4, None)
            .unwrap();
        let mut file = std::fs::File::from(descriptor);
        file.write_all(b"abcd").unwrap();
        worker
            .put(
                vec![storage],
                vec![TensorRecord {
                    key,
                    name: name.into(),
                    storage: 0,
                    offset: 0,
                    bytes: 4,
                    dtype: "uint8".into(),
                    shape: vec![4],
                    strides: vec![1],
                    access: Sharing::Shared,
                }],
            )
            .unwrap();
    }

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
        Server::new(listener, "node".to_owned(), settings, None).unwrap()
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
        publish(&mut worker, Key([1; 32]), "weight");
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
            publish(&mut replica, Key([epoch as u8; 32]), "replica_weight");
        }
        head.publish(vec![2]).unwrap();

        // The exec: the server passes itself on between two rounds once nothing is in flight. A
        // reservation of a client the state does not carry, as the Transfer Server's that ends
        // with the exec, is not carried either.
        control.ask_exec(None);
        let (mut server, settings) = thread.join().unwrap().unwrap();
        let location = server.names.location_id(Location::Device { gpu }).unwrap();
        let reserved = server.take(Input::TransferServerReserve {
            gpu: location,
            items: vec![(3, 200)],
        });
        assert!(matches!(reserved, super::super::ledger::Answer::Done(_)));
        let handoff = server.freeze(settings, lock.hand_over()).unwrap();

        // The state's version header reads as this build's, and a state whose connections
        // agreed on a protocol version this build does not speak is refused naming it.
        assert_eq!(Handoff::speaks(&handoff.state), Ok(()));
        let mut image: Image = ::storage::protocol::decode(&handoff.state).unwrap();
        let unspoken = VERSIONS.newest() + 1;
        image.protocol = vec![unspoken];
        let reason = Handoff::speaks(&::storage::protocol::encode(&image).unwrap()).unwrap_err();
        assert!(reason.contains(&format!("protocol {unspoken}")), "{reason}");

        let (server, _lock) = Server::thaw(handoff, "node".to_owned(), None).unwrap();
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
            Class, Completion, Group, GroupId, Medium, Open, OwnerId, Region, Request, RequestId,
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
        let answer = |question, offset| Request::Reply {
            question,
            offsets: vec![Some(offset)],
            moves: Vec::new(),
        };
        // The pool's question to the queue pair's allocator, under request number 0: its number,
        // and what it states the arena holds when the allocator answers its first.
        let asked = |pair: &mut ::storage::QueuePair| {
            let (number, question) = completion(pair);
            assert_eq!(number, RequestId(0));
            let Completion::Upcall {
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
                items: vec![(OwnerId(1), vec![(0, 64)])],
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
                items: vec![(OwnerId(1), vec![(0, 128)])],
            },
        );
        let (second, held) = asked(&mut pair);
        assert_eq!(held, None);

        // The exec: the question stays unanswered and the commit waits for batch 2, in the pool
        // the state carries.
        control.ask_exec(None);
        let (server, settings) = thread.join().unwrap().unwrap();
        let handoff = server.freeze(settings, lock.hand_over()).unwrap();
        let (server, _lock) = Server::thaw(handoff, "node".to_owned(), None).unwrap();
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
        let Completion::Upcall {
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
            Request::Reply {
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

    /// A device allocation that fits under the GPU quota on its own but leaves no room for an
    /// unheld Transfer Server CUDA context is refused with [`ErrorKind::Quota`] (so the engine
    /// can ask the serving epoch for room from KV cache and retry) rather than failing inside the
    /// Transfer Server as [`ErrorKind::Resource`].
    #[test]
    fn device_allocation_returns_quota_when_unheld_transfer_context_exceeds_limit() {
        let dir = tempfile::tempdir().unwrap();
        let socket = dir.path().join("storage.sock");
        let (listener, starting) = service::host::bind::<::storage::Settings>(&socket)
            .unwrap()
            .owned(&socket)
            .unwrap();
        let _lock = starting
            .finish(&readiness(&socket, None, &::storage::Settings::default()))
            .unwrap();
        let mut server = server_on(listener);
        let (server_end, client_end) = std::os::unix::net::UnixStream::pair().unwrap();
        let transfer_id = server.next_client;
        server.next_client += 1;
        let mut transfer_client = server.admit(server_end).unwrap();
        transfer_client.child = Some(::storage::protocol::Child::TransferServer);
        server.clients.insert(transfer_id, transfer_client);
        let control = Arc::new(Control::new().unwrap());
        let thread = running(server, Arc::clone(&control));

        // Connect a Transfer Server role client announcing a 500-byte CUDA context on `gpu`
        // (initially unheld — no `Item::TransferContext` reservation).
        let gpu = [0x42; 16];
        let mut transfer = Client::on_connection(
            service::Connection::new(client_end).unwrap(),
            Role::Transfer,
        )
        .unwrap();
        let (measured, _) = transfer
            .call(
                &::storage::protocol::Request::Measured {
                    links: Vec::new(),
                    ends: Vec::new(),
                    reads: Vec::new(),
                    contexts: vec![::storage::protocol::ContextBytes { gpu, bytes: 500 }],
                },
                &[],
            )
            .unwrap();
        assert!(matches!(measured, ::storage::protocol::Response::Noted));

        let scope = Scope {
            deployment: "model".into(),
            group: "text".into(),
            rank: 0,
        };
        let mut head = Client::connect(
            &socket,
            Role::Head {
                deployment: "model".into(),
                epoch: 0,
                generation: 0,
                claim: None,
            },
        )
        .unwrap();
        let claim = head
            .claim(Claimant::Head, 1, vec![scope.clone()], Vec::new())
            .unwrap();
        head.publish(vec![1]).unwrap();
        let mut worker = Client::connect(
            &socket,
            Role::Worker {
                scope,
                generation: 1,
                claim,
                epoch: 1,
            },
        )
        .unwrap();

        // Reserve 400 of a 1000-byte quota, which leaves the unheld 500-byte Transfer Server
        // context its room (400 + 500 <= 1000): a 200-byte allocation fits alone (400 + 200 <=
        // 1000), but with the context it exceeds the limit (400 + 200 + 500 > 1000).
        worker
            .reserve(gpu, 2000, Some(1000), vec![(Item::Process, 400)])
            .unwrap();
        let refused = worker.allocate(Location::Device { gpu }, 200, None);
        assert!(
            matches!(
                refused,
                Err(::storage::Error::Server {
                    kind: ::storage::protocol::ErrorKind::Quota,
                    ..
                })
            ),
            "expected Quota refusal, got {refused:?}"
        );
        // Refusal rolled back the pending allocation in the ledger.
        let quotas = worker.usage(vec![gpu]).unwrap().quotas;
        assert_eq!(quotas[0].usage(), 400);

        // Once room is made (200 + 200 + 500 <= 1000), the server admits the allocation and
        // forwards `Event::Allocate` to the Transfer Server.
        worker
            .reserve(gpu, 2000, Some(1000), vec![(Item::Process, 200)])
            .unwrap();
        let alloc_thread = std::thread::spawn(move || {
            let mut w = worker;
            let res = w.allocate(Location::Device { gpu }, 200, None);
            (w, res)
        });
        let event = match transfer
            .wait_next_event(None, Some(Instant::now() + Duration::from_secs(5)))
            .unwrap()
        {
            ::storage::client::Wait::Done((event, _)) => event,
            other => panic!("expected Event::Allocate, got {other:?}"),
        };
        let ::storage::protocol::Event::Allocate {
            request,
            gpu: req_gpu,
            bytes,
        } = event
        else {
            panic!("expected Event::Allocate, got {event:?}");
        };
        assert_eq!((req_gpu, bytes), (gpu, 200));
        let memfd = crate::memory::shared_memory("test-alloc", 200, None, false)
            .unwrap()
            .0;
        let (noted, _) = transfer
            .call(
                &::storage::protocol::Request::Allocated {
                    request,
                    bytes: 200,
                    fabric: None,
                    failure: None,
                },
                &[std::os::fd::AsFd::as_fd(&memfd)],
            )
            .unwrap();
        assert!(matches!(noted, ::storage::protocol::Response::Noted));
        let (_worker, allocated) = alloc_thread.join().unwrap();
        assert!(
            allocated.is_ok(),
            "allocation after MakeRoom failed: {allocated:?}"
        );

        control.stop();
        assert!(thread.join().unwrap().is_none());
    }

    /// A Storage Server image whose committed serving epoch is also in `discarded` serves that
    /// epoch after `Server::thaw`, reports its highest epoch (including discarded trial epochs),
    /// still refuses reclaiming genuinely discarded epochs, and lets a fresh successor epoch read
    /// both shared weights and exclusive KV-cache tensors published by the healed epoch.
    #[test]
    fn an_epoch_named_both_serving_and_discarded_serves_after_thaw() {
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
            .claim(Claimant::Head, 3, vec![scope.clone()], Vec::new())
            .unwrap();
        let mut w3 = Client::connect(
            &path,
            Role::Worker {
                scope: scope.clone(),
                generation: 1,
                claim,
                epoch: 3,
            },
        )
        .unwrap();
        publish(&mut w3, Key([3; 32]), "weight_e3");
        // Also put an exclusive KV-cache segment owned by epoch 3.
        let (kv_storage, _, kv_fd) = w3
            .allocate(Location::Host { numa_node: None }, 4, None)
            .unwrap();
        std::fs::File::from(kv_fd).write_all(b"kv33").unwrap();
        w3.put(
            vec![kv_storage],
            vec![TensorRecord {
                key: Key([33; 32]),
                name: "3/0".into(),
                storage: 0,
                offset: 0,
                bytes: 4,
                dtype: "uint8".into(),
                shape: vec![4],
                strides: vec![1],
                access: Sharing::Private,
            }],
        )
        .unwrap();
        head.publish(vec![3]).unwrap();

        // Roll back trial epoch 4 so `discarded = [4]`.
        head.claim(Claimant::Head, 4, vec![scope.clone()], Vec::new())
            .unwrap();
        head.claim(Claimant::Head, 3, vec![scope.clone()], vec![4])
            .unwrap();

        // Freeze and name committed epoch 3 in `discarded` too.
        control.ask_exec(None);
        let (server, settings) = thread.join().unwrap().unwrap();
        let mut handoff = server.freeze(settings, lock.hand_over()).unwrap();
        let mut image: Image = ::storage::protocol::decode(&handoff.state).unwrap();
        assert_eq!(image.handoff.ledger.deployments.len(), 1);
        image.handoff.ledger.deployments[0].1.discarded.push(3);
        handoff.state = ::storage::protocol::encode(&image).unwrap();

        // `Handoff::highest_epoch` sees discarded epoch 4 even before thawing.
        assert_eq!(Handoff::highest_epoch(&handoff.state, "model"), Some(4));

        // Thawing heals committed epoch 3 out of `discarded` while keeping 4 discarded.
        let (server, _lock) = Server::thaw(handoff, "node".to_owned(), None).unwrap();
        let control = Arc::new(Control::new().unwrap());
        let thread = running(server, Arc::clone(&control));

        // Reclaiming genuinely discarded epoch 4 under the same claim is refused.
        let reused = head.claim(Claimant::Head, 4, vec![scope.clone()], Vec::new());
        assert!(
            matches!(
                reused,
                Err(::storage::Error::Server {
                    kind: ::storage::protocol::ErrorKind::Invalid,
                    ..
                })
            ),
            "expected Invalid refusal when reclaiming discarded epoch 4, got {reused:?}"
        );

        // Fresh epoch 5 claims cleanly and sees BOTH epoch 3's shared weight and exclusive KV cache.
        head.claim(Claimant::Head, 5, vec![scope.clone()], Vec::new())
            .unwrap();
        let mut w5 = Client::connect(
            &path,
            Role::Worker {
                scope,
                generation: 2,
                claim,
                epoch: 5,
            },
        )
        .unwrap();
        let (got_ro, _) = w5.get(vec![Key([3; 32])], Mode::Read, Vec::new()).unwrap();
        assert!(
            got_ro.missing.is_empty(),
            "epoch 5 must see healed epoch 3 shared weight: {got_ro:?}"
        );
        let (got_kv, _) = w5
            .get(vec![Key([33; 32])], Mode::Standby, Vec::new())
            .unwrap();
        assert!(
            got_kv.missing.is_empty(),
            "epoch 5 must map healed epoch 3 exclusive KV cache in standby: {got_kv:?}"
        );

        control.stop();
        assert!(thread.join().unwrap().is_none());
    }

    /// A Storage Server image whose `StorageImage` entries omit the `derivation` field decodes
    /// with `derivation: None`, so a server can `exec` onto this image from an image that states
    /// no derivations.
    #[test]
    fn a_storage_image_without_a_derivation_reads_as_underived() {
        #[derive(Serialize)]
        struct UnderivedStorageImage {
            location: u32,
            size: u64,
            owner: u32,
            state: hlse_core::device_storage::StorageState,
            origin: Option<u32>,
        }
        let encoded = ::storage::protocol::encode(&UnderivedStorageImage {
            location: 1,
            size: 4096,
            owner: 0,
            state: hlse_core::device_storage::StorageState::Retained,
            origin: None,
        })
        .unwrap();
        let decoded: hlse_core::device_storage::StorageImage =
            ::storage::protocol::decode(&encoded).unwrap();
        assert_eq!(decoded.location, 1);
        assert_eq!(decoded.size, 4096);
        assert_eq!(decoded.derivation, None);
    }
}
