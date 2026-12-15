//! The storage server on its thread of the state-holding process, and the operator's listing of
//! a running one.
//!
//! [`Storage::serve`] binds the deployment's storage socket in its runtime directory, with its
//! TCP endpoint for other hosts when the settings name one, publishes the readiness record
//! beside the socket, and serves on a thread of its own until it is stopped or switched over to a
//! successor process ([`Handle::switch_to`], `super::succession`); [`Storage::take`] serves a
//! server restored from a predecessor process. The server runs its children from the process's own
//! executable image ([`crate::child`]): with connector settings the Mooncake connector, and
//! always its Transfer Server, each started again when it ends.

use std::collections::{BTreeMap, BTreeSet};
use std::io::Write;
use std::path::Path;
use std::sync::Arc;

use ::storage::protocol::{
    BlockState, BufferPoolListing, ClaimedScope, DeploymentListing, Listing, Location, Retainer,
    ScopeBytes, TensorListing, Waiting,
};
use ::storage::{Client, Role};
use anyhow::Context;
use service::host::{Bound, SocketLock};

use super::ledger::{Meta, sharing_of};
use super::succession::Switchover;
use super::{Control, Server, StorageId, bind_tcp};
use crate::child::{Children, Program};
use crate::transfer::storage_name;

/// The storage server of a deployment on this node, serving on a thread of this process.
pub struct Storage {
    control: Arc<Control>,
    /// The server's thread: `true` once it handed the server over.
    thread: Option<std::thread::JoinHandle<std::io::Result<bool>>>,
    record: ::storage::Readiness,
}

/// A handle of a running [`Storage`] through which another thread asks for its handover.
#[derive(Clone)]
pub struct Handle {
    control: Arc<Control>,
}

impl Handle {
    /// Asks the server to switch over to the successor process at the other end of
    /// `channel`, serving with `settings` after it, or with its own when unset
    /// (`super::succession`). The server serves on while its state is copied; the receiver is
    /// told `Ok` once the successor serves, after which the server's owner settles it
    /// ([`Storage::switched`]), and the reason otherwise, after which the server serves on as it
    /// was. A server whose thread ended tells nothing: the receiver's sender drops.
    pub fn switch_to(
        &self,
        channel: std::os::unix::net::UnixStream,
        settings: Option<::storage::Settings>,
    ) -> std::sync::mpsc::Receiver<Result<(), String>> {
        let (outcome, told) = std::sync::mpsc::channel();
        self.control.switch_to(Switchover {
            channel,
            settings,
            outcome,
        });
        told
    }

    /// Asks the server, which this process took over from the process `predecessor`
    /// ([`Storage::take`]), to re-bind every client and peer of that process to this one: the
    /// connections the predecessor held as a client of its own server passed to this process
    /// with the rest of it, so the server follows this process's life for them from now on.
    pub fn rebind(&self, predecessor: i32) {
        self.control.rebind(predecessor);
    }

    /// Tells the server that the update that started this process committed: the deployment
    /// never goes back to the build before it, so the server writes the buffer pools' images in
    /// this build's newest format, and agrees on the newest versions of its protocol and its
    /// pools' interface with new connections and sessions, from then on. Until then it holds to
    /// the format and the versions its predecessor's build reads and speaks, should the update
    /// roll back to it. Returns once the server took the commit, so a connection made after it
    /// agrees on the newest version, or once its thread ended.
    pub fn commit(&self) {
        let _ = self.control.commit().recv();
    }

    /// Prevents the server from restarting exited children (such as the Transfer Server) while
    /// the owning daemon is shutting down.
    pub fn suppress_child_restarts(&self) {
        self.control.suppress_child_restarts();
    }
}

impl Storage {
    /// Binds `socket` and serves the node `node` (its name in the deployment) with `settings`,
    /// running the server's children from `program`.
    ///
    /// # Errors
    ///
    /// Fails when another process serves the socket, the socket or the TCP endpoint cannot be
    /// bound, or the server cannot start.
    pub fn serve(
        socket: &Path,
        node: &str,
        settings: ::storage::Settings,
        program: Program,
    ) -> anyhow::Result<Self> {
        let (listener, starting) = match service::host::bind::<::storage::Settings>(socket)
            .with_context(|| format!("binding {}", socket.display()))?
        {
            Bound::Owner { listener, starting } => (listener, starting),
            Bound::Serving(record) => anyhow::bail!(
                "process {} serves the storage socket {}: another daemon serves the deployment \
                 on this node",
                record.pid,
                socket.display()
            ),
        };
        let host_record = crate::transfer::Calibration::host_record();
        let children = Children::of(program, node, &settings, host_record.as_deref(), None)?;
        let gpus: Vec<[u8; 16]> = children
            .transfer
            .calibration
            .gpus
            .iter()
            .map(|context| context.gpu)
            .collect();
        let mut server = Server::new(listener, node.to_owned(), settings.clone(), Some(children))?;
        if !gpus.is_empty() {
            let nvml = platform::Nvml::init()
                .context("reading the GPUs' free storage as the storage server starts")?;
            for gpu in gpus {
                let memory = nvml
                    .storage_of(platform::DeviceUuid(gpu))
                    .with_context(|| {
                        format!(
                            "reading GPU {}'s free storage as the storage server starts",
                            platform::DeviceUuid(gpu)
                        )
                    })?;
                server
                    .calibrate_gpu(gpu, memory.free)
                    .map_err(|(_, message)| anyhow::anyhow!(message))?;
                tracing::info!(
                    gpu = %platform::DeviceUuid(gpu),
                    free_bytes = memory.free,
                    total_bytes = memory.total,
                    "calibrated a GPU's room at storage server start"
                );
            }
        }
        if let Some(endpoint) = &settings.server.tcp {
            let bound = bind_tcp(endpoint)
                .and_then(|listener| server.listen_tcp(listener))
                .with_context(|| format!("binding {endpoint} for other hosts"))?;
            tracing::info!(endpoint = %bound, "accepting other hosts' connections");
        }
        let record = server.prepare_readiness(socket, None);
        let lock = starting
            .finish(&record)
            .context("publishing the readiness record")?;
        tracing::info!(socket = %socket.display(), "the storage server serves");
        Self::run(server, lock, record)
    }

    /// Serves the server of the node `node` the predecessor process at the other end of
    /// `channel` hands over ([`Server::succeed`]), running its children from `program` once one of
    /// them ends; returns it with the highest epoch the taken ledger names for each deployment.
    ///
    /// # Errors
    ///
    /// Fails when this build does not take the server over (the predecessor serves on then) or
    /// the record cannot be published.
    pub fn take(
        channel: std::os::unix::net::UnixStream,
        node: &str,
        program: Program,
    ) -> anyhow::Result<(Self, Vec<(String, u64)>)> {
        let super::Succession {
            mut server,
            lock,
            highest,
        } = Server::succeed(channel, node.to_owned(), Some(program))
            .context("taking over the storage server its predecessor hands over")?;
        let socket = server.socket()?;
        let record = server.prepare_readiness(&socket, None);
        lock.publish(&record)
            .context("publishing the readiness record")?;
        tracing::info!(socket = %socket.display(), "the storage server serves after its predecessor");
        Ok((Self::run(server, lock, record)?, highest))
    }

    /// Serves `server` on a thread of its own, holding `lock`, with `record` published.
    fn run(
        mut server: Server,
        lock: SocketLock,
        record: ::storage::Readiness,
    ) -> anyhow::Result<Self> {
        let control = Arc::new(Control::new().context("creating the storage server's wake")?);
        let serving = Arc::clone(&control);
        let thread = std::thread::Builder::new()
            .name("storage".to_owned())
            .spawn(move || match server.run(&serving, &lock) {
                Ok(true) => {
                    // The successor serves the socket and the record: release the lock and drop
                    // the predecessor's listeners and trace at once, then close the remaining
                    // descriptor copies off the switchover critical path.
                    drop(lock.disarm());
                    server.drop_after_switchover();
                    Ok(true)
                }
                Ok(false) => {
                    // The socket and the record go before the connections close, so a client
                    // that sees its connection close finds no server owning the socket.
                    drop(lock);
                    drop(server);
                    tracing::info!("the storage server stopped");
                    Ok(false)
                }
                Err(error) => {
                    tracing::error!(%error, "the storage server failed");
                    Err(error)
                }
            })
            .context("starting the storage server's thread")?;
        Ok(Self {
            control,
            thread: Some(thread),
            record,
        })
    }

    /// The readiness record the server published: its endpoints and settings.
    pub fn record(&self) -> &::storage::Readiness {
        &self.record
    }

    /// Whether serving with `settings` requires handing the server over to a successor rather
    /// than configuring it in place.
    pub fn restarts(&self, settings: &::storage::Settings) -> bool {
        self.record.settings.restarts(settings)
    }

    /// A handle of the running server that asks it for a switchover from any thread
    /// ([`Handle::switch_to`]) while this owner keeps serving.
    pub fn handle(&self) -> Handle {
        Handle {
            control: Arc::clone(&self.control),
        }
    }

    /// Prevents the server from restarting exited children while the owning daemon is shutting
    /// down, keeping the storage server itself alive until it is dropped or stopped.
    pub fn suppress_child_restarts(&self) {
        self.control.suppress_child_restarts();
    }

    /// Settles a switchover the server's [`Handle::switch_to`] told succeeded: waits for the
    /// server's thread, which ends having switched the server over. The successor serves the
    /// socket and the record from then on, and dropping this owner releases nothing more.
    ///
    /// # Errors
    ///
    /// Fails, without waiting, when the server has not switched over: it serves on, or a
    /// switchover is under way. Fails also when the server's thread failed.
    pub fn switched(&mut self) -> anyhow::Result<()> {
        anyhow::ensure!(
            self.control.switched(),
            "the storage server serves on: it has not switched over"
        );
        let thread = self
            .thread
            .take()
            .context("the storage server's thread ended")?;
        let switched = thread
            .join()
            .map_err(|_| anyhow::anyhow!("the storage server's thread panicked"))?
            .context("switching the storage server over")?;
        anyhow::ensure!(
            switched,
            "the storage server stopped before its successor served"
        );
        Ok(())
    }

    /// Stops the server, which releases everything it holds, and waits for its thread.
    ///
    /// # Errors
    ///
    /// Fails when the server's thread failed.
    pub fn stop(mut self) -> anyhow::Result<()> {
        self.end()
    }

    fn end(&mut self) -> anyhow::Result<()> {
        let Some(thread) = self.thread.take() else {
            return Ok(());
        };
        self.control.stop();
        thread
            .join()
            .map_err(|_| anyhow::anyhow!("the storage server's thread panicked"))?
            .map(drop)
            .context("the storage server failed")
    }
}

impl Drop for Storage {
    fn drop(&mut self) {
        if let Err(error) = self.end() {
            tracing::warn!("{error:#}");
        }
    }
}
impl Server {
    /// Builds the listing for [`::storage::protocol::Request::List`], from the
    /// ledger: every tensor, the bytes of the storages each scope and epoch retains (a storage
    /// shared by scopes counts for each), every claimed deployment and every quota.
    ///
    /// When `include_buffer_pools` is `false` (for [`Role::Worker`] callers that inspect only
    /// ledger tensors, scope byte totals, and quotas), skips the synchronous buffer-pool actor
    /// scan and returns an empty `buffer_pools` vector.
    pub(super) fn listing(&self, include_buffer_pools: bool) -> Listing {
        let mut device = BTreeMap::<([u8; 16], Retainer), u64>::new();
        let mut host = BTreeMap::<Retainer, u64>::new();
        let mut counted = BTreeSet::<(StorageId, Retainer)>::new();
        let mut tensors = Vec::new();
        for ((key, location), tensor) in self.store.ledger().list_tensors() {
            let (Some(storage), Some(location)) = (
                self.store.ledger().storage(tensor.storage),
                self.store.names.location(*location),
            ) else {
                continue;
            };
            let retainers: BTreeSet<Retainer> = tensor
                .retainers
                .iter()
                .filter_map(|(_, scope, epoch)| {
                    Some(Retainer {
                        scope: self.store.names.scope(*scope)?.clone(),
                        epoch: *epoch,
                    })
                })
                .collect();
            for retainer in &retainers {
                if !counted.insert((tensor.storage, retainer.clone())) {
                    continue;
                }
                match location {
                    Location::Device { gpu } => {
                        *device.entry((gpu, retainer.clone())).or_default() += storage.size;
                    }
                    Location::Host { .. } => {
                        *host.entry(retainer.clone()).or_default() += storage.size;
                    }
                }
            }
            let meta = Meta::decode(&tensor.meta);
            let scopes: Vec<::storage::protocol::Scope> = retainers
                .iter()
                .map(|retainer| retainer.scope.clone())
                .collect::<BTreeSet<_>>()
                .into_iter()
                .collect();
            tensors.push(self.build_tensor_listing(
                *key,
                tensor,
                meta,
                scopes,
                retainers.into_iter().collect(),
                location,
                storage.size,
                true,
            ));
        }
        tensors.sort_by(|left, right| left.name.cmp(&right.name));
        let mut children = Vec::new();
        if let Some(child) = self.kv_storage.listed() {
            children.push(child);
        }
        if let Some(child) = self.transfers.process.listed() {
            children.push(child);
        }
        Listing {
            tensors,
            device_bytes: device
                .into_iter()
                .map(|((gpu, retainer), bytes)| ScopeBytes {
                    gpu: Some(gpu),
                    scope: retainer.scope,
                    epoch: retainer.epoch,
                    bytes,
                })
                .collect(),
            host_bytes: host
                .into_iter()
                .map(|(retainer, bytes)| ScopeBytes {
                    gpu: None,
                    scope: retainer.scope,
                    epoch: retainer.epoch,
                    bytes,
                })
                .collect(),
            // The deployments a head claimed: the ledger knows a deployment from a worker's
            // hello on, and records a claim's head only while it is connected.
            deployments: self
                .store
                .ledger()
                .list_deployments()
                .filter(|(_, entry)| entry.claim > 0)
                .map(|(deployment, entry)| {
                    let mut claimed = Vec::new();
                    for (epoch, claimants) in &entry.named {
                        for (claimant_id, scopes) in claimants {
                            let Some(claimant) =
                                self.store.names.claimant(*deployment, *claimant_id)
                            else {
                                continue;
                            };
                            for scope_id in scopes {
                                let Some(scope) = self.store.names.scope(*scope_id) else {
                                    continue;
                                };
                                claimed.push(ClaimedScope {
                                    epoch: *epoch,
                                    claimant,
                                    scope: scope.clone(),
                                });
                            }
                        }
                    }
                    claimed.sort();
                    DeploymentListing {
                        deployment: self.store.names.deployment(*deployment).to_owned(),
                        head_connected: entry.head.is_some(),
                        claimed,
                    }
                })
                .collect(),
            connector: self.kv_storage.is_connected(),
            children,
            transfer: self.listed_transfer(),
            quotas: self.quotas(&[], None),
            buffer_pools: if include_buffer_pools {
                self.sessions.listing()
            } else {
                Vec::new()
            },
        }
    }

    /// Constructs a [`TensorListing`] consistently for both `Request::List` and `Request::Weights`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn build_tensor_listing(
        &self,
        key: ::storage::protocol::Key,
        tensor: &hlse_core::device_storage::TensorRecord,
        meta: Meta,
        scopes: Vec<::storage::protocol::Scope>,
        retainers: Vec<Retainer>,
        location: Location,
        storage_bytes: u64,
        include_writer: bool,
    ) -> TensorListing {
        TensorListing {
            key,
            name: meta.name,
            scopes,
            retainers,
            location,
            storage_bytes,
            dtype: meta.dtype,
            shape: meta.shape,
            access: sharing_of(tensor.access),
            writer: include_writer
                .then_some(tensor.writer)
                .flatten()
                .and_then(|writer| self.connections.peers.get(&writer).map(|(pid, _)| *pid)),
            publisher: tensor.publisher.1,
            private: self.private_epoch(tensor.publisher.0, tensor.publisher.1),
        }
    }
}

/// How [`list`] prints a running server's listing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Rendering {
    /// One line per tensor, deployment, child, quota and buffer pool fact, for an operator.
    Text,
    /// The listing as one JSON document, for tools.
    Json,
}

/// Write to `out` what the server on `socket` holds, a line each: its
/// tensors, its deployments, its connector and Transfer Server, the quotas
/// of its GPUs, and the buffer pool of each deployment (`list_pool`).
///
/// # Errors
///
/// Fails when the server cannot be reached or refuses the listing, or `out`
/// cannot be written.
pub fn list(socket: &Path, rendering: Rendering, out: &mut impl Write) -> anyhow::Result<()> {
    let mut client = Client::connect(socket, Role::Operator)?;
    let listing = client.list()?;
    if rendering == Rendering::Json {
        serde_json::to_writer_pretty(&mut *out, &listing)?;
        writeln!(out)?;
        return Ok(());
    }
    for tensor in &listing.tensors {
        let scopes: Vec<String> = tensor.scopes.iter().map(ToString::to_string).collect();
        writeln!(
            out,
            "{} {:?} {} bytes {:?} {} [{}]{}",
            tensor.key.hex(),
            tensor.location,
            tensor.storage_bytes,
            tensor.access,
            tensor.name,
            scopes.join(", "),
            tensor
                .writer
                .map(|pid| format!(" writer {pid}"))
                .unwrap_or_default()
        )?;
    }
    for deployment in &listing.deployments {
        writeln!(
            out,
            "deployment {} head {}",
            deployment.deployment,
            if deployment.head_connected {
                "connected"
            } else {
                "gone"
            }
        )?;
    }
    if listing.connector {
        writeln!(out, "mooncake connector connected")?;
    }
    if let Some(transfer) = &listing.transfer {
        writeln!(out, "transfer server {} connected", transfer.pid)?;
        for context in &transfer.contexts {
            writeln!(
                out,
                "transfer server context on {}: {} bytes",
                platform::DeviceUuid(context.gpu),
                context.bytes
            )?;
        }
        for measured in &transfer.bandwidths.links {
            writeln!(
                out,
                "link {} -> {}: {:.1} GB/s",
                storage_name(&measured.link.source),
                storage_name(&measured.link.destination),
                measured.bytes_per_second as f64 / 1e9
            )?;
        }
        if let Some(cost) = transfer.task_ns {
            writeln!(out, "task fixed cost: {:.3} ms", cost as f64 / 1e6)?;
        }
        for measured in &transfer.bandwidths.reads {
            writeln!(
                out,
                "reads from another host into {}: {:.1} GB/s",
                storage_name(&measured.destination),
                measured.bytes_per_second as f64 / 1e9
            )?;
        }
        for measured in &transfer.bandwidths.ends {
            writeln!(
                out,
                "end {}: egress {:.1} GB/s, ingress {:.1} GB/s, duplex {:.1} GB/s",
                storage_name(&measured.end),
                measured.egress as f64 / 1e9,
                measured.ingress as f64 / 1e9,
                measured.duplex as f64 / 1e9
            )?;
        }
        for task in &transfer.tasks {
            writeln!(
                out,
                "transfer {} of {}{} {:?}: {} of {} bytes{}",
                task.task,
                task.deployment,
                task.update
                    .map_or_else(String::new, |update| format!(" update {update}")),
                task.priority,
                task.copied,
                task.bytes,
                if task.cancelled { ", cancelled" } else { "" }
            )?;
        }
    }
    for quota in &listing.quotas {
        writeln!(out, "{}", quota.describe())?;
    }
    for pool in &listing.buffer_pools {
        list_pool(pool, out)?;
    }
    Ok(())
}

/// Write one deployment's buffer pool as the architecture documentation states
/// it, each line led by `buffer pool of <deployment>:`: the blocks of each region and class in each observed
/// state, each worker group with the `completed` word last read and the
/// stamps its deferred work waits for, and each request whose copies are in
/// flight, with the time left to a task's deadline.
fn list_pool(pool: &BufferPoolListing, out: &mut impl Write) -> std::io::Result<()> {
    let of = format!("buffer pool of {}:", pool.deployment);

    for count in &pool.blocks {
        let state = match count.state {
            BlockState::Shared => "shared",
            BlockState::Private => "private",
            BlockState::Retired => "retired",
        };
        let what = match count.class {
            Some(class) => format!("blocks of class {class}"),
            None => "slot rows".to_owned(),
        };
        writeln!(
            out,
            "{of} {} {state} {what} in region {}",
            count.blocks, count.region
        )?;
    }

    for group in &pool.groups {
        let waiting: Vec<String> = group
            .waiting
            .iter()
            .map(|(stamp, work)| {
                let work = match work {
                    Waiting::Release => "release",
                    Waiting::Commit => "commit",
                    Waiting::Lend => "lend",
                    Waiting::Finish => "finish",
                    Waiting::Replicate => "replicate",
                };
                format!("{work} at {stamp}")
            })
            .collect();
        let waiting = if waiting.is_empty() {
            "nothing waits".to_owned()
        } else {
            format!("waiting {}", waiting.join(", "))
        };
        writeln!(
            out,
            "{of} group {} of epoch {} completed {}, {waiting}",
            group.group, group.epoch, group.completed
        )?;
    }

    // A task's deadline is on the host's monotonic clock, which this
    // process, on the same host, reads too.
    let now = crate::timer::monotonic();
    for copy in &pool.copies {
        let session = match copy.epoch {
            Some(epoch) => format!("epoch {epoch}"),
            None => "a closed session".to_owned(),
        };
        let deadline = match copy.deadline {
            Some(deadline) if deadline > now => {
                format!(", due in {} ms", (deadline - now) / 1_000_000)
            }
            Some(_) => ", past its deadline".to_owned(),
            None => String::new(),
        };
        writeln!(
            out,
            "{of} {} copies in flight of request {} of scheduler {} of {session}{deadline}",
            copy.copies, copy.request, copy.scheduler
        )?;
    }
    Ok(())
}
