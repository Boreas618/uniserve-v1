//! The storage server on its thread of the state-holding process, and the operator's listing of
//! a running one.
//!
//! [`Storage::serve`] binds the deployment's storage socket in its runtime directory, with its
//! TCP endpoint for other hosts when the settings name one, publishes the readiness record
//! beside the socket, and serves on a thread of its own until it is stopped or passed across the
//! process's `exec` ([`Storage::freeze`], [`crate::exec`]); [`Storage::resume`] goes on with a
//! server the process's previous image passed on. The server runs its children from the
//! process's own executable image ([`crate::child`]): with connector settings the Mooncake
//! connector, and always its Transfer Server, each started again when it ends.

use std::io::Write;
use std::os::fd::{AsFd as _, BorrowedFd, OwnedFd};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use ::storage::protocol::{BlockState, BufferPoolListing, Waiting};
use ::storage::{Client, Role};
use anyhow::Context;
use service::host::{Bound, SocketLock};
use service::{Endpoint, Endpoints, State};

use crate::Server;
use crate::child::{Children, Program};
use crate::exec::Frozen;
use crate::transfer::storage_name;

/// What the owner of a server's thread asks of its loop, and the descriptor that wakes it to
/// read the ask: to stop, or to pass the server on across an exec.
pub struct Control {
    /// An eventfd: written when the owner asks, drained by the loop.
    wake: OwnedFd,
    stop: AtomicBool,
    /// The exec asked for, with the settings the server serves with after it; taken by the loop.
    exec: Mutex<Option<Option<::storage::Settings>>>,
}

impl Control {
    /// A control that asks nothing yet.
    ///
    /// # Errors
    ///
    /// Fails when the eventfd cannot be created.
    pub fn new() -> std::io::Result<Self> {
        let wake = rustix::event::eventfd(
            0,
            rustix::event::EventfdFlags::CLOEXEC | rustix::event::EventfdFlags::NONBLOCK,
        )?;
        Ok(Self {
            wake,
            stop: AtomicBool::new(false),
            exec: Mutex::new(None),
        })
    }

    /// The descriptor the loop waits on beside its clients.
    pub(crate) fn wake(&self) -> BorrowedFd<'_> {
        self.wake.as_fd()
    }

    /// Whether the owner asked the server to stop.
    pub(crate) fn stopping(&self) -> bool {
        self.stop.load(Ordering::Acquire)
    }

    /// The exec the owner asked for since the last call, with the settings it names.
    pub(crate) fn exec(&self) -> Option<Option<::storage::Settings>> {
        service::lock(&self.exec).take()
    }

    /// Asks the server to stop.
    pub fn stop(&self) {
        self.stop.store(true, Ordering::Release);
        self.notify();
    }

    /// Asks the server to pass itself on across an exec, serving with `settings` after it, or
    /// with its own when unset.
    pub fn ask_exec(&self, settings: Option<::storage::Settings>) {
        *service::lock(&self.exec) = Some(settings);
        self.notify();
    }

    fn notify(&self) {
        if let Err(error) = rustix::io::write(&self.wake, &1_u64.to_ne_bytes()) {
            tracing::warn!(%error, "waking the storage server's thread failed");
        }
    }
}

/// The storage server of a deployment on this node, serving on a thread of this process.
pub struct Storage {
    control: Arc<Control>,
    thread: Option<std::thread::JoinHandle<std::io::Result<Option<Frozen>>>>,
    record: ::storage::Readiness,
}

impl Storage {
    /// Binds `socket` and serves with `settings`, running the server's children from `program`.
    ///
    /// # Errors
    ///
    /// Fails when another process serves the socket, the socket or the TCP endpoint cannot be
    /// bound, or the server cannot start.
    pub fn serve(
        socket: &Path,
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
        let children = Children::of(program, &settings)?;
        let mut server = Server::new(listener, settings.clone(), Some(children))?;
        let peer = match &settings.server.tcp {
            Some(endpoint) => {
                let bound = bind_tcp(endpoint)
                    .and_then(|listener| server.listen_tcp(listener))
                    .with_context(|| format!("binding {endpoint} for other hosts"))?;
                tracing::info!(endpoint = %bound, "accepting other hosts' connections");
                Some(bound)
            }
            None => None,
        };
        let record = readiness(socket, peer, &settings);
        let lock = starting
            .finish(&record)
            .context("publishing the readiness record")?;
        server.set_readiness(record.clone());
        tracing::info!(socket = %socket.display(), "the storage server serves");
        Self::run(server, lock, record)
    }

    /// Goes on with the server the process's previous image passed on in `frozen`, running its
    /// children from `program`.
    ///
    /// # Errors
    ///
    /// Fails when this build does not read the state ([`Server::thaw`]) or the record cannot be
    /// published.
    pub fn resume(frozen: Frozen, program: Program) -> anyhow::Result<Self> {
        let resumed = Server::thaw(frozen, Some(program))
            .context("going on with the storage server the previous image passed on")?;
        let mut server = resumed.server;
        let lock = SocketLock::resume(resumed.lock, resumed.socket.clone());
        let record = readiness(&resumed.socket, server.tcp_endpoint(), &resumed.settings);
        lock.publish(&record)
            .context("publishing the readiness record")?;
        server.set_readiness(record.clone());
        tracing::info!(socket = %resumed.socket.display(), "the storage server goes on after the exec");
        Self::run(server, lock, record)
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
            .spawn(move || match server.run(&serving) {
                Ok(Some(pending)) => server.freeze(pending, lock.hand_over()).map(Some),
                Ok(None) => {
                    // The socket and the record go before the connections close, so a client
                    // that sees its connection close finds no server owning the socket.
                    drop(lock);
                    drop(server);
                    tracing::info!("the storage server stopped");
                    Ok(None)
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

    /// Passes the server on across an exec of this process: waits until nothing is in flight
    /// and returns its state with every descriptor it names ([`crate::exec`]), which the next
    /// image goes on with ([`Self::resume`]), serving with `settings`, or with this server's
    /// when unset.
    ///
    /// # Errors
    ///
    /// Fails when the server's thread failed, or ended before it passed itself on.
    pub fn freeze(mut self, settings: Option<::storage::Settings>) -> anyhow::Result<Frozen> {
        self.control.ask_exec(settings);
        let thread = self
            .thread
            .take()
            .context("the storage server's thread ended")?;
        thread
            .join()
            .map_err(|_| anyhow::anyhow!("the storage server's thread panicked"))?
            .context("passing the storage server on")?
            .context("the storage server stopped before it passed itself on")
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
        for measured in &transfer.links {
            writeln!(
                out,
                "link {} -> {}: {:.1} GB/s",
                storage_name(&measured.link.source),
                storage_name(&measured.link.destination),
                measured.bytes_per_second as f64 / 1e9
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

/// Write one deployment's buffer pool as `specs/buffer-pool.md` §8 states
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
    let now = crate::sessions::polling::monotonic();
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

/// Binds the TCP `endpoint` other hosts reach the server at (port 0 picks one).
pub(crate) fn bind_tcp(endpoint: &Endpoint) -> std::io::Result<std::net::TcpListener> {
    match endpoint {
        Endpoint::Tcp { host, port } => std::net::TcpListener::bind((host.as_str(), *port)),
        Endpoint::Unix(_) => Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!("other hosts reach a server over TCP, not at {endpoint}"),
        )),
    }
}

/// The readiness record of a server of this process on `socket`, accepting other hosts on
/// `peer`, serving with `settings`.
pub(crate) fn readiness(
    socket: &Path,
    peer: Option<Endpoint>,
    settings: &::storage::Settings,
) -> ::storage::Readiness {
    service::Readiness::of_process(
        State::Serving,
        None,
        Endpoints {
            storage: Some(Endpoint::unix(socket)),
            peer,
            ..Endpoints::default()
        },
        settings.clone(),
    )
}
