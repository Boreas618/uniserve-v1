//! Cross-host TCP data-plane transport for hosts without usable RDMA ports or NVLink fabric.
//!
//! Implements the exact same [`super::transport::Transport`] contract as NIXL and Mooncake
//! Transfer Engine so cross-host KV handoffs, weight derivations, and calibration work seamlessly
//! over ordinary Ethernet/TCP when `/sys/class/infiniband` is absent or has no active fabric port:
//!
//! - **Authentication.** Each [`Engine`] generates a 32-byte random session token via `getrandom`
//!   and embeds it alongside its routable `host:port` in its exported metadata blob
//!   (`HLSE-TCP-V1\0<token><addr>`), which peers receive only over authenticated `Role::Peer`
//!   connections. Every incoming TCP data-plane connection must present that exact token
//!   (constant-time compared) before any READ is served.
//! - **Memory safety.** Registered host buffers are tracked in a concurrent slot registry keyed by
//!   monotonic `u64` registration IDs. Each server-side READ holds an [`ActiveReadGuard`] on the
//!   referenced slot; [`Registration::drop`] removes the key from the registry and blocks until
//!   every in-flight READ on that slot completes, guaranteeing the backing mapping never unmaps
//!   while a socket read is touching it.
//! - **Connection pooling & zero-restart teardown.** Outgoing READ batches reuse persistent
//!   `TCP_NODELAY` connections per `(addr, token)` on a bounded persistent worker pool sized from
//!   hardware CPU parallelism, reconnecting once on a stale idle socket. The listener thread polls
//!   `[listener, stop_pipe]` so dropping an [`Engine`] shuts down cleanly without blocking.

use std::collections::{HashMap, VecDeque};
use std::io::{self, Read, Write};
use std::net::{TcpListener, TcpStream, ToSocketAddrs};
use std::os::fd::{AsFd as _, OwnedFd};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use ::storage::protocol::Span;

use super::transport::{MemoryKind, Transport};
use crate::Error;

pub(crate) type Result<T> = std::result::Result<T, Error>;

/// Self-describing magic prefix distinguishing TCP data-plane metadata from NIXL binary metadata
/// and Mooncake UTF-8 segment names.
pub(crate) const METADATA_MAGIC: &[u8] = b"HLSE-TCP-V1\0";

/// Size of the random per-engine authentication token in bytes.
const TOKEN_LEN: usize = 32;

/// Handshake magic on each TCP data-plane connection (`"HTCP"` + protocol version `1`).
const WIRE_HELLO: [u8; 5] = [b'H', b'T', b'C', b'P', 1];

const STATUS_OK: u8 = 0;
const STATUS_ERR: u8 = 1;

/// Maximum error string length accepted on the TCP data-plane wire.
const MAX_WIRE_ERROR_BYTES: usize = 4096;

/// Copyable handle to a locally registered TCP data-plane host region.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Region {
    pub(crate) key: u64,
    pub(crate) address: u64,
    pub(crate) offset: u64,
    pub(crate) len: usize,
}

/// Remote TCP data-plane target: peer listener address, session token, registered key, and range.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct TcpEndpoint {
    pub(crate) addr: String,
    pub(crate) token: [u8; TOKEN_LEN],
    pub(crate) key: u64,
    pub(crate) offset: u64,
    pub(crate) len: u64,
}

/// Parses TCP data-plane metadata exported by [`Engine::export_metadata`]. Returns `None` if
/// `metadata` does not carry [`METADATA_MAGIC`].
pub(crate) fn parse_metadata(metadata: &[u8]) -> Option<(String, [u8; TOKEN_LEN])> {
    let rest = metadata.strip_prefix(METADATA_MAGIC)?;
    if rest.len() <= TOKEN_LEN {
        return None;
    }
    let mut token = [0u8; TOKEN_LEN];
    token.copy_from_slice(&rest[..TOKEN_LEN]);
    let addr = std::str::from_utf8(&rest[TOKEN_LEN..]).ok()?;
    if addr.is_empty() {
        return None;
    }
    Some((addr.to_owned(), token))
}

/// Generates 32 cryptographically random bytes from the kernel.
fn random_token() -> io::Result<[u8; TOKEN_LEN]> {
    let mut token = [0u8; TOKEN_LEN];
    let mut offset = 0;
    while offset < token.len() {
        match rustix::rand::getrandom(&mut token[offset..], rustix::rand::GetRandomFlags::empty()) {
            Ok(0) => {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "getrandom returned zero bytes",
                ));
            }
            Ok(n) => offset += n,
            Err(rustix::io::Errno::INTR) => continue,
            Err(err) => return Err(err.into()),
        }
    }
    Ok(token)
}

/// Constant-time equality comparison for 32-byte session tokens.
fn constant_time_eq(a: &[u8; TOKEN_LEN], b: &[u8; TOKEN_LEN]) -> bool {
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

struct RegisteredSlot {
    address: u64,
    len: usize,
    active: Mutex<usize>,
    drained: Condvar,
}

struct ActiveReadGuard {
    slot: Arc<RegisteredSlot>,
}

impl Drop for ActiveReadGuard {
    fn drop(&mut self) {
        let mut active = ::service::lock(&self.slot.active);
        *active = active.saturating_sub(1);
        if *active == 0 {
            self.slot.drained.notify_all();
        }
    }
}

/// Owned local registration in a [`Engine`]. Dropping it removes the key and waits until every
/// active server-side TCP READ on that key has finished before allowing the backing buffer to
/// unmap.
pub(crate) struct Registration {
    shared: Arc<Shared>,
    region: Region,
}

impl Registration {
    pub(crate) fn region(&self) -> Region {
        self.region
    }
}

impl Drop for Registration {
    fn drop(&mut self) {
        let slot = ::service::lock(&self.shared.regions).remove(&self.region.key);
        if let Some(slot) = slot {
            let mut active = ::service::lock(&slot.active);
            while *active > 0 {
                active = ::service::wait(&slot.drained, active);
            }
        }
    }
}

/// One contiguous slice to read from a remote TCP peer into a local host address.
#[derive(Clone, Copy)]
struct ReadItem {
    remote_key: u64,
    remote_offset: u64,
    local_address: u64,
    len: usize,
}

/// Shared completion cell awaited by [`Transfer::wait`] and polled by [`Transfer::wait_cancellable`].
type TransferOutcome = Arc<(Mutex<Option<std::result::Result<(), String>>>, Condvar)>;

/// Pool key for persistent authenticated TCP client connections.
type ClientPoolKey = (String, [u8; TOKEN_LEN]);

struct ClientJob {
    addr: String,
    token: [u8; TOKEN_LEN],
    items: Vec<ReadItem>,
    outcome: TransferOutcome,
}

#[derive(Default)]
struct ClientQueue {
    jobs: VecDeque<ClientJob>,
    idle_workers: usize,
    spawned_workers: usize,
    stopping: bool,
}

struct Shared {
    advertised_addr: String,
    token: [u8; TOKEN_LEN],
    next_key: AtomicU64,
    regions: Mutex<HashMap<u64, Arc<RegisteredSlot>>>,
    client_pool: Mutex<HashMap<ClientPoolKey, Vec<TcpStream>>>,
    client_queue: Mutex<ClientQueue>,
    client_available: Condvar,
    client_workers: Mutex<Vec<std::thread::JoinHandle<()>>>,
    max_client_workers: usize,
    stopping: AtomicBool,
    stop_write: OwnedFd,
}

impl Shared {
    fn acquire_slot(&self, key: u64) -> Option<ActiveReadGuard> {
        let regions = ::service::lock(&self.regions);
        let slot = Arc::clone(regions.get(&key)?);
        let mut active = ::service::lock(&slot.active);
        *active += 1;
        drop(active);
        Some(ActiveReadGuard { slot })
    }

    fn take_client_conn(&self, addr: &str, token: &[u8; TOKEN_LEN]) -> Option<TcpStream> {
        let mut pool = ::service::lock(&self.client_pool);
        let key = (addr.to_owned(), *token);
        let stream = pool.get_mut(&key).and_then(Vec::pop);
        if pool.get(&key).is_some_and(Vec::is_empty) {
            pool.remove(&key);
        }
        stream
    }

    fn return_client_conn(&self, addr: String, token: [u8; TOKEN_LEN], stream: TcpStream) {
        if self.stopping.load(Ordering::Acquire) {
            return;
        }
        let mut pool = ::service::lock(&self.client_pool);
        let entries = pool.entry((addr, token)).or_default();
        if entries.len() < self.max_client_workers {
            entries.push(stream);
        }
    }

    fn submit_client_job(self: &Arc<Self>, job: ClientJob) -> Result<()> {
        let need_spawn = {
            let mut queue = ::service::lock(&self.client_queue);
            if queue.stopping {
                return Err(Error::Io(io::Error::new(
                    io::ErrorKind::BrokenPipe,
                    "TCP transfer engine is shutting down",
                )));
            }
            queue.jobs.push_back(job);
            let spawn = queue.idle_workers == 0 && queue.spawned_workers < self.max_client_workers;
            if spawn {
                queue.spawned_workers += 1;
            }
            self.client_available.notify_one();
            spawn
        };
        if !need_spawn {
            return Ok(());
        }
        let shared = Arc::clone(self);
        let handle = std::thread::Builder::new()
            .name("hlse-tcp-read".into())
            .spawn(move || run_client_worker(shared))
            .map_err(Error::Io)?;
        ::service::lock(&self.client_workers).push(handle);
        Ok(())
    }
}

/// Built-in authenticated TCP data-plane transfer engine used on hosts without usable RDMA ports.
pub(crate) struct Engine {
    shared: Arc<Shared>,
    accept_thread: Option<std::thread::JoinHandle<()>>,
}

impl Engine {
    /// Starts a TCP data-plane listener advertising `node:<ephemeral_port>`.
    pub(crate) fn new(node: &str) -> Result<Self> {
        let bind_host = if node == "127.0.0.1" || node == "localhost" {
            "127.0.0.1:0"
        } else {
            "0.0.0.0:0"
        };
        let listener = TcpListener::bind(bind_host).map_err(Error::Io)?;
        listener.set_nonblocking(true).map_err(Error::Io)?;
        let port = listener.local_addr().map_err(Error::Io)?.port();
        let advertised_addr = if node.contains(':') && !node.starts_with('[') {
            format!("[{node}]:{port}")
        } else {
            format!("{node}:{port}")
        };
        let token = random_token().map_err(Error::Io)?;
        let (stop_read, stop_write) = rustix::pipe::pipe().map_err(io::Error::from)?;
        rustix::fs::fcntl_setfl(&stop_read, rustix::fs::OFlags::NONBLOCK)
            .map_err(io::Error::from)?;
        rustix::fs::fcntl_setfl(&stop_write, rustix::fs::OFlags::NONBLOCK)
            .map_err(io::Error::from)?;

        let max_client_workers =
            std::thread::available_parallelism().map_or(1, |cpus| cpus.get().isqrt().max(1));
        let shared = Arc::new(Shared {
            advertised_addr,
            token,
            next_key: AtomicU64::new(1),
            regions: Mutex::new(HashMap::new()),
            client_pool: Mutex::new(HashMap::new()),
            client_queue: Mutex::new(ClientQueue::default()),
            client_available: Condvar::new(),
            client_workers: Mutex::new(Vec::new()),
            max_client_workers,
            stopping: AtomicBool::new(false),
            stop_write,
        });
        let accept_shared = Arc::clone(&shared);
        let accept_thread = std::thread::Builder::new()
            .name("hlse-tcp-accept".into())
            .spawn(move || run_accept_loop(listener, stop_read, accept_shared))
            .map_err(Error::Io)?;
        Ok(Self {
            shared,
            accept_thread: Some(accept_thread),
        })
    }

    /// Advertised `host:port` endpoint of this engine's listener.
    pub(crate) fn advertised_addr(&self) -> &str {
        &self.shared.advertised_addr
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        self.shared.stopping.store(true, Ordering::Release);
        {
            let mut queue = ::service::lock(&self.shared.client_queue);
            queue.stopping = true;
            self.shared.client_available.notify_all();
        }
        ::service::lock(&self.shared.client_pool).clear();
        let _ = rustix::io::write(&self.shared.stop_write, b"x");

        let current = std::thread::current().id();
        if let Some(handle) = self.accept_thread.take()
            && handle.thread().id() != current
        {
            let _ = handle.join();
        }
        let workers = std::mem::take(&mut *::service::lock(&self.shared.client_workers));
        for handle in workers {
            if handle.thread().id() != current {
                let _ = handle.join();
            }
        }
    }
}

/// In-flight TCP READ batch.
pub(crate) struct Transfer {
    outcome: TransferOutcome,
}

impl Transfer {
    fn poll(&self) -> Result<bool> {
        let guard = ::service::lock(&self.outcome.0);
        match guard.as_ref() {
            None => Ok(false),
            Some(Ok(())) => Ok(true),
            Some(Err(message)) => Err(Error::Io(io::Error::other(message.clone()))),
        }
    }

    /// Waits until the TCP READ batch completes or `timeout` elapses, blocking directly on the
    /// completion condvar with zero sleep polling.
    pub(crate) fn wait(&mut self, expected: Instant, timeout: Duration) -> Result<()> {
        let deadline = Instant::now().max(expected) + timeout;
        let (lock, cv) = &*self.outcome;
        let mut guard = ::service::lock(lock);
        loop {
            match guard.as_ref() {
                Some(Ok(())) => return Ok(()),
                Some(Err(message)) => return Err(Error::Io(io::Error::other(message.clone()))),
                None => {}
            }
            let now = Instant::now();
            if now >= deadline {
                return Err(Error::TransferTimeout { timeout });
            }
            let remaining = deadline.saturating_duration_since(now);
            guard = ::service::wait_timeout(cv, guard, remaining).0;
        }
    }

    /// Waits until the TCP READ batch completes, fails, times out, or `wait_slice` signals
    /// [`crate::timer::WaitAction::Cancel`].
    pub(crate) fn wait_cancellable(
        &mut self,
        _expected: Instant,
        timeout: Duration,
        wait_slice: impl FnMut(Duration) -> crate::timer::WaitAction,
    ) -> Result<()> {
        if self.poll()? {
            return Ok(());
        }
        crate::timer::wait_poll_cancellable(Instant::now(), timeout, wait_slice, || self.poll())
    }

    /// Returns whether the background TCP reader has finished writing destination buffers.
    pub(crate) fn settle(&mut self) -> bool {
        ::service::lock(&self.outcome.0).is_some()
    }
}

fn run_accept_loop(listener: TcpListener, stop_read: OwnedFd, shared: Arc<Shared>) {
    let mut server_threads: Vec<std::thread::JoinHandle<()>> = Vec::new();
    let listener_fd = listener.as_fd();
    let stop_fd = stop_read.as_fd();

    loop {
        if shared.stopping.load(Ordering::Acquire) {
            break;
        }
        reap_finished(&mut server_threads);

        let mut fds = [
            rustix::event::PollFd::new(&listener_fd, rustix::event::PollFlags::IN),
            rustix::event::PollFd::new(&stop_fd, rustix::event::PollFlags::IN),
        ];
        match rustix::event::poll(&mut fds, None) {
            Ok(_) => {}
            Err(rustix::io::Errno::INTR) => continue,
            Err(_) => break,
        }
        if !fds[1].revents().is_empty() {
            break;
        }
        loop {
            match listener.accept() {
                Ok((stream, _)) => {
                    let conn_shared = Arc::clone(&shared);
                    if let Ok(handle) = std::thread::Builder::new()
                        .name("hlse-tcp-serve".into())
                        .spawn(move || serve_connection(stream, conn_shared))
                    {
                        server_threads.push(handle);
                    }
                }
                Err(err) if err.kind() == io::ErrorKind::WouldBlock => break,
                Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
                Err(_) => break,
            }
        }
    }

    let current = std::thread::current().id();
    for handle in server_threads {
        if handle.thread().id() != current {
            let _ = handle.join();
        }
    }
}

fn reap_finished(handles: &mut Vec<std::thread::JoinHandle<()>>) {
    let mut idx = 0;
    while idx < handles.len() {
        if handles[idx].is_finished() {
            let _ = handles.swap_remove(idx).join();
        } else {
            idx += 1;
        }
    }
}

fn configure_stream(stream: &TcpStream) -> io::Result<()> {
    stream.set_nonblocking(false)?;
    stream.set_nodelay(true)?;
    let _ = ::service::keep_alive(stream, ::service::Liveness::DEAD_PEER);
    Ok(())
}

fn serve_connection(mut stream: TcpStream, shared: Arc<Shared>) {
    if configure_stream(&stream).is_err() {
        return;
    }
    let _ = stream.set_read_timeout(Some(Duration::from_secs(1)));

    // Authenticate the peer using the 32-byte session token exchanged over `Role::Peer`.
    let mut hello = [0u8; WIRE_HELLO.len() + TOKEN_LEN];
    if read_exact_interruptible(&mut stream, &mut hello, &shared.stopping).is_err() {
        return;
    }
    let mut peer_token = [0u8; TOKEN_LEN];
    peer_token.copy_from_slice(&hello[WIRE_HELLO.len()..]);
    if hello[..WIRE_HELLO.len()] != WIRE_HELLO || !constant_time_eq(&peer_token, &shared.token) {
        let _ = stream.write_all(&[STATUS_ERR]);
        return;
    }
    if stream.write_all(&[STATUS_OK]).is_err() || stream.flush().is_err() {
        return;
    }

    // Serve pipelined READ batches until EOF or engine shutdown.
    let mut count_buf = [0u8; 4];
    loop {
        if shared.stopping.load(Ordering::Acquire) {
            return;
        }
        match read_exact_interruptible(&mut stream, &mut count_buf, &shared.stopping) {
            Ok(()) => {}
            Err(_) => return,
        }
        let count = u32::from_le_bytes(count_buf) as usize;
        if count == 0 {
            let _ = write_error_reply(&mut stream, "empty TCP read batch");
            return;
        }
        let mut desc_buf = vec![0u8; count.saturating_mul(24)];
        if read_exact_interruptible(&mut stream, &mut desc_buf, &shared.stopping).is_err() {
            return;
        }

        let mut guards: Vec<(ActiveReadGuard, usize, usize)> = Vec::with_capacity(count);
        let mut validation_error: Option<String> = None;
        for chunk in desc_buf.as_chunks::<24>().0 {
            let key = u64::from_le_bytes(chunk[0..8].try_into().unwrap_or([0; 8]));
            let offset = u64::from_le_bytes(chunk[8..16].try_into().unwrap_or([0; 8]));
            let len = u64::from_le_bytes(chunk[16..24].try_into().unwrap_or([0; 8]));
            let Some(guard) = shared.acquire_slot(key) else {
                validation_error = Some(format!("TCP region key {key} is not registered"));
                break;
            };
            let end = offset.checked_add(len);
            let Ok(off_usize) = usize::try_from(offset) else {
                validation_error = Some("TCP read offset exceeds address space".to_owned());
                break;
            };
            let Ok(len_usize) = usize::try_from(len) else {
                validation_error = Some("TCP read length exceeds address space".to_owned());
                break;
            };
            if end.is_none_or(|e| e > guard.slot.len as u64) {
                validation_error = Some(format!(
                    "TCP read [{offset}, +{len}) exceeds registered region of {} bytes",
                    guard.slot.len
                ));
                break;
            }
            guards.push((guard, off_usize, len_usize));
        }

        if let Some(message) = validation_error {
            drop(guards);
            if write_error_reply(&mut stream, &message).is_err() {
                return;
            }
            continue;
        }

        if stream.write_all(&[STATUS_OK]).is_err() {
            return;
        }
        for (guard, off_usize, len_usize) in &guards {
            let Some(ptr_addr) = guard.slot.address.checked_add(*off_usize as u64) else {
                return;
            };
            // SAFETY: `ActiveReadGuard` prevents `Registration::drop` from completing while this
            // read runs; `Registration` caller guarantees `[address, address + len)` stays mapped
            // until after `Registration` drops; bounds `[off_usize, off_usize + len_usize)` were
            // validated against `guard.slot.len` above.
            let slice = unsafe { std::slice::from_raw_parts(ptr_addr as *const u8, *len_usize) };
            if stream.write_all(slice).is_err() {
                return;
            }
        }
        if stream.flush().is_err() {
            return;
        }
        drop(guards);
    }
}

fn read_exact_interruptible(
    stream: &mut TcpStream,
    mut buf: &mut [u8],
    stopping: &AtomicBool,
) -> io::Result<()> {
    while !buf.is_empty() {
        if stopping.load(Ordering::Acquire) {
            return Err(io::Error::new(
                io::ErrorKind::ConnectionAborted,
                "TCP transfer engine stopped",
            ));
        }
        match stream.read(buf) {
            Ok(0) => {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "TCP data-plane peer closed connection",
                ));
            }
            Ok(n) => buf = &mut buf[n..],
            Err(err)
                if matches!(
                    err.kind(),
                    io::ErrorKind::WouldBlock
                        | io::ErrorKind::TimedOut
                        | io::ErrorKind::Interrupted
                ) =>
            {
                continue;
            }
            Err(err) => return Err(err),
        }
    }
    Ok(())
}

fn write_error_reply(stream: &mut TcpStream, message: &str) -> io::Result<()> {
    let bytes = message.as_bytes();
    let clipped = &bytes[..bytes.len().min(MAX_WIRE_ERROR_BYTES)];
    let mut header = [0u8; 5];
    header[0] = STATUS_ERR;
    header[1..5].copy_from_slice(&(clipped.len() as u32).to_le_bytes());
    stream.write_all(&header)?;
    stream.write_all(clipped)?;
    stream.flush()
}

fn run_client_worker(shared: Arc<Shared>) {
    loop {
        let job = {
            let mut queue = ::service::lock(&shared.client_queue);
            loop {
                if let Some(job) = queue.jobs.pop_front() {
                    break Some(job);
                }
                if queue.stopping {
                    break None;
                }
                queue.idle_workers += 1;
                queue = ::service::wait(&shared.client_available, queue);
                queue.idle_workers = queue.idle_workers.saturating_sub(1);
            }
        };
        let Some(job) = job else {
            return;
        };
        let result = execute_client_job(&shared, &job.addr, &job.token, &job.items);
        let (lock, cv) = &*job.outcome;
        *::service::lock(lock) = Some(result);
        cv.notify_all();
    }
}

fn connect_authenticated(addr: &str, token: &[u8; TOKEN_LEN]) -> io::Result<TcpStream> {
    let mut last_err = None;
    let mut connected = None;
    for candidate in addr.to_socket_addrs()? {
        match TcpStream::connect_timeout(&candidate, Duration::from_secs(10)) {
            Ok(stream) => {
                connected = Some(stream);
                break;
            }
            Err(err) => last_err = Some(err),
        }
    }
    let mut stream = connected.ok_or_else(|| {
        last_err.unwrap_or_else(|| {
            io::Error::new(
                io::ErrorKind::NotFound,
                format!("TCP transfer peer {addr} resolved to no address"),
            )
        })
    })?;
    configure_stream(&stream)?;

    let mut hello = [0u8; WIRE_HELLO.len() + TOKEN_LEN];
    hello[..WIRE_HELLO.len()].copy_from_slice(&WIRE_HELLO);
    hello[WIRE_HELLO.len()..].copy_from_slice(token);
    stream.write_all(&hello)?;
    stream.flush()?;

    let mut status = [0u8; 1];
    stream.read_exact(&mut status)?;
    if status[0] != STATUS_OK {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            format!("TCP transfer peer {addr} rejected session authentication"),
        ));
    }
    Ok(stream)
}

fn execute_client_job(
    shared: &Shared,
    addr: &str,
    token: &[u8; TOKEN_LEN],
    items: &[ReadItem],
) -> std::result::Result<(), String> {
    let pooled = shared.take_client_conn(addr, token);
    let reused = pooled.is_some();
    let mut stream = match pooled {
        Some(stream) => stream,
        None => connect_authenticated(addr, token)
            .map_err(|err| format!("connecting TCP data plane to {addr}: {err}"))?,
    };
    match run_read_batch(&mut stream, items) {
        Ok(()) => {
            shared.return_client_conn(addr.to_owned(), *token, stream);
            Ok(())
        }
        Err(first_err) if reused => {
            // Reconnect once if an idle pooled connection was closed by the remote peer.
            let mut fresh = connect_authenticated(addr, token)
                .map_err(|err| format!("reconnecting TCP data plane to {addr}: {err}"))?;
            run_read_batch(&mut fresh, items)
                .map_err(|err| format!("TCP READ from {addr} failed: {err} (after {first_err})"))?;
            shared.return_client_conn(addr.to_owned(), *token, fresh);
            Ok(())
        }
        Err(err) => Err(format!("TCP READ from {addr} failed: {err}")),
    }
}

fn run_read_batch(stream: &mut TcpStream, items: &[ReadItem]) -> io::Result<()> {
    let count = u32::try_from(items.len())
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "TCP read batch too large"))?;
    let mut header = Vec::with_capacity(4 + items.len() * 24);
    header.extend_from_slice(&count.to_le_bytes());
    for item in items {
        header.extend_from_slice(&item.remote_key.to_le_bytes());
        header.extend_from_slice(&item.remote_offset.to_le_bytes());
        header.extend_from_slice(&(item.len as u64).to_le_bytes());
    }
    stream.write_all(&header)?;
    stream.flush()?;

    let mut status = [0u8; 1];
    stream.read_exact(&mut status)?;
    if status[0] != STATUS_OK {
        let mut len_buf = [0u8; 4];
        stream.read_exact(&mut len_buf)?;
        let msg_len = (u32::from_le_bytes(len_buf) as usize).min(MAX_WIRE_ERROR_BYTES);
        let mut msg = vec![0u8; msg_len];
        stream.read_exact(&mut msg)?;
        return Err(io::Error::other(String::from_utf8_lossy(&msg).into_owned()));
    }

    for item in items {
        // SAFETY: caller guarantees `[local_address, local_address + len)` is a valid writable
        // host mapping kept alive until after `Transfer` settles/completes, with no aliasing Rust
        // references.
        let dst =
            unsafe { std::slice::from_raw_parts_mut(item.local_address as *mut u8, item.len) };
        stream.read_exact(dst)?;
    }
    Ok(())
}

fn push_coalesced_item(items: &mut Vec<ReadItem>, next: ReadItem) {
    if let Some(last) = items.last_mut()
        && let Ok(last_len) = u64::try_from(last.len)
        && last.remote_key == next.remote_key
        && last.remote_offset.checked_add(last_len) == Some(next.remote_offset)
        && last.local_address.checked_add(last_len) == Some(next.local_address)
        && let Some(merged_len) = last.len.checked_add(next.len)
    {
        last.len = merged_len;
        return;
    }
    items.push(next);
}

impl Transport for Engine {
    type Registration = Registration;
    type Region = Region;
    type Endpoint = TcpEndpoint;
    type Transfer = Transfer;

    const REMOTE_PATH: super::transport::RemotePath = super::transport::RemotePath::Read;

    unsafe fn register(
        &self,
        kind: MemoryKind,
        address: u64,
        len: usize,
        _writable: bool,
    ) -> Result<Self::Registration> {
        if kind != MemoryKind::Host {
            return Err(Error::Io(io::Error::new(
                io::ErrorKind::InvalidInput,
                "TCP data-plane transport registers host memory only; GPU transfers stage through host bounce buffers",
            )));
        }
        if len == 0 {
            return Err(Error::Io(io::Error::new(
                io::ErrorKind::InvalidInput,
                "TCP registered region must be non-empty",
            )));
        }
        let key = self.shared.next_key.fetch_add(1, Ordering::Relaxed);
        ::service::lock(&self.shared.regions).insert(
            key,
            Arc::new(RegisteredSlot {
                address,
                len,
                active: Mutex::new(0),
                drained: Condvar::new(),
            }),
        );
        Ok(Registration {
            shared: Arc::clone(&self.shared),
            region: Region {
                key,
                address,
                offset: 0,
                len,
            },
        })
    }

    fn region(registration: &Self::Registration) -> Self::Region {
        registration.region()
    }

    fn slice_region(
        region: Self::Region,
        offset: u64,
        bytes: u64,
    ) -> std::result::Result<Self::Region, String> {
        let address = region
            .address
            .checked_add(offset)
            .ok_or_else(|| "TCP region slice address overflows u64".to_owned())?;
        let next_offset = region
            .offset
            .checked_add(offset)
            .ok_or_else(|| "TCP region slice offset overflows u64".to_owned())?;
        let len = usize::try_from(bytes)
            .map_err(|_| "TCP region slice byte length overflows usize".to_owned())?;
        let end = offset
            .checked_add(bytes)
            .ok_or_else(|| "TCP region slice range overflows u64".to_owned())?;
        if end > region.len as u64 {
            return Err(format!(
                "TCP region slice [{offset}, {end}) exceeds registered region of {} bytes",
                region.len
            ));
        }
        Ok(Region {
            key: region.key,
            address,
            offset: next_offset,
            len,
        })
    }

    fn protocol_registration(
        region: Self::Region,
        end: ::storage::protocol::LinkEnd,
        _bytes: u64,
    ) -> ::storage::protocol::Registration {
        ::storage::protocol::Registration {
            end,
            key: region.key,
            // Wire `address` carries the byte offset inside the registered TCP slot.
            address: region.offset,
            bytes: region.len as u64,
            fabric: None,
        }
    }

    fn export_metadata(&self) -> Result<Vec<u8>> {
        let addr_bytes = self.shared.advertised_addr.as_bytes();
        let mut out = Vec::with_capacity(METADATA_MAGIC.len() + TOKEN_LEN + addr_bytes.len());
        out.extend_from_slice(METADATA_MAGIC);
        out.extend_from_slice(&self.shared.token);
        out.extend_from_slice(addr_bytes);
        Ok(out)
    }

    fn same_target(a: &Self::Endpoint, b: &Self::Endpoint) -> bool {
        a.addr == b.addr && a.token == b.token
    }

    fn post_reads(&self, items: &[Span<&Self::Endpoint, Self::Region>]) -> Result<Self::Transfer> {
        let Some(first) = items.first() else {
            return Err(Error::Io(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a batched TCP transfer has at least one item",
            )));
        };
        let mut read_items = Vec::with_capacity(items.len());
        for item in items {
            if !Self::same_target(item.source, first.source) {
                return Err(Error::Io(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "all items in a batched TCP transfer must target one peer",
                )));
            }
            let (rows, row_bytes) = item.folded_rows();
            let row_len = usize::try_from(row_bytes).map_err(|_| {
                Error::Io(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "TCP read row exceeds address space",
                ))
            })?;
            let local_base = item
                .destination
                .address
                .checked_add(item.destination_offset)
                .ok_or_else(|| {
                    Error::Io(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        "TCP local offset overflows",
                    ))
                })?;
            let remote_base = item
                .source
                .offset
                .checked_add(item.source_offset)
                .ok_or_else(|| {
                    Error::Io(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        "TCP remote offset overflows",
                    ))
                })?;
            for row in 0..rows {
                let local_address = row
                    .checked_mul(item.destination_pitch)
                    .and_then(|step| local_base.checked_add(step))
                    .ok_or_else(|| {
                        Error::Io(io::Error::new(
                            io::ErrorKind::InvalidInput,
                            "TCP local row overflows",
                        ))
                    })?;
                let remote_offset = row
                    .checked_mul(item.source_pitch)
                    .and_then(|step| remote_base.checked_add(step))
                    .ok_or_else(|| {
                        Error::Io(io::Error::new(
                            io::ErrorKind::InvalidInput,
                            "TCP remote row overflows",
                        ))
                    })?;
                push_coalesced_item(
                    &mut read_items,
                    ReadItem {
                        remote_key: item.source.key,
                        remote_offset,
                        local_address,
                        len: row_len,
                    },
                );
            }
        }
        let outcome = Arc::new((Mutex::new(None), Condvar::new()));
        self.shared.submit_client_job(ClientJob {
            addr: first.source.addr.clone(),
            token: first.source.token,
            items: read_items,
            outcome: Arc::clone(&outcome),
        })?;
        Ok(Transfer { outcome })
    }

    fn wait(transfer: &mut Self::Transfer, expected: Instant, timeout: Duration) -> Result<()> {
        transfer.wait(expected, timeout)
    }

    fn loopback_pair() -> Result<(Self, Self)> {
        let source = Self::new("127.0.0.1")?;
        let reader = Self::new("127.0.0.1")?;
        Ok((source, reader))
    }

    fn connect_loopback(
        &self,
        source: &Self,
        sources: &[Self::Region],
    ) -> Result<Vec<Self::Endpoint>> {
        let metadata = source.export_metadata()?;
        let (addr, token) = parse_metadata(&metadata).ok_or_else(|| {
            Error::Io(io::Error::new(
                io::ErrorKind::InvalidData,
                "TCP loopback source exported invalid metadata",
            ))
        })?;
        Ok(sources
            .iter()
            .copied()
            .map(|region| TcpEndpoint {
                addr: addr.clone(),
                token,
                key: region.key,
                offset: region.offset,
                len: region.len as u64,
            })
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transfer::transport::LoopbackPair;

    #[test]
    fn tcp_loopback_transfers_1d_and_2d_strided_host_buffers_bit_exact() {
        let mut src_buf: Vec<u8> = (0..65_536usize)
            .map(|i| ((i * 31 + 7) & 0xff) as u8)
            .collect();
        let mut dst_buf = vec![0u8; 65_536];

        let mut pair = LoopbackPair::<Engine>::new().unwrap();
        // SAFETY: `src_buf` and `dst_buf` remain pinned in place until after `pair` and `dst_reg` drop.
        let src_region = unsafe {
            pair.register_source(MemoryKind::Host, src_buf.as_mut_ptr() as u64, src_buf.len())
        }
        .unwrap();
        let endpoints = pair.connect(&[src_region]).unwrap();
        // SAFETY: `dst_buf` remains live and pinned at this address until after `dst_reg` drops.
        let dst_reg = unsafe {
            pair.register_reader(MemoryKind::Host, dst_buf.as_mut_ptr() as u64, dst_buf.len())
        }
        .unwrap();
        let dst_region = Engine::region(&dst_reg);

        // 1D full copy.
        let mut xfer = pair.read(&endpoints[0], dst_region, src_buf.len()).unwrap();
        xfer.wait(Instant::now(), Duration::from_secs(5)).unwrap();
        assert_eq!(dst_buf, src_buf);

        // 2D strided copy: 16 rows of 128 bytes with source_pitch=512, destination_pitch=256.
        dst_buf.fill(0);
        let mut xfer2 = pair
            .reader_for_test()
            .post_read(Span {
                source: &endpoints[0],
                source_offset: 64,
                destination: dst_region,
                destination_offset: 32,
                bytes: 128,
                rows: 16,
                source_pitch: 512,
                destination_pitch: 256,
            })
            .unwrap();
        xfer2.wait(Instant::now(), Duration::from_secs(5)).unwrap();
        for row in 0..16usize {
            let s = 64 + row * 512;
            let d = 32 + row * 256;
            assert_eq!(&dst_buf[d..d + 128], &src_buf[s..s + 128]);
        }

        drop(dst_reg);
        drop(pair);
    }

    #[test]
    fn tcp_engine_rejects_wrong_token_and_out_of_bounds_reads() {
        let mut src_buf = vec![0xABu8; 4096];
        let mut dst_buf = vec![0u8; 4096];

        let source = Engine::new("127.0.0.1").unwrap();
        let reader = Engine::new("127.0.0.1").unwrap();
        // SAFETY: buffers outlive registrations.
        let src_reg = unsafe {
            source.register(
                MemoryKind::Host,
                src_buf.as_mut_ptr() as u64,
                src_buf.len(),
                false,
            )
        }
        .unwrap();
        // SAFETY: `dst_buf` outlives `dst_reg`.
        let dst_reg = unsafe {
            reader.register(
                MemoryKind::Host,
                dst_buf.as_mut_ptr() as u64,
                dst_buf.len(),
                true,
            )
        }
        .unwrap();
        let (addr, mut bad_token) = parse_metadata(&source.export_metadata().unwrap()).unwrap();
        bad_token[0] ^= 0xff;

        let bad_ep = TcpEndpoint {
            addr: addr.clone(),
            token: bad_token,
            key: src_reg.region().key,
            offset: 0,
            len: 4096,
        };
        let mut bad_xfer = reader
            .post_read(Span {
                source: &bad_ep,
                source_offset: 0,
                destination: dst_reg.region(),
                destination_offset: 0,
                bytes: 4096,
                rows: 1,
                source_pitch: 0,
                destination_pitch: 0,
            })
            .unwrap();
        assert!(
            bad_xfer
                .wait(Instant::now(), Duration::from_secs(5))
                .is_err()
        );

        // Out-of-bounds offset fails cleanly with server error (no UB / crash).
        let (_, good_token) = parse_metadata(&source.export_metadata().unwrap()).unwrap();
        let oob_ep = TcpEndpoint {
            addr,
            token: good_token,
            key: src_reg.region().key,
            offset: 2048,
            len: 4096,
        };
        let mut oob_xfer = reader
            .post_read(Span {
                source: &oob_ep,
                source_offset: 0,
                destination: dst_reg.region(),
                destination_offset: 0,
                bytes: 4096,
                rows: 1,
                source_pitch: 0,
                destination_pitch: 0,
            })
            .unwrap();
        assert!(
            oob_xfer
                .wait(Instant::now(), Duration::from_secs(5))
                .is_err()
        );

        drop(dst_reg);
        drop(src_reg);
    }

    #[test]
    fn tcp_registration_drop_waits_for_active_read_guard_before_returning() {
        let mut buf = vec![7u8; 4096];
        let engine = Engine::new("127.0.0.1").unwrap();
        // SAFETY: `buf` outlives `reg` and the active guard below.
        let reg =
            unsafe { engine.register(MemoryKind::Host, buf.as_mut_ptr() as u64, buf.len(), false) }
                .unwrap();
        let key = reg.region().key;
        let guard = engine.shared.acquire_slot(key).unwrap();

        let (dropped_tx, dropped_rx) = std::sync::mpsc::channel();
        let dropper = std::thread::spawn(move || {
            drop(reg);
            dropped_tx.send(()).unwrap();
        });
        assert!(
            dropped_rx.recv_timeout(Duration::from_millis(50)).is_err(),
            "Registration::drop must block while an ActiveReadGuard is held"
        );
        drop(guard);
        dropped_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("Registration::drop must complete once ActiveReadGuard drops");
        dropper.join().unwrap();
    }
}
