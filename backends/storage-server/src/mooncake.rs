//! The Mooncake connector: the distributed host KV cache (L3) behind the
//! buffer pools' host regions.
//!
//! The Storage Server runs the connector as a child process (`crate::child`), so that a fault
//! in Mooncake ends the connector and never the server; the server starts it again. The
//! connector says hello on the channel the server made for it as [`Role::Connector`], maps
//! every pool
//! of pages the server sends it (a rank's part of a host region), registers
//! each with Mooncake (`register_buffer`), and runs the server's tasks:
//!
//! - [`Event::Upload`]: pages from their slots into Mooncake
//!   (`batch_put_from`);
//! - [`Event::Download`]: pages from Mooncake into their slots
//!   (`batch_get_into`).
//!
//! Each task runs in calls of at most [`BATCH_PAGES`] pages, and a page
//! counts only when its call succeeded. The connector never removes
//! objects: Mooncake's master evicts them.
//!
//! A page's object key is `hlse_{hex(page key)}_{hex(pool
//! layout)}_{kv head offset}-{kv head count}`, one object per page per rank
//! and representation: a page key names the logical content, which two
//! cache dtypes store differently. It names no deployment or host, so
//! identical content is shared across both.

use std::collections::HashMap;
use std::ffi::c_void;
use std::io;
use std::os::fd::{AsFd, OwnedFd};
use std::sync::mpsc;
use std::sync::{Arc, Mutex};

use mooncake_store::MooncakeStore;
use rustix::event::{PollFd, PollFlags, poll};
use service::lock;

use ::storage::client::Client;
use ::storage::connector::Settings;
use ::storage::protocol::{Event, Key, PageShape, Request, Response, Role};

/// The most pages one Mooncake call carries.
pub const BATCH_PAGES: usize = 128;

use crate::Error;

/// The bytes Mooncake's client keeps for transfers that do not come from a
/// registered buffer. Every page moves between a registered pool and
/// Mooncake, so this only needs to exist.
const LOCAL_BUFFER_BYTES: u64 = 16 << 20;

/// One pool of pages, mapped into the connector and registered with Mooncake.
#[derive(Clone, Copy)]
struct Mapping {
    /// The address of slot 0.
    base: usize,
    /// Total mapped byte length (`slots * shape.page_bytes`).
    bytes: usize,
    slots: u64,
    shape: PageShape,
}

impl Mapping {
    /// The object key of `key`'s page in this pool.
    fn object(&self, key: &Key) -> String {
        format!(
            "hlse_{}_{}_{}-{}",
            key.hex(),
            self.shape.layout.hex(),
            self.shape.kv_head_offset,
            self.shape.kv_head_count
        )
    }

    /// The address of `slot`, which the server named.
    fn slot(&self, slot: u64) -> Option<*mut c_void> {
        if slot >= self.slots {
            return None;
        }
        let offset = usize::try_from(slot.checked_mul(self.shape.page_bytes)?).ok()?;
        let page_bytes = usize::try_from(self.shape.page_bytes).ok()?;
        let end = offset.checked_add(page_bytes)?;
        if end > self.bytes {
            return None;
        }
        self.base
            .checked_add(offset)
            .map(|addr| addr as *mut c_void)
    }
}

/// Computes the byte length of a pool of `slots` pages of `page_bytes` each,
/// rejecting zero-sized or overflowing products.
fn pool_bytes(slots: u64, page_bytes: u64) -> io::Result<usize> {
    let total = slots.checked_mul(page_bytes).ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("pool byte size overflows u64: {slots} slots * {page_bytes} bytes"),
        )
    })?;
    if total == 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("pool byte size must be nonzero: {slots} slots * {page_bytes} bytes"),
        ));
    }
    usize::try_from(total).map_err(|_| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("pool byte size exceeds address space: {total} bytes"),
        )
    })
}

/// A task for the worker thread.
enum Job {
    Upload {
        task: u64,
        pool: u64,
        pages: Vec<(Key, u64)>,
    },
    Download {
        task: u64,
        pool: u64,
        pages: Vec<(Key, u64)>,
    },
}

/// The connector's state shared with its worker threads.
struct Shared {
    store: MooncakeStore,
    pools: Mutex<HashMap<u64, Mapping>>,
    /// Results of finished tasks, waiting for the main thread to report
    /// them.
    finished: Mutex<Vec<(u64, Vec<bool>)>>,
    /// The write end of the main thread's wake pipe.
    wake: OwnedFd,
}

/// Connect to Mooncake with `settings` as the node `node` names, say hello on `channel`, the
/// connection the Storage Server made for its connector, and run the server's tasks until the
/// server closes the connection. Mooncake's other clients reach this node's segment at `node`:
/// the node's entry of its deployment's `hosts`, which every node resolves.
pub fn run(channel: service::Connection, node: &str, settings: &Settings) -> Result<(), Error> {
    // Mooncake Store's C API is opened by its soname, checked to be the object of that name and
    // to export every entry point the binding calls (`crate::dlopen`) before any store exists;
    // the binding's environment-variable lookup is never asked.
    crate::dlopen::load_mooncake_store().map_err(|error| {
        Error::Settings(format!(
            "Mooncake Store's C API ({}, release {}) cannot be loaded from the loader's default \
             search path, where the Mooncake package built with WITH_STORE_C_SHARED installs it: \
             {error}",
            ::storage::connector::LIBRARY,
            crate::dlopen::MOONCAKE_RELEASE,
        ))
    })?;
    let store = MooncakeStore::new()?;
    store.setup(
        node,
        &settings.metadata.to_string(),
        settings.segment_bytes(),
        LOCAL_BUFFER_BYTES,
        settings.transport.name(),
        &settings.device,
        &settings.master.to_string(),
    )?;
    tracing::info!(master = %settings.master, "connected to Mooncake");

    let mut client = Client::on_connection(channel, Role::Connector)?;
    let (wake_reader, wake_writer) = rustix::pipe::pipe_with(
        rustix::pipe::PipeFlags::CLOEXEC | rustix::pipe::PipeFlags::NONBLOCK,
    )
    .map_err(io::Error::from)?;
    let shared = Arc::new(Shared {
        store,
        pools: Mutex::new(HashMap::new()),
        finished: Mutex::new(Vec::new()),
        wake: wake_writer,
    });
    // Declare `_cleanup` before `transfers` so Rust drops `transfers` first (draining and joining
    // the worker thread) and then unregisters and unmaps every remaining pool.
    let _cleanup = PoolCleanup(Arc::clone(&shared));
    let transfers = Worker::spawn(&shared, "hlse-l3-transfers")?;

    let mut reports: Vec<u64> = Vec::new();
    loop {
        {
            let connection = client.as_fd();
            let mut fds = [
                PollFd::new(&connection, PollFlags::IN),
                PollFd::new(&wake_reader, PollFlags::IN),
            ];
            match poll(&mut fds, None) {
                Ok(_) | Err(rustix::io::Errno::INTR) => {}
                Err(error) => return Err(io::Error::from(error).into()),
            }
        }
        drain(&wake_reader);
        match client.pump() {
            Ok(()) => {}
            // The server closes the connection when it stops, which ends
            // the connector.
            Err(::storage::Error::Io(error)) if error.kind() == io::ErrorKind::UnexpectedEof => {
                tracing::info!("the storage server closed the connection");
                return Ok(());
            }
            Err(error) => return Err(error.into()),
        }
        while let Some((event, descriptors)) = client.next_event() {
            match event {
                Event::Pool { pool, shape, slots } => {
                    let descriptor = descriptors.into_iter().next().ok_or_else(|| {
                        Error::Settings(format!("pool {pool} came without its storage"))
                    })?;
                    let mapped = map(&shared.store, descriptor, shape, slots)?;
                    if let Some(previous) = lock(&shared.pools).insert(pool, mapped) {
                        unmap(&shared.store, previous);
                    }
                    tracing::info!(
                        pool,
                        slots,
                        page_bytes = shape.page_bytes,
                        "registered a pool of pages"
                    );
                }
                Event::PoolReleased { pool } => {
                    // The server releases a pool once the connector has no
                    // task on it, so no worker thread touches its storage.
                    if let Some(mapped) = lock(&shared.pools).remove(&pool) {
                        unmap(&shared.store, mapped);
                        tracing::info!(pool, "unmapped a released pool of pages");
                    }
                }
                Event::Upload { task, pool, pages } => {
                    transfers.send(Job::Upload { task, pool, pages });
                }
                Event::Download { task, pool, pages } => {
                    transfers.send(Job::Download { task, pool, pages });
                }
                // The events of heads, workers and the Transfer Server.
                Event::TaskProgress { .. }
                | Event::TaskEnded { .. }
                | Event::PagesMoved { .. }
                | Event::Allocation { .. }
                | Event::AllocationReleased { .. }
                | Event::StorageReleased { .. }
                | Event::StoragesReleased { .. }
                | Event::Task { .. }
                | Event::Cancel { .. }
                | Event::Throttle { .. }
                | Event::Pace { .. }
                | Event::Register { .. }
                | Event::Deregister { .. }
                | Event::PeerEnded { .. }
                | Event::Peers { .. }
                | Event::Allocate { .. }
                | Event::AllocateBatch { .. }
                | Event::Session { .. }
                | Event::Reclaim { .. }
                | Event::LiftReclaim { .. }
                | Event::LocalCopy { .. } => {}
            }
        }
        let finished = std::mem::take(&mut *lock(&shared.finished));
        for (task, results) in finished {
            reports.push(client.submit(&Request::Finished { task, results }, &[])?);
        }
        // The server acknowledges each report; an error names a task it no
        // longer holds, which changes nothing here.
        reports.retain(|id| match client.take(*id) {
            Some((response, _)) => {
                if let Response::Error { message, .. } = response {
                    tracing::warn!(message, "the storage server refused a task's results");
                }
                false
            }
            None => true,
        });
    }
}

/// Owns the connector's worker thread and joins it cleanly on drop after closing its job queue.
struct Worker {
    sender: Option<mpsc::Sender<Job>>,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl Worker {
    /// Start a thread that runs the jobs sent to it in order.
    fn spawn(shared: &Arc<Shared>, name: &str) -> io::Result<Self> {
        let (sender, receiver) = mpsc::channel::<Job>();
        let shared = Arc::clone(shared);
        let handle = std::thread::Builder::new()
            .name(name.to_owned())
            .spawn(move || {
                for job in receiver {
                    let (task, results) = shared.execute(job);
                    lock(&shared.finished).push((task, results));
                    let _ = rustix::io::write(&shared.wake, b"x");
                }
            })?;
        Ok(Self {
            sender: Some(sender),
            handle: Some(handle),
        })
    }

    fn send(&self, job: Job) {
        if let Some(sender) = &self.sender {
            let _ = sender.send(job);
        }
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        // Closing the channel wakes the worker to exit once pending jobs complete.
        self.sender.take();
        if let Some(handle) = self.handle.take()
            && handle.thread().id() != std::thread::current().id()
            && handle.join().is_err()
        {
            tracing::warn!("the Mooncake transfer worker thread panicked");
        }
    }
}

/// Unregisters and unmaps any remaining registered pools when `run` exits (dropped after `Worker`).
struct PoolCleanup(Arc<Shared>);

impl Drop for PoolCleanup {
    fn drop(&mut self) {
        let remaining: Vec<Mapping> = lock(&self.0.pools).drain().map(|(_, m)| m).collect();
        for mapped in remaining {
            unmap(&self.0.store, mapped);
        }
    }
}

impl Shared {
    /// Run one job; returns its task and one result per page.
    fn execute(&self, job: Job) -> (u64, Vec<bool>) {
        match job {
            Job::Upload { task, pool, pages } => (task, self.transfer(pool, &pages, true)),
            Job::Download { task, pool, pages } => (task, self.transfer(pool, &pages, false)),
        }
    }

    fn pool(&self, pool: u64) -> Option<Mapping> {
        lock(&self.pools).get(&pool).copied()
    }

    /// Move `pages` between their slots and Mooncake: into Mooncake when
    /// `upload`, else out of it. Returns whether each page moved whole.
    fn transfer(&self, pool: u64, pages: &[(Key, u64)], upload: bool) -> Vec<bool> {
        let Some(mapped) = self.pool(pool) else {
            return vec![false; pages.len()];
        };
        let page_bytes = mapped.shape.page_bytes as usize;
        let mut moved = Vec::with_capacity(pages.len());
        for chunk in pages.chunks(BATCH_PAGES) {
            let mut objects = Vec::with_capacity(chunk.len());
            let mut buffers = Vec::with_capacity(chunk.len());
            let mut valid = Vec::with_capacity(chunk.len());
            for (key, slot) in chunk {
                match mapped.slot(*slot) {
                    Some(buffer) => {
                        objects.push(mapped.object(key));
                        buffers.push(buffer);
                        valid.push(true);
                    }
                    None => valid.push(false),
                }
            }
            let names: Vec<&str> = objects.iter().map(String::as_str).collect();
            let sizes = vec![page_bytes; names.len()];
            // Every buffer is a whole slot of a registered pool mapping,
            // which the server releases only once the connector has no task
            // on it (`Event::PoolReleased`), and the buffer pool's task that
            // names a slot holds its block until the connector reports the
            // task.
            let results: Vec<bool> = if upload {
                // SAFETY: see above; Mooncake only reads the slots.
                match unsafe { self.store.batch_put_from(&names, &buffers, &sizes, None) } {
                    Ok(codes) => codes.into_iter().map(|code| code == 0).collect(),
                    Err(error) => {
                        tracing::warn!(%error, "a Mooncake upload failed");
                        vec![false; names.len()]
                    }
                }
            } else {
                // SAFETY: see above; Mooncake writes at most `page_bytes`
                // into each slot.
                match unsafe { self.store.batch_get_into(&names, &buffers, &sizes) } {
                    Ok(read) => read
                        .into_iter()
                        .map(|bytes| bytes == page_bytes as i64)
                        .collect(),
                    Err(error) => {
                        tracing::warn!(%error, "a Mooncake download failed");
                        vec![false; names.len()]
                    }
                }
            };
            let mut results = results.into_iter();
            moved.extend(
                valid
                    .into_iter()
                    .map(|valid| valid && results.next().unwrap_or(false)),
            );
        }
        moved
    }
}

/// Map a pool's memfd and register the mapping with Mooncake. The
/// mapping lives until the server releases the pool ([`unmap`]).
fn map(
    store: &MooncakeStore,
    descriptor: OwnedFd,
    shape: PageShape,
    slots: u64,
) -> io::Result<Mapping> {
    let bytes = pool_bytes(slots, shape.page_bytes)?;
    // SAFETY: a fresh shared mapping of the whole memfd, which the server
    // sized to `slots * page_bytes`.
    let base = unsafe {
        rustix::mm::mmap(
            std::ptr::null_mut(),
            bytes,
            rustix::mm::ProtFlags::READ | rustix::mm::ProtFlags::WRITE,
            rustix::mm::MapFlags::SHARED,
            descriptor.as_fd(),
            0,
        )
    }?;
    // SAFETY: the mapping above, which `unmap` unregisters before it unmaps
    // it; if registration fails we unmap `base` immediately so no VMA leaks.
    if let Err(error) = unsafe { store.register_buffer(base, bytes) } {
        // SAFETY: `base` is the fresh `bytes`-long mapping created above and was not registered.
        if let Err(unmap_error) = unsafe { rustix::mm::munmap(base, bytes) } {
            tracing::warn!(%unmap_error, "unmapping pool after failed Mooncake registration failed");
        }
        return Err(io::Error::other(format!(
            "registering a pool of pages with Mooncake: {error}"
        )));
    }
    Ok(Mapping {
        base: base as usize,
        bytes,
        slots,
        shape,
    })
}

/// Unregister a released pool's mapping from Mooncake and unmap it.
fn unmap(store: &MooncakeStore, mapped: Mapping) {
    let base = mapped.base as *mut c_void;
    // SAFETY: a mapping `map` registered; no task reads or writes it.
    if let Err(error) = unsafe { store.unregister_buffer(base) } {
        tracing::warn!(%error, "unregistering a released pool from Mooncake failed");
    }
    // SAFETY: the mapping `map` made of the whole pool, which nothing uses.
    let unmapped = unsafe { rustix::mm::munmap(base, mapped.bytes) };
    if let Err(error) = unmapped {
        tracing::warn!(%error, "unmapping a released pool failed");
    }
}

/// Empty the wake pipe.
fn drain(reader: &OwnedFd) {
    let mut buffer = [0_u8; 64];
    while matches!(rustix::io::read(reader, &mut buffer), Ok(read) if read > 0) {}
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mapping(layout: u8, kv_head_offset: u32, kv_head_count: u32) -> Mapping {
        Mapping {
            base: 0x1000,
            bytes: 4 * 4096,
            slots: 4,
            shape: PageShape {
                layout: Key([layout; 32]),
                kv_head_offset,
                kv_head_count,
                page_bytes: 4096,
            },
        }
    }

    /// An object is named by the page's key, the pool's byte layout and the rank's head range,
    /// so a get by a rank of one layout never reads the object of another layout or of other
    /// heads: the guard of the data plane model's `Objects` (hazard `LayoutBlind`), on which a
    /// pull between replicas of two tensor-parallel layouts misses and the decode computes.
    #[test]
    fn an_object_is_named_by_its_page_key_its_layout_and_its_rank_s_heads() {
        let key = Key([7; 32]);
        let one = mapping(1, 0, 4).object(&key);

        assert_eq!(one, mapping(1, 0, 4).object(&key));
        assert_ne!(one, mapping(2, 0, 4).object(&key));
        assert_ne!(one, mapping(1, 4, 4).object(&key));
        assert_ne!(one, mapping(1, 0, 8).object(&key));
        assert_ne!(one, mapping(1, 0, 4).object(&Key([8; 32])));
    }

    #[test]
    fn pool_bytes_rejects_overflow_and_zero() {
        assert_eq!(pool_bytes(4, 4096).unwrap(), 16_384);
        assert!(pool_bytes(0, 4096).is_err());
        assert!(pool_bytes(4, 0).is_err());
        assert!(pool_bytes(u64::MAX, 2).is_err());
        assert!(pool_bytes(1 << 40, 1 << 30).is_err());
    }

    #[test]
    fn mapping_slot_checks_bounds_and_overflow() {
        let mapped = mapping(1, 0, 4);
        assert_eq!(mapped.slot(0), Some(0x1000 as *mut c_void));
        assert_eq!(mapped.slot(3), Some((0x1000 + 3 * 4096) as *mut c_void));
        assert_eq!(mapped.slot(4), None);

        // Overflowing address arithmetic returns None instead of wrapping.
        let overflowing = Mapping {
            base: usize::MAX - 1024,
            ..mapped
        };
        assert_eq!(overflowing.slot(1), None);
    }
}
