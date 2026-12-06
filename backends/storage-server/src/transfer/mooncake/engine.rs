//! A Mooncake Transfer Engine, its registrations and the transfers it posts.

use std::ffi::{CStr, CString, c_int, c_void};
use std::ptr::{self, NonNull};
use std::sync::Arc;
use std::time::{Duration, Instant};

use super::capi::{self, Api, BatchId, Handle, SegmentId};
use super::library;
use super::topology::Topology;
use super::{Error, Result};

/// The metadata service of every engine these bindings create: peer-to-peer handshakes, in
/// which an engine serves its own segment's description on the port its name states and no
/// metadata server takes part.
const P2P_HANDSHAKE: &CStr = c"P2PHANDSHAKE";

/// The location every registration states: the engine finds the storage's device (a GPU's, or
/// host storage's NUMA node) from its address, and the network adapters nearest it.
const ANY_LOCATION: &CStr = c"*";

/// One process's Transfer Engine.
///
/// The engine is created with peer-to-peer handshakes ([`P2P_HANDSHAKE`]): it listens on a port
/// of its own for other engines' handshakes, which fetch the description of its segment (the
/// storage it registered, remotely accessible) and set its RDMA connections up, and its name
/// ([`Engine::name`], `host:port`) is the segment name another engine opens it by. Its RDMA
/// transport is installed with the NIC priority matrix its creator states ([`Topology`]).
///
/// The engine is synchronized within: its clones, registrations and batches call it from any
/// thread at once.
#[derive(Clone)]
pub(crate) struct Engine {
    shared: Arc<Shared>,
}

/// The engine's handle, shared by its clones, registrations and batches, which keep it alive
/// until they drop.
pub(crate) struct Shared {
    api: &'static Api,
    handle: Handle,
    name: String,
}

// SAFETY: the Transfer Engine's calls lock its own state: Mooncake's own clients call one engine
// from many threads at once.
unsafe impl Send for Shared {}
// SAFETY: as for `Send`.
unsafe impl Sync for Shared {}

/// `Ok` for a call that returned 0, the failure of `call` otherwise.
fn check(call: &'static str, code: c_int) -> Result<()> {
    if code == 0 {
        Ok(())
    } else {
        Err(Error::TransferEngine { call, code })
    }
}

/// Maximum time [`Drop`] waits for Mooncake to finish freeing a busy batch before abandoning it
/// rather than spinning forever when RDMA or a peer hangs.
const DROP_FREE_TIMEOUT: Duration = Duration::from_secs(5);

/// Owns a Mooncake Transfer Engine handle during construction and destroys it on drop unless
/// ownership transfers into [`Shared`].
struct OwnedHandle {
    handle: Option<NonNull<c_void>>,
    destroy: unsafe extern "C" fn(Handle),
}

impl OwnedHandle {
    fn new(handle: Handle, destroy: unsafe extern "C" fn(Handle)) -> Result<Self> {
        let handle = NonNull::new(handle).ok_or(Error::TransferEngine {
            call: "creating an engine",
            code: -1,
        })?;
        Ok(Self {
            handle: Some(handle),
            destroy,
        })
    }

    fn as_ptr(&self) -> Handle {
        self.handle.map_or(ptr::null_mut(), NonNull::as_ptr)
    }

    fn into_raw(mut self) -> Handle {
        self.handle.take().map_or(ptr::null_mut(), NonNull::as_ptr)
    }
}

impl Drop for OwnedHandle {
    fn drop(&mut self) {
        if let Some(handle) = self.handle.take() {
            // SAFETY: `handle` is a live Transfer Engine owned exclusively by this guard.
            unsafe { (self.destroy)(handle.as_ptr()) };
        }
    }
}

/// Decodes the NUL-terminated UTF-8 segment name (`host:port`) written by `local_name`.
fn decode_local_name(buffer: &[u8]) -> Result<String> {
    let name = CStr::from_bytes_until_nul(buffer).map_err(|_| {
        Error::TransferEngineArgument("the engine's name was not NUL-terminated".to_owned())
    })?;
    let name = name
        .to_str()
        .map_err(|_| Error::TransferEngineArgument("the engine's name is not UTF-8".to_owned()))?;
    if name.is_empty() {
        return Err(Error::TransferEngineArgument(
            "the engine states no name to open its segment by".to_owned(),
        ));
    }
    Ok(name.to_owned())
}

impl Engine {
    /// Creates an engine that other hosts reach at `host` (an address or a host name of this
    /// host), on a port it picks, whose RDMA transport takes the devices `topology` states.
    /// Loads the Transfer Engine's library from the loader's default search path on first use.
    ///
    /// # Errors
    ///
    /// Fails when the library cannot be loaded, or the engine cannot start: no port to listen
    /// on, or a transport that does not install.
    pub(crate) fn new(host: &str, topology: &Topology) -> Result<Self> {
        let api = library::api()?;
        let c_host = CString::new(host).map_err(|_| {
            Error::TransferEngineArgument("a host's name holds no NUL byte".to_owned())
        })?;
        let matrix = CString::new(topology.json()).map_err(|_| {
            Error::TransferEngineArgument("a device's name holds no NUL byte".to_owned())
        })?;

        // SAFETY: the strings outlive the call, which copies them; it returns a new engine, or
        // null when the engine did not start.
        let raw_handle = unsafe {
            (api.create)(
                P2P_HANDSHAKE.as_ptr(),
                c_host.as_ptr(),
                c_host.as_ptr(),
                0,
                0,
            )
        };
        let handle = OwnedHandle::new(raw_handle, api.destroy)?;

        // The RDMA transport takes the matrix as its first argument.
        let mut arguments = [matrix.as_ptr().cast_mut().cast::<c_void>(), ptr::null_mut()];
        // SAFETY: a live engine and a NUL-terminated argument list whose string outlives the
        // call, which parses it; a null transport is one that did not install.
        let transport =
            unsafe { (api.install)(handle.as_ptr(), c"rdma".as_ptr(), arguments.as_mut_ptr()) };
        if transport.is_null() {
            return Err(Error::TransferEngine {
                call: "installing the RDMA transport",
                code: -1,
            });
        }

        // The name an engine of another host opens this one's segment by: `host:port`, the port
        // the engine picked for its handshakes.
        let mut buffer = [0_u8; 512];
        // SAFETY: a live engine and a buffer of the length stated, which the call writes a
        // NUL-terminated string into.
        check("reading the engine's name", unsafe {
            (api.local_name)(handle.as_ptr(), buffer.as_mut_ptr().cast(), buffer.len())
        })?;
        let name = decode_local_name(&buffer)?;

        Ok(Self {
            shared: Arc::new(Shared {
                api,
                handle: handle.into_raw(),
                name,
            }),
        })
    }

    /// The name of the engine's segment, `host:port`, which another engine opens it by
    /// ([`Engine::open`]).
    pub(crate) fn name(&self) -> &str {
        &self.shared.name
    }

    /// Registers `len` bytes from `address` (a host pointer or a CUDA device address of this
    /// process) with every transport of the engine, remotely accessible: this engine's
    /// transfers read and write it, and engines that open this one's segment from now on read
    /// and write it. A range is registered once: a range that overlaps a registration is
    /// refused.
    ///
    /// # Safety
    ///
    /// Until the registration drops, the range stays mapped writable at its address in this
    /// process, and no Rust reference to its bytes is held while a transfer may write them: its
    /// bytes are read and written outside Rust, by this engine's transfers and by other
    /// engines'.
    ///
    /// # Errors
    ///
    /// Fails for an empty range, an overlapping one, or one a transport cannot register.
    pub(crate) unsafe fn register(&self, address: u64, len: usize) -> Result<Registration> {
        if len == 0 {
            return Err(Error::TransferEngineArgument(
                "a registered range is not empty".to_owned(),
            ));
        }
        // SAFETY: a live engine; the caller keeps the range mapped while it is registered. A
        // device address is a unified address, which the engine takes as a pointer value.
        check("registering storage", unsafe {
            (self.shared.api.register)(
                self.shared.handle,
                address as *mut c_void,
                len,
                ANY_LOCATION.as_ptr(),
                1,
            )
        })?;
        Ok(Registration {
            shared: Arc::clone(&self.shared),
            address,
            len,
        })
    }

    /// The segment of the engine named `name`, with the storage it registered up to now: its
    /// description is fetched anew from that engine at every call, so a range it registered
    /// since the last call is reachable.
    ///
    /// # Errors
    ///
    /// Fails when that engine cannot be reached or does not respond to the handshake.
    pub(crate) fn open(&self, name: &str) -> Result<SegmentId> {
        let c_name = CString::new(name).map_err(|_| {
            Error::TransferEngineArgument("a segment's name holds no NUL byte".to_owned())
        })?;
        // SAFETY: a live engine and a string the call copies.
        let segment =
            unsafe { (self.shared.api.open_uncached)(self.shared.handle, c_name.as_ptr()) };
        if segment < 0 {
            return Err(Error::TransferEngine {
                call: "opening another engine's segment",
                code: segment,
            });
        }
        Ok(segment)
    }

    /// Posts one READ of every span's remote range, in `segment`'s registered storage, into its
    /// local range, in storage this engine registered. The caller keeps every destination
    /// mapped and unread until the batch ended.
    ///
    /// # Errors
    ///
    /// Fails for no span or an empty one, or when the engine refuses the batch.
    pub(crate) fn read(&self, segment: SegmentId, spans: &[CopyDesc]) -> Result<Batch> {
        self.post(segment, spans, capi::OPCODE_READ)
    }

    /// Posts one WRITE of every span's local range into its remote range: [`Engine::read`] the
    /// other way, which a handoff's push takes. The caller keeps every source unchanged until
    /// the batch ended, and the other process reads no destination before then.
    ///
    /// # Errors
    ///
    /// As [`Engine::read`].
    pub(crate) fn write(&self, segment: SegmentId, spans: &[CopyDesc]) -> Result<Batch> {
        self.post(segment, spans, capi::OPCODE_WRITE)
    }

    fn post(&self, segment: SegmentId, spans: &[CopyDesc], opcode: c_int) -> Result<Batch> {
        if spans.is_empty() || spans.iter().any(|span| span.len == 0) {
            return Err(Error::TransferEngineArgument(
                "a transfer has at least one span, none of them empty".to_owned(),
            ));
        }
        let mut requests: Vec<capi::Request> = spans
            .iter()
            .map(|span| capi::Request {
                opcode,
                source: span.local as *mut c_void,
                target_id: segment,
                target_offset: span.remote,
                length: span.len,
            })
            .collect();

        let api = self.shared.api;
        // SAFETY: a live engine; the batch is freed by the `Batch` that owns it.
        let id = unsafe { (api.allocate_batch)(self.shared.handle, requests.len()) };
        if id == capi::INVALID_BATCH {
            return Err(Error::TransferEngine {
                call: "allocating a batch",
                code: -1,
            });
        }
        let mut batch = Batch {
            shared: Arc::clone(&self.shared),
            id,
            ended: vec![false; requests.len()],
            submitted: false,
            freed: false,
        };
        // SAFETY: a live engine, a batch it allocated for this many requests, and requests the
        // call copies; their addresses lie in registered storage the caller keeps mapped.
        check("submitting a transfer", unsafe {
            (api.submit)(
                self.shared.handle,
                id,
                requests.as_mut_ptr(),
                requests.len(),
            )
        })?;
        batch.submitted = true;
        Ok(batch)
    }
}

impl Drop for Shared {
    fn drop(&mut self) {
        // SAFETY: the engine this structure created; every registration and batch holds the
        // structure, so none outlives it.
        unsafe { (self.api.destroy)(self.handle) };
    }
}

/// One contiguous piece of a transfer: `len` bytes at `local`, an address of storage this
/// engine registered, and at `remote`, an address of storage the other engine registered, in
/// the process that registered it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct CopyDesc {
    pub(crate) local: u64,
    pub(crate) remote: u64,
    pub(crate) len: u64,
}

/// A range registered with an engine. Dropping it unregisters the range; it keeps the engine
/// alive until then.
pub(crate) struct Registration {
    shared: Arc<Shared>,
    address: u64,
    len: usize,
}

impl Registration {
    /// The registered range's first byte.
    pub(crate) fn address(&self) -> u64 {
        self.address
    }
}

impl std::fmt::Debug for Registration {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("Registration")
            .field("address", &self.address)
            .field("len", &self.len)
            .finish()
    }
}

impl Drop for Registration {
    fn drop(&mut self) {
        // SAFETY: a live engine and a range it registered.
        let code = unsafe {
            (self.shared.api.unregister)(self.shared.handle, self.address as *mut c_void)
        };
        if code != 0 {
            tracing::warn!(
                code,
                name = crate::error::mooncake_code_name(code),
                "unregistering storage from the Transfer Engine failed"
            );
        }
    }
}

/// A posted batch of transfers, polled on the host until every transfer ended.
///
/// The engine frees a batch only once each of its transfers ended, completed or failed, so
/// dropping a batch waits for that: no transfer of it writes a destination after the drop.
pub(crate) struct Batch {
    shared: Arc<Shared>,
    id: BatchId,
    /// Per transfer of the batch, whether it ended.
    ended: Vec<bool>,
    /// Whether the batch's transfers were submitted: a batch whose submission failed holds
    /// none, and is freed at once.
    submitted: bool,
    /// Whether the engine freed the batch ([`Batch::settle`]).
    freed: bool,
}

impl Batch {
    /// Whether every transfer of the batch completed.
    ///
    /// # Errors
    ///
    /// Fails when a transfer failed, timed out or was canceled (the other engine or the network
    /// failed); the destination bytes are then unspecified.
    pub(crate) fn poll(&mut self) -> Result<bool> {
        let api = self.shared.api;
        for (index, ended) in self.ended.iter_mut().enumerate() {
            if *ended {
                continue;
            }
            let mut status = capi::Status::default();
            // SAFETY: a live engine, a batch it allocated, and a transfer of the batch.
            check("reading a transfer's status", unsafe {
                (api.status)(self.shared.handle, self.id, index, &mut status)
            })?;
            match status.status {
                capi::STATUS_COMPLETED => *ended = true,
                capi::STATUS_WAITING | capi::STATUS_PENDING => return Ok(false),
                failed => {
                    *ended = true;
                    return Err(Error::TransferStatus {
                        status: failed,
                        transferred: status.transferred_bytes,
                    });
                }
            }
        }
        Ok(true)
    }

    /// Waits until every transfer of the batch completed, as the host observes it: until
    /// `expected`, when the batch's bytes are due at its path's rate, and then until its status
    /// reports it complete, bounded by `timeout` past `expected`.
    ///
    /// The C API offers no blocking wait and no descriptor that becomes readable when a batch
    /// completes: its status call ([`Batch::poll`]) is the only observation, so the wait polls
    /// with bounded exponential backoff (`crate::timer::poll_until`) from the moment the bytes
    /// are due.
    ///
    /// # Errors
    ///
    /// Returns an error from [`Batch::poll`], or [`Error::TransferTimeout`]; a transfer of the
    /// batch may still run then.
    pub(crate) fn wait(&mut self, expected: Instant, timeout: Duration) -> Result<()> {
        crate::timer::wait_poll(expected, timeout, || self.poll())
    }

    /// Frees the batch once every transfer of it ended, waiting [`DROP_FREE_TIMEOUT`] at most;
    /// returns whether it did. The engine frees a batch only after each of its transfers ended,
    /// so a freed batch reads and writes its regions no more.
    pub(crate) fn settle(&mut self) -> bool {
        if self.freed {
            return true;
        }
        let api = self.shared.api;
        let now = Instant::now();
        let freed = crate::timer::poll_until(
            now,
            now + DROP_FREE_TIMEOUT,
            None,
            || -> std::result::Result<bool, ()> {
                // SAFETY: a live engine and a batch it allocated and has not freed.
                let code = unsafe { (api.free_batch)(self.shared.handle, self.id) };
                if code != capi::ERR_BATCH_BUSY || !self.submitted {
                    return Ok(true);
                }
                // A transfer still runs: its status, read until it ends, is what marks it ended for
                // the engine's free. A failure ends the transfer as well.
                let _ = self.poll();
                Ok(false)
            },
        );
        self.freed = freed.is_ok();
        self.freed
    }
}

impl Drop for Batch {
    fn drop(&mut self) {
        // The copy threads keep the batch of a chunk not seen to end while the process runs
        // (`Copied::Lost`), so a batch dropped busy is a calibration's.
        if !self.settle() {
            tracing::error!(
                batch = self.id,
                timeout = ?DROP_FREE_TIMEOUT,
                "Mooncake Transfer Engine batch remained busy past drop timeout; abandoning handle"
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;

    #[test]
    fn owned_handle_destroys_on_drop_and_skips_when_transferred() {
        static DESTROYED: AtomicUsize = AtomicUsize::new(0);

        unsafe extern "C" fn count_destroy(handle: Handle) {
            assert!(!handle.is_null());
            DESTROYED.fetch_add(1, Ordering::Relaxed);
        }

        let mut token = 0_u8;
        let ptr = ptr::from_mut(&mut token).cast::<c_void>();

        let before = DESTROYED.load(Ordering::Relaxed);
        {
            let guard = OwnedHandle::new(ptr, count_destroy).unwrap();
            assert_eq!(guard.as_ptr(), ptr);
        }
        assert_eq!(DESTROYED.load(Ordering::Relaxed), before + 1);

        let transferred = OwnedHandle::new(ptr, count_destroy).unwrap().into_raw();
        assert_eq!(transferred, ptr);
        assert_eq!(DESTROYED.load(Ordering::Relaxed), before + 1);

        assert!(OwnedHandle::new(ptr::null_mut(), count_destroy).is_err());
    }

    #[test]
    fn decode_local_name_preserves_distinct_validation_errors() {
        assert_eq!(
            decode_local_name(b"node-a:12345\0extra").unwrap(),
            "node-a:12345"
        );

        let missing_nul = decode_local_name(b"node-a:12345").unwrap_err().to_string();
        assert!(missing_nul.contains("NUL-terminated"), "{missing_nul}");

        let invalid_utf8 = decode_local_name(b"\xff\xfe\0").unwrap_err().to_string();
        assert!(invalid_utf8.contains("UTF-8"), "{invalid_utf8}");

        let empty = decode_local_name(b"\0").unwrap_err().to_string();
        assert!(empty.contains("no name"), "{empty}");
    }
}
