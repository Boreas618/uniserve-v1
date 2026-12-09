//! A NIXL agent with the UCX backend, and the READs it posts.

use std::collections::HashSet;
use std::ffi::{CStr, CString, c_void};
use std::ptr;
use std::sync::{Arc, Mutex, MutexGuard, TryLockError};
use std::time::{Duration, Instant};

use ::storage::settings::Transports;

use super::capi::{self, Api, Handle};
use super::check;
use super::regions::{Access, CopyDesc, Region};
use super::{Error, Result};

/// A name no other agent takes, on any host or across restarts: 128 bits from the kernel's
/// random source.
pub(crate) fn agent_name() -> std::io::Result<String> {
    let mut identity = [0_u8; 16];
    fill_random(&mut identity, |buffer| {
        rustix::rand::getrandom(buffer, rustix::rand::GetRandomFlags::empty())
    })?;
    let hex: String = identity.iter().map(|byte| format!("{byte:02x}")).collect();
    Ok(format!("hlse-transfer-{hex}"))
}

/// Fills all of `target` from `read`, retrying `EINTR` and short reads.
fn fill_random(
    target: &mut [u8],
    mut read: impl FnMut(&mut [u8]) -> std::result::Result<usize, rustix::io::Errno>,
) -> std::io::Result<()> {
    let mut offset = 0;
    while offset < target.len() {
        match read(&mut target[offset..]) {
            Ok(0) => {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::UnexpectedEof,
                    "the kernel returned zero random bytes",
                ));
            }
            Ok(filled) => offset += filled,
            Err(rustix::io::Errno::INTR) => continue,
            Err(error) => return Err(error.into()),
        }
    }
    Ok(())
}

/// A region registered with an agent's backend. Dropping it deregisters
/// the region; it keeps the agent alive until then.
pub(crate) struct Registration {
    agent: Arc<Shared>,
    region: Region,
    access: Access,
}

impl Registration {
    pub(crate) fn region(&self) -> Region {
        self.region
    }
}

impl std::fmt::Debug for Registration {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("Registration")
            .field("region", &self.region)
            .field("access", &self.access)
            .finish()
    }
}

impl Drop for Registration {
    fn drop(&mut self) {
        self.agent.deregister(self.region);
    }
}

/// The UCX backend's plugin name: the backend NIXL reaches other hosts' RDMA ports with.
const UCX: &CStr = c"UCX";

/// How an agent's UCX backend reaches other hosts: the transports it takes and the fabric RDMA
/// ports it may open ([`crate::transfer::ports::fabric_ucx_names`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Backend {
    pub(crate) transports: Transports,
    /// The usable fabric RDMA ports, as UCX names them (`mlx5_0:1`); at least one.
    pub(crate) ports: Vec<String>,
}

impl Backend {
    /// The backend over this host's RDMA fabric ports with `transports`.
    ///
    /// # Errors
    ///
    /// Fails when the kernel states no RDMA device or no usable port.
    pub(crate) fn of_host(transports: Transports) -> Result<Self> {
        let class = crate::transfer::ports::CLASS;
        let ports = crate::transfer::ports::fabric_ucx_names(std::path::Path::new(class)).map_err(
            |error| {
                Error::NixlArgument(format!("reading the host's RDMA ports in {class}: {error}"))
            },
        )?;
        if ports.is_empty() {
            return Err(Error::NixlArgument(
                "the host has no usable RDMA port (an active link that holds an address)"
                    .to_owned(),
            ));
        }
        Ok(Self { transports, ports })
    }

    /// The UCX settings the backend's context takes (NIXL's `engine_config`, comma-separated UCX
    /// settings without their `UCX_` prefix), over UCX's defaults:
    ///
    /// - `NET_DEVICES` names the usable ports alone, since UCX fails to start when it cannot open
    ///   a device it found.
    /// - `TLS=rc,cuda_copy` for [`Transports::Rdma`]: RDMA between processes and CUDA copies
    ///   within one; `TLS=rc` in a process shown no GPU, which holds no device storage and loads
    ///   no CUDA module of UCX ([`super::NO_GPU_ENVIRONMENT`]).
    /// - `REG_NONBLOCK_MEM_TYPES=` pins host storage when it is registered. By default UCX
    ///   registers it for on-demand paging, whose page faults on the first READs hold a link
    ///   between hosts to a fraction of its rate, and which defers the refusal of a registration
    ///   the mapping cannot grant to a READ that never completes.
    /// - `RCACHE_ENABLE=n` keeps every registration out of UCX's registration cache. The cache
    ///   keeps a released registration, and learns that its storage was unmapped only through
    ///   UCX's storage hooks, which the Transfer Server's direct system calls bypass: a later
    ///   registration at the same address would then get the stale one, and READs into it would
    ///   land in storage the process no longer maps. Each [`Registration`] registers once and
    ///   deregisters before its storage is unmapped, so the cache saves nothing.
    fn engine_config(&self) -> Result<CString> {
        let mut settings = vec![
            "RCACHE_ENABLE=n".to_owned(),
            "REG_NONBLOCK_MEM_TYPES=".to_owned(),
            format!("NET_DEVICES={}", self.ports.join(",")),
        ];
        if self.transports == Transports::Rdma {
            let tls = if platform::DeviceId::none_visible() {
                "TLS=rc"
            } else {
                "TLS=rc,cuda_copy"
            };
            settings.push(tls.to_owned());
        }
        CString::new(settings.join(","))
            .map_err(|_| Error::NixlArgument("a port's name holds no NUL byte".to_owned()))
    }
}

/// One process's NIXL agent with a UCX backend.
///
/// The agent's metadata ([`Agent::metadata`]) carries its UCX worker
/// address and the remote keys of the storage registered when it is taken;
/// a peer that loaded it ([`Agent::load_peer`]) can READ that storage. The
/// metadata travels over the caller's own channel: the agent runs no
/// listener.
///
/// A progress thread drives the UCX worker, so connection setup and
/// transfers advance while the process makes no NIXL call, as a source
/// whose storage a peer reads does. Clones share the agent; every call on it
/// is serialized, since the agent is created without its own locking.
#[derive(Clone)]
pub(crate) struct Agent {
    shared: Arc<Shared>,
}

/// The agent's handles, shared by its clones, registrations and transfers,
/// which keep it alive until they drop.
pub(crate) struct Shared {
    api: &'static Api,
    name: String,
    state: Mutex<State>,
    /// Cached serialized output of `get_local_md`, stored behind its own short-lived mutex so
    /// repeated `metadata()` cache hits never contend with NIXL transfer/registration calls on
    /// `state`. Invalidation always acquires `state` before `cached_metadata` (never reverse).
    cached_metadata: Mutex<Option<Arc<[u8]>>>,
    /// Monotonic registration key counter scoped to this agent instance.
    next_key: std::sync::atomic::AtomicU64,
}

/// The handles every NIXL C API call takes the lock of.
struct State {
    agent: Handle,
    backend: Handle,
    /// The peers whose metadata is loaded, forgotten before the agent ends.
    peers: HashSet<String>,
}

// SAFETY: the handles are owned by this structure alone and used only under
// its mutex; NIXL's agent accepts calls from any thread one at a time.
unsafe impl Send for State {}

/// Owns a NIXL opaque handle and destroys it on drop unless ownership transfers via
/// [`ScopedHandle::into_raw`].
struct ScopedHandle {
    handle: Option<ptr::NonNull<c_void>>,
    destroy: unsafe extern "C" fn(Handle) -> capi::Status,
}

impl ScopedHandle {
    /// Wraps a nullable handle so partial multi-handle C API results still clean up safely.
    fn from_nullable(
        handle: Handle,
        destroy: unsafe extern "C" fn(Handle) -> capi::Status,
    ) -> Self {
        Self {
            handle: ptr::NonNull::new(handle),
            destroy,
        }
    }

    /// Takes ownership of a handle expected to be non-null.
    fn new(
        handle: Handle,
        destroy: unsafe extern "C" fn(Handle) -> capi::Status,
        null_message: &str,
    ) -> Result<Self> {
        let handle = ptr::NonNull::new(handle)
            .ok_or_else(|| Error::NixlArgument(null_message.to_owned()))?;
        Ok(Self {
            handle: Some(handle),
            destroy,
        })
    }

    fn is_null(&self) -> bool {
        self.handle.is_none()
    }

    fn as_ptr(&self) -> Handle {
        self.handle.map_or(ptr::null_mut(), ptr::NonNull::as_ptr)
    }

    /// Transfers ownership out of the guard without invoking the destructor.
    fn into_raw(mut self) -> Handle {
        self.handle
            .take()
            .map_or(ptr::null_mut(), ptr::NonNull::as_ptr)
    }
}

impl Drop for ScopedHandle {
    fn drop(&mut self) {
        if let Some(handle) = self.handle.take() {
            // SAFETY: `handle` is non-null and owned exclusively by this guard, paired with its
            // matching NIXL destructor.
            unsafe { (self.destroy)(handle.as_ptr()) };
        }
    }
}

/// Owns a heap buffer allocated by NIXL's C API (`malloc`/`strdup`) and frees it on drop.
struct CAlloc(ptr::NonNull<c_void>);

impl CAlloc {
    fn new(pointer: *mut c_void, null_message: &str) -> Result<Self> {
        ptr::NonNull::new(pointer)
            .map(Self)
            .ok_or_else(|| Error::NixlArgument(null_message.to_owned()))
    }

    fn as_ptr(&self) -> *mut c_void {
        self.0.as_ptr()
    }
}

impl Drop for CAlloc {
    fn drop(&mut self) {
        // SAFETY: `self.0` was allocated by NIXL's C API with `malloc`/`strdup` and is freed once.
        unsafe { capi::free(self.0.as_ptr()) };
    }
}

impl Agent {
    /// Creates an agent called `name`, which names it to its peers and must
    /// differ from theirs, with a UCX backend as `backend` states. Loads NIXL's C API library
    /// from the loader's default search path on first use.
    ///
    /// The agent takes NIXL's default configuration with a progress thread
    /// (`nixl_capi_create_agent`): no listener, since metadata travels over the caller's
    /// channel, and no synchronization of its own, since every call on it is serialized here.
    ///
    /// # Errors
    ///
    /// Fails when the library cannot be loaded, the UCX plugin is missing,
    /// or UCX cannot start.
    pub(crate) fn new(name: &str, backend: &Backend) -> Result<Self> {
        let api = super::library::api()?;
        let c_name = CString::new(name)
            .map_err(|_| Error::NixlArgument("an agent's name holds no NUL byte".to_owned()))?;
        let engine_config = backend.engine_config()?;

        let mut raw_agent = ptr::null_mut();
        // SAFETY: the name outlives the call, which writes the new agent's handle on success.
        check("creating an agent", unsafe {
            (api.create_agent)(c_name.as_ptr(), &mut raw_agent)
        })?;
        let agent = ScopedHandle::new(
            raw_agent,
            api.destroy_agent,
            "NIXL created an agent with a null handle",
        )?;

        // The plugin's default parameters (one worker, and peer error handling, under which a
        // peer's failure fails the transfers with it rather than this process), with the
        // backend's UCX settings.
        let backend = Self::create_backend(api, agent.as_ptr(), &engine_config)?;

        Ok(Self {
            shared: Arc::new(Shared {
                api,
                name: name.to_owned(),
                state: Mutex::new(State {
                    agent: agent.into_raw(),
                    backend,
                    peers: HashSet::new(),
                }),
                cached_metadata: Mutex::new(None),
                next_key: std::sync::atomic::AtomicU64::new(1),
            }),
        })
    }

    /// Allocates the next unique registration key for this agent instance.
    pub(crate) fn next_key(&self) -> u64 {
        self.shared
            .next_key
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    }

    /// Creates `agent`'s UCX backend with the plugin's default parameters
    /// and the UCX settings `engine_config` ([`Backend::engine_config`]).
    fn create_backend(api: &Api, agent: Handle, engine_config: &CStr) -> Result<Handle> {
        let mut raw_storages = ptr::null_mut();
        let mut raw_parameters = ptr::null_mut();
        // SAFETY: a live agent; the call writes two lists owned by the guards below.
        check("reading the UCX plugin's parameters", unsafe {
            (api.get_plugin_params)(agent, UCX.as_ptr(), &mut raw_storages, &mut raw_parameters)
        })?;
        // Wrap both handles before checking either so a partial non-null result never leaks.
        let storages = ScopedHandle::from_nullable(raw_storages, api.destroy_mem_list);
        let parameters = ScopedHandle::from_nullable(raw_parameters, api.destroy_params);
        if storages.is_null() || parameters.is_null() {
            return Err(Error::NixlArgument(
                "NIXL returned a null parameter handle for the UCX plugin".to_owned(),
            ));
        }

        // SAFETY: the parameters read above and two NUL-terminated strings,
        // which the call copies.
        check("configuring the UCX backend", unsafe {
            (api.params_add)(
                parameters.as_ptr(),
                c"engine_config".as_ptr(),
                engine_config.as_ptr(),
            )
        })?;

        let mut backend = ptr::null_mut();
        // SAFETY: a live agent and the parameters read above.
        check("creating the UCX backend", unsafe {
            (api.create_backend)(agent, UCX.as_ptr(), parameters.as_ptr(), &mut backend)
        })?;
        if backend.is_null() {
            return Err(Error::NixlArgument(
                "NIXL created a UCX backend with a null handle".to_owned(),
            ));
        }
        Ok(backend)
    }

    /// Registers `region` with the UCX backend for `access`, so that this
    /// agent's READs can write it (with [`Access::ReadWrite`]) and peers
    /// that load metadata taken from now on can read it.
    ///
    /// # Safety
    ///
    /// Until the registration drops, the region stays mapped at its address
    /// in this process, writable when `access` is [`Access::ReadWrite`],
    /// and no Rust reference to its bytes is held while a transfer may
    /// write them. Its bytes are read and written outside Rust: by READs
    /// this agent posts into it and by peers that loaded this agent's
    /// metadata.
    ///
    /// # Errors
    ///
    /// Fails for an empty region or when UCX cannot register the storage.
    pub(crate) unsafe fn register(&self, region: Region, access: Access) -> Result<Registration> {
        if region.len == 0 {
            return Err(Error::NixlArgument(
                "a registered region is not empty".to_owned(),
            ));
        }
        let metadata = access.metadata();
        self.shared
            .with_registration_list(region, metadata, |api, agent, list| {
                // SAFETY: a live agent and a list describing `region`, which the
                // caller keeps mapped while registered.
                check("registering storage", unsafe {
                    (api.register_mem)(agent, list, ptr::null_mut())
                })
            })?;
        Ok(Registration {
            agent: Arc::clone(&self.shared),
            region,
            access,
        })
    }

    /// This agent's metadata, for peers to load: its UCX worker address and
    /// the storage registered now. A region registered later is readable by
    /// a peer once it loads metadata taken after the registration.
    ///
    /// # Errors
    ///
    /// Fails when NIXL cannot serialize the metadata.
    pub(crate) fn metadata(&self) -> Result<Vec<u8>> {
        // Fast path: return cached metadata without touching the NIXL C API mutex (`state`).
        if let Some(cached) = self.shared.cached_metadata() {
            return Ok(cached.to_vec());
        }

        let state = self.shared.lock();
        // Re-check under `state` so concurrent callers serialize cleanly with registrations and
        // avoid redundant `get_local_md` calls.
        if let Some(cached) = self.shared.cached_metadata() {
            return Ok(cached.to_vec());
        }
        let mut data: *mut c_void = ptr::null_mut();
        let mut len = 0;
        // SAFETY: a live agent; on success the call writes a buffer of
        // `len` bytes the caller owns and frees with `free`.
        check("exporting agent metadata", unsafe {
            (self.shared.api.get_local_md)(state.agent, &mut data, &mut len)
        })?;
        let buffer = CAlloc::new(
            data,
            "NIXL exported agent metadata with a null buffer pointer",
        )?;
        let metadata = if len == 0 {
            Vec::new()
        } else {
            // SAFETY: `buffer` is non-null and holds `len` bytes written by NIXL.
            unsafe { std::slice::from_raw_parts(buffer.as_ptr().cast::<u8>(), len) }.to_vec()
        };
        drop(buffer);
        if metadata.is_empty() {
            return Err(Error::NixlArgument(
                "NIXL exported empty agent metadata".to_owned(),
            ));
        }
        let shared_bytes: Arc<[u8]> = Arc::from(metadata.as_slice());
        *::service::lock(&self.shared.cached_metadata) = Some(shared_bytes);
        drop(state);
        Ok(metadata)
    }

    /// Loads a peer's [`Agent::metadata`] and returns the peer's name, which
    /// names it to [`Agent::read`]. Loading a later export of the same peer
    /// adds the storage it registered since.
    ///
    /// # Errors
    ///
    /// Fails for metadata NIXL cannot parse or whose backend this agent
    /// lacks.
    pub(crate) fn load_peer(&self, metadata: &[u8]) -> Result<String> {
        if metadata.is_empty() {
            return Err(Error::NixlArgument("peer metadata is not empty".to_owned()));
        }
        let mut state = self.shared.lock();
        let mut name: *mut std::ffi::c_char = ptr::null_mut();
        // SAFETY: a live agent and `metadata.len()` readable bytes; on
        // success the call writes a NUL-terminated name the caller frees.
        check("loading peer metadata", unsafe {
            (self.shared.api.load_remote_md)(
                state.agent,
                metadata.as_ptr().cast(),
                metadata.len(),
                &mut name,
            )
        })?;
        let buffer = CAlloc::new(
            name.cast(),
            "NIXL loaded peer metadata with a null peer name pointer",
        )?;
        // SAFETY: `buffer` is non-null and NUL-terminated; freed automatically on drop.
        let peer = unsafe { CStr::from_ptr(buffer.as_ptr().cast()) }
            .to_string_lossy()
            .into_owned();
        drop(buffer);
        state.peers.insert(peer.clone());
        Ok(peer)
    }

    /// Forgets `peer`'s metadata and its connection: a peer whose process
    /// ended is not read again, and a later agent of that name is loaded
    /// afresh.
    ///
    /// # Errors
    ///
    /// Fails when no metadata of `peer` is loaded.
    pub(crate) fn forget_peer(&self, peer: &str) -> Result<()> {
        let c_peer = CString::new(peer)
            .map_err(|_| Error::NixlArgument("a peer's name holds no NUL byte".to_owned()))?;
        let mut state = self.shared.lock();
        // SAFETY: a live agent and a NUL-terminated name.
        check("forgetting a peer", unsafe {
            (self.shared.api.invalidate_remote_md)(state.agent, c_peer.as_ptr())
        })?;
        state.peers.remove(peer);
        Ok(())
    }

    /// Posts one READ of every span's source, in storage `peer` registered,
    /// into its destination, in storage this agent registered. All sources
    /// lie in one kind of storage (host or device), and so do all
    /// destinations; NIXL keeps one kind per side of a transfer.
    ///
    /// The READ is one-sided: the peer's process takes no part beyond its
    /// progress thread. The caller keeps every source unchanged and every
    /// destination unread until the transfer completes. The transfer does
    /// not pass through a CUDA stream: its completion, observed on the host
    /// ([`Transfer::poll`]), is the only ordering it offers.
    ///
    /// # Errors
    ///
    /// Fails for an empty span list, spans of unequal or zero length or of
    /// mixed memory kinds, and spans NIXL does not find within storage this
    /// agent or `peer` registered under the span's key.
    pub(crate) fn read(&self, peer: &str, spans: &[CopyDesc]) -> Result<Transfer> {
        self.post(peer, spans, Op::Read)
    }

    /// Posts one WRITE of every span's source, in storage this agent registered, into its
    /// destination, in storage `peer` registered: [`Agent::read`] the other way, which a
    /// handoff's push takes. The caller keeps every source unchanged until the transfer
    /// completes, and the peer's process reads no destination before then.
    ///
    /// # Errors
    ///
    /// As [`Agent::read`].
    pub(crate) fn write(&self, peer: &str, spans: &[CopyDesc]) -> Result<Transfer> {
        self.post(peer, spans, Op::Write)
    }

    /// Posts one transfer of `spans` with `peer`: a READ of its storage into this agent's, or
    /// a WRITE of this agent's into its.
    fn post(&self, peer: &str, spans: &[CopyDesc], op: Op) -> Result<Transfer> {
        let Some(first) = spans.first() else {
            return Err(Error::NixlArgument(
                "a READ has at least one span".to_owned(),
            ));
        };
        let source_kind = first.source.segment;
        let destination_kind = first.destination.segment;
        for span in spans {
            let (source, destination) = (span.source, span.destination);
            if source.len != destination.len || source.len == 0 {
                return Err(Error::NixlArgument(format!(
                    "a span reads {} bytes into {}: the lengths are equal and nonzero",
                    source.len, destination.len
                )));
            }
            if source.segment != source_kind || destination.segment != destination_kind {
                return Err(Error::NixlArgument(
                    "the spans of one READ read one kind of storage into one kind".to_owned(),
                ));
            }
        }
        let c_peer = CString::new(peer)
            .map_err(|_| Error::NixlArgument("a peer's name holds no NUL byte".to_owned()))?;

        // Merge adjacent contiguous spans within the same registered source and destination keys
        // before building the NIXL descriptor lists, avoiding an allocation when `spans` is
        // already coalesced.
        let coalesced_buf;
        let effective_spans: &[CopyDesc] = if has_coalesceable_pair(spans) {
            coalesced_buf = coalesce_copy_descs(spans);
            &coalesced_buf
        } else {
            spans
        };

        // NIXL's local list is this agent's storage, its remote list the peer's: a READ's
        // destinations and sources, a WRITE's sources and destinations.
        let api = self.shared.api;
        let destinations = Descriptors::new(api, destination_kind.kind())?;
        let sources = Descriptors::new(api, source_kind.kind())?;
        for span in effective_spans {
            destinations.add(span.destination)?;
            sources.add(span.source)?;
        }
        let (local, remote, code, what) = match op {
            Op::Read => (&destinations, &sources, capi::XFER_OP_READ, "a READ"),
            Op::Write => (&sources, &destinations, capi::XFER_OP_WRITE, "a WRITE"),
        };

        let state = self.shared.lock();
        let mut request = ptr::null_mut();
        // SAFETY: a live agent, two live lists and a NUL-terminated name;
        // the request copies the descriptors, so the lists may go after.
        check(what, unsafe {
            (api.create_xfer_req)(
                state.agent,
                code,
                local.list,
                remote.list,
                c_peer.as_ptr(),
                &mut request,
                ptr::null_mut(),
            )
        })?;
        if request.is_null() {
            return Err(Error::NixlArgument(
                "NIXL created a transfer request with a null handle".to_owned(),
            ));
        }
        // SAFETY: a live agent and the request created above.
        let posted = unsafe { (api.post_xfer_req)(state.agent, request, ptr::null_mut()) };
        match posted {
            capi::SUCCESS => {
                // Completed synchronously: release and destroy while holding `state` so `Drop`
                // requires zero extra lock acquisitions.
                // SAFETY: `state.agent` is live and `request` is owned exclusively by this call.
                unsafe {
                    (api.release_xfer_req)(state.agent, request);
                    (api.destroy_xfer_req)(request);
                }
                drop(state);
                Ok(Transfer {
                    shared: Arc::clone(&self.shared),
                    request: ptr::null_mut(),
                    complete: true,
                })
            }
            capi::IN_PROG => {
                drop(state);
                Ok(Transfer {
                    shared: Arc::clone(&self.shared),
                    request,
                    complete: false,
                })
            }
            status => {
                // Release and destroy while holding `state` rather than re-acquiring on error drop.
                // SAFETY: `state.agent` is live and `request` is owned exclusively by this call.
                unsafe {
                    (api.release_xfer_req)(state.agent, request);
                    (api.destroy_xfer_req)(request);
                }
                drop(state);
                Err(Error::Nixl {
                    call: match op {
                        Op::Read => "posting a READ",
                        Op::Write => "posting a WRITE",
                    },
                    status,
                })
            }
        }
    }
}

fn has_coalesceable_pair(spans: &[CopyDesc]) -> bool {
    spans
        .windows(2)
        .any(|pair| can_coalesce_copy_desc(&pair[0], &pair[1]))
}

/// Coalesces adjacent contiguous [`CopyDesc`] entries sharing the same registered source and
/// destination keys and memory segments, preserving input order.
pub(crate) fn coalesce_copy_descs(spans: &[CopyDesc]) -> Vec<CopyDesc> {
    let mut merged: Vec<CopyDesc> = Vec::with_capacity(spans.len());
    for &span in spans {
        if let Some(last) = merged.last_mut()
            && can_coalesce_copy_desc(last, &span)
        {
            last.source.len += span.source.len;
            last.destination.len += span.destination.len;
        } else {
            merged.push(span);
        }
    }
    merged
}

fn can_coalesce_copy_desc(prev: &CopyDesc, next: &CopyDesc) -> bool {
    if prev.source.len == 0 || next.source.len == 0 {
        return false;
    }
    let Ok(prev_src_len) = u64::try_from(prev.source.len) else {
        return false;
    };
    let Ok(prev_dst_len) = u64::try_from(prev.destination.len) else {
        return false;
    };
    prev.source.segment == next.source.segment
        && prev.source.key == next.source.key
        && prev.destination.segment == next.destination.segment
        && prev.destination.key == next.destination.key
        && prev.source.address.checked_add(prev_src_len) == Some(next.source.address)
        && prev.destination.address.checked_add(prev_dst_len) == Some(next.destination.address)
        && prev.source.len.checked_add(next.source.len).is_some()
        && prev
            .destination
            .len
            .checked_add(next.destination.len)
            .is_some()
}

/// Which way a transfer with a peer goes.
#[derive(Clone, Copy)]
enum Op {
    Read,
    Write,
}

impl std::fmt::Debug for Agent {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("Agent")
            .field("name", &self.shared.name)
            .finish()
    }
}

impl Shared {
    #[track_caller]
    fn lock(&self) -> MutexGuard<'_, State> {
        ::service::lock(&self.state)
    }

    /// Non-blocking lock acquisition used by polling loops to avoid futex convoying while another
    /// thread posts a transfer or registers memory.
    fn try_lock(&self) -> Option<MutexGuard<'_, State>> {
        match self.state.try_lock() {
            Ok(guard) => Some(guard),
            Err(TryLockError::WouldBlock) => None,
            Err(TryLockError::Poisoned(_)) => {
                panic!("a thread panicked while it held the agent's state");
            }
        }
    }

    fn cached_metadata(&self) -> Option<Arc<[u8]>> {
        ::service::lock(&self.cached_metadata)
            .as_ref()
            .map(Arc::clone)
    }

    /// Runs `call` with the agent's handle and a registration list holding
    /// one descriptor of `region` with `metadata`, under the agent's lock.
    fn with_registration_list(
        &self,
        region: Region,
        metadata: &[u8],
        call: impl FnOnce(&Api, Handle, Handle) -> Result<()>,
    ) -> Result<()> {
        let api = self.api;
        let mut raw_list = ptr::null_mut();
        // SAFETY: the call writes a new list owned by the guard below.
        check("creating a registration list", unsafe {
            (api.create_reg_dlist)(region.segment.kind(), &mut raw_list)
        })?;
        let list = ScopedHandle::new(
            raw_list,
            api.destroy_reg_dlist,
            "NIXL created a registration list with a null handle",
        )?;

        // SAFETY: the list created above; a device address is a unified
        // address, which NIXL and UCX take as a pointer value and never
        // dereference on the host; the metadata is copied by the call.
        check("describing storage", unsafe {
            (api.reg_dlist_add_desc)(
                list.as_ptr(),
                region.address as usize,
                region.len,
                region.key,
                metadata.as_ptr().cast(),
                metadata.len(),
            )
        })?;

        let state = self.lock();
        // Invalidate the metadata cache while holding `state` (preserving lock order
        // `state` -> `cached_metadata`).
        *::service::lock(&self.cached_metadata) = None;
        call(api, state.agent, list.as_ptr())
    }

    /// Deregisters `region`, which a [`Registration`] registered. A failure
    /// leaves the registration to the agent's end.
    pub(crate) fn deregister(&self, region: Region) {
        let _ = self.with_registration_list(region, &[], |api, agent, list| {
            // SAFETY: a live agent and a list describing a registered region.
            check("deregistering storage", unsafe {
                (api.deregister_mem)(agent, list, ptr::null_mut())
            })
        });
    }
}

impl Drop for Shared {
    #[expect(
        clippy::expect_used,
        reason = "a poisoned lock is unreachable under `panic = \"abort\"`"
    )]
    fn drop(&mut self) {
        let api = self.api;
        let state = self
            .state
            .get_mut()
            .expect("a thread panicked while it held the agent's state");
        for peer in state.peers.drain() {
            if let Ok(c_peer) = CString::new(peer) {
                // SAFETY: a live agent and a NUL-terminated name.
                unsafe { (api.invalidate_remote_md)(state.agent, c_peer.as_ptr()) };
            }
        }
        // SAFETY: the backend and the agent this structure created; no
        // registration or transfer holds them any more, since each keeps
        // this structure alive.
        unsafe {
            (api.destroy_backend)(state.backend);
            (api.destroy_agent)(state.agent);
        }
    }
}

/// A descriptor list of one kind of storage for a READ, destroyed on drop.
struct Descriptors {
    api: &'static Api,
    list: Handle,
}

impl Descriptors {
    fn new(api: &'static Api, kind: capi::MemType) -> Result<Self> {
        let mut list = ptr::null_mut();
        // SAFETY: the call writes a new list this structure destroys.
        check("creating a descriptor list", unsafe {
            (api.create_xfer_dlist)(kind, &mut list)
        })?;
        if list.is_null() {
            return Err(Error::NixlArgument(
                "NIXL created a descriptor list with a null handle".to_owned(),
            ));
        }
        Ok(Self { api, list })
    }

    fn add(&self, region: Region) -> Result<()> {
        // SAFETY: a live list; a device address is a unified address, which
        // NIXL and UCX take as a pointer value.
        check("describing a span", unsafe {
            (self.api.xfer_dlist_add_desc)(
                self.list,
                region.address as usize,
                region.len,
                region.key,
            )
        })
    }
}

impl Drop for Descriptors {
    fn drop(&mut self) {
        // SAFETY: the list this structure created, used no more.
        unsafe { (self.api.destroy_xfer_dlist)(self.list) };
    }
}

/// A posted transfer, polled on the host until it completes.
///
/// Dropping a transfer that has not completed asks the backend to abort it,
/// which an RDMA operation already posted may outlive: the transfer can
/// still write its destinations after the drop. Whoever drops an incomplete
/// transfer keeps the destinations mapped and treats their bytes as
/// unspecified.
pub(crate) struct Transfer {
    shared: Arc<Shared>,
    request: Handle,
    complete: bool,
}

// SAFETY: the request is used only under the agent's lock.
unsafe impl Send for Transfer {}

/// Maximum time [`Transfer::wait`] defers to non-blocking `try_lock` polls while the agent mutex
/// is continuously contended before issuing one blocking poll to guarantee forward progress.
const TRY_POLL_BUSY_FALLBACK: Duration = Duration::from_millis(2);

impl Transfer {
    /// Whether every byte of the transfer has arrived. Each call drives the
    /// backend's progress.
    ///
    /// # Errors
    ///
    /// Fails when the transfer failed, for example because the peer
    /// disconnected; the destination bytes are then unspecified.
    pub(crate) fn poll(&mut self) -> Result<bool> {
        if self.complete {
            return Ok(true);
        }
        let state = self.shared.lock();
        poll_locked(
            self.shared.api,
            &state,
            &mut self.request,
            &mut self.complete,
        )
    }

    /// Non-blocking status check: returns `Ok(None)` when another thread currently holds the agent
    /// mutex so polling waiters do not pile onto the futex behind active submissions.
    fn try_poll(&mut self) -> Result<Option<bool>> {
        if self.complete {
            return Ok(Some(true));
        }
        let Some(state) = self.shared.try_lock() else {
            return Ok(None);
        };
        poll_locked(
            self.shared.api,
            &state,
            &mut self.request,
            &mut self.complete,
        )
        .map(Some)
    }
}

fn poll_locked(
    api: &Api,
    state: &State,
    request: &mut Handle,
    complete: &mut bool,
) -> Result<bool> {
    if request.is_null() {
        *complete = true;
        return Ok(true);
    }
    // SAFETY: a live agent and the request it created, not yet released.
    let status = unsafe { (api.get_xfer_status)(state.agent, *request) };
    match status {
        capi::SUCCESS => {
            // Release and destroy the completed request handle while we already hold `state`
            // so dropping `Transfer` acquires no second lock.
            // SAFETY: `state.agent` is live and `*request` is owned exclusively by this transfer.
            unsafe {
                (api.release_xfer_req)(state.agent, *request);
                (api.destroy_xfer_req)(*request);
            }
            *request = ptr::null_mut();
            *complete = true;
            Ok(true)
        }
        capi::IN_PROG => Ok(false),
        status => Err(Error::Nixl {
            call: "reading a transfer's status",
            status,
        }),
    }
}

impl Transfer {
    /// Waits until every byte of the transfer has arrived, as the host observes it: until
    /// `expected`, when the transfer's bytes are due at its path's rate, and then until its
    /// status reports it complete, bounded by `timeout` past `expected`.
    ///
    /// NIXL 1.5.1's C API offers no blocking wait for a transfer and no descriptor that becomes
    /// readable when one completes: its status call ([`Transfer::poll`]) is the only observation,
    /// so the wait polls with bounded exponential backoff (`crate::timer::poll_until`) from the
    /// moment the bytes are due. To avoid futex convoying across concurrent copy threads, polls
    /// use non-blocking [`Transfer::try_poll`] first and fall back to a blocking poll after
    /// [`TRY_POLL_BUSY_FALLBACK`] of continuous lock contention or before reporting a timeout.
    ///
    /// # Errors
    ///
    /// Returns an error from [`Transfer::poll`], or [`Error::TransferTimeout`]; the transfer may
    /// still run then.
    pub(crate) fn wait(
        &mut self,
        expected: std::time::Instant,
        timeout: std::time::Duration,
    ) -> Result<()> {
        if self.complete {
            return Ok(());
        }
        let mut busy_since: Option<Instant> = None;
        let result = crate::timer::wait_poll(expected, timeout, || match self.try_poll()? {
            Some(done) => {
                busy_since = None;
                Ok(done)
            }
            None => {
                let now = Instant::now();
                let since = *busy_since.get_or_insert(now);
                if now.duration_since(since) >= TRY_POLL_BUSY_FALLBACK {
                    busy_since = None;
                    self.poll()
                } else {
                    Ok(false)
                }
            }
        });
        // Guarantee a timeout is never reported solely because the agent lock was busy at the
        // deadline tick.
        match result {
            Err(Error::TransferTimeout { .. }) if self.poll()? => Ok(()),
            other => other,
        }
    }
}

impl Drop for Transfer {
    fn drop(&mut self) {
        if self.request.is_null() {
            return;
        }
        let state = self.shared.lock();
        // SAFETY: a live agent and the request it created; releasing an
        // incomplete request aborts it, and destroying it frees the handle.
        unsafe {
            (self.shared.api.release_xfer_req)(state.agent, self.request);
            (self.shared.api.destroy_xfer_req)(self.request);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fill_random_handles_short_reads_and_eintr() {
        let mut target = [0u8; 16];
        let mut step = 0usize;
        fill_random(&mut target, |buf| {
            step += 1;
            match step {
                1 => {
                    buf[..3].copy_from_slice(&[1, 2, 3]);
                    Ok(3)
                }
                2 => Err(rustix::io::Errno::INTR),
                3 => {
                    buf[..5].copy_from_slice(&[4, 5, 6, 7, 8]);
                    Ok(5)
                }
                _ => {
                    for (idx, slot) in buf.iter_mut().enumerate() {
                        *slot = (idx + 9) as u8;
                    }
                    Ok(buf.len())
                }
            }
        })
        .unwrap();
        assert_eq!(
            target,
            [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
        );
    }

    #[test]
    fn fill_random_rejects_zero_byte_eof() {
        let mut target = [0u8; 8];
        let err = fill_random(&mut target, |_| Ok(0)).unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::UnexpectedEof);
    }

    #[test]
    fn scoped_handle_destroys_on_drop_and_skips_when_transferred() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        static DESTROYED: AtomicUsize = AtomicUsize::new(0);

        unsafe extern "C" fn count_destroy(handle: Handle) -> capi::Status {
            assert!(!handle.is_null());
            DESTROYED.fetch_add(1, Ordering::Relaxed);
            capi::SUCCESS
        }

        let mut token = 0_u8;
        let ptr = std::ptr::from_mut(&mut token).cast::<c_void>();

        let before = DESTROYED.load(Ordering::Relaxed);
        {
            let guard = ScopedHandle::new(ptr, count_destroy, "non-null").unwrap();
            assert_eq!(guard.as_ptr(), ptr);
        }
        assert_eq!(DESTROYED.load(Ordering::Relaxed), before + 1);

        let transferred = ScopedHandle::new(ptr, count_destroy, "non-null")
            .unwrap()
            .into_raw();
        assert_eq!(transferred, ptr);
        assert_eq!(DESTROYED.load(Ordering::Relaxed), before + 1);

        let null_guard = ScopedHandle::from_nullable(ptr::null_mut(), count_destroy);
        assert!(null_guard.is_null());
        drop(null_guard);
        assert_eq!(DESTROYED.load(Ordering::Relaxed), before + 1);
    }

    mod mock_nixl {
        use std::ffi::{c_char, c_void};
        use std::sync::atomic::{AtomicI32, AtomicUsize, Ordering};
        use std::sync::{Arc, Mutex};

        use super::*;

        #[derive(Default)]
        pub(super) struct MockCounters {
            pub(super) get_local_md_calls: AtomicUsize,
            pub(super) register_calls: AtomicUsize,
            pub(super) deregister_calls: AtomicUsize,
            pub(super) create_req_calls: AtomicUsize,
            pub(super) post_req_calls: AtomicUsize,
            pub(super) poll_calls: AtomicUsize,
            pub(super) release_req_calls: AtomicUsize,
            pub(super) destroy_req_calls: AtomicUsize,
            pub(super) post_status: AtomicI32,
            pub(super) poll_status: AtomicI32,
            pub(super) recorded_dlists: Mutex<Vec<Vec<(usize, usize, u64)>>>,
        }

        pub(super) struct MockHandle {
            pub(super) counters: Arc<MockCounters>,
        }

        unsafe extern "C" fn stub_create_agent(_: *const c_char, _: *mut Handle) -> capi::Status {
            capi::SUCCESS
        }
        unsafe extern "C" fn stub_destroy_agent(handle: Handle) -> capi::Status {
            if !handle.is_null() {
                // SAFETY: allocated with `Box::into_raw` in `mock_agent`.
                drop(unsafe { Box::from_raw(handle.cast::<MockHandle>()) });
            }
            capi::SUCCESS
        }
        unsafe extern "C" fn stub_destroy_noop(_: Handle) -> capi::Status {
            capi::SUCCESS
        }
        unsafe extern "C" fn stub_get_local_md(
            agent: Handle,
            data: *mut *mut c_void,
            len: *mut usize,
        ) -> capi::Status {
            // SAFETY: `agent` is a live `MockHandle` created by `mock_agent`.
            let mock = unsafe { &*agent.cast::<MockHandle>() };
            let call = mock
                .counters
                .get_local_md_calls
                .fetch_add(1, Ordering::SeqCst)
                + 1;
            let payload = format!("mock-md-{call}");
            // SAFETY: allocated with `libc::malloc` so `CAlloc` frees it via `capi::free`.
            let buf = unsafe { libc::malloc(payload.len()) };
            assert!(!buf.is_null());
            // SAFETY: `buf` has `payload.len()` writable bytes.
            unsafe {
                ptr::copy_nonoverlapping(payload.as_ptr(), buf.cast::<u8>(), payload.len());
                *data = buf;
                *len = payload.len();
            }
            capi::SUCCESS
        }
        unsafe extern "C" fn stub_load_remote_md(
            _: Handle,
            _: *const c_void,
            _: usize,
            name: *mut *mut c_char,
        ) -> capi::Status {
            let peer = b"mock-peer\0";
            // SAFETY: allocated with `libc::malloc` so `CAlloc` frees it via `capi::free`.
            let buf = unsafe { libc::malloc(peer.len()) };
            assert!(!buf.is_null());
            // SAFETY: `buf` has `peer.len()` writable bytes.
            unsafe {
                ptr::copy_nonoverlapping(peer.as_ptr(), buf.cast::<u8>(), peer.len());
                *name = buf.cast::<c_char>();
            }
            capi::SUCCESS
        }
        unsafe extern "C" fn stub_invalidate_remote_md(
            _: Handle,
            _: *const c_char,
        ) -> capi::Status {
            capi::SUCCESS
        }
        unsafe extern "C" fn stub_get_plugin_params(
            _: Handle,
            _: *const c_char,
            _: *mut Handle,
            _: *mut Handle,
        ) -> capi::Status {
            capi::SUCCESS
        }
        unsafe extern "C" fn stub_params_add(
            _: Handle,
            _: *const c_char,
            _: *const c_char,
        ) -> capi::Status {
            capi::SUCCESS
        }
        unsafe extern "C" fn stub_create_backend(
            _: Handle,
            _: *const c_char,
            _: Handle,
            _: *mut Handle,
        ) -> capi::Status {
            capi::SUCCESS
        }
        unsafe extern "C" fn stub_create_reg_dlist(
            _: capi::MemType,
            out: *mut Handle,
        ) -> capi::Status {
            let boxed = Box::new(Vec::<(usize, usize, u64)>::new());
            // SAFETY: `out` is a valid non-null pointer passed by `with_registration_list`.
            unsafe { *out = Box::into_raw(boxed).cast::<c_void>() };
            capi::SUCCESS
        }
        unsafe extern "C" fn stub_destroy_dlist(handle: Handle) -> capi::Status {
            if !handle.is_null() {
                // SAFETY: allocated with `Box::into_raw` in `stub_create_*_dlist`.
                drop(unsafe { Box::from_raw(handle.cast::<Vec<(usize, usize, u64)>>()) });
            }
            capi::SUCCESS
        }
        unsafe extern "C" fn stub_reg_dlist_add_desc(
            list: Handle,
            addr: usize,
            len: usize,
            key: u64,
            _: *const c_void,
            _: usize,
        ) -> capi::Status {
            // SAFETY: `list` is a live `Vec` allocated by `stub_create_reg_dlist`.
            let vec = unsafe { &mut *list.cast::<Vec<(usize, usize, u64)>>() };
            vec.push((addr, len, key));
            capi::SUCCESS
        }
        unsafe extern "C" fn stub_register_mem(
            agent: Handle,
            _: Handle,
            _: Handle,
        ) -> capi::Status {
            // SAFETY: `agent` is a live `MockHandle`.
            let mock = unsafe { &*agent.cast::<MockHandle>() };
            mock.counters.register_calls.fetch_add(1, Ordering::SeqCst);
            capi::SUCCESS
        }
        unsafe extern "C" fn stub_deregister_mem(
            agent: Handle,
            _: Handle,
            _: Handle,
        ) -> capi::Status {
            // SAFETY: `agent` is a live `MockHandle`.
            let mock = unsafe { &*agent.cast::<MockHandle>() };
            mock.counters
                .deregister_calls
                .fetch_add(1, Ordering::SeqCst);
            capi::SUCCESS
        }
        unsafe extern "C" fn stub_create_xfer_dlist(
            _: capi::MemType,
            out: *mut Handle,
        ) -> capi::Status {
            let boxed = Box::new(Vec::<(usize, usize, u64)>::new());
            // SAFETY: `out` is a valid non-null pointer passed by `Descriptors::new`.
            unsafe { *out = Box::into_raw(boxed).cast::<c_void>() };
            capi::SUCCESS
        }
        unsafe extern "C" fn stub_xfer_dlist_add_desc(
            list: Handle,
            addr: usize,
            len: usize,
            key: u64,
        ) -> capi::Status {
            // SAFETY: `list` is a live `Vec` allocated by `stub_create_xfer_dlist`.
            let vec = unsafe { &mut *list.cast::<Vec<(usize, usize, u64)>>() };
            vec.push((addr, len, key));
            capi::SUCCESS
        }
        unsafe extern "C" fn stub_create_xfer_req(
            agent: Handle,
            _: capi::XferOp,
            local: Handle,
            remote: Handle,
            _: *const c_char,
            out: *mut Handle,
            _: Handle,
        ) -> capi::Status {
            // SAFETY: `agent` is a live `MockHandle` created by `mock_agent`.
            let mock = unsafe { &*agent.cast::<MockHandle>() };
            // SAFETY: `local` is a live `Vec` allocated by `stub_create_xfer_dlist`.
            let local_vec = unsafe { &*local.cast::<Vec<(usize, usize, u64)>>() };
            // SAFETY: `remote` is a live `Vec` allocated by `stub_create_xfer_dlist`.
            let remote_vec = unsafe { &*remote.cast::<Vec<(usize, usize, u64)>>() };
            assert_eq!(local_vec.len(), remote_vec.len());
            mock.counters
                .create_req_calls
                .fetch_add(1, Ordering::SeqCst);
            mock.counters
                .recorded_dlists
                .lock()
                .unwrap()
                .push(remote_vec.clone());
            let req = Box::new(Arc::clone(&mock.counters));
            // SAFETY: `out` is a valid non-null pointer passed by `Agent::post`.
            unsafe { *out = Box::into_raw(req).cast::<c_void>() };
            capi::SUCCESS
        }
        unsafe extern "C" fn stub_post_xfer_req(
            agent: Handle,
            _: Handle,
            _: Handle,
        ) -> capi::Status {
            // SAFETY: `agent` is a live `MockHandle`.
            let mock = unsafe { &*agent.cast::<MockHandle>() };
            mock.counters.post_req_calls.fetch_add(1, Ordering::SeqCst);
            mock.counters.post_status.load(Ordering::SeqCst)
        }
        unsafe extern "C" fn stub_get_xfer_status(agent: Handle, _: Handle) -> capi::Status {
            // SAFETY: `agent` is a live `MockHandle`.
            let mock = unsafe { &*agent.cast::<MockHandle>() };
            mock.counters.poll_calls.fetch_add(1, Ordering::SeqCst);
            mock.counters.poll_status.load(Ordering::SeqCst)
        }
        unsafe extern "C" fn stub_release_xfer_req(agent: Handle, _: Handle) -> capi::Status {
            // SAFETY: `agent` is a live `MockHandle`.
            let mock = unsafe { &*agent.cast::<MockHandle>() };
            mock.counters
                .release_req_calls
                .fetch_add(1, Ordering::SeqCst);
            capi::SUCCESS
        }
        unsafe extern "C" fn stub_destroy_xfer_req(req: Handle) -> capi::Status {
            if !req.is_null() {
                // SAFETY: allocated with `Box::into_raw` in `stub_create_xfer_req`.
                let counters = unsafe { Box::from_raw(req.cast::<Arc<MockCounters>>()) };
                counters.destroy_req_calls.fetch_add(1, Ordering::SeqCst);
            }
            capi::SUCCESS
        }

        static MOCK_API: Api = Api {
            create_agent: stub_create_agent,
            destroy_agent: stub_destroy_agent,
            get_local_md: stub_get_local_md,
            load_remote_md: stub_load_remote_md,
            invalidate_remote_md: stub_invalidate_remote_md,
            get_plugin_params: stub_get_plugin_params,
            destroy_mem_list: stub_destroy_noop,
            destroy_params: stub_destroy_noop,
            params_add: stub_params_add,
            create_backend: stub_create_backend,
            destroy_backend: stub_destroy_noop,
            create_reg_dlist: stub_create_reg_dlist,
            destroy_reg_dlist: stub_destroy_dlist,
            reg_dlist_add_desc: stub_reg_dlist_add_desc,
            register_mem: stub_register_mem,
            deregister_mem: stub_deregister_mem,
            create_xfer_dlist: stub_create_xfer_dlist,
            destroy_xfer_dlist: stub_destroy_dlist,
            xfer_dlist_add_desc: stub_xfer_dlist_add_desc,
            create_xfer_req: stub_create_xfer_req,
            post_xfer_req: stub_post_xfer_req,
            get_xfer_status: stub_get_xfer_status,
            release_xfer_req: stub_release_xfer_req,
            destroy_xfer_req: stub_destroy_xfer_req,
        };

        pub(super) fn mock_agent(
            post_status: capi::Status,
            poll_status: capi::Status,
        ) -> (Agent, Arc<MockCounters>) {
            let counters = Arc::new(MockCounters::default());
            counters.post_status.store(post_status, Ordering::SeqCst);
            counters.poll_status.store(poll_status, Ordering::SeqCst);
            let raw_agent = Box::into_raw(Box::new(MockHandle {
                counters: Arc::clone(&counters),
            }))
            .cast::<c_void>();
            let agent = Agent {
                shared: Arc::new(Shared {
                    api: &MOCK_API,
                    name: "mock-agent".to_owned(),
                    state: Mutex::new(State {
                        agent: raw_agent,
                        backend: ptr::null_mut(),
                        peers: HashSet::new(),
                    }),
                    cached_metadata: Mutex::new(None),
                    next_key: std::sync::atomic::AtomicU64::new(1),
                }),
            };
            (agent, counters)
        }
    }

    #[test]
    fn coalesce_copy_descs_merges_contiguous_same_key_and_preserves_boundaries() {
        let desc =
            |src_addr: u64, dst_addr: u64, len: usize, src_key: u64, dst_key: u64| CopyDesc {
                source: Region {
                    segment: super::super::Segment::Device,
                    address: src_addr,
                    len,
                    key: src_key,
                },
                destination: Region {
                    segment: super::super::Segment::Device,
                    address: dst_addr,
                    len,
                    key: dst_key,
                },
            };

        // 64 contiguous 4 KiB spans collapse to 1 descriptor; a gap, key change, or destination
        // jump starts a new descriptor.
        let mut input: Vec<CopyDesc> = (0..64)
            .map(|i| desc(0x10000 + i * 4096, 0x80000 + i * 4096, 4096, 1, 2))
            .collect();
        // Gap on source.
        input.push(desc(0x10000 + 65 * 4096, 0x80000 + 64 * 4096, 4096, 1, 2));
        // Different source key even though addresses are adjacent.
        input.push(desc(0x10000 + 66 * 4096, 0x80000 + 65 * 4096, 4096, 3, 2));
        // Contiguous with the key-3 entry.
        input.push(desc(0x10000 + 67 * 4096, 0x80000 + 66 * 4096, 4096, 3, 2));

        let (agent, counters) = mock_nixl::mock_agent(capi::SUCCESS, capi::SUCCESS);
        let transfer = agent.read("peer-1", &input).unwrap();
        assert!(transfer.complete);
        assert!(transfer.request.is_null());

        let recorded = counters.recorded_dlists.lock().unwrap();
        assert_eq!(recorded.len(), 1);
        assert_eq!(
            recorded[0],
            vec![
                (0x10000, 64 * 4096, 1),
                (0x10000 + 65 * 4096, 4096, 1),
                (0x10000 + 66 * 4096, 2 * 4096, 3),
            ]
        );

        // Validation errors are still enforced before coalescing.
        let bad_zero = [desc(0x1000, 0x2000, 0, 1, 2)];
        assert!(agent.read("peer-1", &bad_zero).is_err());
        let bad_mixed = [
            desc(0x1000, 0x2000, 4096, 1, 2),
            CopyDesc {
                source: Region {
                    segment: super::super::Segment::Host,
                    address: 0x2000,
                    len: 4096,
                    key: 1,
                },
                destination: Region {
                    segment: super::super::Segment::Device,
                    address: 0x3000,
                    len: 4096,
                    key: 2,
                },
            },
        ];
        assert!(agent.read("peer-1", &bad_mixed).is_err());
    }

    #[test]
    fn metadata_cache_hit_does_not_block_on_agent_state_mutex() {
        use std::sync::atomic::Ordering;

        let (agent, counters) = mock_nixl::mock_agent(capi::SUCCESS, capi::SUCCESS);
        let first = agent.metadata().unwrap();
        assert_eq!(first, b"mock-md-1");
        assert_eq!(counters.get_local_md_calls.load(Ordering::SeqCst), 1);

        // Hold the NIXL C API state mutex (simulating a long `register_mem` or `post_xfer_req`).
        // Concurrent `metadata()` cache hits must complete without waiting on `state`.
        let held = agent.shared.lock();
        let mut handles = Vec::new();
        for _ in 0..4 {
            let clone = agent.clone();
            handles.push(std::thread::spawn(move || clone.metadata().unwrap()));
        }
        for handle in handles {
            assert_eq!(handle.join().unwrap(), b"mock-md-1");
        }
        assert_eq!(counters.get_local_md_calls.load(Ordering::SeqCst), 1);
        drop(held);

        // Registering storage invalidates the cache so the next `metadata()` exports afresh.
        let region = Region {
            segment: super::super::Segment::Host,
            address: 0x4000,
            len: 4096,
            key: 7,
        };
        // SAFETY: synthetic mock API never dereferences `region.address`.
        let reg = unsafe { agent.register(region, Access::ReadWrite) }.unwrap();
        assert_eq!(agent.metadata().unwrap(), b"mock-md-2");
        assert_eq!(counters.get_local_md_calls.load(Ordering::SeqCst), 2);
        drop(reg);
        assert_eq!(counters.deregister_calls.load(Ordering::SeqCst), 1);
        assert_eq!(agent.metadata().unwrap(), b"mock-md-3");
    }

    #[test]
    fn completed_transfers_release_inside_post_and_poll_so_drop_acquires_no_lock() {
        use std::sync::atomic::Ordering;

        let span = [CopyDesc {
            source: Region {
                segment: super::super::Segment::Host,
                address: 0x1000,
                len: 4096,
                key: 1,
            },
            destination: Region {
                segment: super::super::Segment::Host,
                address: 0x2000,
                len: 4096,
                key: 2,
            },
        }];

        // Case 1: synchronous completion inside `post_xfer_req`.
        let (sync_agent, sync_counters) = mock_nixl::mock_agent(capi::SUCCESS, capi::SUCCESS);
        let mut sync_xfer = sync_agent.read("peer", &span).unwrap();
        assert_eq!(sync_counters.release_req_calls.load(Ordering::SeqCst), 1);
        assert_eq!(sync_counters.destroy_req_calls.load(Ordering::SeqCst), 1);
        // Dropping while `state` is held proves `Drop` takes zero locks.
        let held = sync_agent.shared.lock();
        sync_xfer
            .wait(
                Instant::now() + Duration::from_secs(60),
                Duration::from_secs(1),
            )
            .unwrap();
        drop(sync_xfer);
        drop(held);

        // Case 2: async completion observed via `poll()`.
        let (async_agent, async_counters) = mock_nixl::mock_agent(capi::IN_PROG, capi::IN_PROG);
        let mut async_xfer = async_agent.read("peer", &span).unwrap();
        assert_eq!(async_counters.release_req_calls.load(Ordering::SeqCst), 0);
        assert!(!async_xfer.poll().unwrap());
        async_counters
            .poll_status
            .store(capi::SUCCESS, Ordering::SeqCst);
        assert!(async_xfer.poll().unwrap());
        assert_eq!(async_counters.release_req_calls.load(Ordering::SeqCst), 1);
        assert_eq!(async_counters.destroy_req_calls.load(Ordering::SeqCst), 1);
        // Dropping while `state` is held proves `Drop` takes zero locks after poll completion.
        let held = async_agent.shared.lock();
        drop(async_xfer);
        drop(held);
    }

    #[test]
    fn transfer_wait_handles_concurrent_lock_contention_without_starving() {
        use std::sync::atomic::Ordering;

        let (agent, counters) = mock_nixl::mock_agent(capi::IN_PROG, capi::IN_PROG);
        let span = [CopyDesc {
            source: Region {
                segment: super::super::Segment::Device,
                address: 0x1000,
                len: 4096,
                key: 1,
            },
            destination: Region {
                segment: super::super::Segment::Device,
                address: 0x2000,
                len: 4096,
                key: 2,
            },
        }];
        let mut xfer = agent.read("peer", &span).unwrap();

        // Hold the agent lock briefly while `Transfer::wait` begins polling via `try_poll`,
        // then mark the transfer complete and release the lock.
        let holder_agent = agent.clone();
        let holder_counters = Arc::clone(&counters);
        let holder = std::thread::spawn(move || {
            let _guard = holder_agent.shared.lock();
            std::thread::sleep(Duration::from_millis(5));
            holder_counters
                .poll_status
                .store(capi::SUCCESS, Ordering::SeqCst);
        });
        std::thread::sleep(Duration::from_millis(1));
        let started = Instant::now();
        xfer.wait(started, Duration::from_secs(2)).unwrap();
        holder.join().unwrap();
        assert!(started.elapsed() < Duration::from_secs(1));
        assert_eq!(counters.release_req_calls.load(Ordering::SeqCst), 1);
        assert_eq!(counters.destroy_req_calls.load(Ordering::SeqCst), 1);

        // Concurrent 8-thread stress test combining posts, waits, and cached metadata reads.
        counters.post_status.store(capi::IN_PROG, Ordering::SeqCst);
        counters.poll_status.store(capi::SUCCESS, Ordering::SeqCst);
        let _ = agent.metadata().unwrap();
        let mut workers = Vec::new();
        for tid in 0..8usize {
            let a = agent.clone();
            workers.push(std::thread::spawn(move || {
                for iter in 0..32usize {
                    let base = ((tid * 64 + iter) * 4096) as u64;
                    let batch = [
                        CopyDesc {
                            source: Region {
                                segment: super::super::Segment::Device,
                                address: base,
                                len: 4096,
                                key: 1,
                            },
                            destination: Region {
                                segment: super::super::Segment::Device,
                                address: base + 0x1000_0000,
                                len: 4096,
                                key: 2,
                            },
                        },
                        CopyDesc {
                            source: Region {
                                segment: super::super::Segment::Device,
                                address: base + 4096,
                                len: 4096,
                                key: 1,
                            },
                            destination: Region {
                                segment: super::super::Segment::Device,
                                address: base + 0x1000_0000 + 4096,
                                len: 4096,
                                key: 2,
                            },
                        },
                    ];
                    let mut t = a.read("peer", &batch).unwrap();
                    t.wait(Instant::now(), Duration::from_secs(2)).unwrap();
                    assert_eq!(a.metadata().unwrap(), b"mock-md-1");
                }
            }));
        }
        for worker in workers {
            worker.join().unwrap();
        }
        assert_eq!(counters.create_req_calls.load(Ordering::SeqCst), 1 + 8 * 32);
        assert_eq!(
            counters.release_req_calls.load(Ordering::SeqCst),
            1 + 8 * 32
        );
        assert_eq!(
            counters.destroy_req_calls.load(Ordering::SeqCst),
            1 + 8 * 32
        );
    }
}
