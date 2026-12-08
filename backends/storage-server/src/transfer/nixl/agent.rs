//! A NIXL agent with the UCX backend, and the READs it posts.

use std::collections::HashSet;
use std::ffi::{CStr, CString, c_void};
use std::ptr;
use std::sync::{Arc, Mutex, MutexGuard};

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
    /// Monotonic registration key counter scoped to this agent instance.
    next_key: std::sync::atomic::AtomicU64,
}

/// The handles every call takes the lock of.
struct State {
    agent: Handle,
    backend: Handle,
    /// The peers whose metadata is loaded, forgotten before the agent ends.
    peers: HashSet<String>,
    /// Cached serialized output of `get_local_md`, invalidated on any registration or
    /// deregistration so repeated exposures over stable KV pools skip re-serializing all keys.
    cached_metadata: Option<Vec<u8>>,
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
                    cached_metadata: None,
                }),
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
        let mut state = self.shared.lock();
        if let Some(cached) = &state.cached_metadata {
            return Ok(cached.clone());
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
        state.cached_metadata = Some(metadata.clone());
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

        // NIXL's local list is this agent's storage, its remote list the peer's: a READ's
        // destinations and sources, a WRITE's sources and destinations.
        let api = self.shared.api;
        let destinations = Descriptors::new(api, destination_kind.kind())?;
        let sources = Descriptors::new(api, source_kind.kind())?;
        for span in spans {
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
        // From here the request is released when the transfer drops.
        let mut transfer = Transfer {
            shared: Arc::clone(&self.shared),
            request,
            complete: false,
        };
        // SAFETY: a live agent and the request created above.
        let posted = unsafe { (api.post_xfer_req)(state.agent, request, ptr::null_mut()) };
        drop(state);
        match posted {
            capi::SUCCESS => transfer.complete = true,
            capi::IN_PROG => {}
            status => {
                return Err(Error::Nixl {
                    call: match op {
                        Op::Read => "posting a READ",
                        Op::Write => "posting a WRITE",
                    },
                    status,
                });
            }
        }
        Ok(transfer)
    }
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
    fn lock(&self) -> MutexGuard<'_, State> {
        ::service::lock(&self.state)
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

        let mut state = self.lock();
        state.cached_metadata = None;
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

impl Transfer {
    /// Whether every byte of the transfer has arrived. Each call drives the
    /// backend's progress.
    ///
    /// # Errors
    ///
    /// Fails when the transfer failed, for example because the peer
    /// disconnected; the destination bytes are then unspecified.
    pub(crate) fn poll(&mut self) -> Result<bool> {
        if !self.complete {
            let state = self.shared.lock();
            // SAFETY: a live agent and the request it created.
            let status = unsafe { (self.shared.api.get_xfer_status)(state.agent, self.request) };
            match status {
                capi::SUCCESS => self.complete = true,
                capi::IN_PROG => {}
                status => {
                    return Err(Error::Nixl {
                        call: "reading a transfer's status",
                        status,
                    });
                }
            }
        }
        Ok(self.complete)
    }

    /// Waits until every byte of the transfer has arrived, as the host observes it: until
    /// `expected`, when the transfer's bytes are due at its path's rate, and then until its
    /// status reports it complete, bounded by `timeout` past `expected`.
    ///
    /// NIXL 1.5.1's C API offers no blocking wait for a transfer and no descriptor that becomes
    /// readable when one completes: its status call ([`Transfer::poll`]) is the only observation,
    /// so the wait polls with bounded exponential backoff (`crate::timer::poll_until`) from the
    /// moment the bytes are due.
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
        crate::timer::wait_poll(expected, timeout, || self.poll())
    }
}

impl Drop for Transfer {
    fn drop(&mut self) {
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
}
