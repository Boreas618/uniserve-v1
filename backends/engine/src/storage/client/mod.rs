//! The engine's client of its host's Storage Server: one
//! [`StorageClient`] per connection, the head's of the epoch or a rank's.
//!
//! **The head.** The engine's main process is the head of its epoch on the host's Storage Server
//! ([`storage::Role::Head`], [`StorageClient::connect_head`]). Over that connection it opens the
//! epoch's session with the deployment's buffer pool (`Open`, the architecture documentation) and
//! closes it once its workers have stopped (`Close`), and it states what only the head knows: a
//! segment of a device region its ranks created ([`StorageClient::grant`]), one they are about to
//! release ([`StorageClient::withdraw`]), and where a rank of another host keeps its part of a
//! region's units ([`StorageClient::place_remote`]).
//!
//! The response to `Open` carries one queue pair per scheduler: the engine's end of each is mapped
//! here and passed to its scheduler, whose submissions and completions travel in it with no system
//! call. The same queue pair holds the registers of its scheduler's groups: each group's
//! `completed` word, which the group's workers write through a mapping of their own
//! ([`StorageClient::completed_registers`]), and the capacity words the buffer pool writes.
//!
//! **A rank.** Everything a rank would lose by exiting, and that costs time or memory to rebuild,
//! is storage the host's Storage Server retains: the weights, which every process that maps them
//! shares read-only, and the exclusive storages of the rank's scope (the cache planes, the memory
//! of a buffer pool region). Each rank of the engine speaks to the same server on a connection of
//! its own ([`storage::Role::Worker`], [`StorageClient::connect_rank`]), which the
//! [`StorageLaunch`] names. The owners of exclusive storage take it through the client
//! ([`crate::storage::exclusive::ExclusiveStorage`]), the weight store publishes and maps weights through it
//! ([`WeightStore`](crate::storage::weights::WeightStore)), and the rank's share of its GPU's quota
//! is stated and read through it. Over it the rank also states where its part of a device region's
//! units lies ([`StorageClient::place`]) and takes its part of a host region
//! ([`StorageClient::host_part`]).
//!
//! ## A region's storage across processes and epochs
//!
//! A cache plane's storage is keyed by its region's memory and what fixes its shape: a segment's
//! part by the segment the region's segment table names (the epoch that created it and its
//! ordinal), and a storage that is not split into segments by the epoch of the table's first
//! segment ([`crate::storage::exclusive::ExclusiveConfig::epoch`]). Every epoch that names the region, a standby and a
//! restarted engine of the same scope map the same storages, writable, each as a standby of them
//! that is never promoted to their writer (`Mode::Standby`): the buffer pool, not a writer, keeps
//! the blocks they write apart, so nothing of the cache is copied or passed on between them, and
//! a new claim of the deployment fences every process that maps them. The server creates each
//! storage ([`Client::allocate`]) and the rank maps the descriptor it grants.
//!
//! A rank makes no Storage Server call while it serves: only at startup, when the segments of
//! its planes are given back or created again, and at its orderly close.

mod accounting;
mod exclusive;
mod rpc;
mod session;
#[cfg(test)]
mod tests;
mod transport;

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex, RwLock, Weak};

use anyhow::Context as _;
use platform::private::StorageAccounting;
use platform::runtime::DeviceRuntime;
use platform::{Background, DeviceId};
use proto::request::StandbyStorage;
use serde::{Deserialize, Serialize};
use service::lock;
use storage::protocol::{Request, Response, Sharing, UnitRun};
use storage::runtime::{Open, Opened};
use storage::{Claim, Client, Key, Location, Quota, Role, Scope, StorageTag, TensorRecord};

pub(crate) use accounting::{AccountingGuard, ReclaimGpuInfo, RoomMaker};
use accounting::{DeltaLedger, DeviceAccounting, SanitizerAccounting, ServingAccounting};
#[cfg(test)]
pub(in crate::storage) use rpc::available_device_room_from_quotas;
use transport::{FullDuplex, PendingResponse, unexpected_response};

use crate::error::{Error, Result};
use crate::process::control::host::CancelSignal;
use crate::storage::allocation::Storage;
use crate::storage::capacity::{CapacityPlanner, CoResidentPredecessor, ProcessFootprint};
use crate::storage::exclusive::{CachePlaneRun, SegmentPart};
use crate::storage::pool::local_copy::DeviceBufferRegistry;

/// In-flight `Request::LocalCopyDone` RPC submitted asynchronously over the multiplexed head
/// transport; calling [`Self::wait`] collects the Storage Server's acknowledgment.
pub(crate) struct PendingLocalCopyDone {
    pending: PendingResponse,
}

impl PendingLocalCopyDone {
    /// Awaits the Storage Server's `Response::LocalCopyNoted` acknowledgment.
    pub(crate) fn wait(self) -> Result<()> {
        match self
            .pending
            .wait()
            .map_err(|error| storage_error("reporting local copy completion", error))?
            .0
        {
            Response::LocalCopyNoted => Ok(()),
            other => Err(storage_error(
                "reporting local copy completion",
                unexpected_response("local_copy_done", &other),
            )),
        }
    }
}

/// Explicit host-level execution context passed into [`StorageClient`] and its owned storage
/// objects at construction time so the storage layer never reads thread-local process-control
/// state.
#[derive(Clone, Default)]
pub struct StorageContext {
    pub(crate) runtime: Option<Arc<dyn DeviceRuntime>>,
    pub(crate) device_buffers: Option<Arc<DeviceBufferRegistry>>,
    pub(crate) cancel: Option<Arc<CancelSignal>>,
}

impl StorageContext {
    /// Constructs a storage context carrying explicit host runtime, device buffer registry, and
    /// epoch cancellation handles.
    pub(crate) fn new(
        runtime: Option<Arc<dyn DeviceRuntime>>,
        device_buffers: Option<Arc<DeviceBufferRegistry>>,
        cancel: Option<Arc<CancelSignal>>,
    ) -> Self {
        Self {
            runtime,
            device_buffers,
            cancel,
        }
    }
}

/// The Storage Server a rank retains its storage at, and its deployment's claim there: what a
/// rank's connection is made from ([`StorageClient::connect_rank`]).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StorageLaunch {
    /// The Unix socket of the worker's host's Storage Server.
    pub socket: String,
    /// The deployment the worker's scope belongs to: the served model name.
    pub deployment: String,
    /// The token of the claim the head holds at that server, which the
    /// worker states so that the server knows it belongs to the current
    /// head.
    pub claim: [u8; 16],
    /// Where an engine on another host reaches the server (`host:port`), for
    /// page requests; `None` on the engine's host, or when the server accepts
    /// no other host.
    pub tcp: Option<String>,
    /// Where processes of this host reach the deployment's Storage Servers
    /// on its other nodes (`host:port`), each of which may hold the storage
    /// of the deployment's other epochs: the weights a rank receives from
    /// another host. Empty for a deployment of one node.
    pub peers: Vec<String>,
    /// The epoch the worker belongs to: the exclusive storages it creates
    /// are its epoch's, and it retains what it uses in its epoch.
    pub epoch: u64,
    /// Whether the worker stands by for the worker of its scope: it maps
    /// the exclusive storages that worker holds without taking write
    /// access, warms up on scratch units, parks with the storages read-only
    /// and serves once promoted.
    pub standby: bool,
    /// How the worker, parked as a standby, keeps the device storage of its
    /// graph pools and scratch (`worker_config.standby_storage`).
    pub standby_storage: StandbyStorage,
}

/// A deployment's limit of a GPU of `total` bytes: `fraction` of the whole of it
/// (`mem_fraction_static`), rounded down, as the Storage Server's quota states it.
pub fn quota_limit(total: u64, fraction: f64) -> u64 {
    (total as f64 * fraction) as u64
}

/// A full-duplex multiplexed connection to the host's Storage Server (module documentation): the
/// head's of the epoch, with the session it opened with the deployment's buffer pool, or a rank's,
/// with what the rank retains there and its share of each GPU's quota.
///
/// Cloning shares the same underlying full-duplex connection (dedicated reader and writer threads
/// over one socket). Every RPC takes `&self` and holds no mutex across network I/O, so concurrent
/// callers (`LocalCopyDone`, `Grant`, `Withdraw`, `Usage`, `Reclaimed`, rank allocations) and
/// unsolicited server events (`Event::Reclaim`, `Event::LiftReclaim`, `Event::LocalCopy`) never
/// contend or invert locks.
#[derive(Clone)]
pub struct StorageClient {
    inner: Arc<StorageClientInner>,
}

struct StorageClientInner {
    /// The deployment the connection belongs to.
    deployment: String,
    /// The rank's scope, which keys and retains its storage; `None` on the head's connection,
    /// which retains nothing of a scope.
    scope: Option<Scope>,
    /// The epoch the connection belongs to, which retains what a rank uses and keys the
    /// storages of no segmented region.
    epoch: u64,
    /// Full-duplex multiplexed transport (dedicated reader & writer threads over one socket).
    transport: FullDuplex,
    /// Fast in-memory rank bookkeeping (GPU UUID cache, taken/retained keys, local segment buffer
    /// registrations); NEVER held across any Storage Server RPC or CUDA VMM operation.
    local: Mutex<LocalState>,
    /// The layout the head opened the session with and the buffer pool's response to it; `None`
    /// on a rank's connection and until the head opens the session. NEVER held across any RPC.
    session: RwLock<Option<(Open, Opened)>>,
    /// Socket and worker role used to open a dedicated measurement-window connection for
    /// `platform::private` (`WindowBegin`/`WindowEnd`/`RequestReclaim`) with its own server-side
    /// `WindowOwner` identity.
    window_launch: Option<(PathBuf, Role)>,
    /// Resident host [`DeviceRuntime`] providing pooled VMM slabs and local peer device discovery;
    /// `None` for standalone engines outside a hosted `Process`.
    runtime: Option<Arc<dyn DeviceRuntime>>,
    /// Host-owned registry of live in-process device buffers for zero-IPC P2P copies across
    /// co-resident epochs.
    buffers: Arc<DeviceBufferRegistry>,
    /// Epoch cancellation signal propagated into owned segmented storages, extents, and buffer
    /// drains so waits unwind promptly on shutdown without reading thread-local state.
    cancel: Option<Arc<CancelSignal>>,
    /// Single-owner per-device [`SanitizerAccounting`] handles registered by this client so
    /// explicit `reserve_sanitizer` calls route over the exact same Storage Server connection
    /// (`WindowOwner`) as private VMM deltas and `MeasuredWindow` settlements.
    sanitizer_accounting: Mutex<BTreeMap<DeviceId, Weak<SanitizerAccounting>>>,
    /// Monotonic version clock serializing dual-arena session-count observations
    /// (`dual_region_states_versioned`) so concurrent RPC callers cannot stamp an older session
    /// count with a newer mirror version.
    dual_sessions_seq: Mutex<u64>,
    /// Count of out-of-lock deferred segment key releases currently executing `cuMemUnmap`,
    /// `cuMemRelease`, and `Request::Retain`. Retained segment restores/imports wait until this
    /// reaches zero so newly published part keys never collide with still-retiring keys.
    in_flight_releases: (Mutex<usize>, Condvar),
}

/// RAII guard tracking one in-flight deferred segment release on [`StorageClientInner`].
pub(super) struct InFlightReleaseGuard {
    inner: Arc<StorageClientInner>,
}

impl InFlightReleaseGuard {
    pub(super) fn enter(client: &StorageClient) -> Self {
        let mut count = lock(&client.inner.in_flight_releases.0);
        *count += 1;
        Self {
            inner: Arc::clone(&client.inner),
        }
    }
}

impl Drop for InFlightReleaseGuard {
    fn drop(&mut self) {
        let mut count = lock(&self.inner.in_flight_releases.0);
        *count = count.saturating_sub(1);
        if *count == 0 {
            self.inner.in_flight_releases.1.notify_all();
        }
    }
}

/// Fast local bookkeeping held beside the full-duplex transport; NEVER locked across RPCs.
struct LocalState {
    /// The GPU UUID of each device the rank addressed, by ordinal.
    gpus: BTreeMap<i32, [u8; 16]>,
    /// The exclusive storages the rank took and maps.
    taken: BTreeSet<Key>,
    /// All keys retained by this rank's `(scope, epoch)` at the Storage Server when
    /// `retained_synced` is true, allowing `release_keys` to send `retain` directly without a
    /// full-server `list()` round trip.
    retained: BTreeSet<Key>,
    retained_synced: bool,
    /// Locations outside the rank's own whose copies it retains: another GPU of the host whose
    /// retained weights the rank's derivations read ([`StorageClient::record_retained_at`]).
    elsewhere: BTreeSet<Location>,
    /// Live segmented [`Storage`] weak handles keyed by base VA so `restore_many` and
    /// `import_existing_segments` can attach `DeviceBufferRegistry` registrations directly to the
    /// owning `Storage` (and detach them cleanly on client drop) without extending storage
    /// lifetime past `Arena::drop`.
    storages: HashMap<u64, Weak<Storage>>,
}

impl Drop for LocalState {
    fn drop(&mut self) {
        for storage in self.storages.values().filter_map(Weak::upgrade) {
            storage.unregister_all_buffers();
        }
    }
}

impl LocalState {
    /// Where the rank's retained storage lies: the GPUs it addressed, host storage, and the
    /// other locations whose copies it retains.
    fn locations(&self) -> Vec<Location> {
        let mut locations: Vec<Location> = self
            .gpus
            .values()
            .map(|gpu| Location::Device { gpu: *gpu })
            .chain(std::iter::once(Location::Host { numa_node: None }))
            .collect();
        for location in &self.elsewhere {
            if !locations.contains(location) {
                locations.push(*location);
            }
        }
        locations
    }
}

impl StorageClient {
    /// Connects to the Storage Server at `socket` as the head of `epoch` of `deployment`: the
    /// main process of the engine its daemon started at launch `generation`
    /// (`EngineArgs::engine`), whose ranks state the same generation. The generation names the
    /// engine's session among those of its epoch (a standby's beside the serving engine's).
    /// The head states `claim`, the token of the claim its daemon holds at that server
    /// ([`StorageLaunch::claim`]): the server opens the engine's session only under the
    /// deployment's current claim.
    ///
    /// # Errors
    ///
    /// When the server cannot be reached or refuses the head.
    pub fn connect_head(
        socket: &Path,
        deployment: &str,
        epoch: u64,
        generation: u64,
        claim: [u8; 16],
        context: StorageContext,
    ) -> anyhow::Result<Self> {
        let role = Role::Head {
            deployment: deployment.to_owned(),
            epoch,
            generation,
            claim: Some(Claim(claim)),
        };
        let client = Client::connect(socket, role).with_context(|| {
            format!(
                "connecting to the Storage Server at {} as the head of epoch {epoch}",
                socket.display()
            )
        })?;

        Self::over(
            client,
            deployment.to_owned(),
            None,
            epoch,
            None,
            true,
            context,
        )
        .context("starting full-duplex Storage Server head transport")
    }

    /// Connects as rank `rank` of worker group `group`, started by the group's launch
    /// `generation`, to the server `launch` names.
    ///
    /// # Errors
    ///
    /// When the server cannot be reached or refuses the rank.
    pub fn connect_rank(
        launch: &StorageLaunch,
        group: &str,
        rank: u32,
        generation: u64,
        context: StorageContext,
    ) -> Result<Arc<Self>> {
        let scope = Scope {
            deployment: launch.deployment.clone(),
            group: group.to_owned(),
            rank,
        };
        let role = Role::Worker {
            scope: scope.clone(),
            generation,
            claim: Claim(launch.claim),
            epoch: launch.epoch,
        };
        let socket = PathBuf::from(&launch.socket);
        let client = Client::connect(&socket, role.clone())
            .map_err(|error| storage_error("connecting to the storage server", error))?;

        let client = Arc::new(
            Self::over(
                client,
                launch.deployment.clone(),
                Some(scope),
                launch.epoch,
                Some((socket, role)),
                false,
                context,
            )
            .map_err(|error| storage_error("starting full-duplex storage transport", error))?,
        );
        // Rank worker connections carry potentially blocking allocation RPCs (`Allocate` /
        // `AllocateBatch`). Link the epoch's `CancelSignal` via a weak handle so epoch shutdown
        // aborts parked Storage Server RPCs and closes the rank socket immediately without
        // extending client lifetime or affecting the head session's orderly `CloseSession`.
        if let Some(cancel) = client.cancel() {
            let weak = Arc::downgrade(&client.inner);
            cancel.on_cancel(move || {
                if let Some(inner) = weak.upgrade() {
                    inner.transport.abort();
                }
            });
        }
        Ok(client)
    }

    /// The client over `client`, a connection of `deployment` in `epoch`, of the rank of `scope`
    /// or, without one, of the head.
    fn over(
        client: Client,
        deployment: String,
        scope: Option<Scope>,
        epoch: u64,
        window_launch: Option<(PathBuf, Role)>,
        buffer_events: bool,
        context: StorageContext,
    ) -> storage::Result<Self> {
        let transport = FullDuplex::from_client(client, buffer_events)?;
        let buffers = context
            .device_buffers
            .unwrap_or_else(|| Arc::new(DeviceBufferRegistry::new()));
        Ok(Self {
            inner: Arc::new(StorageClientInner {
                deployment,
                scope,
                epoch,
                transport,
                local: Mutex::new(LocalState {
                    gpus: BTreeMap::new(),
                    taken: BTreeSet::new(),
                    retained: BTreeSet::new(),
                    retained_synced: false,
                    elsewhere: BTreeSet::new(),
                    storages: HashMap::new(),
                }),
                session: RwLock::new(None),
                window_launch,
                runtime: context.runtime,
                buffers,
                cancel: context.cancel,
                sanitizer_accounting: Mutex::new(BTreeMap::new()),
                dual_sessions_seq: Mutex::new(0),
                in_flight_releases: (Mutex::new(0), Condvar::new()),
            }),
        })
    }

    /// Returns the resident [`DeviceRuntime`] bound to this client at construction, if any.
    pub(crate) fn runtime(&self) -> Option<&Arc<dyn DeviceRuntime>> {
        self.inner.runtime.as_ref()
    }

    /// Returns the epoch [`CancelSignal`] bound to this client at construction, if any.
    pub(crate) fn cancel(&self) -> Option<&Arc<CancelSignal>> {
        self.inner.cancel.as_ref()
    }

    /// Aborts this client's full-duplex Storage Server transport immediately so any in-flight
    /// blocking RPC wakes with `Interrupted` and the Storage Server cancels parked allocations.
    pub(crate) fn abort_transport(&self) {
        self.inner.transport.abort();
    }

    /// Whether this client's transport was aborted for epoch cancellation/shutdown.
    pub(crate) fn is_aborted(&self) -> bool {
        self.inner.transport.is_aborted()
    }

    /// Waits for any in-flight deferred segment key releases on this client to finish `cuMemRelease`
    /// and `Request::Retain` before re-creating or re-importing retained segment keys.
    pub(super) fn wait_in_flight_releases(&self) {
        let (lock_count, cvar) = &self.inner.in_flight_releases;
        let mut count = lock(lock_count);
        while *count > 0 {
            count = cvar
                .wait(count)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
    }

    /// Returns the host-owned [`DeviceBufferRegistry`] shared by all co-resident epochs bound to
    /// this client's `hlse engine` host (or a client-local registry outside a host).
    pub(crate) fn device_buffers(&self) -> &Arc<DeviceBufferRegistry> {
        &self.inner.buffers
    }

    /// Registers the active isolated [`platform::private::PrivateScope`]'s sanitizer accounting
    /// backend on `device`, which books every allocation and measured growth at its exact size
    /// against the GPU's room, asking `room` for what a refused raise lacks ([`RoomMaker`]).
    pub(crate) fn register_sanitizer_device(
        self: &Arc<Self>,
        device: DeviceId,
        room: Option<RoomMaker>,
    ) -> Result<Option<AccountingGuard>> {
        let Some((socket, role)) = self.inner.window_launch.clone() else {
            return Ok(None);
        };
        let gpu = self.gpu(device)?;
        let total = device.total_memory()?;
        let mut installed: Option<Arc<SanitizerAccounting>> = None;
        let guard = platform::private::register_if_unregistered(device, || {
            let dedicated = Client::connect(&socket, role)
                .and_then(|c| FullDuplex::from_client(c, false))
                .map_err(|error| platform::Error::InvalidArgument(error.to_string()))?;
            let backend = Arc::new(SanitizerAccounting::new(
                gpu,
                total,
                dedicated,
                room.clone(),
            ));
            installed = Some(Arc::clone(&backend));
            Ok(backend as Arc<dyn StorageAccounting>)
        })?;
        Ok(guard.and_then(|guard| {
            installed.map(|backend| {
                lock(&self.inner.sanitizer_accounting).insert(device, Arc::downgrade(&backend));
                AccountingGuard::sanitizer(guard, backend)
            })
        }))
    }

    /// Returns the active single-owner [`SanitizerAccounting`] backend for `device`, if any.
    fn sanitizer_accounting(&self, device: DeviceId) -> Option<Arc<SanitizerAccounting>> {
        let mut table = lock(&self.inner.sanitizer_accounting);
        let entry = table.get(&device).and_then(Weak::upgrade);
        if entry.is_none() {
            table.remove(&device);
        }
        entry
    }

    #[cfg(test)]
    fn bind_sanitizer_accounting_for_test(
        &self,
        device: DeviceId,
        backend: &Arc<SanitizerAccounting>,
    ) {
        lock(&self.inner.sanitizer_accounting).insert(device, Arc::downgrade(backend));
    }

    /// Registers `device` with `platform::private` for a serving rank of this client's epoch, so
    /// every private VMM allocation pre-books against the Storage Server before `cuMemCreate` and
    /// every [`platform::private::MeasuredWindow`] serializes through a dedicated Storage Server
    /// connection without deadlocking on `self.state`.
    ///
    /// The private storage the epoch's threads create in its serving private scope is booked on
    /// this client's connection under the epoch itself. The process's driver memory and the
    /// default scope's private storage are booked once per OS process and device through the
    /// per-device [`DeviceAccounting`] (one entry per distinct epoch on `device`), so a retiring
    /// slot zeroes only what it held for the process without tearing down accounting for surviving
    /// slots. Returns `Ok(None)` if another rank of the same epoch already registered `device`.
    pub(crate) fn register_private_device(
        self: &Arc<Self>,
        background: &Background,
        device: DeviceId,
        tag: StorageTag,
    ) -> Result<Option<AccountingGuard>> {
        let Some((socket, role)) = self.inner.window_launch.clone() else {
            return Ok(None);
        };
        let gpu = self.gpu(device)?;
        let total = device.total_memory()?;
        let this = Arc::clone(self);

        let hub = DeviceAccounting::for_device(device);
        if lock(&hub.slots)
            .iter()
            .any(|(_, epoch, _)| *epoch == self.inner.epoch)
        {
            return Ok(None);
        }
        let dedicated = Client::connect(&socket, role)
            .and_then(|c| FullDuplex::from_client(c, false))
            .map_err(|error| storage_error("connecting dedicated accounting client", error))?;
        let backend = Arc::new(ServingAccounting {
            this,
            tag,
            gpu,
            total,
            client: dedicated,
            ledger: Mutex::new(DeltaLedger::default()),
            raising: Mutex::new(()),
            scope: platform::private::current_scope(),
        });
        Ok(hub.register_slot(background, self.inner.epoch, backend)?)
    }

    /// Records the process's CUDA primary-context baseline on `device` once on first startup so
    /// subsequent co-resident epochs in the same OS process do not subtract the shared primary
    /// context when estimating retiring predecessor bytes.
    pub(crate) fn record_baseline_process(&self, device: DeviceId, bytes: u64) {
        DeviceAccounting::for_device(device).record_baseline_process(bytes);
    }

    /// Returns the retiring same-process predecessor driver bytes snapshotted when this client's
    /// epoch superseded an active older epoch on `device`, or zero otherwise.
    pub(crate) fn co_resident_predecessor_bytes(&self, device: DeviceId) -> CoResidentPredecessor {
        DeviceAccounting::for_device(device).co_resident_predecessor(self.inner.epoch)
    }

    /// Submits a `Request::LocalCopyDone` RPC onto the full-duplex writer without waiting for the
    /// Storage Server's acknowledgment so burst completions pipeline without round-trip stalls.
    pub(crate) fn submit_local_copy_done(
        &self,
        number: u64,
        ok: bool,
        fallback: bool,
    ) -> Result<PendingLocalCopyDone> {
        let pending = self
            .inner
            .transport
            .submit(&Request::LocalCopyDone {
                number,
                ok,
                fallback,
            })
            .map_err(|error| storage_error("reporting local copy completion", error))?;
        Ok(PendingLocalCopyDone { pending })
    }

    /// Advertises whether this local engine head currently runs an active [`Event::LocalCopy`]
    /// watcher loop (`Request::SetLocalCopy`).
    pub(crate) fn set_local_copy(&self, enabled: bool) -> Result<()> {
        match self
            .inner
            .transport
            .request(&Request::SetLocalCopy { enabled })
            .map_err(|error| storage_error("setting local copy subscription", error))?
            .0
        {
            Response::LocalCopyNoted => Ok(()),
            other => Err(storage_error(
                "setting local copy subscription",
                unexpected_response("set_local_copy", &other),
            )),
        }
    }

    /// The group name of this rank's scope, when this is a rank connection.
    pub(crate) fn scope_group(&self) -> Option<String> {
        self.inner.scope.as_ref().map(|scope| scope.group.clone())
    }

    /// The rank ordinal of this rank's scope, when this is a rank connection.
    pub(crate) fn scope_rank(&self) -> Option<u32> {
        self.inner.scope.as_ref().map(|scope| scope.rank)
    }

    /// Whether this connection carries `expected` as its rank scope.
    pub fn has_scope(&self, expected: &Scope) -> bool {
        self.inner.scope.as_ref() == Some(expected)
    }

    /// Builds a [`CapacityPlanner`] for this rank's scope and epoch under `quota`.
    pub(crate) fn capacity_planner(
        &self,
        quota: &Quota,
        kept: u64,
        local: ProcessFootprint,
        free: u64,
    ) -> Result<CapacityPlanner> {
        let scope = self.rank_scope()?;
        CapacityPlanner::from_quota(quota, scope, self.inner.epoch, kept, local, free)
    }

    /// The scope of the rank whose connection this is, which keys what it retains.
    ///
    /// # Errors
    ///
    /// [`Error::Invalid`] on the head's connection, which retains nothing of a scope.
    fn rank_scope(&self) -> Result<&Scope> {
        self.inner.scope.as_ref().ok_or_else(|| {
            Error::Invalid("the head's connection retains no storage of a rank".to_owned())
        })
    }

    /// The connection's epoch.
    pub fn epoch(&self) -> u64 {
        self.inner.epoch
    }

    /// The deployment the connection belongs to.
    pub fn deployment(&self) -> &str {
        &self.inner.deployment
    }
}

/// Converts a slice of [`CachePlaneRun`]s to [`UnitRun`]s, each carrying the device UUID
/// that holds its storage as the location. What a rank places at its own server
/// ([`StorageClient::place`]) and a peer's rank has the scheduler node place for it
/// ([`StorageClient::place_remote`]).
pub(crate) fn unit_runs(runs: impl AsRef<[CachePlaneRun]>) -> Vec<UnitRun> {
    runs.as_ref()
        .iter()
        .map(|run| UnitRun {
            field: run.field.clone(),
            key: run.key,
            location: Location::Device { gpu: run.gpu },
            first: run.first,
            count: run.count,
            offset: run.offset,
            bytes: run.bytes,
        })
        .collect()
}

/// The record of the one-dimensional byte tensor of `bytes` bytes at byte `offset` of the first
/// storage a `put` names (the caller sets [`TensorRecord::storage`] for another). The server
/// never interprets a tensor's bytes, so every storage this crate publishes is stated as bytes;
/// its owner knows what they hold.
pub(in crate::storage) fn byte_tensor(
    key: Key,
    name: String,
    offset: u64,
    bytes: u64,
    access: Sharing,
) -> TensorRecord {
    TensorRecord {
        key,
        name,
        storage: 0,
        offset,
        bytes,
        dtype: "uint8".into(),
        shape: vec![bytes],
        strides: vec![1],
        access,
    }
}

/// The name a part of a segmented storage is retained under.
fn segment_name(name: &str, part: &SegmentPart) -> String {
    format!("{name}#{}/{}", part.column, part.segment.ordinal)
}

/// The storage a retained tensor named `name` belongs to: the segmented storage of a part
/// ([`segment_name`]), or the whole storage of that name.
fn storage_of(name: &str) -> &str {
    name.split_once('#').map_or(name, |(storage, _)| storage)
}

/// A Storage Server failure while the rank was doing `what`.
fn storage_error(what: &str, error: storage::Error) -> Error {
    Error::transport_source(what, error)
}
