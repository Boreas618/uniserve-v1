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
//! ([`ExclusiveStorage`]), the weight store publishes and maps weights through it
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
//! segment ([`ExclusiveConfig::epoch`]). Every epoch that names the region, a standby and a
//! restarted engine of the same scope map the same storages, writable, each as a standby of them
//! that is never promoted to their writer (`Mode::Standby`): the buffer pool, not a writer, keeps
//! the blocks they write apart, so nothing of the cache is copied or passed on between them, and
//! a new claim of the deployment fences every process that maps them. The server creates each
//! storage ([`Client::allocate`]) and the rank maps the descriptor it grants.
//!
//! A rank makes no Storage Server call while it serves: only at startup, when the segments of
//! its planes are given back or created again, and at its orderly close.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::os::fd::OwnedFd;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak};

use anyhow::{Context as _, bail};
use platform::private::{AccountingGuard, StorageAccounting};
use platform::{DeviceId, Protection};
use proto::request::StandbyStorage;
use serde::{Deserialize, Serialize};
use service::lock;
use storage::protocol::{ErrorKind, Sharing, TensorListing, Tensors, UnitRun};
use storage::runtime::{GroupId, HostAttachment, Medium, Open, Opened, Segments};
use storage::{
    Claim, Client, HostStorage, Key, Location, Mode, QueuePair, Quota, Role, Scope, Segment,
    StorageRecord, StorageTag, TensorRecord,
};

use crate::error::{Error, Result};
use crate::storage::allocation::Storage;
use crate::storage::capacity::CapacityPlanner;
use crate::storage::exclusive::{
    CachePlaneRun, ExclusiveConfig, ExclusiveStorage, SegmentPart, SegmentedConfig,
};
use crate::storage::pool::local_copy::{LiveDeviceBuffer, host_buffers};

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

/// A connection to the host's Storage Server (module documentation): the head's of the epoch,
/// with the session it opened with the deployment's buffer pool, or a rank's, with what the rank
/// retains there and its share of each GPU's quota.
///
/// One client serves every owner of a rank, behind one lock, so two owners' requests never
/// interleave on the connection. The head's session changes only through `&mut self`.
pub struct StorageClient {
    /// The deployment the connection belongs to.
    deployment: String,
    /// The rank's scope, which keys and retains its storage; `None` on the head's connection,
    /// which retains nothing of a scope.
    scope: Option<Scope>,
    /// The epoch the connection belongs to, which retains what a rank uses and keys the
    /// storages of no segmented region.
    epoch: u64,
    state: Mutex<State>,
    /// The layout the head opened the session with and the buffer pool's response to it; `None`
    /// on a rank's connection and until the head opens the session.
    session: Option<(Open, Opened)>,
    /// Socket and worker role used to open a dedicated measurement-window connection for
    /// `platform::private` (`WindowBegin`/`WindowEnd`/`RequestReclaim`) without contending on
    /// `self.state`.
    window_launch: Option<(PathBuf, Role)>,
}

/// Per-GPU Storage Server reclaim context read in one `usage(vec![gpu])` round-trip.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct ReclaimGpuInfo {
    /// Calibrated host-link transfer rate (`bytes/s`) reported by the Storage Server for `gpu`.
    pub host_link_bytes_per_second: Option<u64>,
    /// [`Segment`]s on `gpu` currently held by more than one epoch (`epochs.len() > 1`).
    /// Releasing a shared segment from one epoch frees 0 physical GPU bytes in the ledger.
    pub shared_cache_segments: BTreeSet<Segment>,
    /// Whether another epoch of this deployment currently holds any GPU reservation on `gpu`.
    pub has_other_epoch: bool,
}

/// Dedicated Storage Server connection implementing [`StorageAccounting`] for a serving rank's GPU.
///
/// Separate from [`StorageClient::state`] so `WindowEnd` never blocks behind another thread's
/// raising `Reserve`/`Allocate` on the main rank connection (which the Storage Server holds until
/// `WindowEnd` exits the GPU's exclusive measurement window).
struct ServingAccounting {
    this: Arc<StorageClient>,
    tag: StorageTag,
    gpu: [u8; 16],
    total: u64,
    client: Mutex<Client>,
}

impl ServingAccounting {
    /// Zeroes this slot's process-owned reservations on BOTH its main rank connection (`this`:
    /// `StorageTag::Private` / any fallback `Process`) and its dedicated measurement-window
    /// connection (`client`: `StorageTag::Process`) before either socket closes, so
    /// `StorageServer::DisconnectProc` records `0` `lost` bytes on both connections.
    fn clear_reservations(&self) {
        let _ = lock(&self.this.state).client.reserve(
            self.gpu,
            self.total,
            None,
            vec![(StorageTag::Process, 0), (self.tag, 0)],
        );
        let _ =
            lock(&self.client).reserve(self.gpu, self.total, None, vec![(StorageTag::Process, 0)]);
    }

    /// Re-books the live process's `StorageTag::Private` onto this surviving slot's main rank
    /// connection (`this`) and routes `StorageTag::Process` strictly through its dedicated window
    /// connection (`WindowBegin`/`WindowEnd`) so `StorageTag::Process` never leaves a stale peak
    /// on the main rank connection that would mask later `settle_process` reductions.
    fn sync_survivor(&self, device: DeviceId) {
        let private = platform::private::reserved_bytes(device);
        let _ = lock(&self.this.state).client.reserve(
            self.gpu,
            self.total,
            None,
            vec![(self.tag, private)],
        );
        let process = platform::private::process_bytes(device);
        if let Ok(window) = platform::private::MeasuredWindow::enter(
            device,
            platform::private::StorageTag::Process,
            process,
        ) {
            let _ = window.settle_total(process);
        }
    }
}

impl StorageAccounting for ServingAccounting {
    fn charge(&self, device: DeviceId, bytes: u64) -> platform::Result<()> {
        self.this
            .reserve_tag(device, self.total, self.tag, bytes)
            .map_err(|error| platform::Error::InvalidArgument(error.to_string()))
    }

    fn begin_window(&self, _device: DeviceId) -> platform::Result<()> {
        lock(&self.client)
            .window_begin(self.gpu)
            .map_err(|error| platform::Error::InvalidArgument(error.to_string()))
    }

    fn end_window(&self, _device: DeviceId, tag: StorageTag, bytes: u64) -> platform::Result<()> {
        lock(&self.client)
            .window_end(self.gpu, self.total, tag, bytes)
            .map(|_| ())
            .map_err(|error| platform::Error::InvalidArgument(error.to_string()))
    }

    fn reclaim(&self, _device: DeviceId, bytes: u64) -> platform::Result<bool> {
        match lock(&self.client).request_reclaim(self.gpu, bytes) {
            Ok(freed) => Ok(freed > 0),
            Err(storage::Error::Server {
                kind: ErrorKind::Quota,
                ..
            }) => Ok(false),
            Err(error) => Err(platform::Error::InvalidArgument(error.to_string())),
        }
    }
}

/// Process-wide per-device multiplexer keeping `platform::private` accounting live across
/// overlapping `EpochSlot`s inside one `hlse engine` host.
///
/// When an earlier epoch slot shuts down while a successor slot is still serving on `device`:
/// 1. the retiring slot zeroes its own `StorageTag::Process` and `StorageTag::Private` entries at
///    the Storage Server before its worker socket closes so `DisconnectProc` leaves `0` bytes in
///    `lost` and immediately releases that retiring epoch's `ProcessQuota`;
/// 2. the hub transfers active `StorageAccounting` ownership to the surviving slot and re-books
///    current process/private bytes onto the surviving slot's `StorageClient`;
/// 3. `platform::private`'s underlying `AccountingGuard` drops only when the last slot on `device`
///    exits.
///
/// `window_holder` pins the exact slot backend that called [`StorageAccounting::begin_window`] so
/// the paired [`StorageAccounting::end_window`] always routes to the same Storage Server
/// `WindowOwner` even if a sibling slot registers or exits while the window is open.
struct DeviceAccountingHub<B: StorageAccounting = ServingAccounting> {
    device: DeviceId,
    slots: Mutex<Vec<(u64, u64, Arc<B>)>>,
    window_holder: Mutex<Option<Arc<B>>>,
    platform_guard: Mutex<Option<AccountingGuard>>,
}

impl DeviceAccountingHub<ServingAccounting> {
    fn for_device(device: DeviceId) -> Arc<Self> {
        static HUBS: OnceLock<Mutex<BTreeMap<i32, Arc<DeviceAccountingHub>>>> = OnceLock::new();
        let map = HUBS.get_or_init(|| Mutex::new(BTreeMap::new()));
        let mut guard = lock(map);
        Arc::clone(guard.entry(device.0).or_insert_with(|| {
            Arc::new(Self {
                device,
                slots: Mutex::new(Vec::new()),
                window_holder: Mutex::new(None),
                platform_guard: Mutex::new(None),
            })
        }))
    }
}

impl<B: StorageAccounting> DeviceAccountingHub<B> {
    fn active(&self) -> platform::Result<Arc<B>> {
        lock(&self.slots)
            .last()
            .map(|(_, _, backend)| Arc::clone(backend))
            .ok_or_else(|| {
                platform::Error::InvalidArgument(format!(
                    "no active epoch slot accounting registered for {}",
                    self.device
                ))
            })
    }
}

impl<B: StorageAccounting> StorageAccounting for DeviceAccountingHub<B> {
    fn charge(&self, device: DeviceId, bytes: u64) -> platform::Result<()> {
        self.active()?.charge(device, bytes)
    }

    fn begin_window(&self, device: DeviceId) -> platform::Result<()> {
        let slot = self.active()?;
        slot.begin_window(device)?;
        *lock(&self.window_holder) = Some(slot);
        Ok(())
    }

    fn end_window(&self, device: DeviceId, tag: StorageTag, bytes: u64) -> platform::Result<()> {
        let slot = match lock(&self.window_holder).take() {
            Some(slot) => slot,
            None => self.active()?,
        };
        slot.end_window(device, tag, bytes)
    }

    fn reclaim(&self, device: DeviceId, bytes: u64) -> platform::Result<bool> {
        self.active()?.reclaim(device, bytes)
    }
}

static NEXT_ACCOUNTING_TOKEN: AtomicU64 = AtomicU64::new(1);

/// RAII accounting registration for one rank of one `EpochSlot` (or a standalone sanitizer child).
pub(crate) struct SlotAccountingGuard(SlotAccountingKind);

enum SlotAccountingKind {
    /// Standalone non-MPS sanitizer process directly owning `platform::private::AccountingGuard`.
    Standalone { _guard: AccountingGuard },
    /// Co-resident serving `EpochSlot` registered in [`DeviceAccountingHub`].
    Multiplexed {
        hub: Arc<DeviceAccountingHub>,
        token: u64,
    },
}

impl Drop for SlotAccountingGuard {
    fn drop(&mut self) {
        let SlotAccountingKind::Multiplexed { hub, token } = &self.0 else {
            return;
        };
        // Flush deferred CUDA unmaps (`GraphPool`, `VirtualRange`, `PhysicalAllocation`) before
        // detaching this slot so its `GraphPool` zeroing, `PrivateReservation` drops, and
        // `created_bytes` decrements complete before we sample `reserved_bytes` for the survivor.
        let _ = platform::reclaim::flush();
        let (removed, survivor) = {
            // Wait for any active in-process `MeasuredWindow` on `hub.device` to complete before
            // detaching the retiring slot, then release the local window lock prior to RPCs.
            let _window = platform::private::lock_device_window(hub.device);
            let mut slots = lock(&hub.slots);
            let removed = slots
                .iter()
                .position(|(t, _, _)| *t == *token)
                .map(|idx| slots.remove(idx).2);
            let survivor = slots.last().map(|(_, _, b)| Arc::clone(b));
            (removed, survivor)
        };
        // Zero the retiring slot's process/private reservations on BOTH its main and dedicated
        // window connections BEFORE they disconnect so `StorageServer::DisconnectProc` records `0`
        // `lost` bytes and immediately deducts that retiring session's `ProcessQuota`.
        if let Some(retiring) = removed {
            retiring.clear_reservations();
        }
        if let Some(survivor) = survivor {
            // Re-book live `Private` on the surviving slot's main connection and `Process`
            // strictly through the dedicated window connection so later `settle_process` calls
            // can lower `Item::Process` without hitting a stale peak on the main connection.
            survivor.sync_survivor(hub.device);
        } else {
            // Last slot on this device exited: release the underlying `platform::private` hook.
            drop(lock(&hub.platform_guard).take());
        }
    }
}

/// Dedicated Storage Server connection for a shadow sandbox worker's GPU, combining both private
/// VMM allocations (`charge`) and driver-measured context/module bytes (`end_window`) into the
/// single [`StorageTag::Sanitizer`] reservation (outside deployment quota, bounded by whole-GPU
/// room).
struct ShadowAccounting {
    gpu: [u8; 16],
    total: u64,
    private_bytes: AtomicU64,
    driver_bytes: AtomicU64,
    client: Mutex<Client>,
}

impl StorageAccounting for ShadowAccounting {
    fn charge(&self, _device: DeviceId, bytes: u64) -> platform::Result<()> {
        self.private_bytes.store(bytes, Ordering::Release);
        let total_shadow = bytes.saturating_add(self.driver_bytes.load(Ordering::Acquire));
        lock(&self.client)
            .reserve(
                self.gpu,
                self.total,
                None,
                vec![(StorageTag::Sanitizer, total_shadow)],
            )
            .map(|_| ())
            .map_err(|error| platform::Error::InvalidArgument(error.to_string()))
    }

    fn begin_window(&self, _device: DeviceId) -> platform::Result<()> {
        lock(&self.client)
            .window_begin(self.gpu)
            .map_err(|error| platform::Error::InvalidArgument(error.to_string()))
    }

    fn end_window(&self, _device: DeviceId, _tag: StorageTag, bytes: u64) -> platform::Result<()> {
        self.driver_bytes.store(bytes, Ordering::Release);
        let total_shadow = bytes.saturating_add(self.private_bytes.load(Ordering::Acquire));
        lock(&self.client)
            .window_end(self.gpu, self.total, StorageTag::Sanitizer, total_shadow)
            .map(|_| ())
            .map_err(|error| platform::Error::InvalidArgument(error.to_string()))
    }

    fn reclaim(&self, _device: DeviceId, bytes: u64) -> platform::Result<bool> {
        match lock(&self.client).request_reclaim(self.gpu, bytes) {
            Ok(freed) => Ok(freed > 0),
            Err(storage::Error::Server {
                kind: ErrorKind::Quota,
                ..
            }) => Ok(false),
            Err(error) => Err(platform::Error::InvalidArgument(error.to_string())),
        }
    }
}

/// What the connection holds between requests.
struct State {
    client: Client,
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
    /// `import_existing_segments` can pin keepalives in [`host_buffers()`] without extending
    /// storage lifetime past `Arena::drop`.
    storages: HashMap<u64, Weak<Storage>>,
    /// Registrations placed by this rank in [`host_buffers()`] for in-process zero-IPC P2P copies,
    /// automatically unregistered on segment give-back or client drop.
    buffer_tokens: HashMap<(Key, [u8; 16]), u64>,
}

impl Drop for State {
    fn drop(&mut self) {
        let registry = host_buffers();
        for ((key, gpu), token) in self.buffer_tokens.drain() {
            registry.unregister(key, gpu, token);
        }
    }
}

impl State {
    /// The UUID of `device`, which retained keys and records name.
    fn gpu(&mut self, device: DeviceId) -> Result<[u8; 16]> {
        if let Some(uuid) = self.gpus.get(&device.0) {
            return Ok(*uuid);
        }

        let uuid = device.uuid()?.0;
        self.gpus.insert(device.0, uuid);
        Ok(uuid)
    }

    /// Where the rank's retained storage lies: the GPUs it addressed, host storage, and the
    /// other locations whose copies it retains. A key has a copy at each location that holds it,
    /// so the rank retains and releases the copies at its locations and leaves other ranks'
    /// copies to them. A restatement of what the rank retains ([`Client::retain`]) holds the
    /// listed copies at these locations and releases every other tensor of the rank's scope, so
    /// a location left out would release the copies there the rank still reads.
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

        Ok(Self::over(client, deployment.to_owned(), None, epoch, None))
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

        Ok(Arc::new(Self::over(
            client,
            launch.deployment.clone(),
            Some(scope),
            launch.epoch,
            Some((socket, role)),
        )))
    }

    /// The client over `client`, a connection of `deployment` in `epoch`, of the rank of `scope`
    /// or, without one, of the head.
    fn over(
        client: Client,
        deployment: String,
        scope: Option<Scope>,
        epoch: u64,
        window_launch: Option<(PathBuf, Role)>,
    ) -> Self {
        Self {
            deployment,
            scope,
            epoch,
            state: Mutex::new(State {
                client,
                gpus: BTreeMap::new(),
                taken: BTreeSet::new(),
                retained: BTreeSet::new(),
                retained_synced: false,
                elsewhere: BTreeSet::new(),
                storages: HashMap::new(),
                buffer_tokens: HashMap::new(),
            }),
            session: None,
            window_launch,
        }
    }

    /// Registers `device` with `platform::private` so every private VMM allocation
    /// (`StorageTag::Private` or `StorageTag::Sanitizer`) pre-books against the Storage Server
    /// before `cuMemCreate` and every [`platform::private::MeasuredWindow`] serializes through a
    /// dedicated Storage Server connection without deadlocking on `self.state`.
    ///
    /// Serving ranks register into the per-device [`DeviceAccountingHub`] (one entry per distinct
    /// epoch on `device`) so co-resident `EpochSlot`s seamlessly share `platform::private` and a
    /// retiring slot cleanly zeroes its own `ProcessQuota` without tearing down accounting for
    /// surviving slots. Returns `Ok(None)` if another rank of the same epoch already registered
    /// `device`.
    pub(crate) fn register_private_device(
        self: &Arc<Self>,
        device: DeviceId,
        tag: StorageTag,
    ) -> Result<Option<SlotAccountingGuard>> {
        let Some((socket, role)) = self.window_launch.clone() else {
            return Ok(None);
        };
        let gpu = self.gpu(device)?;
        let total = device.total_memory()?;
        let this = Arc::clone(self);

        if tag == StorageTag::Sanitizer {
            let guard = platform::private::register_if_unregistered(device, move || {
                let dedicated = Client::connect(&socket, role)
                    .map_err(|error| platform::Error::InvalidArgument(error.to_string()))?;
                Ok(Arc::new(ShadowAccounting {
                    gpu,
                    total,
                    private_bytes: AtomicU64::new(0),
                    driver_bytes: AtomicU64::new(0),
                    client: Mutex::new(dedicated),
                }) as Arc<dyn StorageAccounting>)
            })?;
            return Ok(guard.map(|guard| {
                SlotAccountingGuard(SlotAccountingKind::Standalone { _guard: guard })
            }));
        }

        let hub = DeviceAccountingHub::for_device(device);
        if lock(&hub.slots)
            .iter()
            .any(|(_, epoch, _)| *epoch == self.epoch)
        {
            return Ok(None);
        }
        let dedicated = Client::connect(&socket, role)
            .map_err(|error| storage_error("connecting dedicated accounting client", error))?;
        let backend = Arc::new(ServingAccounting {
            this,
            tag,
            gpu,
            total,
            client: Mutex::new(dedicated),
        });
        let token = NEXT_ACCOUNTING_TOKEN.fetch_add(1, Ordering::Relaxed);
        {
            let mut slots = lock(&hub.slots);
            if slots.iter().any(|(_, epoch, _)| *epoch == self.epoch) {
                return Ok(None);
            }
            slots.push((token, self.epoch, backend));
        }
        {
            let mut platform_guard = lock(&hub.platform_guard);
            if platform_guard.is_none() {
                let hub_backend: Arc<dyn StorageAccounting> =
                    Arc::clone(&hub) as Arc<dyn StorageAccounting>;
                match platform::private::register(device, hub_backend) {
                    Ok(guard) => *platform_guard = Some(guard),
                    Err(error) => {
                        lock(&hub.slots).retain(|(t, _, _)| *t != token);
                        return Err(error.into());
                    }
                }
            }
        }
        Ok(Some(SlotAccountingGuard(SlotAccountingKind::Multiplexed {
            hub,
            token,
        })))
    }

    /// Reports completion (or Transfer Server fallback) of a same-PID [`Event::LocalCopy`] task
    /// delegated to this engine head (`storage::Client::local_copy_done`).
    pub(crate) fn local_copy_done(&self, number: u64, ok: bool, fallback: bool) -> Result<()> {
        let mut state = lock(&self.state);
        state
            .client
            .local_copy_done(number, ok, fallback)
            .map_err(|error| storage_error("reporting local copy completion", error))
    }

    /// Registers a mapped KV segment part in the process-wide [`host_buffers()`] address table so
    /// sibling co-resident epochs inside this `hlse engine` host can resolve same-PID `LocalCopy`
    /// spans without IPC handle export/import.
    #[expect(
        clippy::too_many_arguments,
        reason = "segment registration maps storage identity, device, VA range, and writability"
    )]
    fn register_segment_buffer(
        state: &mut State,
        key: Key,
        gpu: [u8; 16],
        device: DeviceId,
        storage: &Arc<Storage>,
        part_offset: u64,
        part_len: u64,
        dual_ro: bool,
    ) {
        if part_len == 0 {
            return;
        }
        let read_ptr = storage.address().saturating_add(part_offset);
        let write_ptr = if dual_ro {
            storage
                .write_lease_at(part_offset, part_len)
                .ok()
                .map(|lease| {
                    #[expect(
                        clippy::disallowed_methods,
                        reason = "base-private CopyEngine destination for in-process LocalCopy; \
                                  never exposed to ops tensors or package handles"
                    )]
                    // SAFETY: `LiveDeviceBuffer` holds `Arc::clone(storage)` as its keepalive, so
                    // the base-private VA stays reserved and valid while the registry entry lives.
                    unsafe {
                        lease.launch_address()
                    }
                })
        } else {
            None
        };
        let registry = host_buffers();
        if let Some(prev) = state.buffer_tokens.remove(&(key, gpu)) {
            registry.unregister(key, gpu, prev);
        }
        let keepalive: Arc<dyn std::any::Any + Send + Sync> =
            Arc::clone(storage) as Arc<dyn std::any::Any + Send + Sync>;
        let token = registry.register_raw(
            key,
            LiveDeviceBuffer::new(device, gpu, read_ptr, write_ptr, part_len, keepalive),
        );
        state.buffer_tokens.insert((key, gpu), token);
    }

    /// Updates a single process-owned ledger tag without changing the deployment's quota limit.
    fn reserve_tag(&self, device: DeviceId, total: u64, tag: StorageTag, bytes: u64) -> Result<()> {
        let mut state = lock(&self.state);
        let gpu = state.gpu(device)?;
        state
            .client
            .reserve(gpu, total, None, vec![(tag, bytes)])
            .map_err(|error| match error {
                storage::Error::Server {
                    kind: ErrorKind::Quota,
                    message,
                } => Error::Unsupported(format!(
                    "the {} storage on {device} does not fit its quota: {message}",
                    tag.name()
                )),
                error => storage_error("reserving private device storage", error),
            })?;
        Ok(())
    }

    /// The rank's scope, which its epoch's quota reservations name; `None` on the head's
    /// connection.
    /// The group name of this rank's scope, when this is a rank connection.
    pub(crate) fn scope_group(&self) -> Option<String> {
        self.scope.as_ref().map(|scope| scope.group.clone())
    }

    /// The rank ordinal of this rank's scope, when this is a rank connection.
    pub(crate) fn scope_rank(&self) -> Option<u32> {
        self.scope.as_ref().map(|scope| scope.rank)
    }

    /// Whether this connection carries `expected` as its rank scope.
    pub fn has_scope(&self, expected: &Scope) -> bool {
        self.scope.as_ref() == Some(expected)
    }

    /// Builds a [`CapacityPlanner`] for this rank's scope and epoch under `quota`.
    pub(crate) fn capacity_planner(
        &self,
        quota: &Quota,
        kept: u64,
        process: u64,
        free: u64,
    ) -> Result<CapacityPlanner> {
        let scope = self.rank_scope()?;
        CapacityPlanner::from_quota(quota, scope, self.epoch, kept, process, free)
    }

    /// The scope of the rank whose connection this is, which keys what it retains.
    ///
    /// # Errors
    ///
    /// [`Error::Invalid`] on the head's connection, which retains nothing of a scope.
    fn rank_scope(&self) -> Result<&Scope> {
        self.scope.as_ref().ok_or_else(|| {
            Error::Invalid("the head's connection retains no storage of a rank".to_owned())
        })
    }

    /// The connection's epoch.
    pub fn epoch(&self) -> u64 {
        self.epoch
    }

    /// The deployment the connection belongs to.
    pub fn deployment(&self) -> &str {
        &self.deployment
    }

    /// Makes one request on the connection, as the rank doing `what`.
    ///
    /// # Errors
    ///
    /// The server's refusal or the connection's failure, stated with `what`.
    pub fn call<T>(
        &self,
        what: &str,
        request: impl FnOnce(&mut Client) -> storage::Result<T>,
    ) -> Result<T> {
        request(&mut lock(&self.state).client).map_err(|error| storage_error(what, error))
    }

    /// Sends `request` on the Storage Server connection, returning `Ok(Err(message))` when the
    /// server refuses for quota (`ErrorKind::Quota`) and `Err(_)` for transport or other errors.
    pub(crate) fn call_within_quota<T>(
        &self,
        what: &str,
        request: impl FnOnce(&mut Client) -> storage::Result<T>,
    ) -> Result<std::result::Result<T, String>> {
        match request(&mut lock(&self.state).client) {
            Ok(value) => Ok(Ok(value)),
            Err(storage::Error::Server {
                kind: ErrorKind::Quota,
                message,
            }) => Ok(Err(message)),
            Err(error) => Err(storage_error(what, error)),
        }
    }

    /// The UUID of `device`, which the keys and records of its storage name.
    pub(super) fn gpu(&self, device: DeviceId) -> Result<[u8; 16]> {
        lock(&self.state).gpu(device)
    }

    /// Records keys retained at the Storage Server by callers using [`Self::call`] (such as
    /// `WeightStore`), keeping the local retention set complete so [`Self::release_keys`] avoids
    /// full-server `list()` round trips.
    pub(crate) fn record_retained(&self, keys: impl IntoIterator<Item = Key>) {
        lock(&self.state).retained.extend(keys);
    }

    /// [`Self::record_retained`] for copies at `location`, which may lie outside the rank's own
    /// locations (another GPU of the host): every later restatement of what the rank retains
    /// names that location, so it keeps those copies until the rank releases them.
    pub(crate) fn record_retained_at(
        &self,
        keys: impl IntoIterator<Item = Key>,
        location: Location,
    ) {
        let mut state = lock(&self.state);
        state.retained.extend(keys);
        state.elsewhere.insert(location);
    }

    /// Ends the epoch's retention of `keys` at the rank's locations, as the rank doing `doing`.
    pub(super) fn end_retention(&self, keys: &BTreeSet<Key>, doing: &str) -> Result<()> {
        self.release_keys(&mut lock(&self.state), keys, doing)
    }

    /// The key of an exclusive storage of the rank: the digest of its scope, the epoch of its
    /// region's memory (the rank's own for a storage of no segmented region), its name, its
    /// length and its GPU. It covers the storage's shape only, so every epoch that names the
    /// region, and a restart of the epoch, maps the storage again whatever else changed.
    fn exclusive_key(&self, config: &ExclusiveConfig<'_>, gpu: &[u8; 16]) -> Result<Key> {
        Ok(storage::key::exclusive(
            self.rank_scope()?,
            config.name,
            config.bytes as u64,
            gpu,
            config.epoch.unwrap_or(self.epoch),
        ))
    }

    /// The key of one part of a segmented storage, as the exclusive storage
    /// `{name}#{column}/{ordinal}` of the part's length that the segment's epoch created.
    fn part_key(&self, name: &str, part: &SegmentPart, gpu: &[u8; 16]) -> Result<Key> {
        Ok(storage::key::exclusive(
            self.rank_scope()?,
            &segment_name(name, part),
            part.length as u64,
            gpu,
            part.segment.epoch,
        ))
    }

    /// The scope's retained device bytes on `device`, which NVML attributes to no process: the
    /// bytes of the storages the rank uses (its weights and the exclusive storages it took), and
    /// the bytes of the exclusive storages a predecessor left that the rank has not taken.
    ///
    /// The owners take the second again, or release them when their shape changed, before
    /// allocating storage of their own, so a rank sizing its memory counts the first as its
    /// own and the second as free.
    pub(crate) fn scope_bytes(&self, device: DeviceId) -> Result<(u64, u64)> {
        let scope = self.rank_scope()?;
        let mut state = lock(&self.state);
        let gpu = state.gpu(device)?;
        let listing = state
            .client
            .list()
            .map_err(|error| storage_error("listing the storage server", error))?;

        let total: u64 = listing
            .device_bytes
            .iter()
            .filter(|entry| {
                entry.gpu == Some(gpu) && entry.scope == *scope && entry.epoch == self.epoch
            })
            .map(|entry| entry.bytes)
            .sum();

        let untaken =
            untaken_device_bytes(&listing, scope, self.epoch, gpu, &state.taken).min(total);

        Ok((total.saturating_sub(untaken), untaken))
    }

    /// Releases the exclusive storages a predecessor left that no owner of this rank took and
    /// that `taking` does not take now, of the owner `owner` alone when it names one. An owner
    /// that allocates new storage calls this first: [`Self::scope_bytes`] counted those storages
    /// as free, and an owner whose shape changed, or that this rank does not have, leaves them to
    /// no one.
    ///
    /// `owner` is the name of a segmented storage that creates parts ([`Self::segmented`]): it
    /// releases what its own predecessor left under other keys, a part or the whole storage of
    /// its name, and leaves every other storage to its owner. The rank takes its segmented
    /// storages one after another (every field's values): one that
    /// creates a part must not release the parts of one taken after it, which that one would
    /// then create anew, losing what they held. `None` releases every untaken storage, as the
    /// whole storages a cache takes before its segmented ones do ([`Self::exclusive`]).
    fn release_untaken(
        &self,
        state: &mut State,
        taking: &BTreeSet<Key>,
        owner: Option<&str>,
    ) -> Result<()> {
        let listing = state
            .client
            .list()
            .map_err(|error| storage_error("listing the storage server", error))?;

        let mut keep = Vec::new();
        let mut untaken = 0;
        for tensor in listing.tensors.iter().filter(|tensor| self.retains(tensor)) {
            if tensor.access == Sharing::Private
                && owner.is_none_or(|owner| storage_of(&tensor.name) == owner)
                && !state.taken.contains(&tensor.key)
                && !taking.contains(&tensor.key)
            {
                untaken += 1;
            } else {
                keep.push(tensor.key);
            }
        }

        if untaken > 0 {
            let at = state.locations();
            state
                .client
                .retain(keep.clone(), at)
                .map_err(|error| storage_error("releasing untaken storages", error))?;
            tracing::info!(
                released = untaken,
                "released exclusive storages no owner takes again"
            );
        }
        state.retained = keep.into_iter().collect();
        state.retained_synced = true;
        Ok(())
    }

    /// The Storage Server's half of taking the segmented storage of `config`, whose parts are
    /// retained under `keys` in their order: only the parts whose `create` is set (the segments
    /// the buffer pool's table grants, or that a fresh start is about to grant) are requested from
    /// the server as `Mode::Standby`. Parts with `create == false` stay unmapped, and any leftover
    /// retained storages of `config.name` in this epoch outside the taken set (such as orphan
    /// segments left by a process killed mid-grow before `grant` or mid-release after `withdraw`)
    /// are released so a relaunch opens cleanly and later grows do not collide with stale keys.
    fn take_parts(
        &self,
        state: &mut State,
        config: &SegmentedConfig<'_>,
        keys: &[Option<Key>],
    ) -> Result<(Tensors, Vec<OwnedFd>)> {
        let retained_count = keys
            .iter()
            .zip(config.parts)
            .filter(|(key, part)| key.is_some() && part.is_retained())
            .count();
        let wanted: Vec<Key> = keys
            .iter()
            .zip(config.parts)
            .filter_map(|(key, part)| {
                (part.is_retained() && part.create)
                    .then_some(*key)
                    .flatten()
            })
            .collect();
        let has_ungranted = wanted.len() < retained_count;
        let (got, descriptors) = if wanted.is_empty() {
            (
                Tensors {
                    tensors: Vec::new(),
                    storages: Vec::new(),
                    missing: Vec::new(),
                },
                Vec::new(),
            )
        } else {
            state
                .client
                .get(wanted, Mode::Standby, Vec::new())
                .map_err(|error| storage_error("taking a segmented storage", error))?
        };

        if (!got.missing.is_empty() || has_ungranted) && retained_count > 0 {
            let taking = got.tensors.iter().map(|tensor| tensor.key).collect();
            self.release_untaken(state, &taking, Some(config.name))?;
        }
        Ok((got, descriptors))
    }

    /// Ends the epoch's retention of `keys` alone. The server's retention is the scope's in the
    /// epoch, which every worker of the scope shares, and the rank's owners take their storages
    /// one after another in its startup, so every other storage the scope retains stays.
    fn release_keys(&self, state: &mut State, keys: &BTreeSet<Key>, doing: &str) -> Result<()> {
        if keys.is_empty() {
            return Ok(());
        }

        let at = state.locations();
        // Protocol v56+ supports `Request::Unretain`, sending only the dropped keys (~150 B)
        // rather than resending every still-retained key (~1 MB of MessagePack arrays) or
        // listing the entire Storage Server on the first give-back.
        if state.client.version() >= 56 {
            let dropped: Vec<Key> = keys.iter().copied().collect();
            state
                .client
                .unretain(dropped, at)
                .map_err(|error| storage_error(doing, error))?;
            if state.retained_synced {
                for key in keys {
                    state.retained.remove(key);
                }
            }
            return Ok(());
        }

        let keep: Vec<Key> = if state.retained_synced {
            for key in keys {
                state.retained.remove(key);
            }
            state.retained.iter().copied().collect()
        } else {
            let listing = state
                .client
                .list()
                .map_err(|error| storage_error("listing the storage server", error))?;
            let kept: BTreeSet<Key> = listing
                .tensors
                .iter()
                .filter(|tensor| self.retains(tensor) && !keys.contains(&tensor.key))
                .map(|tensor| tensor.key)
                .collect();
            state.retained = kept;
            state.retained_synced = true;
            state.retained.iter().copied().collect()
        };

        state
            .client
            .retain(keep, at)
            .map_err(|error| storage_error(doing, error))?;
        Ok(())
    }

    /// Whether the rank's scope retains `tensor` in the rank's epoch; the head's connection
    /// retains nothing.
    fn retains(&self, tensor: &TensorListing) -> bool {
        tensor.retainers.iter().any(|retainer| {
            self.scope.as_ref() == Some(&retainer.scope) && retainer.epoch == self.epoch
        })
    }

    /// States this epoch's quota of the GPU of `device`, `fraction` of the whole of it: every
    /// storage retained there from now on fits it or is refused, and the cache's segments are
    /// given back against it. What this rank holds already stays.
    ///
    /// Returns whether this rank's `(scope, epoch)` already held process reservations in `quota`
    /// before this rank booked anything of its own (indicating a relaunch replacing a lost
    /// process of the same scope and epoch).
    pub(crate) fn state_quota(&self, device: DeviceId, fraction: f64) -> Result<bool> {
        let total = device.total_memory()?;

        let quota = self.reserve(device, total, quota_limit(total, fraction), Vec::new())?;
        let replaces = self
            .scope
            .as_ref()
            .is_some_and(|scope| CapacityPlanner::reserved_by(&quota, scope, self.epoch) > 0);
        // A fresh `(scope, epoch)` with zero existing quota reservations has no pre-existing
        // tensors at the Storage Server, so local retention tracking starts synchronized.
        if !replaces && self.scope.is_some() {
            let mut state = lock(&self.state);
            if state.retained.is_empty() {
                state.retained_synced = true;
            }
        }
        Ok(replaces)
    }

    /// The deployment's quota of the GPU of `device`, and what the host admits of new host
    /// storage.
    pub fn usage(&self, device: DeviceId) -> Result<(Quota, HostStorage)> {
        let mut state = lock(&self.state);
        let gpu = state.gpu(device)?;
        let usage = state
            .client
            .usage(vec![gpu])
            .map_err(|error| storage_error("reading the quota", error))?;

        Ok((self.of_deployment(gpu, usage.quotas), usage.host))
    }

    /// The bytes the ledger counts on the GPU of `device`: every reservation of every quota of
    /// the GPU, each deployment's and the Transfer Server's, whichever epoch holds it.
    ///
    /// # Errors
    ///
    /// When the GPU states no identity, or the Storage Server does not answer.
    pub(crate) fn gpu_ledger(&self, device: DeviceId) -> Result<u64> {
        let mut state = lock(&self.state);
        let gpu = state.gpu(device)?;
        let usage = state
            .client
            .usage(vec![gpu])
            .map_err(|error| storage_error("reading the GPU's quotas", error))?;

        Ok(usage
            .quotas
            .iter()
            .filter(|quota| quota.gpu == gpu)
            .map(Quota::usage)
            .sum())
    }

    /// Reserves `items` of the rank on the GPU of `device` of `total` bytes, stating the
    /// epoch's limit `quota` there, and returns the deployment's quota of the GPU after it.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] with the server's refusal, which names every reservation of the
    /// quota, when the reservation would take the GPU's usage past its limit.
    pub(crate) fn reserve(
        &self,
        device: DeviceId,
        total: u64,
        quota: u64,
        items: Vec<(StorageTag, u64)>,
    ) -> Result<Quota> {
        let mut state = lock(&self.state);
        let gpu = state.gpu(device)?;
        let quotas = state
            .client
            .reserve(gpu, total, Some(quota), items)
            .map_err(|error| match error {
                storage::Error::Server {
                    kind: ErrorKind::Quota,
                    message,
                } => Error::Unsupported(format!(
                    "the device storage the rank holds on {device} does not fit its quota: \
                     {message}"
                )),
                error => storage_error("reserving device storage", error),
            })?;

        Ok(self.of_deployment(gpu, quotas))
    }

    /// Reserves `bytes` for the colocated sanitizer outside the deployment's quota on `device`
    /// (`storage::StorageTag::Sanitizer`), declaring `limit` (`sanitizer_config.memory_limit`) so
    /// Storage Server's `DeviceStorage` authoritatively enforces both `OutsideBound` and
    /// whole-GPU `DeviceBound` (`0` releases the reservation).
    pub(crate) fn reserve_sanitizer(&self, device: DeviceId, bytes: u64, limit: u64) -> Result<()> {
        let total = device.total_memory()?;
        let mut state = lock(&self.state);
        let gpu = state.gpu(device)?;
        state
            .client
            .reserve_with_outside_limit(
                gpu,
                total,
                None,
                Some(limit),
                vec![(StorageTag::Sanitizer, bytes)],
            )
            .map_err(|error| match error {
                storage::Error::Server {
                    kind: ErrorKind::Quota,
                    message,
                } => Error::Unsupported(format!(
                    "sanitizer reservation of {bytes} bytes on {device} exceeds \
                     sanitizer_config.memory_limit ({limit} bytes) or whole-GPU calibrated room: \
                     {message}"
                )),
                error => storage_error("reserving sanitizer outside-quota storage", error),
            })?;
        Ok(())
    }

    /// Queries the authoritative `storage::StorageTag::Sanitizer` bytes currently reserved for this
    /// deployment on `device` in Storage Server's `DeviceStorage`.
    pub(crate) fn sanitizer_usage(&self, device: DeviceId) -> Result<u64> {
        let mut state = lock(&self.state);
        let gpu = state.gpu(device)?;
        let usage = state
            .client
            .usage(vec![gpu])
            .map_err(|error| storage_error("querying sanitizer outside-quota usage", error))?;
        let quota = self.of_deployment(gpu, usage.quotas);
        Ok(quota
            .reservations
            .iter()
            .find(|reservation| reservation.tag == StorageTag::Sanitizer)
            .map_or(0, |reservation| reservation.bytes))
    }

    /// The quota of the rank's deployment among `quotas` of `gpu`; an empty one when the
    /// server keeps none yet.
    fn of_deployment(&self, gpu: [u8; 16], quotas: Vec<Quota>) -> Quota {
        quotas
            .into_iter()
            .find(|quota| quota.deployment.as_ref() == Some(&self.deployment))
            .unwrap_or(Quota {
                gpu,
                deployment: Some(self.deployment.clone()),
                total: 0,
                limit: None,
                reservations: Vec::new(),
                host_link_bytes_per_second: None,
            })
    }

    /// Has the Storage Server create, then maps and publishes, `requests` (each
    /// `(plane_index, part_index, key)`) across `planes` in one atomic Storage Server `put`.
    ///
    /// Each segment part is a device allocation of its own the server creates
    /// ([`Client::allocate`]), admitted against the GPU's quota at the size its creator made it,
    /// and mapped at its part's offset through the granted descriptor (CUDA's `cuMemMap` maps a
    /// whole allocation from its offset 0); the parts of one plane are mapped together. Every
    /// created part across all planes is published together. On any failure, every newly mapped
    /// part across all planes is unmapped before returning the error; the server frees the
    /// allocations no put named when the rank's connection closes.
    fn create_and_publish_segments(
        state: &mut State,
        planes: &[(&SegmentedConfig<'_>, &Storage)],
        requests: &[(usize, usize, Key)],
    ) -> Result<()> {
        if requests.is_empty() {
            return Ok(());
        }

        const ALLOCATE_BATCH_MAX: usize = 64;
        const IMPORT_SLICE_SEGMENTS: usize = 8;

        let mut mapped_by_plane: Vec<Vec<usize>> = vec![Vec::new(); planes.len()];
        let mut tensors = Vec::with_capacity(requests.len());
        let mut storages: Vec<u64> = Vec::with_capacity(requests.len());

        let result: Result<()> = (|| {
            // Each plane's granted descriptors, by part, mapped once the plane's parts are all
            // created.
            let mut granted_by_plane: Vec<Vec<(usize, OwnedFd)>> =
                (0..planes.len()).map(|_| Vec::new()).collect();

            // Unsegmented epoch-private `kv_rw` segments (`column == 3`) never enter
            // `BufferPool::segments` or `SegmentIndex`: allocating them in one protocol v53
            // `AllocateBatch` per chunk (<= 64 fds, well below SCM_MAX_FD) lets Storage Server
            // trigger ONE coarse `Event::Reclaim` for the full batch (e.g. 512 MiB) instead of
            // 32 individual 16 MiB reclaim round-trips during cross-layout pre-copy growth.
            let batch_gpu = if requests.len() > 1
                && state.client.version() >= 53
                && requests.iter().all(|&(plane_idx, part_idx, _)| {
                    planes[plane_idx].0.parts[part_idx].column == 3
                }) {
                let first_gpu = state.gpu(planes[requests[0].0].0.device)?;
                let mut same_gpu = true;
                for &(plane_idx, _, _) in &requests[1..] {
                    if state.gpu(planes[plane_idx].0.device)? != first_gpu {
                        same_gpu = false;
                        break;
                    }
                }
                same_gpu.then_some(first_gpu)
            } else {
                None
            };

            if let Some(gpu) = batch_gpu {
                for chunk in requests.chunks(ALLOCATE_BATCH_MAX) {
                    let sizes: Vec<u64> = chunk
                        .iter()
                        .map(|&(plane_idx, part_idx, _)| {
                            planes[plane_idx].0.parts[part_idx].length as u64
                        })
                        .collect();
                    let allocated = state
                        .client
                        .allocate_batch(Location::Device { gpu }, sizes)
                        .map_err(|error| {
                            storage_error("creating a cache plane's segment batch", error)
                        })?;
                    for (&(plane_idx, part_idx, key), (storage_id, _, descriptor)) in
                        chunk.iter().zip(allocated)
                    {
                        let (config, _) = planes[plane_idx];
                        let part = &config.parts[part_idx];
                        let bytes = part.length as u64;
                        let storage_idx = u32::try_from(storages.len()).map_err(|_| {
                            Error::Invalid("a cache plane has too many parts".into())
                        })?;
                        let mut tensor = byte_tensor(
                            key,
                            segment_name(config.name, part),
                            0,
                            bytes,
                            Sharing::Private,
                        );
                        tensor.storage = storage_idx;
                        tensors.push(tensor);
                        storages.push(storage_id);
                        granted_by_plane[plane_idx].push((part_idx, descriptor));
                    }
                }
            } else {
                for &(plane_idx, part_idx, key) in requests {
                    let (config, _) = planes[plane_idx];
                    let gpu = state.gpu(config.device)?;
                    let part = &config.parts[part_idx];
                    let bytes = part.length as u64;
                    // The quota reserves the storages of one segment together, as the cache's.
                    let segment = Segment {
                        epoch: part.segment.epoch,
                        ordinal: part.segment.ordinal,
                    };
                    let (storage_id, _, descriptor) = state
                        .client
                        .allocate(Location::Device { gpu }, bytes, Some(segment))
                        .map_err(|error| {
                            storage_error("creating a cache plane's segment", error)
                        })?;

                    let storage_idx = u32::try_from(storages.len())
                        .map_err(|_| Error::Invalid("a cache plane has too many parts".into()))?;
                    let mut tensor = byte_tensor(
                        key,
                        segment_name(config.name, part),
                        0,
                        bytes,
                        Sharing::Private,
                    );
                    tensor.storage = storage_idx;
                    tensors.push(tensor);
                    storages.push(storage_id);
                    granted_by_plane[plane_idx].push((part_idx, descriptor));
                }
            }

            // Map imported descriptors in small `driver_gate` slices with `yield_now()` between
            // slices so a large `AllocateBatch` never holds the CUDA VMM gate long enough to stall
            // live decode batches.
            for (plane_idx, granted) in granted_by_plane.iter().enumerate() {
                if granted.is_empty() {
                    continue;
                }
                let slice_count = granted.len().div_ceil(IMPORT_SLICE_SEGMENTS);
                for (si, slice) in granted.chunks(IMPORT_SLICE_SEGMENTS).enumerate() {
                    let imports: Vec<(usize, &OwnedFd)> = slice
                        .iter()
                        .map(|(part_idx, descriptor)| (*part_idx, descriptor))
                        .collect();
                    planes[plane_idx].1.import_segments(&imports)?;
                    mapped_by_plane[plane_idx].extend(slice.iter().map(|(part_idx, _)| *part_idx));
                    if si + 1 < slice_count {
                        std::thread::yield_now();
                    }
                }
            }

            state
                .client
                .put(std::mem::take(&mut storages), std::mem::take(&mut tensors))
                .map_err(|error| storage_error("publishing a cache plane's segments", error))
        })();

        if let Err(error) = result {
            for (plane_idx, undo_indices) in mapped_by_plane.iter().enumerate() {
                if undo_indices.is_empty() {
                    continue;
                }
                planes[plane_idx]
                    .1
                    .release_segments(undo_indices)
                    .map_err(|undo| {
                        Error::Invariant(format!(
                            "creating a cache plane's segments failed ({error}), and unmapping the \
                             {} part(s) it created failed too ({undo})",
                            undo_indices.len()
                        ))
                    })?;
            }
            // Release any storages allocated before the failure (`put-frees-named`) so a mid-batch
            // quota refusal leaves zero orphaned allocations in the Storage Server ledger.
            let unput = std::mem::take(&mut storages);
            if !unput.is_empty() {
                let _ = state.client.put(unput, Vec::new());
            }
            return Err(error);
        }

        Ok(())
    }
}

/// The head's session with the deployment's buffer pool, and what the head states of the
/// memory spaces of its device regions.
impl StorageClient {
    /// Opens the epoch's session with the buffer pool of its deployment, stating `layout`.
    /// Returns the engine's end of each scheduler's queue pair, in the order of
    /// `layout.schedulers`; the layout and the response are kept ([`Self::session`]).
    ///
    /// The segments each device region of `layout` states were created by the engine's ranks before
    /// this call, on every rank that maps the region. A region an earlier session named keeps the
    /// numbering the buffer pool holds for it (`Opened::limits`), which may differ from the one
    /// `layout` states when the epochs measured their devices apart or state another capacity: the
    /// kept layout states each region with the numbering the response states, which the ranks lay
    /// their memory out by.
    ///
    /// The kept layout's units are those each region serves, which its schedulers resize it to
    /// once the engine is promoted (`crate::process::epoch::promote`); until then each region
    /// holds what the response states. A device region that asks for no unit at `Open`, the memory
    /// of the KV planes its ranks create once the session is open, serves its
    /// capacity: the units past its reserved ones of the numbering `layout` states, the epoch's
    /// own (`kv_cache_config.max_tokens`, or what its share holds), within the numbering the
    /// buffer pool holds. An epoch of the same layout that shares the region with an epoch of
    /// another capacity therefore resizes it to its own at its promotion, and not before.
    ///
    /// # Errors
    ///
    /// A session open already; the server's refusal of the layout; a response that does not state
    /// every region and scheduler of the layout, or a queue pair that cannot be mapped.
    pub fn open(&mut self, mut layout: Open) -> anyhow::Result<Vec<QueuePair>> {
        if self.session.is_some() {
            bail!(
                "the session of epoch {} with the buffer pool is open already",
                layout.epoch
            );
        }

        let (opened, descriptors) = lock(&self.state)
            .client
            .open_pool(layout.clone())
            .with_context(|| format!("opening epoch {}'s session", layout.epoch))?;
        if opened.regions.len() != layout.regions.len()
            || opened.segments.len() != layout.regions.len()
            || opened.limits.len() != layout.regions.len()
        {
            bail!(
                "a layout of {} regions was responded to for {} regions, {} segment tables and {} \
                 numberings",
                layout.regions.len(),
                opened.regions.len(),
                opened.segments.len(),
                opened.limits.len()
            );
        }
        for (region, &limit) in layout.regions.iter_mut().zip(&opened.limits) {
            // The stated numbering is the epoch's capacity, and the response's may be another
            // epoch's: the region serves the smaller, past its reserved units.
            if region.tier == Medium::Device && region.units == 0 {
                region.units = region.limit.min(limit).saturating_sub(region.reserved);
            }
            region.limit = limit;
        }

        // The engine's end of each queue pair: the scheduler writes its submission queue and
        // reads its completion queue.
        let pairs = descriptors
            .into_iter()
            .map(|descriptors| {
                QueuePair::open(descriptors, true).context("mapping a scheduler's queue pair")
            })
            .collect::<anyhow::Result<Vec<_>>>()?;

        self.session = Some((layout, opened));
        Ok(pairs)
    }

    /// The layout the session was opened with, each region numbered as the buffer pool holds it
    /// and stating the units it serves ([`Self::open`]), and the buffer
    /// pool's response to it; `None` before the session is open and on a rank's connection. The
    /// response's segment table of each region is the one the Storage Server holds for the region's
    /// memory space: as `Open` responded to it, with the segments this head granted since
    /// ([`Self::grant`]) and without those it withdrew ([`Self::withdraw`]).
    pub(crate) fn session(&self) -> Option<(&Open, &Opened)> {
        self.session
            .as_ref()
            .map(|(layout, opened)| (layout, opened))
    }

    /// Updates the served unit count recorded in this head's session layout for region `index`,
    /// clamped to `limit - reserved` (used when same-epoch rollback or deferred shared-segment
    /// import maps more units than startup division initially stated).
    pub(crate) fn set_region_units(&mut self, index: usize, units: u32) -> anyhow::Result<()> {
        let (layout, _) = self
            .session
            .as_mut()
            .context("the session with the buffer pool is not open")?;
        let region = layout
            .regions
            .get_mut(index)
            .with_context(|| format!("the session states no region at index {index}"))?;
        region.units = units.min(region.limit.saturating_sub(region.reserved));
        Ok(())
    }

    /// Where the `completed` word of `group` lies: the engine's mapping of the queue pair of the
    /// scheduler that lists the group, mapped again from `pairs` (the queue pairs [`Self::open`]
    /// returned, in their order), and the word's index among its registers. What the group's
    /// workers write their ended sequence into (`crate::worker::Watermark::new`); the
    /// mapping is theirs for as long as they may write it.
    ///
    /// # Errors
    ///
    /// A session not open, a group no scheduler of the layout lists, or a queue pair that cannot
    /// be mapped again.
    pub(crate) fn completed_registers(
        &self,
        group: GroupId,
        pairs: &[QueuePair],
    ) -> anyhow::Result<Vec<(QueuePair, usize)>> {
        let (layout, opened) = self
            .session()
            .context("the session with the buffer pool is not open")?;

        let mut registers = Vec::new();
        for (scheduler, groups) in layout.schedulers.iter().enumerate() {
            let Some(place) = groups.iter().position(|listed| *listed == group) else {
                continue;
            };
            let index = opened
                .registers
                .get(scheduler)
                .and_then(|registers| registers.completed.get(place))
                .with_context(|| {
                    format!(
                        "the response states no completed word of group {} of scheduler \
                         {scheduler}",
                        group.0
                    )
                })?;
            let pair = pairs
                .get(scheduler)
                .with_context(|| format!("scheduler {scheduler} has no queue pair"))?;

            let descriptors = pair
                .duplicate()
                .context("duplicating a queue pair's descriptors")?;
            let mapping =
                QueuePair::open(descriptors, true).context("mapping a queue pair's registers")?;
            registers.push((mapping, *index as usize));
        }

        if registers.is_empty() {
            bail!("no scheduler of the session lists group {}", group.0);
        }
        Ok(registers)
    }

    /// Ends the session: the epoch's workers have stopped, and the buffer pool does what it does
    /// for an engine that is gone.
    ///
    /// # Errors
    ///
    /// A session not open, or the server's refusal.
    pub(crate) fn close(&mut self) -> anyhow::Result<()> {
        if self.session.is_none() {
            bail!("the session with the buffer pool is not open");
        }

        lock(&self.state)
            .client
            .close_pool()
            .context("closing the session with the buffer pool")?;
        self.session = None;
        Ok(())
    }

    /// Opens a transfer session over every GPU of this host the deployment holds storage on, and
    /// returns it (`None` when it holds storage on none): the Transfer Server starts each GPU's CUDA context as the session opens, in
    /// the background, and keeps it until [`Self::close_transfers`] or the connection's close. An
    /// epoch update's target opens it as it starts beside its predecessor, whose GPUs hold the
    /// deployment's storage then, so the copies of the switch (the imports of what the
    /// predecessor's drain lends) find both epochs' contexts started. Each context counts in
    /// every quota of its GPU while held at its exact measured bytes.
    ///
    /// # Errors
    ///
    /// The server's refusal, or a server that cannot be reached.
    pub(crate) fn open_transfers(&self) -> anyhow::Result<Option<u64>> {
        let mut state = lock(&self.state);
        let usage = state
            .client
            .usage(Vec::new())
            .map_err(|error| storage_error("reading the deployment's quotas", error))?;

        // A quota of the deployment with a reservation an epoch holds is a GPU one of its epochs
        // holds storage on: the target's own, and its predecessor's. The Transfer Server's items
        // name no epoch.
        let gpus: Vec<[u8; 16]> = usage
            .quotas
            .iter()
            .filter(|quota| quota.deployment.as_deref() == Some(self.deployment.as_str()))
            .filter(|quota| {
                quota
                    .reservations
                    .iter()
                    .any(|reservation| !reservation.epochs.is_empty())
            })
            .map(|quota| quota.gpu)
            .collect();
        if gpus.is_empty() {
            return Ok(None);
        }
        state
            .client
            .open_session(gpus)
            .map(Some)
            .context("opening the deployment's transfer session")
    }

    /// Ends the transfer session [`Self::open_transfers`] opened: each GPU's context goes once
    /// no task holds it.
    ///
    /// # Errors
    ///
    /// The server's refusal, or a server that cannot be reached.
    pub(crate) fn close_transfers(&self, session: u64) -> anyhow::Result<()> {
        lock(&self.state)
            .client
            .close_session(session)
            .context("closing the deployment's transfer session")
    }

    /// Duplicates the head's Storage Server socket descriptor so a lightweight watcher thread can
    /// `poll(2)` for unsolicited server events (`Event::Reclaim`, `Event::LiftReclaim`) without
    /// holding `self.state`.
    pub(crate) fn dup_fd(&self) -> anyhow::Result<OwnedFd> {
        let state = lock(&self.state);
        rustix::io::dup(state.client.as_fd())
            .context("duplicating the Storage Server head socket descriptor")
    }

    /// Pumps non-blocking inbound messages from the Storage Server connection and drains all
    /// queued unsolicited events (`Event::Reclaim`, `Event::LiftReclaim`, etc.).
    pub(crate) fn drain_events(&self) -> anyhow::Result<Vec<storage::protocol::Event>> {
        let mut state = lock(&self.state);
        state
            .client
            .pump()
            .context("pumping unsolicited events from the Storage Server")?;
        let mut events = Vec::new();
        while let Some((event, _)) = state.client.next_event() {
            events.push(event);
        }
        Ok(events)
    }

    /// Queries `gpu`'s host-link rate, shared cache segments (`epochs.len() > 1`), and whether
    /// another epoch of this deployment holds reservations on `gpu` from this host's Storage
    /// Server in one `usage` round-trip.
    pub(crate) fn reclaim_gpu_info(&self, gpu: [u8; 16]) -> ReclaimGpuInfo {
        let mut state = lock(&self.state);
        let Ok(usage) = state.client.usage(vec![gpu]) else {
            return ReclaimGpuInfo::default();
        };
        let host_link_bytes_per_second = usage
            .quotas
            .iter()
            .find(|quota| quota.gpu == gpu && quota.host_link_bytes_per_second.is_some())
            .and_then(|quota| quota.host_link_bytes_per_second);
        let quota = self.of_deployment(gpu, usage.quotas);
        let has_other_epoch = quota
            .reservations
            .iter()
            .any(|r| r.epochs.iter().any(|&e| e != self.epoch));
        let shared_cache_segments = quota
            .reservations
            .into_iter()
            .filter(|r| r.tag == StorageTag::CacheSegment && r.epochs.len() > 1)
            .filter_map(|r| r.segment)
            .collect();
        ReclaimGpuInfo {
            host_link_bytes_per_second,
            shared_cache_segments,
            has_other_epoch,
        }
    }

    /// Attaches a temporary switch-time host region to this head's open buffer pool session
    /// (Interface v19 `AttachHost`).
    pub(crate) fn attach_host(&mut self, attach: HostAttachment) -> anyhow::Result<(u8, u32)> {
        lock(&self.state)
            .client
            .attach_host(attach)
            .context("attaching a temporary switch-time host region")
    }

    /// Detaches a temporary switch-time host region from this head's open buffer pool session
    /// (Interface v19 `DetachHost`).
    pub(crate) fn detach_host(&mut self, region: String) -> anyhow::Result<bool> {
        lock(&self.state)
            .client
            .detach_host(region)
            .context("detaching a temporary switch-time host region")
    }

    /// Reports reclaim progress or exhaustion for `gpu` on this head's Storage Server connection
    /// (Protocol v51 `Reclaimed`).
    pub(crate) fn reclaimed(&self, gpu: [u8; 16], exhausted: bool) -> anyhow::Result<()> {
        lock(&self.state)
            .client
            .reclaimed(gpu, exhausted)
            .context("reporting GPU reclaim status to the Storage Server")
    }

    /// States that every rank that maps the device region `region` created the storages of
    /// `segments`, each `(segment, first, units)` of the region's memory space, in the order of
    /// their first units: they join the space's free ranges, from which a resize grows its
    /// regions. Each run of consecutive segments goes to the server as one grant, which the server
    /// takes whole or refuses whole.
    ///
    /// # Errors
    ///
    /// The server's refusal of a run: the region is no device region of the deployment's buffer
    /// pool, or a segment or a unit of it lies past its numbering, in the space's table or in a
    /// region already. The runs before it stay granted.
    pub(crate) fn grant(
        &mut self,
        region: &str,
        segments: &[(Segment, u32, u32)],
    ) -> anyhow::Result<()> {
        let mut rest = segments;
        while let Some(&(head, first, _)) = rest.first() {
            // The run: the segments that each start where the one before it ends.
            let mut end = first;
            let length = rest
                .iter()
                .take_while(|&&(_, from, units)| {
                    let next = from == end;
                    end = from.saturating_add(units);
                    next
                })
                .count();
            let (run, after) = rest.split_at(length);
            let units: Vec<(Segment, u32)> = run
                .iter()
                .map(|&(segment, _, units)| (segment, units))
                .collect();
            lock(&self.state)
                .client
                .grant(region.to_owned(), first, &units)
                .with_context(|| {
                    format!(
                        "granting {} segments of region {region} from segment {}/{}",
                        run.len(),
                        head.epoch,
                        head.ordinal
                    )
                })?;

            // The space's table holds the run from here on, in the order of the first units: it
            // lies between the entries before its first unit and those after it. Strip any stale
            // overlapping or identically named local entries first so the local view stays
            // duplicate-free.
            let run_end = end;
            self.change_table(region, |table| {
                table.retain(|&(held, from, count)| {
                    let overlaps = from < run_end && first < from.saturating_add(count);
                    let same_seg = run.iter().any(|&(seg, _, _)| seg == held);
                    !overlaps && !same_seg
                });
                let at = table.partition_point(|(_, from, _)| *from < first);
                table.splice(at..at, run.iter().copied());
            });
            rest = after;
        }
        Ok(())
    }

    /// Reads the authoritative segment table currently held by the Storage Server buffer pool for
    /// the memory space of device region `region` (Protocol v54 `Request::Segments`).
    pub(crate) fn server_segments(&self, region: &str) -> anyhow::Result<Segments> {
        lock(&self.state)
            .client
            .segments(region.to_owned())
            .with_context(|| format!("reading the authoritative segment table of region {region}"))
    }

    /// Reads the authoritative segment table, minimum mapped units of any other open session
    /// sharing `region`, and open session count currently held by the Storage Server buffer pool
    /// for device region `region` (Protocol v54 `Request::Segments`).
    pub(crate) fn server_region_state(
        &self,
        region: &str,
    ) -> anyhow::Result<(Segments, Option<u32>, Option<u32>)> {
        lock(&self.state)
            .client
            .region_state(region.to_owned())
            .with_context(|| format!("reading the authoritative state of region {region}"))
    }

    /// Reads the authoritative arena reach, pinned running reach, and unheld cached keys strictly
    /// past `bound_bytes` for device region `region` from the Storage Server buffer pool.
    pub(crate) fn region_tail(
        &self,
        region: &str,
        bound_bytes: u64,
    ) -> anyhow::Result<(u64, u64, Vec<storage::Key>)> {
        lock(&self.state)
            .client
            .tail(region.to_owned(), bound_bytes)
            .with_context(|| format!("reading authoritative tail state of region {region}"))
    }

    /// Replaces the local cached segment table for the memory space of `region` with `entries`
    /// without issuing a Storage Server RPC (used to sync the head's view to what its ranks map).
    pub(crate) fn set_local_table(&mut self, region: &str, entries: Segments) {
        self.change_table(region, |table| {
            *table = entries.clone();
        });
    }

    /// Removes `segment` from the local cached segment table of `region`'s memory space without
    /// issuing a Storage Server withdrawal (used when the segment was already withdrawn by another
    /// epoch or belongs to a process-local mutable arena below another epoch's tail).
    pub(crate) fn remove_local_segment(&mut self, region: &str, segment: Segment) {
        self.change_table(region, |table| {
            table.retain(|(held, _, _)| *held != segment);
        });
    }

    /// States that the ranks are about to release the storages of `segment` of the memory space
    /// of the device region `region`: once this returns, no region grows into its units until a
    /// grant.
    ///
    /// # Errors
    ///
    /// The server's refusal: a unit of the segment is in a region (a resize shrinks the regions
    /// first), or the space's table holds no such segment.
    pub(crate) fn withdraw(&mut self, region: &str, segment: Segment) -> anyhow::Result<()> {
        lock(&self.state)
            .client
            .withdraw(region.to_owned(), segment)
            .with_context(|| {
                format!(
                    "withdrawing segment {}/{} of region {region}",
                    segment.epoch, segment.ordinal
                )
            })?;

        self.change_table(region, |table| {
            table.retain(|(held, _, _)| *held != segment);
        });
        Ok(())
    }

    /// Applies `change` to the segment table of the memory space of the region named `region`,
    /// as the session's response states it for every region of that space: the Storage Server keeps
    /// one table per space. Nothing changes before the session is open, or for a region it does
    /// not state.
    fn change_table(&mut self, region: &str, change: impl Fn(&mut Segments)) {
        let Some((layout, opened)) = self.session.as_mut() else {
            return;
        };
        let Some(space) = layout
            .regions
            .iter()
            .find(|stated| stated.name == region)
            .map(|stated| stated.space.clone())
        else {
            return;
        };

        let tables = layout.regions.iter().zip(opened.segments.iter_mut());
        for (_, table) in tables.filter(|(stated, _)| stated.space == space) {
            change(table);
        }
    }

    /// States where part `part` of the units of the device region `region` lies in the device
    /// memory `memory`, for its rank of the host whose Storage Server listens at `endpoint` (the
    /// rank whose index in its worker group is `part`): `runs`, as that rank stated them for its
    /// own server ([`unit_runs`]), each with the location of its storage there.
    ///
    /// # Errors
    ///
    /// The server's refusal.
    pub(crate) fn place_remote(
        &mut self,
        region: &str,
        memory: &str,
        part: u32,
        (endpoint, layout): (&str, Option<::storage::protocol::UnitLayout>),
        runs: &[UnitRun],
    ) -> anyhow::Result<()> {
        lock(&self.state)
            .client
            .place_remote(
                region.to_owned(),
                memory.to_owned(),
                part,
                endpoint.to_owned(),
                runs.to_vec(),
                layout,
            )
            .with_context(|| {
                format!("placing part {part} of {endpoint} in region {region} of memory {memory}")
            })
    }

    /// Opens, on a peer's host, the session of the host regions of `layout`, the layout the
    /// scheduler node opened its session with at its own host: the
    /// host regions alone, with no class, group, scheduler or device region, so that this host's
    /// Storage Server creates the parts of them its ranks take and follows the epoch's processes
    /// for the session's close. Its buffer pool holds no table anyone reads: the scheduler node's
    /// holds the regions' tables.
    ///
    /// # Errors
    ///
    /// As [`Self::open`].
    pub(crate) fn open_hosts(&mut self, layout: &Open) -> anyhow::Result<()> {
        let mut host_regions = Vec::new();
        let mut host_indices: HashMap<u8, u8> = HashMap::new();
        for (idx, region) in layout.regions.iter().enumerate() {
            if region.tier == Medium::Host {
                let new_idx =
                    u8::try_from(host_regions.len()).context("host region count exceeds u8")?;
                let old_idx = u8::try_from(idx).context("region count exceeds u8")?;
                host_indices.insert(old_idx, new_idx);
                host_regions.push(region.clone());
            }
        }
        // Preserve the session's class table (remapping any pre-existing host-region index into
        // `host_regions`) so later switch-time `AttachHost` RPCs on this peer host can bind
        // temporary host regions to the exact classes required by `BufferPool::attach_host`.
        let classes: Vec<_> = layout
            .classes
            .iter()
            .map(|cls| {
                let mut remapped = cls.clone();
                remapped.host = cls
                    .host
                    .and_then(|(reg_idx, units)| host_indices.get(&reg_idx).map(|&i| (i, units)));
                remapped
            })
            .collect();
        let trajectory = if classes.is_empty() {
            0
        } else {
            layout.trajectory
        };
        let hosts = Open {
            regions: host_regions,
            classes,
            trajectory,
            groups: Vec::new(),
            schedulers: Vec::new(),
            ..layout.clone()
        };
        self.open(hosts).map(drop)
    }
}

/// A rank's parts of the buffer pool's regions.
impl StorageClient {
    /// States where the rank's part of the units of the device region `region` lies in the
    /// device memory `memory` its group addresses: `runs`, each field of a unit as the rank's
    /// cache planes hold it (`KvStorage::info`). A transfer or a store that touches the
    /// rank's units is turned into copies with it.
    ///
    /// # Errors
    ///
    /// The server's refusal or the connection's failure.
    pub(crate) fn place(
        &self,
        region: &str,
        memory: &str,
        part: u32,
        runs: &[UnitRun],
        layout: Option<::storage::protocol::UnitLayout>,
    ) -> Result<()> {
        self.call("placing the rank's units", |client| {
            client.place(
                region.to_owned(),
                memory.to_owned(),
                part,
                runs.to_vec(),
                layout.clone(),
            )
        })
    }

    /// Takes part `part` of the host region `region`: `bytes` of every unit, on `numa_node` when
    /// the server creates it. Returns the part's units and its memfd, which the rank maps and
    /// registers with its device. A part is named by the rank's index in its worker group: the
    /// ranks of one index, in every group and replica, hold the same share of every unit and
    /// share the part.
    ///
    /// # Errors
    ///
    /// The server's refusal (no open session states the region, or the parts' bytes of a unit
    /// exceed the region's unit size) or the connection's failure.
    pub(crate) fn host_part(
        &self,
        region: &str,
        part: u32,
        bytes: u64,
        numa_node: Option<u32>,
    ) -> Result<(u32, OwnedFd)> {
        self.call("taking the rank's part of a host region", |client| {
            client.host_part(region.to_owned(), part, bytes, numa_node)
        })
    }
}

/// The buffer pool's statement of `runs`: each run of a field of the rank's units, with the GPU
/// that holds its storage as the location. What a rank places at its own server
/// ([`StorageClient::place`]) and a peer's rank has the scheduler node place for it
/// ([`StorageClient::place_remote`]).
pub(crate) fn unit_runs(runs: &[CachePlaneRun]) -> Vec<UnitRun> {
    runs.iter()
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

/// The storages of a cache's planes are the memory of a buffer pool region: they are taken
/// with `Mode::Standby`, which maps them without making the rank their writer and shoots no
/// other process down, so every epoch that names the region maps them (writable, as the rank
/// maps them itself) at once; the buffer pool, not a writer, keeps their blocks apart. The rank
/// is recorded as a standby of each, so a new claim of the deployment fences it.
impl ExclusiveStorage for StorageClient {
    /// Maps the storages the server holds under the configs' keys, and creates and publishes
    /// the others.
    fn exclusive(&self, configs: &[ExclusiveConfig<'_>]) -> Result<Vec<(Arc<Storage>, bool)>> {
        let mut state = lock(&self.state);
        let state = &mut *state;

        let mut keyed = Vec::with_capacity(configs.len());
        for config in configs {
            let gpu = state.gpu(config.device)?;
            keyed.push((self.exclusive_key(config, &gpu)?, gpu));
        }
        let keys: Vec<Key> = keyed.iter().map(|(key, _)| *key).collect();

        let (got, descriptors) = state
            .client
            .get(keys, Mode::Standby, Vec::new())
            .map_err(|error| storage_error("taking exclusive storages", error))?;
        if !got.missing.is_empty() {
            let taking = got.tensors.iter().map(|tensor| tensor.key).collect();
            self.release_untaken(state, &taking, None)?;
        }

        let mut storages: Vec<Option<(StorageRecord, OwnedFd)>> = got
            .storages
            .into_iter()
            .zip(descriptors)
            .map(Some)
            .collect();
        let mut found = BTreeMap::new();
        for tensor in &got.tensors {
            let storage = storages
                .get_mut(tensor.storage as usize)
                .and_then(Option::take)
                .ok_or_else(|| Error::Interface("a retained storage was named twice".into()))?;
            found.insert(tensor.key, storage);
        }

        let mut taken = Vec::with_capacity(configs.len());
        for (config, (key, gpu)) in configs.iter().zip(&keyed) {
            let (storage, created) = match found.remove(key) {
                Some((record, descriptor)) => {
                    let storage = match record.location {
                        Location::Host { .. } => Storage::map_host(
                            descriptor,
                            record.bytes as usize,
                            config.device,
                            true,
                        )?,
                        Location::Device { .. } => Storage::map_device(
                            &descriptor,
                            record.bytes as usize,
                            config.device,
                            config.access,
                            Protection::ReadWrite,
                        )?,
                    };
                    (storage, false)
                }

                None => {
                    // The server creates the storage and the rank maps it through the granted
                    // descriptor, as a later worker maps it: retained storage is held through
                    // descriptors alone, which NVML attributes to no process.
                    let (storage_id, record, descriptor) = state
                        .client
                        .allocate(Location::Device { gpu: *gpu }, config.bytes as u64, None)
                        .map_err(|error| storage_error("creating an exclusive storage", error))?;
                    let storage = Storage::map_device(
                        &descriptor,
                        record.bytes as usize,
                        config.device,
                        config.access,
                        Protection::ReadWrite,
                    )?;
                    let tensor = byte_tensor(
                        *key,
                        config.name.to_owned(),
                        0,
                        record.bytes,
                        Sharing::Private,
                    );

                    state
                        .client
                        .put(vec![storage_id], vec![tensor])
                        .map_err(|error| storage_error("publishing an exclusive storage", error))?;
                    (storage, true)
                }
            };

            state.taken.insert(*key);
            state.retained.insert(*key);
            taken.push((storage, created));
        }

        tracing::debug!(
            mapped = configs.len() - got.missing.len(),
            created = got.missing.len(),
            "took exclusive storages"
        );
        Ok(taken)
    }

    fn key(&self, config: &ExclusiveConfig<'_>) -> Result<Option<(Key, [u8; 16])>> {
        let gpu = self.gpu(config.device)?;

        Ok(Some((self.exclusive_key(config, &gpu)?, gpu)))
    }

    /// Takes the parts of a segmented storage as [`Self::exclusive`] takes whole storages,
    /// except that a missing part whose `create` is unset (a segment given back) is left
    /// unmapped.
    fn pre_reclaim(&self, device: DeviceId, bytes: u64) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        let mut state = lock(&self.state);
        let gpu = state.gpu(device)?;
        if let Ok(usage) = state.client.usage(vec![gpu]) {
            let quota = self.of_deployment(gpu, usage.quotas);
            if let Some(limit) = quota.limit {
                let free = limit.saturating_sub(quota.usage());
                let deficit = bytes.saturating_sub(free);
                if deficit > 0 {
                    let _ = state.client.request_reclaim(gpu, deficit);
                }
            }
        }
        Ok(())
    }

    fn segmented(&self, config: &SegmentedConfig<'_>) -> Result<(Arc<Storage>, Vec<bool>)> {
        let mut results = self.segmented_many(std::slice::from_ref(config))?;
        results
            .pop()
            .ok_or_else(|| Error::Invariant("segmented_many returned no storage".into()))
    }

    /// Takes multiple segmented storages, fetching all retained descriptors from the Storage
    /// Server up front and importing each plane's CUDA VMM mappings in parallel before creating
    /// and publishing any missing parts.
    fn segmented_many(
        &self,
        configs: &[SegmentedConfig<'_>],
    ) -> Result<Vec<(Arc<Storage>, Vec<bool>)>> {
        if configs.is_empty() {
            return Ok(Vec::new());
        }

        // Phase 1: fetch descriptors for all retained planes/parts from the Storage Server under
        // the client lock. Process-local (`MutableArena`) and `Guard` parts carry `None` keys and
        // never touch the Storage Server.
        let t_fetch = std::time::Instant::now();
        struct Fetched {
            keys: Vec<Option<Key>>,
            found: BTreeMap<Key, OwnedFd>,
        }
        let mut fetched = Vec::with_capacity(configs.len());
        let mut total_found = 0usize;
        {
            let mut state = lock(&self.state);
            let state = &mut *state;
            for config in configs {
                let gpu = state.gpu(config.device)?;
                let keys: Vec<Option<Key>> = config
                    .parts
                    .iter()
                    .map(|part| {
                        if part.is_retained() {
                            self.part_key(config.name, part, &gpu).map(Some)
                        } else {
                            Ok(None)
                        }
                    })
                    .collect::<Result<_>>()?;
                let indices: BTreeMap<Key, usize> = keys
                    .iter()
                    .enumerate()
                    .filter_map(|(index, key)| key.map(|key| (key, index)))
                    .collect();
                let (got, descriptors) = self.take_parts(state, config, &keys)?;
                let mut storages: Vec<Option<(StorageRecord, OwnedFd)>> = got
                    .storages
                    .into_iter()
                    .zip(descriptors)
                    .map(Some)
                    .collect();
                let mut found = BTreeMap::new();
                for tensor in &got.tensors {
                    let (record, descriptor) = storages
                        .get_mut(tensor.storage as usize)
                        .and_then(Option::take)
                        .ok_or_else(|| {
                            Error::Interface("a retained segment was named twice".into())
                        })?;
                    let index = *indices
                        .get(&tensor.key)
                        .ok_or_else(|| Error::Interface("an unasked segment was found".into()))?;
                    let part_len = config.parts[index].length as u64;
                    if tensor.offset != 0 || record.bytes != part_len {
                        return Err(Error::Interface(
                            "a retained segment does not match its storage".into(),
                        ));
                    }
                    found.insert(tensor.key, descriptor);
                }
                total_found += found.len();
                fetched.push(Fetched { keys, found });
            }
        }
        let fetch_ms = t_fetch.elapsed().as_millis() as u64;

        // Phase 2: reserve VA ranges (`DualMapping` when `config.dual`, `SegmentedMapping`
        // otherwise) and import existing VMM segments in parallel across planes.
        let t_import = std::time::Instant::now();
        let reserve = |config: &SegmentedConfig<'_>| -> Result<Arc<Storage>> {
            if config.dual {
                Storage::dual_segmented(config.device, &config.dual_segments(), config.access)
            } else {
                Storage::segmented(config.device, &config.lengths(), config.access)
            }
        };
        let imported: Vec<(Arc<Storage>, Vec<bool>)> = if configs.len() == 1 {
            let config = &configs[0];
            let item = fetched
                .pop()
                .ok_or_else(|| Error::Invariant("segmented_many fetched no plane".into()))?;
            let keys = item.keys;
            let storage = reserve(config)?;
            let mapped = import_found(&storage, &keys, item.found)?;
            fetched.push(Fetched {
                keys,
                found: BTreeMap::new(),
            });
            vec![(storage, mapped)]
        } else {
            let mut results = Vec::with_capacity(configs.len());
            std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(configs.len());
                for (config, item) in configs.iter().zip(fetched.iter_mut()) {
                    let found = std::mem::take(&mut item.found);
                    let keys = &item.keys;
                    handles.push(scope.spawn(move || -> Result<(Arc<Storage>, Vec<bool>)> {
                        let storage = reserve(config)?;
                        let mapped = import_found(&storage, keys, found)?;
                        Ok((storage, mapped))
                    }));
                }
                for handle in handles {
                    results.push(handle.join().map_err(|_| {
                        Error::Invariant("a plane import thread panicked".into())
                    })??);
                }
                Ok::<(), Error>(())
            })?;
            results
        };

        let import_ms = t_import.elapsed().as_millis() as u64;

        // Phase 3: allocate any missing process-local parts outside `self.state` (their private
        // VMM reservations re-enter `StorageClient::reserve_item`), then lock `self.state` to
        // allocate, map, and publish all missing retained parts in one atomic `put`.
        let t_create = std::time::Instant::now();
        let mut created_flags: Vec<Vec<bool>> = Vec::with_capacity(configs.len());
        let mut missing = Vec::new();
        for (plane_idx, ((config, item), (storage, mapped))) in
            configs.iter().zip(&fetched).zip(&imported).enumerate()
        {
            let mut flags = vec![false; item.keys.len()];
            for (part_idx, key) in item.keys.iter().enumerate() {
                let part = &config.parts[part_idx];
                // Never re-create a missing retained segment owned by an earlier epoch: if the
                // predecessor just gave back tail segments of a shared `kv_ro` arena during
                // `pre_reclaim` so this successor's local `MutableArena` fits, leave those tail
                // slots unmapped (they will regrow under this epoch once the predecessor retires).
                if mapped[part_idx]
                    || !part.create
                    || part.kind == platform::SegmentKind::Guard
                    || (part.segment.epoch != self.epoch && key.is_some())
                {
                    continue;
                }
                if let Some(key) = key {
                    missing.push((plane_idx, part_idx, *key));
                } else if config.dual {
                    storage.create_segment_local_pooled(part_idx, self.epoch, part.length)?;
                } else {
                    storage.create_segment(part_idx)?;
                }
                flags[part_idx] = true;
            }
            created_flags.push(flags);
        }
        let missing_count = missing.len();
        let plane_refs: Vec<(&SegmentedConfig<'_>, &Storage)> = configs
            .iter()
            .zip(&imported)
            .map(|(config, (storage, _))| (config, storage.as_ref()))
            .collect();
        let out = {
            let mut state = lock(&self.state);
            let state = &mut *state;
            // When opening multiple new KV segments during an epoch switch, request one coalesced
            // exact reclaim for the batch's total quota deficit before the per-segment loop so
            // the predecessor offloads/unmaps in one pass instead of N separate 16 MiB rounds.
            if missing.len() > 1 {
                let mut by_gpu: BTreeMap<[u8; 16], u64> = BTreeMap::new();
                for &(plane_idx, part_idx, _) in &missing {
                    let gpu = state.gpu(configs[plane_idx].device)?;
                    let bytes = configs[plane_idx].parts[part_idx].length as u64;
                    let entry = by_gpu.entry(gpu).or_insert(0);
                    *entry = entry.saturating_add(bytes);
                }
                let gpus: Vec<[u8; 16]> = by_gpu.keys().copied().collect();
                if let Ok(usage) = state.client.usage(gpus) {
                    for (gpu, batch_bytes) in by_gpu {
                        let quota = self.of_deployment(gpu, usage.quotas.clone());
                        if let Some(limit) = quota.limit {
                            let free = limit.saturating_sub(quota.usage());
                            let deficit = batch_bytes.saturating_sub(free);
                            if deficit > 0 {
                                let _ = state.client.request_reclaim(gpu, deficit);
                            }
                        }
                    }
                }
            }
            Self::create_and_publish_segments(state, &plane_refs, &missing)?;
            let create_ms = t_create.elapsed().as_millis() as u64;
            if total_found + missing_count >= 64 {
                tracing::info!(
                    device = configs[0].device.0,
                    planes = configs.len(),
                    imported = total_found,
                    created = missing_count,
                    fetch_ms,
                    import_ms,
                    create_ms,
                    "mapped segmented storage planes"
                );
            }

            let mut out = Vec::with_capacity(configs.len());
            for ((config, item), ((storage, _), created)) in configs
                .iter()
                .zip(fetched)
                .zip(imported.into_iter().zip(created_flags))
            {
                let gpu = state.gpu(config.device)?;
                state
                    .storages
                    .insert(storage.address(), Arc::downgrade(&storage));
                let mut part_offset = 0u64;
                for (index, key) in item.keys.iter().enumerate() {
                    let part = &config.parts[index];
                    let part_len = part.length as u64;
                    if let Some(key) = key
                        && storage.segment_mapped(index)?
                    {
                        state.taken.insert(*key);
                        state.retained.insert(*key);
                        Self::register_segment_buffer(
                            state,
                            *key,
                            gpu,
                            config.device,
                            &storage,
                            part_offset,
                            part_len,
                            part.kind == platform::SegmentKind::DualReadOnly,
                        );
                    }
                    part_offset += part_len;
                }
                out.push((storage, created));
            }
            out
        };

        Ok(out)
    }

    fn segment_key(
        &self,
        config: &SegmentedConfig<'_>,
        index: usize,
    ) -> Result<Option<(Key, [u8; 16])>> {
        let part = config
            .parts
            .get(index)
            .ok_or_else(|| Error::Invalid(format!("{} has no part {index}", config.name)))?;
        if !part.is_retained() {
            return Ok(None);
        }
        let gpu = self.gpu(config.device)?;

        Ok(Some((self.part_key(config.name, part, &gpu)?, gpu)))
    }

    /// Unmaps the parts `segments` and has the Storage Server drop them.
    fn release_segments(
        &self,
        config: &SegmentedConfig<'_>,
        storage: &Storage,
        segments: &[usize],
    ) -> Result<()> {
        self.release_many(&[(config, storage)], segments)
    }

    /// Unmaps `segments` and drops Storage Server retained keys for both `segments` and
    /// already-parked `key_parts` in one retention RPC.
    fn release_segments_with_keys(
        &self,
        config: &SegmentedConfig<'_>,
        storage: &Storage,
        segments: &[usize],
        key_parts: &[usize],
    ) -> Result<()> {
        if segments.is_empty() && key_parts.is_empty() {
            return Ok(());
        }
        let unmapped = std::time::Instant::now();
        if !segments.is_empty() {
            storage.release_segments(segments)?;
        }
        let unmapping = unmapped.elapsed();

        let began = std::time::Instant::now();
        let mut state = lock(&self.state);
        let locked = began.elapsed();
        let gpu = state.gpu(config.device)?;
        let mut given = BTreeSet::new();
        for &index in key_parts {
            let Some(part) = config.parts.get(index) else {
                continue;
            };
            if !part.is_retained() {
                continue;
            }
            let key = self.part_key(config.name, part, &gpu)?;
            state.taken.remove(&key);
            if let Some(token) = state.buffer_tokens.remove(&(key, gpu)) {
                host_buffers().unregister(key, gpu, token);
            }
            given.insert(key);
        }

        let retaining = std::time::Instant::now();
        let released = self.release_keys(&mut state, &given, "giving back segments");
        tracing::info!(
            segments = segments.len(),
            parked_keys = key_parts.len(),
            planes = 1usize,
            lock_ms = locked.as_millis() as u64,
            unmap_ms = unmapping.as_millis() as u64,
            retain_ms = retaining.elapsed().as_millis() as u64,
            "the stages of a give-back of segments"
        );
        released
    }

    /// Unmaps the parts `segments` across every plane in `releases` and drops all of their
    /// retained keys at the Storage Server in a single `list` + `retain` round trip.
    fn release_many(
        &self,
        releases: &[(&SegmentedConfig<'_>, &Storage)],
        segments: &[usize],
    ) -> Result<()> {
        if releases.is_empty() || segments.is_empty() {
            return Ok(());
        }
        // Unmap segments before taking `self.state`: releasing private VMM segments re-enters
        // `StorageClient::reserve_item` to decrement `Item::Private`.
        let mut unmapping = std::time::Duration::ZERO;
        for &(_, storage) in releases {
            let unmapped = std::time::Instant::now();
            storage.release_segments(segments)?;
            unmapping += unmapped.elapsed();
        }

        let began = std::time::Instant::now();
        let mut state = lock(&self.state);
        let locked = began.elapsed();
        let mut given = BTreeSet::new();
        for &(config, _) in releases {
            let gpu = state.gpu(config.device)?;
            for &index in segments {
                let part = &config.parts[index];
                if !part.is_retained() {
                    continue;
                }
                let key = self.part_key(config.name, part, &gpu)?;
                state.taken.remove(&key);
                if let Some(token) = state.buffer_tokens.remove(&(key, gpu)) {
                    host_buffers().unregister(key, gpu, token);
                }
                given.insert(key);
            }
        }

        let retaining = std::time::Instant::now();
        let released = self.release_keys(&mut state, &given, "giving back segments");
        // The stages of a give-back: the wait for the client's lock, the driver's unmaps and
        // releases of the mapped parts, and the Storage Server's retain of the keys kept, which
        // frees the parts given back there.
        tracing::info!(
            segments = segments.len(),
            planes = releases.len(),
            lock_ms = locked.as_millis() as u64,
            unmap_ms = unmapping.as_millis() as u64,
            retain_ms = retaining.elapsed().as_millis() as u64,
            "the stages of a give-back of segments"
        );
        released
    }

    /// Creates the parts `segments` again, as segments of the rank's own, and publishes them.
    fn restore_segments(
        &self,
        config: &SegmentedConfig<'_>,
        storage: &Storage,
        segments: &[usize],
    ) -> Result<()> {
        self.restore_many(&[(config, storage)], segments)
    }

    /// Creates the parts `segments` across every plane in `restores` (packed into one VMM
    /// allocation per segment) and publishes all retained parts in one atomic `put` so a mid-grow
    /// crash cannot leave one plane published without the other.
    fn restore_many(
        &self,
        restores: &[(&SegmentedConfig<'_>, &Storage)],
        segments: &[usize],
    ) -> Result<()> {
        if restores.is_empty() || segments.is_empty() {
            return Ok(());
        }
        // Allocate non-retained process-local segments outside `self.state` because their private
        // VMM reservations re-enter `StorageClient::reserve_item`.
        let mut created_local: Vec<(&Storage, Vec<usize>)> = Vec::new();
        let local_result: Result<()> = (|| {
            for &(config, storage) in restores {
                let mut local_parts = Vec::new();
                for &part_idx in segments {
                    let part = &config.parts[part_idx];
                    if part.kind == platform::SegmentKind::Guard || part.is_retained() {
                        continue;
                    }
                    if config.dual {
                        storage.create_segment_local_pooled(part_idx, self.epoch, part.length)?;
                    } else {
                        storage.create_segment(part_idx)?;
                    }
                    local_parts.push(part_idx);
                }
                if !local_parts.is_empty() {
                    created_local.push((storage, local_parts));
                }
            }
            Ok(())
        })();
        if let Err(error) = local_result {
            for (storage, parts) in created_local {
                let _ = storage.release_segments(&parts);
            }
            return Err(error);
        }

        let retained_result: Result<()> = {
            let mut state = lock(&self.state);
            let mut requests = Vec::with_capacity(restores.len() * segments.len());
            let mut keys = Vec::with_capacity(restores.len() * segments.len());
            for (plane_idx, &(config, _)) in restores.iter().enumerate() {
                let gpu = state.gpu(config.device)?;
                for &part_idx in segments {
                    let part = &config.parts[part_idx];
                    if part.kind == platform::SegmentKind::Guard || !part.is_retained() {
                        continue;
                    }
                    let key = self.part_key(config.name, part, &gpu)?;
                    requests.push((plane_idx, part_idx, key));
                    keys.push(key);
                }
            }
            Self::create_and_publish_segments(&mut state, restores, &requests)?;

            for &(plane_idx, part_idx, key) in &requests {
                let (config, storage) = restores[plane_idx];
                let gpu = state.gpu(config.device)?;
                if let Some(arc_storage) = state
                    .storages
                    .get(&storage.address())
                    .and_then(Weak::upgrade)
                {
                    let part_offset: u64 = config.parts[..part_idx]
                        .iter()
                        .map(|p| p.length as u64)
                        .sum();
                    let part = &config.parts[part_idx];
                    Self::register_segment_buffer(
                        &mut state,
                        key,
                        gpu,
                        config.device,
                        &arc_storage,
                        part_offset,
                        part.length as u64,
                        part.kind == platform::SegmentKind::DualReadOnly,
                    );
                }
            }
            state.taken.extend(keys.iter().copied());
            state.retained.extend(keys);
            Ok(())
        };
        if let Err(error) = retained_result {
            for (storage, parts) in created_local {
                let _ = storage.release_segments(&parts);
            }
            return Err(error);
        }
        Ok(())
    }

    /// Zero-copy maps existing retained segment parts `segments` from the Storage Server in
    /// `Mode::Standby` without allocating new physical memory or zeroing their contents. Maps
    /// only the contiguous leading prefix of `segments` still held by the server and releases
    /// any non-contiguous tail keys immediately so the arena's mapped extent stays gap-free.
    fn import_existing_segments(
        &self,
        config: &SegmentedConfig<'_>,
        storage: &Storage,
        segments: &[usize],
    ) -> Result<usize> {
        if segments.is_empty() {
            return Ok(0);
        }
        let mut wanted_keys: Vec<(usize, Key)> = Vec::with_capacity(segments.len());
        let found: BTreeMap<Key, OwnedFd> = {
            let mut state = lock(&self.state);
            let gpu = state.gpu(config.device)?;
            let mut keys = Vec::with_capacity(segments.len());
            let mut by_key = BTreeMap::new();
            for &part_idx in segments {
                let Some(part) = config.parts.get(part_idx) else {
                    return Err(Error::Invalid(format!(
                        "{} has no part {part_idx}",
                        config.name
                    )));
                };
                if part.kind == platform::SegmentKind::Guard || !part.is_retained() {
                    break;
                }
                let key = self.part_key(config.name, part, &gpu)?;
                wanted_keys.push((part_idx, key));
                keys.push(key);
                by_key.insert(key, part_idx);
            }
            if keys.is_empty() {
                return Ok(0);
            }
            let (got, descriptors) = state
                .client
                .get(keys, Mode::Standby, Vec::new())
                .map_err(|error| storage_error("importing shared cache segments", error))?;
            let mut storages: Vec<Option<(StorageRecord, OwnedFd)>> = got
                .storages
                .into_iter()
                .zip(descriptors)
                .map(Some)
                .collect();
            let mut found = BTreeMap::new();
            for tensor in &got.tensors {
                let (record, descriptor) = storages
                    .get_mut(tensor.storage as usize)
                    .and_then(Option::take)
                    .ok_or_else(|| Error::Interface("a retained segment was named twice".into()))?;
                let Some(&part_idx) = by_key.get(&tensor.key) else {
                    return Err(Error::Interface("an unasked segment was found".into()));
                };
                let part_len = config.parts[part_idx].length as u64;
                if tensor.offset != 0 || record.bytes != part_len {
                    return Err(Error::Interface(
                        "a retained segment does not match its storage".into(),
                    ));
                }
                found.insert(tensor.key, descriptor);
            }
            found
        };

        // Keep only the contiguous leading prefix so mapped segments never contain a gap.
        let mut found = found;
        let mut imports: Vec<(usize, OwnedFd)> = Vec::new();
        let mut kept_keys: Vec<Key> = Vec::new();
        let mut skipped_keys: BTreeSet<Key> = BTreeSet::new();
        let mut hit_gap = false;
        for &(part_idx, key) in &wanted_keys {
            if let Some(fd) = found.remove(&key) {
                if hit_gap {
                    skipped_keys.insert(key);
                } else {
                    imports.push((part_idx, fd));
                    kept_keys.push(key);
                }
            } else {
                hit_gap = true;
            }
        }
        let mapped_count = imports.len();
        if mapped_count > 0 {
            let refs: Vec<(usize, &OwnedFd)> = imports.iter().map(|(idx, fd)| (*idx, fd)).collect();
            if let Err(error) = storage.import_segments(&refs) {
                let drop_keys: BTreeSet<Key> = kept_keys.into_iter().chain(skipped_keys).collect();
                let mut state = lock(&self.state);
                let _ = self.release_keys(&mut state, &drop_keys, "undoing failed shared import");
                return Err(error);
            }
        }
        {
            let mut state = lock(&self.state);
            let gpu = state.gpu(config.device)?;
            let arc_storage = state
                .storages
                .get(&storage.address())
                .and_then(Weak::upgrade);
            if let Some(arc_storage) = arc_storage {
                for &(part_idx, _) in &imports {
                    if let Some((_, key)) = wanted_keys.iter().find(|(idx, _)| *idx == part_idx) {
                        let part_offset: u64 = config.parts[..part_idx]
                            .iter()
                            .map(|p| p.length as u64)
                            .sum();
                        let part = &config.parts[part_idx];
                        Self::register_segment_buffer(
                            &mut state,
                            *key,
                            gpu,
                            config.device,
                            &arc_storage,
                            part_offset,
                            part.length as u64,
                            part.kind == platform::SegmentKind::DualReadOnly,
                        );
                    }
                }
            }
            state.taken.extend(kept_keys.iter().copied());
            state.retained.extend(kept_keys);
            if !skipped_keys.is_empty() {
                let _ = self.release_keys(
                    &mut state,
                    &skipped_keys,
                    "releasing non-contiguous shared segments",
                );
            }
        }
        Ok(mapped_count)
    }
}

/// Maps into `storage`, a segmented storage whose retained part `index` is named by
/// `keys[index]`, every part `found` holds the descriptor of, all at once
/// (`Storage::import_segments`), and returns which parts were mapped.
///
/// # Errors
///
/// What the device refuses of a mapping.
fn import_found(
    storage: &Storage,
    keys: &[Option<Key>],
    mut found: BTreeMap<Key, OwnedFd>,
) -> Result<Vec<bool>> {
    let imports: Vec<(usize, OwnedFd)> = keys
        .iter()
        .enumerate()
        .filter_map(|(index, key)| {
            key.as_ref()
                .and_then(|key| found.remove(key))
                .map(|descriptor| (index, descriptor))
        })
        .collect();
    let lent: Vec<(usize, &OwnedFd)> = imports
        .iter()
        .map(|(index, descriptor)| (*index, descriptor))
        .collect();
    storage.import_segments(&lent)?;

    let mut imported = vec![false; keys.len()];
    for (index, _) in &imports {
        imported[*index] = true;
    }
    Ok(imported)
}

/// The record of the one-dimensional byte tensor of `bytes` bytes at byte `offset` of the first
/// storage a `put` names (the caller sets [`TensorRecord::storage`] for another). The server
/// never interprets a tensor's bytes, so every storage this crate publishes is stated as bytes;
/// its owner knows what they hold.
pub(super) fn byte_tensor(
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

/// Bytes of exclusive tensors on `gpu` retained exclusively by `(scope, epoch)` that this rank
/// has not yet taken.
///
/// Uses each tensor's own byte span (`shape` product for `uint8` byte tensors) rather than
/// `tensor.storage_bytes`, because packed KV segments place multiple exclusive tensors inside one
/// shared physical VMM allocation; summing `storage_bytes` across them would overcount by the
/// number of parts per segment.
fn untaken_device_bytes(
    listing: &storage::Listing,
    scope: &Scope,
    epoch: u64,
    gpu: [u8; 16],
    taken: &BTreeSet<Key>,
) -> u64 {
    listing
        .tensors
        .iter()
        .filter(|tensor| {
            tensor.access == Sharing::Private
                && tensor.location == Location::Device { gpu }
                && tensor
                    .retainers
                    .iter()
                    .any(|retainer| retainer.scope == *scope && retainer.epoch == epoch)
                && tensor
                    .retainers
                    .iter()
                    .all(|retainer| retainer.epoch == epoch)
                && !taken.contains(&tensor.key)
        })
        .map(|tensor| {
            if tensor.dtype == "uint8" && !tensor.shape.is_empty() {
                tensor
                    .shape
                    .iter()
                    .copied()
                    .fold(1_u64, u64::saturating_mul)
            } else {
                tensor.storage_bytes
            }
        })
        .sum()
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

#[cfg(test)]
mod tests {
    use super::*;

    /// A lost rank's relaunch takes the parts of every segmented storage its predecessor left:
    /// the first of them that creates a part releases only what its own predecessor left under
    /// other keys, never the parts of the storages the rank takes after it, which those then map
    /// rather than create anew.
    #[test]
    fn a_relaunched_storage_that_creates_parts_leaves_the_next_storage_s_parts() {
        use crate::storage::exclusive::CacheSegment;
        use storage::Claimant;
        use testkit::serving::{DEPLOYMENT, StorageServer};

        const EPOCH: u64 = 2;
        const KEYS: &str = "prefix_cache.key.values";
        const VALUES: &str = "prefix_cache.value.values";

        let server = StorageServer::start();
        let scope = Scope {
            deployment: DEPLOYMENT.into(),
            group: "model-0".into(),
            rank: 0,
        };
        let mut head = Client::connect(
            &server.socket,
            Role::Head {
                deployment: DEPLOYMENT.into(),
                epoch: EPOCH,
                generation: 6,
                claim: None,
            },
        )
        .unwrap();
        let claim = head
            .claim(Claimant::Head, EPOCH, vec![scope.clone()], Vec::new())
            .unwrap();

        // The lost rank (launch generation 6) left its parts of segment 2/0 of the key and the
        // value planes, and a part of the key plane of another length that its relaunch does
        // not ask for. The server never interprets a storage, so host storage stands in for them.
        let (found, next, stale, created) =
            (Key([1; 32]), Key([2; 32]), Key([3; 32]), Key([4; 32]));
        let parts = [
            (found, format!("{KEYS}#0/0"), 4096),
            (next, format!("{VALUES}#0/0"), 4096),
            (stale, format!("{KEYS}#0/0"), 8192),
        ];
        let mut lost = Client::connect(
            &server.socket,
            Role::Worker {
                scope: scope.clone(),
                generation: 6,
                claim,
                epoch: EPOCH,
            },
        )
        .unwrap();
        let mut tensors = Vec::new();
        let mut storages = Vec::new();
        for (index, (key, name, bytes)) in parts.iter().enumerate() {
            let segment = Segment {
                epoch: EPOCH,
                ordinal: 0,
            };
            let (storage, _, _) = lost
                .allocate(Location::Host { numa_node: None }, *bytes, Some(segment))
                .unwrap();
            let mut tensor = byte_tensor(*key, name.clone(), 0, *bytes, Sharing::Private);
            tensor.storage = index as u32;
            tensors.push(tensor);
            storages.push(storage);
        }
        lost.put(storages, tensors).unwrap();
        drop(lost);

        // The relaunch (generation 7) takes its key plane of segments 2/0, which its predecessor
        // left, and 2/1, which it creates.
        let launch = StorageLaunch {
            socket: server.socket.to_string_lossy().into_owned(),
            deployment: DEPLOYMENT.into(),
            claim: claim.0,
            tcp: None,
            peers: Vec::new(),
            epoch: EPOCH,
            standby: false,
            standby_storage: StandbyStorage::default(),
        };
        let relaunch = StorageClient::connect_rank(&launch, "model-0", 0, 7).unwrap();
        let part = |ordinal| SegmentPart {
            length: 4096,
            column: 0,
            segment: CacheSegment {
                epoch: EPOCH,
                ordinal,
                units: 1,
            },
            create: true,
            kind: platform::SegmentKind::ReadWrite,
            local: false,
        };
        let key_parts = [part(0), part(1)];
        let config = SegmentedConfig {
            name: KEYS,
            device: DeviceId(0),
            parts: &key_parts,
            access: &[],
            spares: &[],
            dual: false,
        };
        let mut state = lock(&relaunch.state);
        let (got, _descriptors) = relaunch
            .take_parts(&mut state, &config, &[Some(found), Some(created)])
            .unwrap();
        assert_eq!(got.missing, [created]);
        let taken: Vec<Key> = got.tensors.iter().map(|tensor| tensor.key).collect();
        assert_eq!(taken, [found]);

        // Before creating 2/1 it released the stale part of its own plane; the value plane's part
        // stays for the value plane, which the rank takes next.
        let listing = state.client.list().unwrap();
        let retained: BTreeSet<Key> = listing
            .tensors
            .iter()
            .filter(|tensor| relaunch.retains(tensor))
            .map(|tensor| tensor.key)
            .collect();
        assert_eq!(retained, BTreeSet::from([found, next]));
    }

    /// A relaunch after a predecessor was killed mid-grow (having published ungranted segments of
    /// one plane before `grant`) takes only the buffer pool's granted segments (`create == true`)
    /// and releases the orphaned ungranted segments of that plane without touching the next plane.
    #[test]
    fn a_relaunch_releases_ungranted_orphan_segments_from_an_interrupted_grow() {
        use crate::storage::exclusive::CacheSegment;
        use storage::Claimant;
        use testkit::serving::{DEPLOYMENT, StorageServer};

        const EPOCH: u64 = 2;
        const KEYS: &str = "prefix_cache.key.values";
        const VALUES: &str = "prefix_cache.value.values";

        let server = StorageServer::start();
        let scope = Scope {
            deployment: DEPLOYMENT.into(),
            group: "model-0".into(),
            rank: 0,
        };
        let mut head = Client::connect(
            &server.socket,
            Role::Head {
                deployment: DEPLOYMENT.into(),
                epoch: EPOCH,
                generation: 6,
                claim: None,
            },
        )
        .unwrap();
        let claim = head
            .claim(Claimant::Head, EPOCH, vec![scope.clone()], Vec::new())
            .unwrap();

        // Predecessor had segment 0 granted on both planes, then published segment 1 of the key
        // plane before being killed mid-grow (before publishing value segment 1 or calling grant).
        let (key0, key1_orphan, val0) = (Key([11; 32]), Key([12; 32]), Key([13; 32]));
        let parts = [
            (key0, format!("{KEYS}#0/0"), 0_u32),
            (key1_orphan, format!("{KEYS}#0/1"), 1_u32),
            (val0, format!("{VALUES}#0/0"), 0_u32),
        ];
        let mut lost = Client::connect(
            &server.socket,
            Role::Worker {
                scope: scope.clone(),
                generation: 6,
                claim,
                epoch: EPOCH,
            },
        )
        .unwrap();
        let mut tensors = Vec::new();
        let mut storages = Vec::new();
        for (index, (key, name, ordinal)) in parts.iter().enumerate() {
            let segment = Segment {
                epoch: EPOCH,
                ordinal: *ordinal,
            };
            let (storage, _, _) = lost
                .allocate(Location::Host { numa_node: None }, 4096, Some(segment))
                .unwrap();
            let mut tensor = byte_tensor(*key, name.clone(), 0, 4096, Sharing::Private);
            tensor.storage = index as u32;
            tensors.push(tensor);
            storages.push(storage);
        }
        lost.put(storages, tensors).unwrap();
        drop(lost);

        // Relaunch opens against the buffer pool's granted table: segment 0 granted (`create = true`),
        // segment 1 ungranted (`create = false`).
        let launch = StorageLaunch {
            socket: server.socket.to_string_lossy().into_owned(),
            deployment: DEPLOYMENT.into(),
            claim: claim.0,
            tcp: None,
            peers: Vec::new(),
            epoch: EPOCH,
            standby: false,
            standby_storage: StandbyStorage::default(),
        };
        let relaunch = StorageClient::connect_rank(&launch, "model-0", 0, 7).unwrap();
        let part = |ordinal, create| SegmentPart {
            length: 4096,
            column: 0,
            segment: CacheSegment {
                epoch: EPOCH,
                ordinal,
                units: 1,
            },
            create,
            kind: platform::SegmentKind::ReadWrite,
            local: false,
        };
        let key_parts = [part(0, true), part(1, false)];
        let config = SegmentedConfig {
            name: KEYS,
            device: DeviceId(0),
            parts: &key_parts,
            access: &[],
            spares: &[],
            dual: false,
        };
        let mut state = lock(&relaunch.state);
        let (got, _descriptors) = relaunch
            .take_parts(&mut state, &config, &[Some(key0), Some(key1_orphan)])
            .unwrap();
        assert!(got.missing.is_empty());
        let taken: Vec<Key> = got.tensors.iter().map(|tensor| tensor.key).collect();
        assert_eq!(taken, [key0]);

        // The orphaned key segment 1 was dropped so subsequent grows can republish it cleanly,
        // while segment 0 of both planes stays retained.
        let listing = state.client.list().unwrap();
        let retained: BTreeSet<Key> = listing
            .tensors
            .iter()
            .filter(|tensor| relaunch.retains(tensor))
            .map(|tensor| tensor.key)
            .collect();
        assert_eq!(retained, BTreeSet::from([key0, val0]));
    }

    /// Packed KV segments publish multiple exclusive `uint8` tensors backed by one shared
    /// `StorageRecord`; `untaken_device_bytes` must count each tensor's own span rather than
    /// overcounting the shared storage's full byte length once per tensor.
    #[test]
    fn untaken_device_bytes_does_not_overcount_packed_shared_storage() {
        let gpu = [7_u8; 16];
        let scope = Scope {
            deployment: "dep".into(),
            group: "model-0".into(),
            rank: 0,
        };
        let retainer = storage::protocol::Retainer {
            scope: scope.clone(),
            epoch: 3,
        };
        let mut tensors = Vec::new();
        for i in 0_u8..4 {
            tensors.push(TensorListing {
                key: Key([i + 1; 32]),
                name: format!("prefix_cache.key.values#{i}/0"),
                scopes: vec![scope.clone()],
                retainers: vec![retainer.clone()],
                location: Location::Device { gpu },
                storage_bytes: 4 * 4096,
                dtype: "uint8".into(),
                shape: vec![4096],
                access: Sharing::Private,
                writer: None,
                publisher: 3,
                private: false,
            });
        }
        let listing = storage::Listing {
            tensors,
            device_bytes: Vec::new(),
            host_bytes: Vec::new(),
            deployments: Vec::new(),
            connector: false,
            children: Vec::new(),
            transfer: None,
            quotas: Vec::new(),
            buffer_pools: Vec::new(),
        };

        let all_untaken = untaken_device_bytes(&listing, &scope, 3, gpu, &BTreeSet::new());
        assert_eq!(all_untaken, 4 * 4096);

        let one_taken =
            untaken_device_bytes(&listing, &scope, 3, gpu, &BTreeSet::from([Key([1; 32])]));
        assert_eq!(one_taken, 3 * 4096);
    }

    /// `DeviceAccountingHub` must route `end_window` to the exact slot backend that called
    /// `begin_window`, even when a newer co-resident epoch slot registers while the window is
    /// still open; otherwise the Storage Server leaks the prior owner's exclusive device window.
    #[test]
    fn device_accounting_hub_pairs_window_owner_across_slot_registration() {
        struct RecordingSlot {
            id: u64,
            events: Arc<Mutex<Vec<(u64, &'static str)>>>,
        }

        impl StorageAccounting for RecordingSlot {
            fn charge(&self, _device: DeviceId, _total_bytes: u64) -> platform::Result<()> {
                self.events.lock().unwrap().push((self.id, "charge"));
                Ok(())
            }

            fn begin_window(&self, _device: DeviceId) -> platform::Result<()> {
                self.events.lock().unwrap().push((self.id, "begin"));
                Ok(())
            }

            fn end_window(
                &self,
                _device: DeviceId,
                _tag: StorageTag,
                _bytes: u64,
            ) -> platform::Result<()> {
                self.events.lock().unwrap().push((self.id, "end"));
                Ok(())
            }

            fn reclaim(&self, _device: DeviceId, _bytes: u64) -> platform::Result<bool> {
                Ok(false)
            }
        }

        let events = Arc::new(Mutex::new(Vec::new()));
        let slot1 = Arc::new(RecordingSlot {
            id: 1,
            events: Arc::clone(&events),
        });
        let slot2 = Arc::new(RecordingSlot {
            id: 2,
            events: Arc::clone(&events),
        });
        let hub = DeviceAccountingHub {
            device: DeviceId(0),
            slots: Mutex::new(vec![(1, 1, Arc::clone(&slot1))]),
            window_holder: Mutex::new(None),
            platform_guard: Mutex::new(None),
        };

        hub.begin_window(DeviceId(0)).unwrap();
        // A newer co-resident slot registers before `end_window` runs.
        hub.slots.lock().unwrap().push((2, 2, Arc::clone(&slot2)));
        hub.end_window(DeviceId(0), StorageTag::Process, 1024)
            .unwrap();

        // Subsequent windows use the newer active slot end-to-end.
        hub.begin_window(DeviceId(0)).unwrap();
        hub.end_window(DeviceId(0), StorageTag::Process, 2048)
            .unwrap();

        assert_eq!(
            *events.lock().unwrap(),
            vec![(1, "begin"), (1, "end"), (2, "begin"), (2, "end")]
        );
    }

    /// Retiring an earlier co-resident `EpochSlot` must zero `StorageTag::Process` on its
    /// dedicated window connection (not just its main rank connection) so `DisconnectProc` leaves
    /// `0` `lost` bytes, and syncing the surviving slot must keep `StorageTag::Process` exclusively
    /// on the surviving window connection so subsequent `WindowEnd` reductions actually lower the
    /// GPU ledger instead of being masked by a stale peak on the surviving main rank connection.
    #[test]
    fn slot_retirement_clears_window_connection_and_keeps_process_off_survivor_main() {
        use storage::Claimant;
        use testkit::serving::{DEPLOYMENT, StorageServer};

        let server = StorageServer::start();
        let gpu = [0x99_u8; 16];
        let total = 32_u64 << 30;
        let limit = 24_u64 << 30;
        let scope = Scope {
            deployment: DEPLOYMENT.into(),
            group: "model".into(),
            rank: 0,
        };
        // Use a high fake device ordinal isolated from any real CUDA device.
        let device = DeviceId(917);

        let mut head = Client::connect(
            &server.socket,
            Role::Head {
                deployment: DEPLOYMENT.into(),
                epoch: 1,
                generation: 1,
                claim: None,
            },
        )
        .unwrap();
        let claim1 = head
            .claim(Claimant::Head, 1, vec![scope.clone()], Vec::new())
            .unwrap();
        let claim2 = head
            .claim(Claimant::Head, 2, vec![scope.clone()], Vec::new())
            .unwrap();

        let connect_slot = |epoch: u64, claim: Claim| -> Arc<ServingAccounting> {
            let role = Role::Worker {
                scope: scope.clone(),
                generation: epoch,
                claim,
                epoch,
            };
            let mut main = Client::connect(&server.socket, role.clone()).unwrap();
            main.reserve(gpu, total, Some(limit), Vec::new()).unwrap();
            let dedicated = Client::connect(&server.socket, role).unwrap();
            let storage_client = Arc::new(StorageClient {
                deployment: DEPLOYMENT.into(),
                scope: Some(scope.clone()),
                epoch,
                state: Mutex::new(State {
                    client: main,
                    gpus: BTreeMap::from([(device.0, gpu)]),
                    retained: BTreeSet::new(),
                    retained_synced: false,
                    elsewhere: BTreeSet::new(),
                    taken: BTreeSet::new(),
                    storages: HashMap::new(),
                    buffer_tokens: HashMap::new(),
                }),
                session: None,
                window_launch: None,
            });
            Arc::new(ServingAccounting {
                this: storage_client,
                tag: StorageTag::Private,
                gpu,
                total,
                client: Mutex::new(dedicated),
            })
        };

        let slot1 = connect_slot(1, claim1);
        let slot2 = connect_slot(2, claim2);

        // Register a DeviceAccountingHub with both co-resident slots (epoch 1 retiring, epoch 2
        // surviving) on `device`.
        let hub = Arc::new(DeviceAccountingHub {
            device,
            slots: Mutex::new(vec![(1, 1, Arc::clone(&slot1)), (2, 2, Arc::clone(&slot2))]),
            window_holder: Mutex::new(None),
            platform_guard: Mutex::new(None),
        });
        let pguard =
            platform::private::register(device, Arc::clone(&hub) as Arc<dyn StorageAccounting>)
                .unwrap();
        *lock(&hub.platform_guard) = Some(pguard);

        // Epoch 1 books 2 GiB Private on `slot1.this` and 6 GiB Process on `slot1.client`.
        slot1.charge(device, 2 << 30).unwrap();
        slot1.begin_window(device).unwrap();
        slot1
            .end_window(device, StorageTag::Process, 6 << 30)
            .unwrap();

        // Epoch 2 books 4 GiB Private on `slot2.this` and 6 GiB Process on `slot2.client`.
        slot2.charge(device, 4 << 30).unwrap();
        let w =
            platform::private::MeasuredWindow::enter(device, StorageTag::Process, 6 << 30).unwrap();
        w.settle_total(6 << 30).unwrap();

        // Drop epoch 1's SlotAccountingGuard while epoch 2 survives.
        drop(SlotAccountingGuard(SlotAccountingKind::Multiplexed {
            hub: Arc::clone(&hub),
            token: 1,
        }));
        drop(slot1);

        // Verify epoch 1 left ZERO bytes (no leaked Process/Private in `lost`), even before
        // `claim(retire=[1])`.
        let quota_after_retire = lock(&slot2.this.state)
            .client
            .usage(vec![gpu])
            .unwrap()
            .quotas
            .into_iter()
            .next()
            .unwrap();
        let ep1_bytes: u64 = quota_after_retire
            .reservations
            .iter()
            .filter(|item| item.epochs.contains(&1))
            .map(|item| item.bytes)
            .sum();
        assert_eq!(ep1_bytes, 0, "retiring slot must leave 0 bytes in ledger");

        // Now settle epoch 2's Process DOWN from 6 GiB to 3 GiB via its MeasurementWindow:
        // because `sync_survivor` never wrote Process onto `slot2.this`, the Storage Server
        // ledger must reflect the exact reduced 3 GiB (no 6 GiB stale peak).
        let w2 =
            platform::private::MeasuredWindow::enter(device, StorageTag::Process, 6 << 30).unwrap();
        w2.settle_total(3 << 30).unwrap();

        let quota_after_settle = lock(&slot2.this.state)
            .client
            .usage(vec![gpu])
            .unwrap()
            .quotas
            .into_iter()
            .next()
            .unwrap();
        let ep2_process: u64 = quota_after_settle
            .reservations
            .iter()
            .filter(|item| item.epochs.contains(&2) && item.tag == StorageTag::Process)
            .map(|item| item.bytes)
            .sum();
        assert_eq!(
            ep2_process,
            3 << 30,
            "surviving epoch Process must lower cleanly with no stale peak on main connection"
        );

        // Clean up the final slot on `device`.
        drop(SlotAccountingGuard(SlotAccountingKind::Multiplexed {
            hub,
            token: 2,
        }));
        drop(slot2);
    }
}
