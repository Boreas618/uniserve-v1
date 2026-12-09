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
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock, Weak};

use anyhow::Context as _;
use platform::DeviceId;
use platform::private::StorageAccounting;
use proto::request::StandbyStorage;
use serde::{Deserialize, Serialize};
use service::lock;
use storage::protocol::{ErrorKind, Request, Response, Sharing, UnitRun};
use storage::runtime::{Open, Opened};
use storage::{Claim, Client, Key, Location, Quota, Role, Scope, StorageTag, TensorRecord};

use accounting::{
    DeviceAccountingHub, NEXT_ACCOUNTING_TOKEN, ServingAccounting, ShadowAccounting,
    SlotAccountingKind,
};
pub(crate) use accounting::{ReclaimGpuInfo, SlotAccountingGuard};
use transport::{FullDuplex, unexpected_response};

use crate::error::{Error, Result};
use crate::storage::allocation::Storage;
use crate::storage::capacity::CapacityPlanner;
use crate::storage::exclusive::{CachePlaneRun, SegmentPart};
use crate::storage::pool::local_copy::{DeviceBufferRegistry, LiveDeviceBuffer};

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
    /// Host-owned registry of live in-process device buffers for zero-IPC P2P copies across
    /// co-resident `EpochSlot`s.
    buffers: Arc<DeviceBufferRegistry>,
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
    /// `import_existing_segments` can pin keepalives in `buffers` without extending
    /// storage lifetime past `Arena::drop`.
    storages: HashMap<u64, Weak<Storage>>,
    /// Host-owned device buffer registry used for segment registration and cleanup on drop.
    buffers: Arc<DeviceBufferRegistry>,
    /// Registrations placed by this rank in `buffers` for in-process zero-IPC P2P copies,
    /// automatically unregistered on segment give-back or client drop.
    buffer_tokens: HashMap<(Key, [u8; 16]), u64>,
}

impl Drop for LocalState {
    fn drop(&mut self) {
        for ((key, gpu), token) in self.buffer_tokens.drain() {
            self.buffers.unregister(key, gpu, token);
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

    /// Registers one mapped cache segment part in the host-owned [`DeviceBufferRegistry`] for
    /// in-process zero-IPC `LocalCopy` transfers, replacing any prior registration for `(key, gpu)`.
    fn register_segment_buffer(
        &mut self,
        key: Key,
        (gpu, device): ([u8; 16], DeviceId),
        storage: &Arc<Storage>,
        (part_offset, part_len): (u64, u64),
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
        let registry = &self.buffers;
        if let Some(prev) = self.buffer_tokens.remove(&(key, gpu)) {
            registry.unregister(key, gpu, prev);
        }
        let keepalive: Arc<dyn std::any::Any + Send + Sync> =
            Arc::clone(storage) as Arc<dyn std::any::Any + Send + Sync>;
        let token = registry.register_raw(
            key,
            LiveDeviceBuffer::new(device, gpu, read_ptr, write_ptr, part_len, keepalive),
        );
        self.buffer_tokens.insert((key, gpu), token);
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

        Self::over(client, deployment.to_owned(), None, epoch, None, true)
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

        Ok(Arc::new(
            Self::over(
                client,
                launch.deployment.clone(),
                Some(scope),
                launch.epoch,
                Some((socket, role)),
                false,
            )
            .map_err(|error| storage_error("starting full-duplex storage transport", error))?,
        ))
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
    ) -> storage::Result<Self> {
        let transport = FullDuplex::from_client(client, buffer_events)?;
        let buffers = crate::process::control::host::current_device_buffers()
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
                    buffers: Arc::clone(&buffers),
                    buffer_tokens: HashMap::new(),
                }),
                session: RwLock::new(None),
                window_launch,
                buffers,
            }),
        })
    }

    /// Returns the host-owned [`DeviceBufferRegistry`] shared by all co-resident `EpochSlot`s
    /// bound to this client's `EngineHost` (or a client-local registry outside a host).
    pub(crate) fn device_buffers(&self) -> &Arc<DeviceBufferRegistry> {
        &self.inner.buffers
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
        let Some((socket, role)) = self.inner.window_launch.clone() else {
            return Ok(None);
        };
        let gpu = self.gpu(device)?;
        let total = device.total_memory()?;
        let this = Arc::clone(self);

        if tag == StorageTag::Sanitizer {
            let guard = platform::private::register_if_unregistered(device, move || {
                let dedicated = Client::connect(&socket, role)
                    .and_then(|c| FullDuplex::from_client(c, false))
                    .map_err(|error| platform::Error::InvalidArgument(error.to_string()))?;
                Ok(Arc::new(ShadowAccounting {
                    gpu,
                    total,
                    private_bytes: AtomicU64::new(0),
                    driver_bytes: AtomicU64::new(0),
                    client: dedicated,
                }) as Arc<dyn StorageAccounting>)
            })?;
            return Ok(guard.map(|guard| {
                SlotAccountingGuard(SlotAccountingKind::Standalone { _guard: guard })
            }));
        }

        let hub = DeviceAccountingHub::for_device(device);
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
        });
        let token = NEXT_ACCOUNTING_TOKEN.fetch_add(1, Ordering::Relaxed);
        {
            let mut slots = lock(&hub.slots);
            if slots.iter().any(|(_, epoch, _)| *epoch == self.inner.epoch) {
                return Ok(None);
            }
            slots.push((token, self.inner.epoch, backend));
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
    /// delegated to this engine head (`Request::LocalCopyDone`).
    pub(crate) fn local_copy_done(&self, number: u64, ok: bool, fallback: bool) -> Result<()> {
        let version = self.inner.transport.version();
        if version < storage::protocol::LOCAL_COPY_VERSION {
            return Err(storage_error(
                "reporting local copy completion",
                storage::Error::Protocol(format!(
                    "the server speaks protocol version {version}, which does not serve \
                     local_copy_done ({} required)",
                    storage::protocol::LOCAL_COPY_VERSION,
                )),
            ));
        }
        match self
            .inner
            .transport
            .request(&Request::LocalCopyDone {
                number,
                ok,
                fallback,
            })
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

    /// Registers a mapped KV segment part in the process-wide [`host_buffers()`] address table so
    /// sibling co-resident epochs inside this `hlse engine` host can resolve same-PID `LocalCopy`
    /// spans without IPC handle export/import.
    /// Updates a single process-owned ledger tag without changing the deployment's quota limit.
    fn reserve_tag(&self, device: DeviceId, total: u64, tag: StorageTag, bytes: u64) -> Result<()> {
        let gpu = self.gpu(device)?;
        self.inner
            .transport
            .reserve(gpu, total, None, None, vec![(tag, bytes)])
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
        process: u64,
        free: u64,
    ) -> Result<CapacityPlanner> {
        let scope = self.rank_scope()?;
        CapacityPlanner::from_quota(quota, scope, self.inner.epoch, kept, process, free)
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
