//! The server's backend of its device storage ledger ([`DeviceStorage`]): the only record of
//! the storage the server retains, its claims, epochs, writers, quotas, weight moves and the
//! authority over its buffer pool sessions.
//!
//! Each request that changes the ledger becomes one [`Input`]; the server then carries out every
//! output the input gave ([`Server::take`]) and answers the request from the rest. An effect on
//! the ledger's behalf (a fence, an allocation, a copy, a session's close, a storage's release)
//! is made only from an output, and what it came to is fed back by consuming that output
//! ([`Kill::exited`], [`Allocate::done`], [`Move::done`], [`Close::closed`]).
//!
//! The server's loop waits on its clients, its children and its timers at once, so it cannot
//! hand the ledger a [`machine::Backend`] whose `wait` blocks ([`machine::run`]); and carrying
//! an output out needs the rest of the server (its connections, its Transfer Server, its buffer
//! pools), which a backend borrowed beside the ledger could not reach. The server therefore
//! takes, drains and performs in the same order `machine::run` does, one input at a time.
//!
//! The ledger states deployments, scopes, locations and claimants by number. [`Names`] holds
//! what each number stands for: the names the protocol states, interned as the server first
//! sees them. GPU location IDs lie below [`HOST_LOCATION_BASE`], while host NUMA locations start
//! at [`HOST_LOCATION_BASE`].
//! host locations take the numbers past them.
//!
//! The descriptor of every storage the ledger holds lives in the server's table of storages
//! ([`Backing`]), under the ledger's number of it; a rank's part of a host region, which lives
//! with its deployment's buffer pool outside the ledger, is numbered from [`PARTS`] on, a range
//! the ledger's numbers never reach.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::os::fd::{AsFd as _, BorrowedFd, OwnedFd};
use std::sync::Arc;

use ::storage::protocol::{
    Claimant, ErrorKind, Key, Location, Mode, Role, Scope, Sharing, StorageRecord, TensorRecord,
};
use hlse_core::device_storage::{
    Allocate, AllocateBatch, ClaimantId, Close, DeploymentId, GetMode, Kill, LocationId, Output,
    ProcId, Refusal, ScopeId, StorageHolder, StorageId, StorageState, TensorAccess,
};
use hlse_core::machine::{self, Machine as _};
use serde::{Deserialize, Serialize};

pub(super) use hlse_core::device_storage::{DeviceStorage, Input};

use super::connections::Attachment;
use super::holders::SegmentHolders;
use super::{Server, quota};

/// High-bit partition separating GPU `LocationId`s (`0..HOST_LOCATION_BASE`) from host NUMA
/// `LocationId`s (`HOST_LOCATION_BASE..`), analogous to [`PARTS`] for `StorageId`.
pub(super) const HOST_LOCATION_BASE: LocationId = 1 << 31;

/// The first number of a rank's part of a host region in the server's table of storages: the
/// ledger numbers its storages from 0 up, and never reaches it.
pub(super) const PARTS: StorageId = 1 << 63;

/// One storage the server holds: its record, as its creator made it, and the descriptor that
/// keeps it alive and travels with every response that maps it.
pub(super) struct Backing {
    pub(super) record: StorageRecord,
    pub(super) descriptor: OwnedFd,
}

/// Pre-validated ledger and backing snapshot prepared off the boundary pause window inside
/// [`Store::prepare_restore`], carrying the ledger-derived [`quota::Tally`] and host index.
pub(super) struct PreparedStore {
    ledger: DeviceStorage,
    names: Names,
    storages: HashMap<StorageId, Backing>,
    host_storages: BTreeSet<StorageId>,
    totals: BTreeMap<[u8; 16], u64>,
    tally: quota::Tally,
}

impl PreparedStore {
    /// Extracts the backing descriptors back out if a newer pre-copy round supersedes this one.
    pub(super) fn into_storages(self) -> HashMap<StorageId, Backing> {
        self.storages
    }
}

/// Authoritative storage ledger, backing descriptors, interned names, ledger-derived quota
/// tallies, GPU total capacities, and monotonic change version.
///
/// All mutations to the ledger, backing table, or GPU totals flow through methods on [`Store`]
/// so the derived [`quota::Tally`], host-storage index, weights cache, and change version can
/// never drift from the authoritative ledger.
pub(super) struct Store {
    /// The descriptor of every storage the server holds, with its record: the ledger's storages
    /// by the ledger's numbers, and the parts of host regions from [`PARTS`] on.
    storages: HashMap<StorageId, Backing>,
    /// Subset of [`Self::storages`] located on the host (`Location::Host`), indexed for O(host)
    /// [`Server::host_storage`] accounting without scanning tens of thousands of GPU storages.
    host_storages: BTreeSet<StorageId>,
    /// The number the next part of a host region takes.
    next_part: StorageId,
    /// The only record of the storage the server retains, its claims, epochs, writers, quotas,
    /// weight moves and session authority ([`DeviceStorage`]).
    ledger: DeviceStorage,
    /// Monotonic counter incremented on every ledger, storage-table, or GPU-total mutation so a
    /// switchover's pre-copied ledger snapshot stays valid across the boundary without re-encoding.
    ledger_version: u64,
    /// What the ledger's numbers of deployments, scopes, locations and claimants stand for.
    pub(super) names: Names,
    /// The storage part of every quota, kept atomically synchronized with [`Self::ledger`] and
    /// [`Self::storages`] ([`quota::Tally`]).
    tally: quota::Tally,
    /// Each GPU's total storage, as the last process that reserved on it stated it.
    totals: BTreeMap<[u8; 16], u64>,
    /// Cached [`::storage::protocol::RetainedWeights`] per deployment keyed by
    /// [`Self::ledger_version`], cleared on every ledger or storage-table mutation so concurrent
    /// `Describe` / peer `Request::Weights` calls reuse one scan instead of rebuilding on every
    /// connection.
    weights_cache: HashMap<String, (u64, ::storage::protocol::RetainedWeights)>,
}

impl Store {
    /// Initializes an empty store whose GPU quota slots cover every physical GPU discovered on the
    /// host (via `/proc/driver/nvidia/gpus`, without opening a CUDA context) — and at least the
    /// host's CPU parallelism so GPU-less hosts remain able to host synthetic multi-GPU tests —
    /// with change tracking enabled from birth so every subsequent ledger mutation updates the
    /// derived quota tally automatically.
    pub(super) fn new() -> Self {
        let gpu_capacity = default_gpu_capacity();
        let mut ledger = DeviceStorage::new((0..gpu_capacity).collect());
        ledger.track_changes();
        Self {
            storages: HashMap::new(),
            host_storages: BTreeSet::new(),
            next_part: PARTS,
            ledger,
            ledger_version: 0,
            names: Names::with_gpu_capacity(gpu_capacity),
            tally: quota::Tally::default(),
            totals: BTreeMap::new(),
            weights_cache: HashMap::new(),
        }
    }

    /// Validates a switchover [`hlse_core::device_storage::Image`] and derives its [`quota::Tally`]
    /// and host-storage index directly from the authoritative ledger inside [`Store`].
    pub(super) fn prepare_restore(
        image: hlse_core::device_storage::Image,
        names: Names,
        storages: HashMap<StorageId, Backing>,
        totals: BTreeMap<[u8; 16], u64>,
    ) -> Option<PreparedStore> {
        let mut ledger = DeviceStorage::restore(image)?;
        let tally = quota::Tally::from_ledger(&ledger, &names, &storages);
        ledger.track_changes();
        let host_storages = storages
            .iter()
            .filter_map(|(&id, backing)| {
                matches!(backing.record.location, Location::Host { .. }).then_some(id)
            })
            .collect();
        Some(PreparedStore {
            ledger,
            names,
            storages,
            host_storages,
            totals,
            tally,
        })
    }

    /// Reconstructs live store state from a [`PreparedStore`] validated during pre-copy.
    pub(super) fn from_prepared(prepared: PreparedStore, next_part: StorageId) -> Self {
        let PreparedStore {
            ledger,
            names,
            storages,
            host_storages,
            totals,
            tally,
        } = prepared;
        Self {
            storages,
            host_storages,
            next_part,
            ledger,
            ledger_version: 0,
            names,
            tally,
            totals,
            weights_cache: HashMap::new(),
        }
    }

    /// Read-only view of the authoritative storage ledger.
    pub(super) fn ledger(&self) -> &DeviceStorage {
        &self.ledger
    }

    /// Read-only view of all storage backings (ledger storages and host-region parts).
    pub(super) fn storages(&self) -> &HashMap<StorageId, Backing> {
        &self.storages
    }

    /// Read-only lookup of one storage backing.
    pub(super) fn storage(&self, id: &StorageId) -> Option<&Backing> {
        self.storages.get(id)
    }

    /// Read-only view of host-located storage ids.
    pub(super) fn host_storages(&self) -> &BTreeSet<StorageId> {
        &self.host_storages
    }

    /// Read-only view of the latest reported total capacity per GPU.
    pub(super) fn totals(&self) -> &BTreeMap<[u8; 16], u64> {
        &self.totals
    }

    /// Next host-region part storage id (`>= PARTS`).
    pub(super) fn next_part(&self) -> StorageId {
        self.next_part
    }

    /// Current monotonic change version covering ledger, storage-table, and GPU-total mutations.
    pub(super) fn ledger_version(&self) -> u64 {
        self.ledger_version
    }

    /// Read-only view of the ledger-derived quota and segment tally.
    pub(super) fn tally(&self) -> &quota::Tally {
        &self.tally
    }

    /// Shared handle to the ledger-derived KV cache segment holder index.
    pub(super) fn segment_index(&self) -> Arc<std::sync::Mutex<super::holders::SegmentIndex>> {
        self.tally.segment_index()
    }

    /// Returns cached retained weights for `deployment` if they match the current ledger version.
    pub(super) fn cached_weights(
        &self,
        deployment: &str,
    ) -> Option<&::storage::protocol::RetainedWeights> {
        let (version, cached) = self.weights_cache.get(deployment)?;
        (*version == self.ledger_version).then_some(cached)
    }

    /// Caches `weights` for `deployment` against the current ledger version.
    pub(super) fn cache_weights(
        &mut self,
        deployment: &str,
        weights: ::storage::protocol::RetainedWeights,
    ) {
        self.weights_cache
            .insert(deployment.to_owned(), (self.ledger_version, weights));
    }

    /// Atomically applies `input` to the authoritative ledger, increments the change version,
    /// clears derived weight caches, synchronizes the derived quota tally, and drains all outputs.
    pub(super) fn apply(&mut self, input: Input) -> Vec<Output> {
        self.note_change();
        self.ledger.take(input);
        self.tally
            .sync_changes(&mut self.ledger, &self.names, &self.storages);
        machine::drain(&mut self.ledger)
    }

    /// Marks the ledger, storage table, or GPU totals changed since the last switchover snapshot.
    fn note_change(&mut self) {
        self.ledger_version = self.ledger_version.wrapping_add(1);
        self.weights_cache.clear();
    }

    /// Inserts `backing` under `storage`, keeping [`Self::host_storages`], [`Self::ledger_version`],
    /// and the derived [`Self::tally`] synchronized atomically.
    pub(super) fn insert_backing(&mut self, storage: StorageId, backing: Backing) {
        self.note_change();
        if matches!(backing.record.location, Location::Host { .. }) {
            self.host_storages.insert(storage);
        } else {
            self.host_storages.remove(&storage);
        }
        self.storages.insert(storage, backing);
        if storage < PARTS {
            self.tally
                .recount(&self.ledger, &self.names, &self.storages, storage);
        }
    }

    /// Removes `storage` from [`Self::storages`] and [`Self::host_storages`], keeping
    /// [`Self::ledger_version`] and [`Self::tally`] synchronized.
    pub(super) fn remove_backing(&mut self, storage: &StorageId) -> Option<Backing> {
        let removed = self.storages.remove(storage)?;
        self.host_storages.remove(storage);
        self.note_change();
        if *storage < PARTS {
            self.tally
                .recount(&self.ledger, &self.names, &self.storages, *storage);
        }
        Some(removed)
    }

    /// Inserts a host-region part outside the ledger's storage namespace ([`PARTS`] and up).
    pub(super) fn alloc_part(&mut self, backing: Backing) -> StorageId {
        let storage = self.next_part;
        self.next_part += 1;
        self.insert_backing(storage, backing);
        storage
    }

    /// Records the latest reported total capacity for `gpu` and bumps the ledger version.
    pub(super) fn record_total(&mut self, gpu: [u8; 16], total: u64) {
        self.totals.insert(gpu, total);
        self.note_change();
    }

    /// Clears every exported fabric handle after a Transfer Server disconnects or restarts and
    /// bumps the ledger version so any pre-copied snapshot refreshes.
    pub(super) fn clear_fabric_handles(&mut self) {
        let mut changed = false;
        for backing in self.storages.values_mut() {
            if backing.record.fabric.take().is_some() {
                changed = true;
            }
        }
        if changed {
            self.note_change();
        }
    }

    /// Resolves outbound storage attachments into borrowed descriptors in order.
    pub(super) fn resolve_attachments(&self, attachments: &[Attachment]) -> Vec<BorrowedFd<'_>> {
        attachments
            .iter()
            .filter_map(|attachment| match attachment {
                Attachment::Storage(storage) => self
                    .storages
                    .get(storage)
                    .map(|entry| entry.descriptor.as_fd()),
            })
            .collect()
    }

    /// Exhaustive field classification for switchover pre-copy and boundary validation: returns the
    /// ledger image, interned names, storage records, GPU totals, and next host-part id, proving
    /// every field of [`Store`] is either carried or deterministically derived on restore.
    #[expect(
        clippy::type_complexity,
        reason = "switchover ledger pre-copy unpacks Store's five carried components directly"
    )]
    pub(super) fn checkpoint_snapshot(
        &self,
    ) -> (
        hlse_core::device_storage::Image,
        Names,
        Vec<(StorageId, StorageRecord)>,
        Vec<([u8; 16], u64)>,
        StorageId,
    ) {
        let Self {
            storages,
            host_storages: _,
            next_part,
            ledger,
            ledger_version: _,
            names,
            tally: _,
            totals,
            weights_cache: _,
        } = self;
        (
            ledger.image(),
            names.clone(),
            storages
                .iter()
                .map(|(id, backing)| (*id, backing.record))
                .collect(),
            totals.iter().map(|(gpu, bytes)| (*gpu, *bytes)).collect(),
            *next_part,
        )
    }
}

/// What the ledger's numbers stand for, interned as the server first sees each name; carried
/// across an exec with the ledger's image.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub(super) struct Names {
    /// Deployments by number.
    deployments: Vec<String>,
    /// Worker scopes by number.
    scopes: Vec<Scope>,
    /// GPUs by location number.
    gpus: Vec<[u8; 16]>,
    /// Number of GPU quota slots initialized in the backing ledger (`<= HOST_LOCATION_BASE`).
    #[serde(default = "default_gpu_capacity")]
    gpu_capacity: LocationId,
    /// Host locations (their NUMA nodes) by location number less [`HOST_LOCATION_BASE`].
    hosts: Vec<Option<u32>>,
    /// Each deployment's claimants by the number the ledger knows them by.
    claimants: Vec<((DeploymentId, Claimant), ClaimantId)>,
}

fn default_gpu_capacity() -> LocationId {
    let discovered = platform::host_devices().map_or(0, |devices| {
        LocationId::try_from(devices.len()).unwrap_or(HOST_LOCATION_BASE - 1)
    });
    let min_slots = std::thread::available_parallelism()
        .map_or(1, std::num::NonZeroUsize::get)
        .min((HOST_LOCATION_BASE - 1) as usize) as LocationId;
    discovered.max(min_slots).min(HOST_LOCATION_BASE - 1)
}

impl Names {
    /// Creates an empty name table matching a ledger initialized with `gpu_capacity` GPU slots.
    pub(super) fn with_gpu_capacity(gpu_capacity: LocationId) -> Self {
        Self {
            gpu_capacity: gpu_capacity.min(HOST_LOCATION_BASE),
            ..Self::default()
        }
    }

    /// Whether `id` denotes a GPU location rather than a host NUMA location.
    pub(super) const fn is_gpu(id: LocationId) -> bool {
        id < HOST_LOCATION_BASE
    }

    /// Iterates the `LocationId`s of every GPU registered on this server.
    pub(super) fn gpu_ids(&self) -> std::ops::Range<LocationId> {
        0..(self.gpus.len() as LocationId)
    }
    /// Total interned entries across every table; grows monotonically as names are interned.
    pub(super) fn count(&self) -> usize {
        self.deployments.len()
            + self.scopes.len()
            + self.gpus.len()
            + self.hosts.len()
            + self.claimants.len()
    }

    /// The number of deployment `name`, interned when it has none.
    pub(super) fn deployment_id(&mut self, name: &str) -> DeploymentId {
        intern(
            &mut self.deployments,
            name,
            |known| known == name,
            str::to_owned,
        )
    }

    /// The number of deployment `name`, if the server has seen it.
    pub(super) fn find_deployment(&self, name: &str) -> Option<DeploymentId> {
        position(&self.deployments, |known| known == name)
    }

    /// The name of deployment `id`.
    pub(super) fn deployment(&self, id: DeploymentId) -> &str {
        self.deployments.get(id as usize).map_or("", String::as_str)
    }

    /// The number of `scope`, interned when it has none.
    pub(super) fn scope_id(&mut self, scope: &Scope) -> ScopeId {
        intern(
            &mut self.scopes,
            scope,
            |known| known == scope,
            Scope::clone,
        )
    }

    /// The numbers of `scopes`, interned when they have none.
    pub(super) fn scope_ids(&mut self, scopes: &[Scope]) -> Vec<ScopeId> {
        scopes.iter().map(|scope| self.scope_id(scope)).collect()
    }

    /// Scope `id`.
    pub(super) fn scope(&self, id: ScopeId) -> Option<&Scope> {
        self.scopes.get(id as usize)
    }

    /// The number of `location`, given to it when it has none; refused for a GPU past the
    /// ledger's initialized GPU slot capacity.
    pub(super) fn location_id(
        &mut self,
        location: Location,
    ) -> Result<LocationId, (ErrorKind, String)> {
        match location {
            Location::Device { gpu } => {
                let id = intern(&mut self.gpus, &gpu, |known| *known == gpu, |gpu| *gpu);
                let capacity = if self.gpu_capacity == 0 {
                    default_gpu_capacity()
                } else {
                    self.gpu_capacity
                };
                if id >= capacity {
                    self.gpus.pop();
                    return Err((
                        ErrorKind::Invalid,
                        format!(
                            "GPU {} is past the {capacity} GPUs a host's server holds quotas on",
                            ::storage::protocol::gpu_name(&gpu)
                        ),
                    ));
                }
                Ok(id)
            }
            Location::Host { numa_node } => {
                let id = intern(
                    &mut self.hosts,
                    &numa_node,
                    |known| *known == numa_node,
                    |node| *node,
                );
                Ok(HOST_LOCATION_BASE + id)
            }
        }
    }

    /// The number of `location`, if the server has seen it.
    pub(super) fn find_location(&self, location: &Location) -> Option<LocationId> {
        match location {
            Location::Device { gpu } => self.find_gpu(gpu),
            Location::Host { numa_node } => {
                position(&self.hosts, |known| known == numa_node).map(|id| HOST_LOCATION_BASE + id)
            }
        }
    }

    /// The numbers of `locations`, given to them when they have none.
    pub(super) fn location_ids(
        &mut self,
        locations: &[Location],
    ) -> Result<Vec<LocationId>, (ErrorKind, String)> {
        locations
            .iter()
            .map(|location| self.location_id(*location))
            .collect()
    }

    /// Location `id`.
    pub(super) fn location(&self, id: LocationId) -> Option<Location> {
        if Self::is_gpu(id) {
            let gpu = *self.gpus.get(id as usize)?;
            Some(Location::Device { gpu })
        } else {
            let numa_node = *self.hosts.get((id - HOST_LOCATION_BASE) as usize)?;
            Some(Location::Host { numa_node })
        }
    }

    /// The UUID of the GPU at location `id`; `None` for a host location.
    pub(super) fn gpu(&self, id: LocationId) -> Option<[u8; 16]> {
        match self.location(id)? {
            Location::Device { gpu } => Some(gpu),
            Location::Host { .. } => None,
        }
    }

    /// The location number of GPU `gpu`, if the server has seen it.
    pub(super) fn find_gpu(&self, gpu: &[u8; 16]) -> Option<LocationId> {
        position(&self.gpus, |known| known == gpu)
    }

    /// The number deployment `deployment` knows `claimant` by: the one it has, or the smallest
    /// no claimant of the deployment that `named` lists (those its epochs name) holds. `None`
    /// when every number is held.
    pub(super) fn claimant_id(
        &mut self,
        deployment: DeploymentId,
        claimant: Claimant,
        named: &BTreeSet<ClaimantId>,
    ) -> Option<ClaimantId> {
        // A number no epoch names any more is free to give again.
        self.claimants
            .retain(|((of, _), id)| *of != deployment || named.contains(id));
        if let Some((_, id)) = self
            .claimants
            .iter()
            .find(|(known, _)| *known == (deployment, claimant))
        {
            return Some(*id);
        }
        let id = (0..=ClaimantId::MAX).find(|id| {
            !named.contains(id)
                && !self
                    .claimants
                    .iter()
                    .any(|((of, _), known)| *of == deployment && known == id)
        })?;
        self.claimants.push(((deployment, claimant), id));
        Some(id)
    }

    /// The claimant deployment `deployment` knows by `id`.
    pub(super) fn claimant(&self, deployment: DeploymentId, id: ClaimantId) -> Option<Claimant> {
        self.claimants
            .iter()
            .find(|((of, _), known)| *of == deployment && *known == id)
            .map(|((_, claimant), _)| *claimant)
    }
}

/// The index of the entry `matches` finds in `known`, interning `value` when there is none.
fn intern<T, V: ?Sized>(
    known: &mut Vec<T>,
    value: &V,
    matches: impl Fn(&T) -> bool,
    own: impl FnOnce(&V) -> T,
) -> u32 {
    if let Some(id) = position(known, matches) {
        return id;
    }
    known.push(own(value));
    (known.len() - 1) as u32
}

fn position<T>(known: &[T], matches: impl Fn(&T) -> bool) -> Option<u32> {
    known.iter().position(matches).map(|id| id as u32)
}

pub(super) fn access_of(sharing: Sharing) -> TensorAccess {
    match sharing {
        Sharing::Shared => TensorAccess::Shared,
        Sharing::Private => TensorAccess::Private,
    }
}

pub(super) fn sharing_of(access: TensorAccess) -> Sharing {
    match access {
        TensorAccess::Shared => Sharing::Shared,
        TensorAccess::Private => Sharing::Private,
    }
}

pub(super) fn mode_of(mode: Mode) -> GetMode {
    match mode {
        Mode::Read => GetMode::Read,
        Mode::Write => GetMode::Write,
        Mode::Standby => GetMode::Standby,
    }
}

/// A claim token as the protocol states it ([`::storage::protocol::Claim`]), as the ledger
/// holds it.
pub(super) fn token(claim: ::storage::protocol::Claim) -> u128 {
    u128::from_le_bytes(claim.0)
}

/// A fresh claim token, from the kernel's random source (`getrandom(2)`): the ledger's secret of
/// a claim, which only the claim's holder learns and passes to the processes it launches.
pub(super) fn random_token() -> std::io::Result<u128> {
    let mut token = [0_u8; 16];
    let filled = rustix::rand::getrandom(&mut token, rustix::rand::GetRandomFlags::empty())?;
    if filled != token.len() {
        return Err(std::io::Error::other(
            "the kernel gave fewer random bytes than asked",
        ));
    }
    Ok(u128::from_le_bytes(token))
}

/// What a tensor's DLPack record states beside the ledger's facts, which the ledger carries as
/// bytes and never reads ([`hlse_core::device_storage::TensorRecord::meta`]).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(super) struct Meta {
    pub(super) name: String,
    pub(super) dtype: String,
    pub(super) shape: Vec<u64>,
    /// Strides in elements.
    pub(super) strides: Vec<u64>,
}

impl Meta {
    pub(super) fn of(record: &TensorRecord) -> Self {
        Self {
            name: record.name.clone(),
            dtype: record.dtype.clone(),
            shape: record.shape.clone(),
            strides: record.strides.clone(),
        }
    }

    pub(super) fn encode(&self) -> Vec<u8> {
        // A record of strings and integers always encodes.
        rmp_serde::to_vec_named(self).unwrap_or_default()
    }

    /// The record `bytes` encode; an empty one for bytes the server did not write.
    pub(super) fn decode(bytes: &[u8]) -> Self {
        rmp_serde::from_slice(bytes).unwrap_or(Self {
            name: String::new(),
            dtype: String::new(),
            shape: Vec::new(),
            strides: Vec::new(),
        })
    }

    /// The tensor record of `key`, `bytes` long at `offset` of storage `storage` of a response.
    pub(super) fn record(
        self,
        key: Key,
        storage: u32,
        (offset, bytes): (u64, u64),
        access: TensorAccess,
    ) -> TensorRecord {
        TensorRecord {
            key,
            name: self.name,
            storage,
            offset,
            bytes,
            dtype: self.dtype,
            shape: self.shape,
            strides: self.strides,
            access: sharing_of(access),
        }
    }
}

/// A ledger refusal as the protocol states it, for a request doing `what`.
pub(super) fn refused(reason: Refusal, what: &str) -> (ErrorKind, String) {
    let (kind, why) = match reason {
        Refusal::NotHead => (
            ErrorKind::Invalid,
            "the caller is not its deployment's connected head",
        ),
        Refusal::StaleClaim => (
            ErrorKind::Invalid,
            "the caller states no current claim of its deployment: it belongs to a previous \
             head of its deployment",
        ),
        Refusal::UnheldEpoch => (
            ErrorKind::Invalid,
            "the caller belongs to a previous head of its deployment or to an epoch its head \
             does not hold",
        ),
        Refusal::DiscardedEpoch => (
            ErrorKind::Invalid,
            "the epoch was discarded after a rolled-back trial under the current claim and \
             cannot be reclaimed",
        ),
        Refusal::BlockedByWriter => (
            ErrorKind::Held,
            "a live worker of the current head holds write access",
        ),
        Refusal::ExclusiveReadForbidden => (
            ErrorKind::Invalid,
            "an exclusive tensor is taken for writing or in standby, not read",
        ),
        Refusal::ForeignDeployment => (
            ErrorKind::Invalid,
            "another deployment retains the key at the location",
        ),
        Refusal::StorageExists => (ErrorKind::Invalid, "the storage exists already"),
        Refusal::ExclusivePutExists => (
            ErrorKind::Invalid,
            "an exclusive tensor is already retained, or lies beside another tensor",
        ),
        Refusal::HiddenCopy => (
            ErrorKind::Invalid,
            "an epoch of the deployment that is held and not published reads its copy of the \
             key at the location; another epoch's put or move takes it or merges into it only \
             once that epoch is published or discarded",
        ),
        Refusal::QuotaExceeded => (
            ErrorKind::Quota,
            "the storage would take its deployment's quota of the GPU past its limit",
        ),
        Refusal::OutsideExceeded => (
            ErrorKind::Quota,
            "the sanitizer's outside-quota reservation on the GPU would exceed its declared limit",
        ),
        Refusal::DeviceExceeded => (
            ErrorKind::Quota,
            "the storage would take the GPU's usage past its calibrated room",
        ),
        Refusal::NotStandby => (ErrorKind::Invalid, "the tensor is not held in standby"),
        Refusal::UnknownProcess => (
            ErrorKind::Invalid,
            "the caller is no connected worker the server knows",
        ),
        Refusal::NotAllocated => (
            ErrorKind::Invalid,
            "a storage is no allocation the caller holds and has not put, at that location, \
             holding that range; or its creator made none",
        ),
        Refusal::NotGpu => (
            ErrorKind::Invalid,
            "a calibration or outside-quota cap named a location that is not a GPU",
        ),
        Refusal::InvalidBatch => (
            ErrorKind::Invalid,
            "a batch allocation asked for zero storages, or its observed sizes did not match the \
             batch length",
        ),
        Refusal::ShootDownFailed => (
            ErrorKind::ShootDown,
            "a previous writer did not leave its GPU after it was killed; the GPU needs a reset",
        ),
        Refusal::Unanswered => (ErrorKind::Invalid, "nothing waits for that report"),
        Refusal::SessionOpen => (
            ErrorKind::Held,
            "the engine's session is open, or its engine's processes have not left yet",
        ),
        Refusal::NotOpener => (
            ErrorKind::Invalid,
            "this connection opened no such session, or it closes already",
        ),
        Refusal::Overflow => (
            ErrorKind::Resource,
            "a counter of the ledger would overflow",
        ),
        Refusal::Repeated => (ErrorKind::Invalid, "the request names one item twice"),
        Refusal::NotDerivable => (
            ErrorKind::Invalid,
            "a derivation names no source, or a source that is not a read-only tensor the \
             caller's scope and epoch retains",
        ),
        Refusal::CopyFailed => (
            ErrorKind::Resource,
            "the derivation's copy did not complete, or made less storage than asked",
        ),
    };
    (kind, format!("{what}: {why}"))
}

/// What one input of a request came to.
pub(super) enum Answer {
    Done(hlse_core::device_storage::Done),
    Refused(Refusal),
    /// The request waits for the fences it started, or that run already, to end.
    Wait,
    Grant(hlse_core::device_storage::Grant),
    Granting(hlse_core::device_storage::Granting),
    GrantingBatch(hlse_core::device_storage::GrantingBatch),
    Open(hlse_core::device_storage::Open),
    Allocate(hlse_core::device_storage::Allocate),
    AllocateBatch(hlse_core::device_storage::AllocateBatch),
    Moves(Vec<hlse_core::device_storage::Move>),
    Derive(hlse_core::device_storage::Derive),
    /// The input changed what it names and answered nothing (a session's close).
    Taken,
}

impl Server {
    /// Takes `input` and carries out every fence, release and session close it gave; returns
    /// what is left for the request that fed it: its response, or the allocations and copies it
    /// performs itself ([`Answer`]).
    pub(super) fn take(&mut self, input: Input) -> Answer {
        self.trace_input(&input);
        // Atomically advance the ledger, synchronize the derived quota tally, and drain every
        // output before carrying any out (carrying one out may feed the ledger an input of its
        // own, whose outputs follow these).
        let readings = self.reclaim.read(&self.store, &input);
        let outputs = self.store.apply(input);
        self.reclaim.settle(&self.store, readings);
        let mut answer = Answer::Taken;
        let mut moves = Vec::new();
        for output in outputs {
            match output {
                Output::Kill(kill) => self.fence(kill),
                Output::Release(release) => self.release_storages(release.storages()),
                Output::Close(close) => self.close_session(close),
                Output::Move(copy) => moves.push(copy),
                Output::Done(done) => answer = Answer::Done(done),
                Output::Refused { reason } => answer = Answer::Refused(reason),
                Output::Wait => answer = Answer::Wait,
                Output::Grant(grant) => answer = Answer::Grant(grant),
                Output::Granting(granting) => answer = Answer::Granting(granting),
                Output::GrantingBatch(granting) => answer = Answer::GrantingBatch(granting),
                Output::Open(open) => answer = Answer::Open(open),
                Output::Allocate(allocate) => answer = Answer::Allocate(allocate),
                Output::AllocateBatch(allocate) => answer = Answer::AllocateBatch(allocate),
                Output::Derive(derive) => answer = Answer::Derive(derive),
            }
        }
        if moves.is_empty() {
            answer
        } else {
            Answer::Moves(moves)
        }
    }

    /// Keeps `backing` for the ledger's storage `storage`: [`Store::insert_backing`] atomically
    /// updates the backing table, bumps `ledger_version`, and recounts the storage's quota entry
    /// (including its KV cache segment tag).
    pub(super) fn back(&mut self, storage: StorageId, backing: Backing) {
        self.store.insert_backing(storage, backing);
    }

    /// Takes an input that reports how an output ended, whose own answer is the ledger's alone:
    /// a refusal says the report was not one the ledger waited for, which a correct backend
    /// never makes.
    pub(super) fn report(&mut self, input: Input) {
        if let Answer::Refused(reason) = self.take(input) {
            tracing::error!(?reason, "the ledger refused a report of an output it gave");
        }
    }

    /// Reports that the allocator made none of `allocate`'s storage. The ledger frees the
    /// pending allocation and answers the allocation's request with `NotAllocated`, which the
    /// caller's own response states with the allocator's reason; any other answer is a report
    /// the ledger did not wait for.
    pub(super) fn allocation_failed(&mut self, allocate: Allocate) {
        match self.take(allocate.failed()) {
            Answer::Refused(Refusal::NotAllocated) => {}
            Answer::Refused(reason) => {
                tracing::error!(
                    ?reason,
                    "the ledger refused the report of a failed allocation"
                );
            }
            _ => tracing::error!("the ledger answered the report of a failed allocation"),
        }
    }

    /// Reports that the allocator failed to make `allocate`'s batch. The ledger frees every
    /// pending storage of the batch atomically and answers with `NotAllocated`.
    pub(super) fn allocation_batch_failed(&mut self, allocate: AllocateBatch) {
        match self.take(allocate.failed()) {
            Answer::Refused(Refusal::NotAllocated) => {}
            Answer::Refused(reason) => {
                tracing::error!(
                    ?reason,
                    "the ledger refused the report of a failed batch allocation"
                );
            }
            _ => tracing::error!("the ledger answered the report of a failed batch allocation"),
        }
    }

    /// Who holds the memory of `deployment`'s buffer pool tables, as the ledger records it.
    ///
    /// The live epochs are those the deployment's claim names and those with a session of the
    /// pool still open or waiting for its engine's processes, whose ranks may still map what
    /// they granted. Who holds each KV cache segment's storage, the epochs that retain its
    /// tensors and the epoch of a process that allocated it and has not put it yet, is read from
    /// the index the server keeps as the ledger changes ([`SegmentIndex`]). A segment's name says
    /// which epoch numbered it, not which epoch holds its storage now: an epoch creates again
    /// the segments a predecessor gave back under the predecessor's names.
    ///
    /// [`SegmentIndex`]: super::holders::SegmentIndex
    pub(super) fn segment_holders(&mut self, deployment: &str) -> SegmentHolders {
        let mut live = self.sessions.session_epochs(deployment);
        let deployment_id = self.store.names.deployment_id(deployment);
        if let Some(state) = self.store.ledger().deployment(deployment_id) {
            live.extend(state.epochs.iter().copied());
        }
        SegmentHolders::new(live, deployment_id, self.store.segment_index())
    }

    /// Starts the fence of process `kill` names: it is killed with its process group, and its
    /// fence ends once it exited and left every GPU it held storage on ([`super::shoot`]).
    fn fence(&mut self, kill: Kill) {
        let proc_id = kill.proc_id();
        let Some((pid, pidfd)) = self.connections.peers.get(&proc_id).cloned() else {
            // Every process the ledger knows connected on the host with its pidfd: one the
            // server cannot name is one whose leaving it cannot tell.
            tracing::error!(proc_id, "a process to fence has no pidfd");
            self.report(kill.failed());
            return;
        };
        let gpus = self.gpus_held_by(proc_id);
        self.shootdowns.start(kill, pid, pidfd, gpus);
    }

    /// The GPUs whose storage process `proc_id` may still address: those of the tensors it
    /// writes, holds in standby or wrote, and of the allocations it was granted and not put.
    fn gpus_held_by(&self, proc_id: ProcId) -> Vec<[u8; 16]> {
        let mut gpus = BTreeSet::new();
        for ((_, location), tensor) in self.store.ledger().list_tensors() {
            let holds = tensor.writer == Some(proc_id)
                || tensor.standby.contains(&proc_id)
                || tensor.wrote.contains(&proc_id);
            if holds && let Some(gpu) = self.store.names.gpu(*location) {
                gpus.insert(gpu);
            }
        }
        for (_, storage) in self.store.ledger().list_storages() {
            let held = matches!(
                storage.state,
                StorageState::Allocating(StorageHolder::Proc(holder))
                    | StorageState::Allocated(StorageHolder::Proc(holder))
                    if holder == proc_id
            );
            if held && let Some(gpu) = self.store.names.gpu(storage.location) {
                gpus.insert(gpu);
            }
        }
        gpus.into_iter().collect()
    }

    /// Returns whether OS process `pid` behind `pidfd` is still alive AND still holds at least
    /// one active, non-hung-up connection (`Role::Head` with `epoch > 0`, or `Role::Worker`)
    /// belonging to a sibling hosted epoch other than `engine`.
    ///
    /// Both `!pidfd_exited(pidfd)` and a non-hung-up sibling socket (`!(POLLHUP | POLLERR)`) are
    /// required so a dying resident host whose kernel teardown is still closing descriptors is
    /// still followed through [`ShootDowns::follow`] rather than quarantined prematurely.
    fn is_live_shared_host_in(
        connections: &super::connections::Connections,
        pid: i32,
        pidfd: BorrowedFd<'_>,
        engine: (&str, u64, u64),
    ) -> bool {
        if super::shoot::pidfd_exited(pidfd) {
            return false;
        }
        connections.clients.values().any(|client| {
            if client.pidfd.is_none() || client.pid != pid {
                return false;
            }
            let sibling = match &client.role {
                Some(Role::Head {
                    deployment,
                    epoch,
                    generation,
                    ..
                }) => *epoch > 0 && (deployment.as_str(), *epoch, *generation) != engine,
                Some(Role::Worker {
                    scope,
                    epoch,
                    generation,
                    ..
                }) => (scope.deployment.as_str(), *epoch, *generation) != engine,
                _ => false,
            };
            if !sibling {
                return false;
            }
            let mut fd = [rustix::event::PollFd::new(
                &client.connection,
                rustix::event::PollFlags::HUP | rustix::event::PollFlags::ERR,
            )];
            let hung_up = matches!(
                rustix::event::poll(&mut fd, Some(&rustix::time::Timespec::default())),
                Ok(count)
                    if count > 0
                        && fd[0]
                            .revents()
                            .intersects(rustix::event::PollFlags::HUP | rustix::event::PollFlags::ERR)
            );
            !hung_up
        })
    }

    /// Closes the session `close` names: at once when its opener closed it, or once the
    /// engine's processes and its opener are out of every GPU when its opener's connection
    /// closed ([`super::shoot::ShootDowns::follow`]).
    ///
    /// Every ungraceful head disconnect with unexited OS processes stays bound to those
    /// processes' `pidfd`s rather than dropping [`Close`] eagerly at disconnect time: when a
    /// shared resident process is `SIGKILL`ed and Linux closes its sockets sequentially across
    /// hosted epochs, every hosted session closes cleanly once the `pidfd` exits, while genuinely
    /// live shared hosts are only quarantined if live switchover requires quiescence.
    fn close_session(&mut self, close: Close) {
        let (deployment, epoch, generation) = close.session();
        let engine = (
            self.store.names.deployment(deployment).to_owned(),
            epoch,
            generation,
        );
        if !close.follow() {
            self.close_engine(&engine);
            self.report(close.closed());
            return;
        }
        let mut seen_pids = BTreeSet::new();
        let mut processes = Vec::new();
        for proc_id in close.procs().iter().chain([&close.head()]) {
            if let Some((pid, pidfd)) = self.connections.peers.get(proc_id)
                && seen_pids.insert(*pid)
            {
                processes.push((*pid, std::sync::Arc::clone(pidfd)));
            }
        }
        if processes.is_empty() {
            // Nothing of the engine's is left to leave a GPU.
            self.close_engine(&engine);
            self.report(close.closed());
            return;
        }
        let gpus: Vec<[u8; 16]> = close
            .locations()
            .iter()
            .filter_map(|location| self.store.names.gpu(*location))
            .collect();
        tracing::info!(
            deployment = engine.0,
            epoch,
            generation,
            processes = processes.len(),
            "an engine's main process left; its session closes once its processes are out"
        );
        self.sessions.mark_engine_gone(&engine);
        self.shootdowns.follow(close, processes, gpus);
    }

    /// Advances active shoot-down fences and session follows, keeping any follow whose unexited
    /// process still serves a live sibling epoch bound to its `pidfd` until the process exits or
    /// live switchover quarantines it, then settles any ended entries.
    pub(super) fn advance_shootdowns(&mut self) {
        let names = &self.store.names;
        let connections = &self.connections;
        let ended =
            self.shootdowns
                .advance_with_shared(|pid, pidfd, (deployment, epoch, generation)| {
                    Self::is_live_shared_host_in(
                        connections,
                        pid,
                        pidfd,
                        (names.deployment(deployment), epoch, generation),
                    )
                });
        if !ended.is_empty() {
            self.settle_shootdowns(ended);
            self.prune();
            self.on_any_gpu_space_freed();
        }
    }

    /// Advances active shoot-downs and, during live switchover convergence, quarantines
    /// fail-closed any follow that has survived past [`super::shoot::NVML_PERIOD`] while its OS
    /// process still genuinely serves a live sibling epoch so `BoundaryProof` converges without
    /// racing `SIGKILL` fd teardown across hosted epochs.
    pub(super) fn quarantine_live_shared_follows(&mut self) {
        self.advance_shootdowns();
        let names = &self.store.names;
        let connections = &self.connections;
        let quarantined = self.shootdowns.drain_live_shared_for_switchover(
            |pid, pidfd, (deployment, epoch, generation)| {
                Self::is_live_shared_host_in(
                    connections,
                    pid,
                    pidfd,
                    (names.deployment(deployment), epoch, generation),
                )
            },
        );
        if !quarantined.is_empty() {
            for close in quarantined {
                let (deployment, epoch, generation) = close.session();
                tracing::error!(
                    deployment = self.store.names.deployment(deployment),
                    epoch,
                    generation,
                    "live switchover keeping a disconnected hosted epoch quarantined because its \
                     OS process still serves a live sibling epoch"
                );
            }
            self.prune();
            self.on_any_gpu_space_freed();
        }
    }

    /// The fences and follows the shoot-downs ended: each fence's end and each closed session
    /// is reported to the ledger.
    pub(super) fn settle_shootdowns(&mut self, ended: Vec<super::shoot::Ended>) {
        for end in ended {
            match end {
                super::shoot::Ended::Fence(kill, true) => self.report(kill.exited()),
                super::shoot::Ended::Fence(kill, false) => self.report(kill.failed()),
                super::shoot::Ended::Follow(close, true) => {
                    let (deployment, epoch, generation) = close.session();
                    let engine = (
                        self.store.names.deployment(deployment).to_owned(),
                        epoch,
                        generation,
                    );
                    tracing::info!(
                        deployment = engine.0,
                        epoch,
                        generation,
                        "an engine's processes are out; its session closes"
                    );
                    self.close_engine(&engine);
                    self.report(close.closed());
                }
                super::shoot::Ended::Follow(close, false) => {
                    let (deployment, epoch, generation) = close.session();
                    let engine = self.store.names.deployment(deployment).to_owned();
                    tracing::error!(
                        deployment = engine,
                        epoch,
                        generation,
                        "an engine's processes failed to leave their GPUs; keeping its buffer-pool \
                         session quarantined and ending the follow"
                    );
                }
            }
        }
    }

    /// Forgets every process and head the ledger no longer refers to, and the pidfds of those
    /// no connection and no ledger record names.
    pub(super) fn prune(&mut self) {
        self.report(Input::Prune);
        self.connections.prune_peers(self.store.ledger());
    }

    /// Sets the whole-device room of `gpu` to `bytes` (`Input::Calibrate`): accepted once per GPU
    /// while what the ledger counts there fits.
    ///
    /// # Errors
    ///
    /// Fails when `gpu` cannot be mapped to a ledger GPU location, was already calibrated, or its
    /// counted usage already exceeds `bytes`.
    pub fn calibrate_gpu(&mut self, gpu: [u8; 16], bytes: u64) -> Result<(), (ErrorKind, String)> {
        let what = format!("calibrating GPU {}", ::storage::protocol::gpu_name(&gpu));
        let location = self.store.names.location_id(Location::Device { gpu })?;
        match self.take(Input::Calibrate {
            gpu: location,
            bytes,
        }) {
            Answer::Done(hlse_core::device_storage::Done::Calibrated) => Ok(()),
            Answer::Refused(Refusal::DeviceExceeded) => Err(self.device_refusal(location, &what)),
            Answer::Refused(reason) => Err(refused(reason, &what)),
            _ => Err((
                ErrorKind::Invalid,
                format!("{what}: the ledger answered nothing"),
            )),
        }
    }

    /// What the ledger counts on `gpu` across every deployment and the Transfer Server, and its
    /// calibrated room, if the server has seen `gpu`.
    pub fn device_usage(&self, gpu: [u8; 16]) -> Option<hlse_core::device_storage::DeviceUsage> {
        let location = self.store.names.find_gpu(&gpu)?;
        Some(self.store.ledger().device(location))
    }

    /// Whether `token` is the claim token of `deployment`'s current claim: a worker's request
    /// reaches the deployment's storage, its quota and its Transfer Server only under it.
    pub(super) fn claimed_by(&self, deployment: &str, claim: ::storage::protocol::Claim) -> bool {
        self.store
            .names
            .find_deployment(deployment)
            .and_then(|id| self.store.ledger().deployment(id))
            .is_some_and(|entry| entry.claim > 0 && entry.secret == token(claim))
    }

    /// Whether epoch `epoch` of the deployment `deployment` is private to this server: claimed
    /// and not published, or discarded (`Private(d)` of `DeviceStorage.tla`). A get grants the
    /// tensors such an epoch published to its own processes alone; a deployment the ledger does
    /// not know has no private epoch.
    pub(super) fn private_epoch(&self, deployment: DeploymentId, epoch: u64) -> bool {
        self.store
            .ledger()
            .deployment(deployment)
            .is_some_and(|entry| {
                (entry.epochs.contains(&epoch) && !entry.published.contains(&epoch))
                    || entry.discarded.contains(&epoch)
            })
    }

    /// Whether the head connection `head` holds `deployment`'s current claim on this host.
    pub(super) fn claim_held_by(&self, deployment: &str, head: crate::ClientId) -> bool {
        self.store
            .names
            .find_deployment(deployment)
            .and_then(|id| self.store.ledger().deployment(id))
            .is_some_and(|entry| entry.claim > 0 && entry.head == Some(head))
    }

    /// The deployment of the worker `id`, as the ledger knows it.
    pub(super) fn deployment_of_proc(&self, id: crate::ClientId) -> String {
        self.store
            .ledger()
            .proc(id)
            .map(|process| {
                self.store
                    .names
                    .deployment(process.identity.deployment)
                    .to_owned()
            })
            .unwrap_or_default()
    }

    /// Whether `claim` is `deployment`'s current claim and holds `epoch`: a head's or a worker's
    /// request reaches its deployment's sessions only so.
    pub(super) fn holds(
        &self,
        deployment: &str,
        epoch: u64,
        claim: ::storage::protocol::Claim,
    ) -> bool {
        self.store
            .names
            .find_deployment(deployment)
            .and_then(|id| self.store.ledger().deployment(id))
            .is_some_and(|entry| {
                entry.claim > 0 && entry.secret == token(claim) && entry.epochs.contains(&epoch)
            })
    }

    /// Resolves the retained copy of `key` for `deployment` (optionally constrained to `at`),
    /// avoiding full location scans when `at` is specified and deferring metadata decoding to
    /// error paths via [`Copy::name`].
    pub(super) fn retained_copy(
        &self,
        deployment: DeploymentId,
        key: &Key,
        at: Option<&Location>,
    ) -> RetainedCopy<'_> {
        let ledger = self.store.ledger();
        if let Some(target) = at {
            let Some(location) = self.store.names.find_location(target) else {
                return RetainedCopy::None;
            };
            let Some(tensor) = ledger.tensor(*key, location) else {
                return RetainedCopy::None;
            };
            return if tensor.retainers.iter().any(|(of, _, _)| *of == deployment) {
                RetainedCopy::One(Copy {
                    storage: tensor.storage,
                    offset: tensor.offset,
                    bytes: tensor.len,
                    access: sharing_of(tensor.access),
                    meta: &tensor.meta,
                })
            } else {
                RetainedCopy::None
            };
        }

        let mut found: Option<Copy<'_>> = None;
        for location in ledger.copies(*key) {
            let Some(tensor) = ledger.tensor(*key, location) else {
                continue;
            };
            if !tensor.retainers.iter().any(|(of, _, _)| *of == deployment) {
                continue;
            }
            if found.is_some() {
                return RetainedCopy::Ambiguous;
            }
            found = Some(Copy {
                storage: tensor.storage,
                offset: tensor.offset,
                bytes: tensor.len,
                access: sharing_of(tensor.access),
                meta: &tensor.meta,
            });
        }
        match found {
            Some(copy) => RetainedCopy::One(copy),
            None => RetainedCopy::None,
        }
    }

    /// Whether the Transfer Server maps `storage` for writing: it holds an exclusive tensor.
    /// Read-only tensors are immutable, so a storage of read-only tensors alone is mapped
    /// read-only.
    pub(super) fn holds_exclusive(&self, storage: StorageId) -> bool {
        self.store
            .ledger()
            .storage_tensors(storage)
            .any(|(key, location)| {
                self.store
                    .ledger()
                    .tensor(*key, *location)
                    .is_some_and(|tensor| tensor.access == TensorAccess::Private)
            })
    }
}

/// Result of resolving a deployment's retained copy of a tensor key ([`Server::retained_copy`]).
pub(super) enum RetainedCopy<'a> {
    None,
    One(Copy<'a>),
    Ambiguous,
}

/// One copy of a key a deployment retains ([`Server::retained_copy`]).
pub(super) struct Copy<'a> {
    pub(super) storage: StorageId,
    pub(super) offset: u64,
    /// The tensor's length from its offset, as its put stated it.
    pub(super) bytes: u64,
    pub(super) access: Sharing,
    meta: &'a [u8],
}

impl Copy<'_> {
    /// Decodes the tensor's name lazily (used only when formatting refusal diagnostics).
    pub(super) fn name(&self) -> String {
        Meta::decode(self.meta).name
    }
}
