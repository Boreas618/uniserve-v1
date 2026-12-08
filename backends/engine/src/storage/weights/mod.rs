//! The rank's retained weights.
//!
//! A weight is converted once and kept: `weights::WeightLoader` reads a checkpoint tensor, converts
//! it to the deployment's representation and publishes the bytes through
//! [`weights::RetainedWeights`], which [`WeightStore`] implements over the host's Storage Server.
//! Every later load of the same weight, by this rank, another rank of the GPU or a later
//! epoch, is a read-only mapping of what was published.
//!
//! ## The key
//!
//! A weight is filed under the digest of [`weights::WeightKey`]'s text ([`storage_key`]): its logical
//! identity (the identity of every checkpoint file the weight was read from, the tensors, the
//! element type the loader resolved and the layout the reading operator declares) and its
//! regions, the indices of each logical tensor it holds. No kernel's name or revision enters it,
//! so a generation that changes which kernel reads a weight finds the weight retained; a change
//! of mathematics, precision or format changes the element type, the layout or the checkpoint,
//! and the key with it, and another parallel configuration's shard is another region.
//!
//! A record names the allocation on the GPU that published it, so each GPU keeps a copy of its
//! own under the key of that GPU (`storage::key::device_weight`): two ranks of one host never
//! read one allocation across the link between their devices.
//!
//! ## The manifest
//!
//! Each load a store finishes retains, beside the weights, the manifest of the weights it maps on
//! its device ([`manifest`]): every weight's layout in logical tensors and the record it lies
//! in. The manifests an epoch retains are the source epoch another epoch's copy manifest is
//! computed from (`storage::manifest::weights::sources`). A manifest is keyed by the records it
//! lists, so an epoch that maps the weights of the one it replaces retains that epoch's manifest
//! again rather than stating it anew.
//!
//! ## The allocations
//!
//! A weight is published as a device allocation the Storage Server retains by its descriptor,
//! outside the rank's own regions, and every reader maps it read-only: a kernel reads the
//! weight in device memory with no copy at load, and none can write what the epochs share. A
//! record that states host storage (an epoch's weights the daemon moved to the host,
//! `storage::protocol::Request::Offload`) is refused by name rather than mapped, because every
//! forward would then read the model across the host link; the daemon moves such weights back
//! before the epoch's engines start (`Request::Restore`).
//!
//! The server imports an allocation in whole multiples of the device's allocation granularity
//! (2 MiB), so a weight of its own allocation takes its length rounded up to one. A weight
//! smaller than the granularity (a norm, a bias, a quantization scale) is **packed**: it lies
//! in an allocation shared with other small weights, which is published as one storage whose
//! tensors lie at their offsets when the load ends ([`WeightStore::finish`]). Every weight has
//! a mapping of its own, a packed one included.
//!
//! A table a model writes after its load ([`weights::RetainedWeights::writable`]) is device storage
//! of this process alone, since published storage is read-only.
//!
//! ## Allocation admission
//!
//! The server creates every allocation a weight is published in and admits or queues it against
//! the GPU's exact ledger and demand-reclaim queue.
//!
//! ## A replacement in place
//!
//! A weight tensor is `ops::retained` over the lease of the weight's mapping, and the modules
//! and the captured graphs of a rank hold that lease, so the mapping outlives a store that forgot
//! it for as long as any of them reads it. An expert redistribution
//! (`docs/admin.md`, "Expert redistribution") keeps it: the model is loaded again in the new
//! expert order beside the weights that serve ([`Reload`](crate::storage::reload::Reload)), each
//! weight whose key changed is published where the one it replaces lies (in an allocation of the
//! same length, or at the same offset of a shared allocation of its own), and
//! [`WeightStore::rebind`] then maps each replacement's allocation at the address of the weight
//! it replaces. No module is rebuilt and no published byte is written.
//!
//! ## An offloaded layer stack
//!
//! A rank whose blocks keep their weights in host storage (`weights = "host"`) holds the matrices
//! of its layer stack in host storage instead ([`HostLayers`], set by [`WeightStore::offload`]):
//! the store answers for them through the stack, which maps or writes their host copies and
//! returns tensors over the device slots their layers stream through, and answers for every other
//! weight as above.

pub(crate) mod convert;
mod layout;

use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;
use std::os::fd::OwnedFd;
use std::os::unix::fs::FileExt;
use std::sync::{Arc, Mutex, OnceLock};

use platform::{DeviceId, HandleType, Protection, Quiet, Stream};
use serde::{Deserialize, Serialize};
use storage::protocol::Sharing;
use storage::{Key, Location, Mode, StorageRecord, TensorRecord};
use weights::{RetainedWeights, Shape, Tensor, WeightKey};

use self::convert::Converter;
pub(crate) use self::layout::refusal;
use self::layout::{byte_length, packed_offset, rounded_allocation_bytes, weight_name};
use crate::error::{Error, Result};
use crate::storage::allocation::Storage;
use crate::storage::client::{StorageClient, byte_tensor};
use crate::storage::manifest;
use crate::storage::offload::{HostLayers, Plan, Scope};
use crate::storage::pool::local_copy::{BufferRegistration, LiveDeviceBuffer, host_buffers};
pub(crate) use crate::storage::storage_key;
use service::lock;

/// One granted storage in a batch allocation: `(storage_id, record, descriptor)`.
pub(crate) type BatchEntry = (u64, StorageRecord, OwnedFd);

/// What a rank responds of an expert commit.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct WeightsUpdated {
    /// The rank's worker group and rank; `None` from a worker of no
    /// storage scope.
    #[serde(default)]
    pub(crate) group: Option<String>,
    #[serde(default)]
    pub(crate) rank: Option<u32>,
    /// The weights the commit mapped at the addresses of the ones they replace.
    #[serde(default)]
    pub(crate) moved: usize,
}

/// A rank's read-only mapping of one retained weight.
///
/// The mapping is the weight's own, also when its allocation is shared with other weights, so
/// a replacement maps another allocation at this weight's address without moving its neighbours.
/// The mappings of a shared allocation share its physical memory.
#[derive(Clone)]
struct Mapping {
    storage: Arc<Storage>,
    /// The weight's first byte in the allocation.
    offset: u64,
    /// The weight's length in bytes, as its record states it.
    length: u64,
    /// RAII registration in the process-wide [`host_buffers()`] table so co-resident `EpochSlot`s
    /// resolve this weight's live VA directly for zero-IPC P2P derivation.
    registration: Option<Arc<BufferRegistration>>,
}

impl Mapping {
    fn new(storage: Arc<Storage>, offset: u64, length: u64) -> Self {
        Self {
            storage,
            offset,
            length,
            registration: None,
        }
    }

    /// The device address of the weight's first byte.
    fn address(&self) -> u64 {
        self.storage.address() + self.offset
    }

    /// The lease of the weight's bytes, which shares the mapping's storage: a tensor of the
    /// weight, and a graph captured over it, keep the mapping after the store forgets it.
    fn lease(&self) -> Result<platform::Lease> {
        Ok(self.storage.lease().narrow(self.address(), self.length)?)
    }
}

/// An allocation small weights are packed into, until their tensor records are published in it.
struct Pack {
    /// The number the Storage Server gave the allocation it created, which the put names.
    storage: u64,
    /// The allocation's writable mapping, which the weights are copied in through.
    written: Arc<Storage>,
    /// The descriptor the server granted the allocation with, which each weight's mapping
    /// imports.
    descriptor: OwnedFd,
    /// The byte ranges its weights take.
    taken: Vec<Range<usize>>,
    /// The records of its weights, published with the allocation.
    tensors: Vec<TensorRecord>,
}

/// A shared Storage Server allocation holding small (`< granularity`) candidate-only weights
/// loaded into a read-only store ([`WeightStore::new_readonly`], e.g. an in-place drafter such as
/// `mtp.*` verified by the sanitizer). Never published under any tensor key; freed via
/// [`WeightStore::free_storages`] once every weight placed in it is forgotten or the store drops.
struct EphemeralPack {
    storage: u64,
    written: Arc<Storage>,
    descriptor: OwnedFd,
    taken: Vec<Range<usize>>,
    keys: BTreeSet<Key>,
}

/// A table a model writes after its load ([`weights::RetainedWeights::writable`]): device storage of
/// this process alone, under the key the load asked it by.
struct Written {
    key: WeightKey,
    storage: Arc<Storage>,
    /// The table's bytes, from the storage's first: the storage is rounded up to the allocation
    /// granularity.
    length: usize,
}

/// What a [`WeightStore`] changes while it serves loads.
#[derive(Default)]
struct State {
    /// Every weight this rank has mapped on the device, by the key of the device's copy.
    mapped: BTreeMap<Key, Mapping>,
    /// The shared allocations of the weights packed since the last [`WeightStore::finish`].
    packs: Vec<Pack>,
    /// Unpublished Storage Server allocations backing whole-granularity candidate-only weights
    /// loaded into a read-only store (`WeightStore::new_readonly`).
    ephemeral_storages: BTreeMap<Key, u64>,
    /// Shared unpublished Storage Server allocations backing small (`< granularity`)
    /// candidate-only weights loaded into a read-only store.
    ephemeral_packs: Vec<EphemeralPack>,
    /// The tables the serving model writes after its load, released when a replacement commits.
    serving_tables: Option<Vec<Written>>,
    /// Writable tables allocated during the load currently in progress.
    loading_tables: Vec<Written>,
    /// Writable tables from a completed replacement load awaiting commit or rollback.
    staged_tables: Option<Vec<Written>>,
    /// The weights the load in progress reached, in its order, each with whether the model
    /// writes it after the load.
    order: Vec<(WeightKey, bool)>,
    /// How many weights this rank read back from the Storage Server instead of converting.
    from_store: usize,
    /// How many weights this rank published.
    published: usize,
    /// The bytes of the weights it published from its load's checkpoint reads
    /// ([`WeightStore::publish`]); a computed weight's bytes are not among them.
    checkpoint_bytes: u64,
    /// The bytes of the weights the Storage Server derived on its GPU for it from copies of
    /// weights the host's GPUs retain ([`super::derive`]).
    derived_bytes: u64,
    /// Of the weights published, how many were packed, and the allocations they share.
    packed: usize,
    packed_allocations: usize,
    /// The key of the weights manifest the store retains for its device's weights
    /// ([`WeightStore::finish`]).
    manifest: Option<Key>,
}

/// A rank's retained weights on one device: the mappings of the weights it serves from, and
/// the publication of the ones nobody published yet.
///
/// The store lives as long as the rank serves from its weights: a tensor it returned is over an
/// address the store keeps mapped, and [`WeightStore::rebind`] and [`WeightStore::forget`] are
/// the only calls that change what an address holds. A rank that serves two devices holds one
/// store per device, over the same client.
///
/// A store serves one load at a time. A load asks for its weights in a deterministic order (the
/// same code over a checkpoint of the same model asks for the same weights one after another),
/// which the store records: [`WeightStore::finish`] or [`WeightStore::abandon`] ends the load
/// and returns its order. A position in that order identifies a weight across two loads, which
/// is what pairs each serving weight with its replacement although their keys differ
/// ([`paired`](crate::storage::reload::paired)).
pub struct WeightStore {
    client: Arc<StorageClient>,
    /// The device this store's weights are mapped on.
    device: DeviceId,
    /// The UUID of the device's GPU, which the key of every copy on it names.
    gpu: [u8; 16],
    /// The granularity the Storage Server imports a retained allocation in, on the device.
    granularity: usize,
    /// The stream the store's copies run on, beside the streams the rank serves on.
    stream: Stream,
    /// The rank's offloaded layer stack, whose weights the store holds in host storage; unset
    /// for a rank that keeps every weight in device storage.
    offload: OnceLock<Arc<HostLayers>>,
    /// For a read-only store ([`Self::new_readonly`]), the keys the Storage Server retained on
    /// the device when the store was made: the only weights it maps from the server. `None` for a
    /// store that publishes its weights there.
    readonly: Option<BTreeSet<Key>>,
    /// The gather of runs on the store's device that its conversions between layouts launch
    /// ([`Self::converter`]); `None` for a store that converts nothing on its device.
    converter: Option<Arc<Converter>>,
    state: Mutex<State>,
}

impl WeightStore {
    /// A store over `client` that maps every weight on `device`, with nothing mapped yet.
    ///
    /// # Errors
    ///
    /// When the device does not state its identity or its allocation granularity, or gives no
    /// stream.
    pub fn new(client: Arc<StorageClient>, device: DeviceId) -> Result<Self> {
        let gpu = client.gpu(device)?;
        let granularity = HandleType::Descriptor.granularity(device)?;
        if granularity == 0 {
            return Err(Error::Invariant(format!(
                "{device} states a zero allocation granularity"
            )));
        }

        Ok(Self {
            client,
            device,
            gpu,
            granularity,
            stream: Stream::new(device)?,
            offload: OnceLock::new(),
            readonly: None,
            converter: None,
            state: Mutex::new(State::default()),
        })
    }

    /// A store over `client` that maps on `device` the weights the Storage Server retains there
    /// now, read-only, and never changes what the server retains or what its quota holds: the
    /// store of the resident shadow sandbox (`process::shadow`), which computes with the serving
    /// epoch's weights in place. A weight the server does not retain, such as one a model writes
    /// after its load, is written into this process's own device memory instead.
    ///
    /// # Errors
    ///
    /// As [`Self::new`], or a listing the server refuses.
    pub(crate) fn new_readonly(client: Arc<StorageClient>, device: DeviceId) -> Result<Self> {
        let mut store = Self::new(client, device)?;
        let listing = store
            .client
            .call("listing the weights the shadow sandbox maps", |client| {
                client.list()
            })?;
        store.readonly = Some(listing.tensors.iter().map(|tensor| tensor.key).collect());
        Ok(store)
    }

    /// Holds the matrices of the layer stack the weights of a load of `loads` (as a meta load
    /// states them) form within `scope` in host storage from here on: every load of the store
    /// answers for them through the stack ([`HostLayers`]). Returns the stack's plan.
    ///
    /// # Errors
    ///
    /// A store that holds a stack already, no stack among the weights of the scope, or the
    /// refusal of the stack's slots or host storage.
    pub fn offload(
        &self,
        loads: &[(WeightKey, bool, u64)],
        scope: &Scope,
    ) -> Result<Arc<HostLayers>> {
        if self.offload.get().is_some() {
            return Err(Error::State(
                "the rank's store holds an offloaded layer stack already",
            ));
        }
        let plan = Plan::of(loads, scope, self.granularity as u64)?;
        let layers = Arc::new(HostLayers::new(
            plan,
            Arc::clone(&self.client),
            self.device,
        )?);
        self.offload
            .set(Arc::clone(&layers))
            .map_err(|_| Error::State("the rank's store holds an offloaded layer stack already"))?;
        Ok(layers)
    }

    /// The rank's offloaded layer stack when `key` is one of its weights.
    fn offloaded(&self, key: &WeightKey) -> Option<&Arc<HostLayers>> {
        self.offload.get().filter(|layers| layers.holds(key))
    }

    /// The store, converting weights between layouts on its device with `converter`, the
    /// gather of runs loaded on it ([`convert`]).
    pub(crate) fn with_converter(mut self, converter: Arc<Converter>) -> Self {
        self.converter = Some(converter);
        self
    }

    /// The gather of runs on the store's device; `None` for a store given none (a start onto
    /// the meta device, or a process that compiles nothing).
    pub(crate) fn converter(&self) -> Option<&Converter> {
        self.converter.as_deref()
    }

    /// Has the Storage Server derive `tensors`, each on the GPU it states, from the copies
    /// `spans`, in `rounds` over them ([`storage::Client::derive`]), doing `what`: all of them
    /// are published once every copy landed, or none, retained by this store's scope. Returns the
    /// bytes derived.
    ///
    /// # Errors
    ///
    /// When the server refuses or the derivation fails.
    pub(crate) fn derive_tensor(
        &self,
        what: &str,
        tensors: Vec<(Location, TensorRecord)>,
        (spans, rounds): (Vec<storage::protocol::Span>, storage::protocol::Rounds),
    ) -> Result<u64> {
        self.try_derive_within_room(what, tensors, (spans, rounds))?
            .map_err(Error::Unsupported)
    }

    /// Like [`Self::derive_tensor`], returning `Ok(Err(reason))` when the GPU's quota refuses
    /// after server-side `ReclaimQueue` admission, so bounded-staging callers can halve their wave
    /// budget without losing typed quota-refusal distinction.
    pub(crate) fn try_derive_within_room(
        &self,
        what: &str,
        tensors: Vec<(Location, TensorRecord)>,
        (spans, rounds): (Vec<storage::protocol::Span>, storage::protocol::Rounds),
    ) -> Result<std::result::Result<u64, String>> {
        let bytes: u64 = tensors
            .iter()
            .filter_map(|(location, tensor)| match location {
                Location::Device { .. } => Some(self.storage_bytes(tensor.bytes)),
                Location::Host { .. } => None,
            })
            .sum();
        match self
            .client
            .call_within_quota(what, |client| client.derive(tensors, spans, rounds))?
        {
            Ok(derived) => Ok(Ok(derived)),
            Err(refused) => Ok(Err(format!(
                "{what}: the GPUs' quotas refused {bytes} bytes ({refused})"
            ))),
        }
    }

    /// Submits `spans` as one background transfer task writing into already-published exclusive
    /// tensors and waits synchronously until the Transfer Server reports `TaskStatus::Complete`.
    pub(crate) fn copy_spans(
        &self,
        what: &str,
        spans: Vec<storage::protocol::Span>,
    ) -> Result<u64> {
        self.client.call(what, |client| {
            let task = client.copy(spans, storage::protocol::Priority::Background, 0)?;
            match client.wait_task(task, None, None)? {
                storage::client::Wait::Done((bytes, status)) => match status {
                    storage::protocol::TaskStatus::Complete => Ok(bytes),
                    storage::protocol::TaskStatus::Cancelled => Err(storage::Error::Server {
                        kind: storage::protocol::ErrorKind::Invalid,
                        message: format!("transfer task {task} was cancelled"),
                    }),
                    storage::protocol::TaskStatus::Failed { failure, message } => {
                        Err(storage::Error::Server {
                            kind: storage::protocol::ErrorKind::Unavailable,
                            message: format!(
                                "transfer task {task} failed ({failure:?}): {message}"
                            ),
                        })
                    }
                    storage::protocol::TaskStatus::Lost { message } => {
                        Err(storage::Error::Server {
                            kind: storage::protocol::ErrorKind::Unavailable,
                            message: format!("transfer task {task} lost: {message}"),
                        })
                    }
                },
                storage::client::Wait::Interrupted | storage::client::Wait::TimedOut => {
                    Err(storage::Error::Server {
                        kind: storage::protocol::ErrorKind::Unavailable,
                        message: format!("waiting for transfer task {task} was interrupted"),
                    })
                }
            }
        })
    }

    /// The device bytes the GPU's quota counts for a storage of `length` bytes of its own: its
    /// length rounded up to the granularity the server creates storage in.
    pub(crate) fn storage_bytes(&self, length: u64) -> u64 {
        crate::storage::capacity::CapacityPlanner::allocation_bytes(length, self.granularity as u64)
    }
    /// Runs `read` over the lease of the record `key` the Storage Server retains on the store's
    /// GPU, mapped read-only for the call alone, then ends this rank's retention of it; `None`,
    /// running nothing, when the server retains no such record. The caller has observed the
    /// completion of every device read `read` issued before it returns, since the mapping ends
    /// with the call.
    ///
    /// The mapping is released on this thread before the retention ends, so a record no one
    /// else retains has left the GPU once this returns: a conversion's staging, whose release
    /// frees device memory before the next conversion allocates.
    ///
    /// # Errors
    ///
    /// When the record cannot be mapped, as `read` fails, or the mapping or the retention
    /// cannot be released.
    pub(crate) fn with_record<T>(
        &self,
        key: Key,
        read: impl FnOnce(&platform::Lease) -> Result<T>,
    ) -> Result<Option<T>> {
        let Some(mapping) = self.fetch(key)? else {
            return Ok(None);
        };
        let lease = mapping.lease()?;
        let read = read(&lease);
        drop(lease);
        // A read that failed may have left device work behind: its mapping goes through the
        // reclaimer, which a drop defers to, and only a completed read's goes at once.
        match &read {
            Ok(_) => mapping.storage.release_mapping()?,
            Err(_) => drop(mapping),
        }
        self.client
            .end_retention(&BTreeSet::from([key]), "releasing a record read once")?;
        read.map(Some)
    }

    /// Has the Storage Server create device storage of at least `bytes` on the store's GPU, the
    /// server's request doing `what`: the GPU's quota counts the storage from this request on, at
    /// the size the server's Transfer Server made it.
    ///
    /// Returns the storage's number, which a put names, its record and its descriptor.
    ///
    /// # Errors
    ///
    /// The server's refusal or connection failure.
    fn allocate(&self, what: &str, bytes: u64) -> Result<(u64, StorageRecord, OwnedFd)> {
        let location = Location::Device { gpu: self.gpu };
        self.client
            .call(what, |client| client.allocate(location, bytes, None))
    }

    /// The device this store's weights are mapped on.
    pub(crate) fn device(&self) -> DeviceId {
        self.device
    }

    /// The VMM allocation granularity of this store's device, in bytes.
    pub(crate) fn granularity(&self) -> u64 {
        self.granularity as u64
    }

    /// The dedicated CUDA stream this store uses for weight copies and layout conversions.
    pub(crate) fn stream(&self) -> &Stream {
        &self.stream
    }

    /// Atomically allocates `sizes` device storages on this store's GPU in one request
    /// (`Request::AllocateBatch`), triggering at most one server-side reclaim for the combined
    /// size.
    pub(crate) fn allocate_batch(&self, what: &str, sizes: &[u64]) -> Result<Vec<BatchEntry>> {
        self.try_allocate_batch(what, sizes)?
            .map_err(Error::Unsupported)
    }

    /// Like [`Self::allocate_batch`], returning `Ok(Err(reason))` when the GPU's quota refuses,
    /// so callers with optional staging can halve or drop the staging entry cleanly.
    pub(crate) fn try_allocate_batch(
        &self,
        what: &str,
        sizes: &[u64],
    ) -> Result<std::result::Result<Vec<BatchEntry>, String>> {
        let total: u64 = sizes.iter().copied().fold(0_u64, u64::saturating_add);
        let location = Location::Device { gpu: self.gpu };
        match self.client.call_within_quota(what, |client| {
            client.allocate_batch(location, sizes.to_vec())
        })? {
            Ok(granted) => Ok(Ok(granted)),
            Err(refused) => Ok(Err(format!(
                "{what}: the GPU's quota refused {total} bytes ({refused})"
            ))),
        }
    }

    /// Maps an allocated device descriptor writable on this store's GPU.
    pub(crate) fn map_writable(&self, descriptor: &OwnedFd, bytes: usize) -> Result<Arc<Storage>> {
        Storage::map_device(descriptor, bytes, self.device, &[], Protection::ReadWrite)
    }

    /// Publishes `tensors` placed inside `storages` (read-only, retained by this rank's epoch)
    /// without mapping them immediately: `Model::open` maps each weight as it loads.
    pub(crate) fn publish_batch(
        &self,
        what: &str,
        storages: Vec<u64>,
        tensors: Vec<TensorRecord>,
    ) -> Result<()> {
        let keys: Vec<Key> = tensors.iter().map(|tensor| tensor.key).collect();
        self.client
            .call(what, |client| client.put(storages, tensors))?;
        self.client.record_retained(keys);
        Ok(())
    }

    /// Frees unpublished storages allocated by this rank via an empty `Request::Put`.
    pub(crate) fn free_storages(&self, storages: Vec<u64>) -> Result<()> {
        if storages.is_empty() {
            return Ok(());
        }
        self.client
            .call("freeing unpublished weight storages", |client| {
                client.put(storages, Vec::new())
            })
    }
    /// Ends the load: publishes the shared allocations of the weights packed since the last
    /// call and returns the weights the load reached, in its order, each with whether the
    /// model writes it after the load.
    ///
    /// A packed weight is retained only from here on: until its allocation is published, a
    /// reader of another process misses it.
    ///
    /// # Errors
    ///
    /// When the Storage Server refuses a put: its weights are not retained, and the load fails.
    pub fn finish(&self) -> Result<Vec<(WeightKey, bool)>> {
        // The offloaded weights this load wrote are put before the device weights: every weight
        // of the load is retained once its order is returned.
        if let Some(layers) = self.offload.get() {
            layers.finish()?;
        }
        let mut state = lock(&self.state);

        // Each pack's storage was created, and counted by the GPU's quota, when the pack began
        // ([`Self::pack`]); the put names it, and one that holds no weight is given back by it.
        for pack in std::mem::take(&mut state.packs) {
            let keys: Vec<Key> = pack.tensors.iter().map(|tensor| tensor.key).collect();
            self.client
                .call("publishing an allocation of packed weights", |client| {
                    client.put(vec![pack.storage], pack.tensors)
                })?;
            self.client.record_retained(keys);
        }

        let loaded_tables = std::mem::take(&mut state.loading_tables);
        self.equate(&loaded_tables, state.serving_tables.as_deref())?;
        if state.serving_tables.is_none() {
            state.serving_tables = Some(loaded_tables);
        } else {
            state.staged_tables = Some(loaded_tables);
        }

        let order = std::mem::take(&mut state.order);
        self.retain_manifest(&mut state, &order)?;

        Ok(order)
    }

    /// Retains the manifest of the weights `order` names that this store maps on its device
    /// ([`manifest`]): host bytes beside the weights, under the name the copy manifest reads the
    /// source epochs of weights by, and ends the retention of the manifest it retained before,
    /// when that one differs. A manifest of the same records another epoch retains already is
    /// retained by this store's epoch as it is ([`manifest::key`]). A weight the model writes after the load or an offloaded layer
    /// stack holds in host storage lies on no device of a source and is not listed; a read-only
    /// store publishes nothing.
    ///
    /// # Errors
    ///
    /// When a weight's layout cannot be stated, or the Storage Server refuses the manifest's
    /// storage or its put.
    fn retain_manifest(&self, state: &mut State, order: &[(WeightKey, bool)]) -> Result<()> {
        if self.readonly.is_some() {
            return Ok(());
        }

        let mut listed = BTreeSet::new();
        let mut retained = Vec::new();
        for (key, writable) in order {
            if *writable || self.offloaded(key).is_some() {
                continue;
            }
            let record = self.key(key);
            if !state.mapped.contains_key(&record) {
                continue;
            }
            if listed.insert(record) {
                retained.push((key, record));
            }
        }
        if retained.is_empty() {
            return Ok(());
        }

        // The manifest's key follows from the records alone (`manifest::key`), so the manifest
        // of weights an earlier epoch retained as they are (an epoch that maps the weights of
        // the one it replaces) is found by its key and retained for this store's epoch by the
        // get, without stating the layout of every weight again.
        let key = manifest::key(retained.iter().map(|(_, record)| *record));
        if state.manifest == Some(key) {
            return Ok(());
        }
        let host = Location::Host { numa_node: None };
        let (found, _) = self
            .client
            .call("retaining an earlier epoch's weights manifest", |client| {
                client.get(vec![key], Mode::Read, vec![host])
            })?;
        if found.tensors.iter().any(|tensor| tensor.key == key) {
            self.client.record_retained([key]);
        } else {
            self.publish_manifest(key, &retained)?;
        }

        if let Some(previous) = state.manifest.replace(key) {
            self.client.end_retention(
                &BTreeSet::from([previous]),
                "releasing a superseded weights manifest",
            )?;
        }
        Ok(())
    }

    /// Publishes the manifest of the weights `retained` (each its key and the record its copy on
    /// this store's GPU is retained under) as host bytes under `key`, which this store's epoch
    /// retains from then on.
    ///
    /// # Errors
    ///
    /// When a weight's layout cannot be stated, or the Storage Server refuses the manifest's
    /// storage or its put.
    fn publish_manifest(&self, key: Key, retained: &[(&WeightKey, Key)]) -> Result<()> {
        let storages = retained
            .iter()
            .map(|(weight, record)| Ok((*weight, manifest::storage(weight, *record)?)))
            .collect::<Result<Vec<_>>>()?;
        let text = manifest::text(&storages)?;

        let length = text.len() as u64;
        let (storage, _, descriptor) = self.client.call(
            "creating the host storage of the weights manifest",
            |client| client.allocate(Location::Host { numa_node: None }, length, None),
        )?;
        std::fs::File::from(descriptor)
            .write_all_at(text.as_bytes(), 0)
            .map_err(|error| Error::Invalid(format!("writing the weights manifest: {error}")))?;
        let record = byte_tensor(
            key,
            storage::manifest::weights::NAME.to_owned(),
            0,
            length,
            Sharing::Shared,
        );
        self.client
            .call("publishing the weights manifest", |client| {
                client.put(vec![storage], vec![record])
            })?;
        self.client.record_retained([key]);
        Ok(())
    }

    /// Ends a load that will not serve: returns the weights it reached, in its order, for the
    /// caller to [`forget`](Self::forget). The shared allocations it packed stay unpublished and
    /// any writable tables allocated during the load are released immediately.
    pub(crate) fn abandon(&self) -> Vec<(WeightKey, bool)> {
        let mut state = lock(&self.state);
        state.loading_tables.clear();
        std::mem::take(&mut state.order)
    }

    /// States the address ranges of `loaded`, the tables a load just wrote, to the launch
    /// fingerprints (`ops::fingerprint::equate`): a table of a replacement load whose key, length
    /// and bytes are a serving table's folds as that table, so a graph captured over the serving
    /// table fingerprints as one the replacement model would capture; any other table folds as
    /// itself. Each range is kept by its storage: once a commit or a rollback released a table
    /// and no graph holds it (`ops::Context::take_referenced`), its addresses fold as plain
    /// addresses again.
    ///
    /// The load's writes have completed: what fills a table is issued on this store's stream or
    /// copied synchronously while `Model::open` runs, and the stream is waited for first.
    ///
    /// # Errors
    ///
    /// When the stream cannot be waited for or a table cannot be read.
    fn equate(&self, loaded: &[Written], serving: Option<&[Written]>) -> Result<()> {
        if !loaded.is_empty() && serving.is_some() {
            self.stream.synchronize()?;
        }
        for table in loaded {
            let address = table.storage.address();
            let earlier = serving
                .into_iter()
                .flatten()
                .find(|held| held.key == table.key && held.length == table.length);
            let canonical = match earlier {
                Some(held) if self.read(held)? == self.read(table)? => {
                    ops::fingerprint::canonical(held.storage.address())
                }
                _ => address,
            };
            let table_lease = table.storage.lease().narrow(address, table.length as u64)?;
            ops::fingerprint::equate(&table_lease, canonical);
        }
        Ok(())
    }

    /// The bytes of `table`, read to the host on this store's stream.
    fn read(&self, table: &Written) -> Result<Vec<u8>> {
        let mut bytes = vec![0_u8; table.length];
        let from = table.storage.lease().slice(0, table.length as u64)?;
        platform::copy_to_host(&mut bytes, &from, &self.stream)?;
        Ok(bytes)
    }

    /// Promotes the staged writable tables of a committed replacement model, dropping the
    /// superseded serving model's writable device allocations.
    pub(crate) fn commit_tables(&self) {
        let replaced = {
            let mut state = lock(&self.state);
            state
                .staged_tables
                .take()
                .and_then(|staged| state.serving_tables.replace(staged))
        };
        drop(replaced);
    }

    /// Releases the staged writable tables of a rolled-back or discarded replacement model.
    pub(crate) fn release_tables(&self) {
        let released = lock(&self.state).staged_tables.take();
        drop(released);
    }

    /// How many weights the load in progress reached: the position of the next one.
    pub(crate) fn reached(&self) -> usize {
        lock(&self.state).order.len()
    }

    /// Records a table the load in progress reached and that this store holds no storage for.
    pub(crate) fn note_table(&self, key: &WeightKey) {
        lock(&self.state).order.push((key.clone(), true));
    }

    /// How many weights this rank read back from the Storage Server instead of converting them.
    pub fn from_store(&self) -> usize {
        lock(&self.state).from_store
    }

    /// The bytes of the weights this rank published from what its load read from the
    /// checkpoint: zero for a load whose every weight the Storage Server already held, mapped in
    /// place or derived from another epoch's copies ([`super::derive`]).
    pub fn checkpoint_bytes(&self) -> u64 {
        lock(&self.state).checkpoint_bytes
    }

    /// The bytes of the weights the Storage Server derived on this rank's GPU for its loads from
    /// copies of weights the host's GPUs retain ([`super::derive`]), which no checkpoint read
    /// gave.
    pub fn derived_bytes(&self) -> u64 {
        lock(&self.state).derived_bytes
    }

    /// Counts `bytes` of a weight derived for this store's loads.
    pub(crate) fn note_derived(&self, bytes: u64) {
        lock(&self.state).derived_bytes += bytes;
    }

    /// The key the Storage Server retains this device's copy of `weight` under.
    pub(crate) fn record(&self, weight: &WeightKey) -> Key {
        self.key(weight)
    }

    /// Whether this rank maps the record `record`: a weight it serves, whose retention by the
    /// rank's epoch outlives any one load.
    pub(crate) fn maps(&self, record: Key) -> bool {
        lock(&self.state).mapped.contains_key(&record)
    }

    /// The GPU of the store's device.
    pub(crate) fn gpu(&self) -> [u8; 16] {
        self.gpu
    }

    /// The connection the store retains its weights over.
    pub(crate) fn client(&self) -> &Arc<StorageClient> {
        &self.client
    }

    /// Whether the store publishes nothing ([`Self::new_readonly`]).
    pub(crate) fn is_readonly(&self) -> bool {
        self.readonly.is_some()
    }

    /// Whether `key` lies in the host storage of an offloaded layer stack.
    pub(crate) fn is_offloaded(&self, key: &WeightKey) -> bool {
        self.offloaded(key).is_some()
    }

    /// How many weights this rank published to the Storage Server.
    ///
    /// The server keeps a weight for as long as an epoch retains it, so this is what the host
    /// gained: a load that published nothing grew the store by nothing, and one that published
    /// after a key change added that many records beside the ones the previous key left.
    pub fn published(&self) -> usize {
        lock(&self.state).published
    }

    /// The device bytes a replacement of the weight under `key` takes beside it: the weight's
    /// own length when it shares an allocation, else its whole allocation.
    ///
    /// # Errors
    ///
    /// When this rank maps no weight under `key` and the Storage Server holds none.
    pub(crate) fn replacement_bytes(&self, key: &WeightKey) -> Result<u64> {
        let mapping = self
            .mapping(&mut lock(&self.state), self.key(key))?
            .ok_or_else(|| Error::Invariant(format!("the rank maps no weight {key}")))?;

        Ok(if self.packs(mapping.length) {
            mapping.length
        } else {
            mapping.storage.bytes() as u64
        })
    }

    /// Publishes `bytes` under `key` as [`RetainedWeights::publish`] does, placed as the weight
    /// under `replaced` lies, so that [`Self::rebind`] maps it at that weight's address: a
    /// packed weight at the same offset of a shared allocation. A `replaced` this rank does not
    /// map places the weight as a first load does.
    pub(crate) fn publish_replacing(
        &self,
        key: &WeightKey,
        shape: &Shape,
        bytes: &[u8],
        replaced: &WeightKey,
    ) -> Result<Tensor> {
        // The bytes a reload publishes are the ones it read from the checkpoint, as a first
        // load's are.
        lock(&self.state).checkpoint_bytes += bytes.len() as u64;
        self.publish_bytes(key, shape, bytes, Some(replaced))
    }

    /// Publishes under `key` the stack that is the weight under `replaced` with its slots in
    /// another order: slot `to` of the published weight holds slot `slots[to]` of the one that
    /// serves. Returns `None`, publishing nothing, when this rank maps no weight under
    /// `replaced`.
    ///
    /// The bytes are on the device already, at the address the rank serves from, so they are
    /// copied over the device's own memory rather than read from the checkpoint again: on the
    /// store's stream, beside the batches, which read the same bytes.
    ///
    /// # Errors
    ///
    /// When the two weights differ in length or `slots` is no order of the stack's slots, and
    /// as [`RetainedWeights::publish`].
    pub(crate) fn publish_rearranged(
        &self,
        key: &WeightKey,
        shape: &Shape,
        replaced: &WeightKey,
        slots: &[usize],
    ) -> Result<Option<Tensor>> {
        let length = byte_length(key, shape)?;
        let Some(source) = self.mapping(&mut lock(&self.state), self.key(replaced))? else {
            return Ok(None);
        };

        let count = slots.len() as u64;
        if count == 0
            || source.length != length
            || !length.is_multiple_of(count)
            || slots.iter().any(|from| *from as u64 >= count)
        {
            return Err(Error::Invalid(format!(
                "{key} of {length} bytes is no order of the {} slots of {replaced}, of {} bytes",
                slots.len(),
                source.length
            )));
        }
        let slot = length / count;
        let base = source.lease()?;

        let tensor = self.publish_with(
            key,
            shape,
            length as usize,
            Some(replaced),
            |target, stream| {
                // The source is the serving weight's read-only mapping and the destination the
                // writable mapping this publication created; the copies hold both until the
                // device passed them.
                let mut copied = platform::Event::recording(stream);
                for (to, from) in slots.iter().enumerate() {
                    let to = target.slice(to as u64 * slot, slot)?;
                    let from = base.slice(*from as u64 * slot, slot)?;
                    copied.join(platform::copy(&to, &from, stream)?)?;
                }
                copied.wait()?;
                Ok(())
            },
        )?;
        drop(source);

        Ok(Some(tensor))
    }

    /// Puts each pair's replacement at the address of the weight that serves, and ends the
    /// rank's retention of the weights replaced. Each pair is the key that serves and the key
    /// that takes its place ([`paired`](crate::storage::reload::paired)).
    ///
    /// The address is what the rank's captured graphs and its modules' tensors hold, so it
    /// stays; the allocation behind it becomes the replacement's, which the Storage Server
    /// retains under the key a load of that expert order asks for. A relaunch therefore finds it
    /// without this rank saying anything, and the mapping stays read-only throughout: no
    /// process writes a published weight.
    ///
    /// `quiet` states that the device ran every use it was given (`platform::quiesce`), which
    /// the region permission map requires before it grants each replacement; the caller issues
    /// no read of the weights until this returns. Returns how many weights moved.
    ///
    /// # Errors
    ///
    /// When the rank maps no weight under a key of a pair, or a replacement does not lie as
    /// the weight it replaces does: nothing moved, and the rank serves on. A refusal of the
    /// permission map or the driver while the weights move leaves the rank with weights of two
    /// orders, and the caller retires the rank.
    pub fn rebind(&self, pairs: &[(WeightKey, WeightKey)], quiet: &Quiet) -> Result<usize> {
        let mut state = lock(&self.state);

        // Every pair is checked before any mapping changes, so a refusal changes nothing.
        let mut named = BTreeSet::new();
        for (serving, replacement) in pairs {
            let (serving_key, replacement_key) = (self.key(serving), self.key(replacement));
            if !named.insert(serving_key) || !named.insert(replacement_key) {
                return Err(Error::Invariant(format!(
                    "the weight {serving} or its replacement {replacement} is named by two pairs"
                )));
            }

            let target = state.mapped.get(&serving_key).ok_or_else(|| {
                Error::Invariant(format!("the rank maps no weight {serving} to rebind"))
            })?;
            let source = state.mapped.get(&replacement_key).ok_or_else(|| {
                Error::Invariant(format!(
                    "the rank mapped no weight {replacement} to rebind onto"
                ))
            })?;

            // The replacement's allocation is mapped over the whole of the serving one: a
            // packed weight's replacement lies at its offset of a shared allocation, so the
            // address the rank's tensors and graphs hold is the replacement's first byte.
            if (target.offset, target.storage.bytes()) != (source.offset, source.storage.bytes()) {
                return Err(Error::Invariant(format!(
                    "the weight {serving} lies at byte {} of {} and its replacement at byte {} \
                     of {}",
                    target.offset,
                    target.storage.bytes(),
                    source.offset,
                    source.storage.bytes()
                )));
            }
        }

        let mut released = BTreeSet::new();
        for (serving, replacement) in pairs {
            let (serving_key, replacement_key) = (self.key(serving), self.key(replacement));
            let (Some(target), Some(source)) = (
                state.mapped.remove(&serving_key),
                state.mapped.remove(&replacement_key),
            ) else {
                return Err(Error::Invariant(format!(
                    "the weight {serving} or its replacement {replacement} left the store while \
                     it moved"
                )));
            };
            target.storage.rebind(&source.storage, quiet)?;

            // The mapping the replacement was published through ends with `source`: its
            // address is one nothing reads, and the allocation lives on behind the serving
            // address. Drop `target.registration` and re-register under `replacement_key`.
            self.insert_mapped(
                &mut state,
                replacement_key,
                Mapping::new(target.storage, target.offset, source.length),
            );
            released.insert(serving_key);
        }

        self.client
            .end_retention(&released, "ending the retention of replaced weights")?;
        Ok(released.len())
    }

    /// The device bytes a load of `weights`, `(key, writable, length)` of weights this rank
    /// maps none of, takes on the device: a weight of its own allocation its length rounded up
    /// to the granularity, the packed weights the allocations of the granularity their aligned
    /// lengths fill, and a table the model writes its length. A weight another rank of the GPU
    /// published is mapped and takes nothing more, which this figure does not know: it bounds
    /// what the load takes from above.
    pub(crate) fn added_bytes(&self, weights: &[(WeightKey, bool, u64)]) -> u64 {
        let granularity = self.granularity as u64;
        let alignment = ops::allocator::ALIGNMENT;
        let (mut own, mut packed) = (0_u64, 0_u64);
        for (key, writable, length) in weights {
            // An offloaded weight lies in host storage and takes no device storage of its own.
            if self.offloaded(key).is_some() {
                continue;
            }
            if *writable {
                own = own.saturating_add(length.next_multiple_of(alignment));
            } else if self.packs(*length) {
                packed = packed.saturating_add(length.next_multiple_of(alignment));
            } else {
                own = own.saturating_add(length.div_ceil(granularity).saturating_mul(granularity));
            }
        }
        let packs = packed.div_ceil(granularity).saturating_mul(granularity);
        own.saturating_add(packs)
    }

    /// Unmaps the weights of `keys` and ends the rank's retention of them: a load that will
    /// not serve leaves no storage behind. The caller holds no tensor over them that a kernel
    /// may still read.
    pub(crate) fn forget(&self, keys: &[WeightKey]) -> Result<()> {
        let (released, dropped_mappings, dropped_packs, freed_ephemeral) = {
            let mut state = lock(&self.state);

            let mut released = BTreeSet::new();
            let mut dropped_mappings = Vec::with_capacity(keys.len());
            for key in keys {
                let key = self.key(key);
                if let Some(mapping) = state.mapped.remove(&key) {
                    dropped_mappings.push(mapping);
                }
                released.insert(key);
            }

            // A weight packed in an allocation not published yet is not published with it.
            for pack in &mut state.packs {
                pack.tensors
                    .retain(|tensor| !released.contains(&tensor.key));
            }

            let mut freed_ephemeral = Vec::new();
            let mut dropped_packs = Vec::new();
            if self.readonly.is_some() {
                for key in &released {
                    if let Some(storage) = state.ephemeral_storages.remove(key) {
                        freed_ephemeral.push(storage);
                    }
                }
                let mut kept_packs = Vec::with_capacity(state.ephemeral_packs.len());
                for mut pack in std::mem::take(&mut state.ephemeral_packs) {
                    pack.keys.retain(|key| !released.contains(key));
                    if pack.keys.is_empty() {
                        freed_ephemeral.push(pack.storage);
                        dropped_packs.push(pack);
                    } else {
                        kept_packs.push(pack);
                    }
                }
                state.ephemeral_packs = kept_packs;
            }
            (released, dropped_mappings, dropped_packs, freed_ephemeral)
        };

        drop(dropped_mappings);
        drop(dropped_packs);

        // A read-only store retains no published keys at the server; release any unpublished
        // ephemeral Storage Server allocations backing forgotten candidate-only weights.
        if self.readonly.is_some() {
            if !freed_ephemeral.is_empty() {
                let _ = platform::reclaim::flush();
                self.free_storages(freed_ephemeral)?;
            }
            return Ok(());
        }
        self.client
            .end_retention(&released, "releasing an abandoned weight load")
    }

    /// The key this device's copy of `weight` is retained under.
    fn key(&self, weight: &WeightKey) -> Key {
        storage::key::device_weight(&storage_key(weight), &self.gpu)
    }

    /// Whether a weight of `length` bytes shares an allocation with other weights rather than
    /// taking one of its own.
    fn packs(&self, length: u64) -> bool {
        length < self.granularity as u64
    }

    /// The tensor of `shape` elements of `key`'s element type over `mapping`.
    fn tensor(&self, mapping: &Mapping, key: &WeightKey, shape: &Shape) -> Result<Tensor> {
        let expected = byte_length(key, shape)?;
        if expected != mapping.length {
            return Err(Error::Invalid(format!(
                "the store holds {} bytes under {key}, and {:?} of {} take {expected}",
                mapping.length,
                shape.dims(),
                ops::abi::name(key.dtype)
            )));
        }

        Ok(ops::retained(
            &mapping.lease()?,
            shape.clone(),
            key.dtype,
            &ops::cuda(self.device.0 as usize),
        )?)
    }

    /// The rank's mapping of the weight retained under `key`, mapped now when the rank has not
    /// mapped it yet; `None` when the Storage Server holds nothing under the key. A miss is not
    /// remembered: another rank of the deployment may publish the weight while this one serves.
    fn mapping(&self, state: &mut State, key: Key) -> Result<Option<Mapping>> {
        if let Some(mapping) = state.mapped.get(&key) {
            return Ok(Some(mapping.clone()));
        }

        let Some(mapping) = self.fetch(key)? else {
            return Ok(None);
        };
        let mapping = self.insert_mapped(state, key, mapping);
        state.from_store += 1;
        Ok(Some(mapping))
    }

    /// Registers `mapping` in the process-wide [`host_buffers()`] table when it backs live device
    /// memory (for zero-IPC intra-host weight derivation) and stores it under `key` in `state`.
    fn insert_mapped(&self, state: &mut State, key: Key, mut mapping: Mapping) -> Mapping {
        if mapping.length > 0 && mapping.storage.device().is_some() {
            let keepalive: Arc<dyn std::any::Any + Send + Sync> =
                Arc::clone(&mapping.storage) as Arc<dyn std::any::Any + Send + Sync>;
            let reg = host_buffers().register(
                key,
                LiveDeviceBuffer::new(
                    self.device,
                    self.gpu,
                    mapping.address(),
                    None,
                    mapping.length,
                    keepalive,
                ),
            );
            mapping.registration = Some(Arc::new(reg));
        }
        let cloned = mapping.clone();
        state.mapped.insert(key, mapping);
        cloned
    }

    /// Maps `key` read-only on this device if the Storage Server holds it; returns `None` when no
    /// epoch has published it there.
    fn fetch(&self, key: Key) -> Result<Option<Mapping>> {
        // A read-only store maps only what the server retained when it was made.
        if self
            .readonly
            .as_ref()
            .is_some_and(|retained| !retained.contains(&key))
        {
            return Ok(None);
        }
        let (got, descriptors) = self.client.call("taking a retained weight", |client| {
            client.get(vec![key], Mode::Read, Vec::new())
        })?;
        let Some(tensor) = got.tensors.iter().find(|tensor| tensor.key == key) else {
            return Ok(None);
        };
        if self.readonly.is_none() {
            self.client.record_retained([key]);
        }
        let (record, descriptor) = got
            .storages
            .iter()
            .zip(descriptors)
            .nth(tensor.storage as usize)
            .ok_or_else(|| Error::Interface("a retained weight names no storage".into()))?;

        // Host storage registered with the device is addressable from a kernel, but every
        // forward would read the model's bytes across the host link: the record is refused by
        // name, where a mapping of it would hide the cost behind a slow run.
        if let Location::Host { .. } = record.location {
            return Err(Error::Interface(format!(
                "the weight {} lies in host storage; a weight is mapped from a device allocation, \
                 so the epoch's weights are moved back to their GPUs before its engines start",
                key.hex()
            )));
        }
        let storage = Storage::map_device(
            &descriptor,
            record.bytes as usize,
            self.device,
            &[],
            Protection::ReadOnly,
        )?;

        let length = tensor.shape.iter().product::<u64>();
        let inside = tensor
            .offset
            .checked_add(length)
            .is_some_and(|end| end <= storage.bytes() as u64);
        if !inside {
            return Err(Error::Interface(format!(
                "the weight {} is recorded as {length} bytes at byte {} of an allocation of {}",
                key.hex(),
                tensor.offset,
                storage.bytes()
            )));
        }

        Ok(Some(Mapping::new(storage, tensor.offset, length)))
    }

    /// Publishes the host bytes `bytes` under `key`, placed as `replaced` lies when it names a
    /// weight this rank maps.
    fn publish_bytes(
        &self,
        key: &WeightKey,
        shape: &Shape,
        bytes: &[u8],
        replaced: Option<&WeightKey>,
    ) -> Result<Tensor> {
        // The key states the element type the bytes are in, so a length the shape does not
        // state would make the next load read the bytes as other numbers.
        let expected = byte_length(key, shape)?;
        if bytes.len() as u64 != expected {
            return Err(Error::Invalid(format!(
                "{:?} of {} is {expected} bytes, not {}",
                shape.dims(),
                ops::abi::name(key.dtype),
                bytes.len()
            )));
        }

        self.publish_with(key, shape, bytes.len(), replaced, |target, stream| {
            // `target` is the weight's writable device bytes of the mapping this publication
            // created; the copy is waited for before the weight is mapped read-only.
            platform::copy_from_host(target, bytes, stream)?.wait()?;
            Ok(())
        })
    }

    /// Publishes a weight of `length` bytes under `key`, whose bytes `write` copies on the
    /// device, and returns the tensor over its read-only mapping.
    ///
    /// `write` is given the device address of the weight's first byte in a writable mapping
    /// and the store's stream to issue its copies on; the stream is waited for before the
    /// weight's record is published, so no reader maps a weight that is partly written.
    fn publish_with(
        &self,
        key: &WeightKey,
        shape: &Shape,
        length: usize,
        replaced: Option<&WeightKey>,
        write: impl FnOnce(&platform::Lease, &Stream) -> Result<()>,
    ) -> Result<Tensor> {
        if length == 0 {
            return Err(Error::Invalid(format!("the weight {key} holds no bytes")));
        }
        let storage_key = self.key(key);

        let mut state = lock(&self.state);
        state.order.push((key.clone(), false));

        // Publishing a key this rank already mapped returns the tensor over the mapping it
        // holds: the bytes are the same weight.
        if let Some(mapping) = state.mapped.get(&storage_key) {
            return self.tensor(mapping, key, shape);
        }

        // A read-only store publishes no tensor keys: allocate candidate-only weights (such as a
        // newly enabled MTP drafter absent from Gen 0's snapshot) as unpublished ephemeral
        // Storage Server allocations mapped read-only, so exact deployment quota accounts for the
        // checkpoint weights rather than misbilling them against `sanitizer_config.memory_limit`.
        if self.readonly.is_some() {
            if self.packs(length as u64) {
                let (pack_index, offset) = self.reserve_ephemeral_pack(&mut state, length)?;
                let lease = state.ephemeral_packs[pack_index]
                    .written
                    .lease()
                    .slice(offset as u64, length as u64)?;
                write(&lease, &self.stream)?;
                self.stream.synchronize()?;
                let mapping = self.finish_ephemeral_packed(
                    &mut state,
                    pack_index,
                    storage_key,
                    offset,
                    length,
                )?;
                let tensor = self.tensor(&mapping, key, shape)?;
                let _ = self.insert_mapped(&mut state, storage_key, mapping);
                return Ok(tensor);
            }
            drop(state);
            let (storage_id, descriptor, alloc_bytes, written) =
                self.allocate_ephemeral_own(length)?;
            let mapped_ro = (|| -> Result<Arc<Storage>> {
                write(&written.lease().slice(0, length as u64)?, &self.stream)?;
                self.stream.synchronize()?;
                drop(written);
                Storage::map_device(
                    &descriptor,
                    alloc_bytes,
                    self.device,
                    &[],
                    Protection::ReadOnly,
                )
            })();
            let ro = match mapped_ro {
                Ok(ro) => ro,
                Err(error) => {
                    let _ = platform::reclaim::flush();
                    let _ = self.free_storages(vec![storage_id]);
                    return Err(error);
                }
            };
            let mapping = Mapping::new(ro, 0, length as u64);
            let tensor = self.tensor(&mapping, key, shape)?;
            let mut state = lock(&self.state);
            let _ = self.insert_mapped(&mut state, storage_key, mapping);
            state.ephemeral_storages.insert(storage_key, storage_id);
            return Ok(tensor);
        }

        let mapping = if self.packs(length as u64) {
            // The replacement of a packed weight lies at that weight's offset of a shared
            // allocation of its own, which the rebind then maps at the serving address.
            let at = replaced
                .and_then(|replaced| state.mapped.get(&self.key(replaced)))
                .filter(|replaced| self.packs(replaced.length))
                .map(|replaced| replaced.offset as usize);

            let mapping = self.pack(&mut state, storage_key, length, at, write)?;
            state.packed += 1;
            mapping
        } else {
            // The copy of a whole allocation runs with the store free: a reader of this rank
            // waits for no device work of a load.
            drop(state);
            let mapping = self.publish_own(storage_key, length, write)?;
            state = lock(&self.state);
            mapping
        };

        let tensor = self.tensor(&mapping, key, shape)?;
        let _ = self.insert_mapped(&mut state, storage_key, mapping);
        state.published += 1;
        Ok(tensor)
    }

    /// Publishes a weight of `length` bytes in an allocation of its own and maps it read-only.
    ///
    /// The allocation is the weight's length rounded up to the granularity, which the server
    /// creates ([`Self::allocate`]) and this rank writes through a mapping of the granted
    /// descriptor. The tensor states the weight's own length, and the bytes past it are read by
    /// nothing.
    fn publish_own(
        &self,
        key: Key,
        length: usize,
        write: impl FnOnce(&platform::Lease, &Stream) -> Result<()>,
    ) -> Result<Mapping> {
        let allocation = rounded_allocation_bytes(length, self.granularity).ok_or_else(|| {
            Error::Invalid(format!(
                "a weight of {length} bytes has no allocation of whole multiples of {}",
                self.granularity
            ))
        })?;

        let (storage, record, descriptor) =
            self.allocate("creating a retained weight's storage", allocation as u64)?;
        let written = Storage::map_device(
            &descriptor,
            record.bytes as usize,
            self.device,
            &[],
            Protection::ReadWrite,
        )?;
        write(&written.lease().slice(0, length as u64)?, &self.stream)?;
        self.stream.synchronize()?;

        let tensor = byte_tensor(key, weight_name(&key), 0, length as u64, Sharing::Shared);
        self.client.call("publishing a retained weight", |client| {
            client.put(vec![storage], vec![tensor])
        })?;
        self.client.record_retained([key]);
        drop(written);

        // The weight is mapped as any reader maps it. When another rank published the key
        // first, the server kept that allocation, and this is the one both read.
        self.fetch(key)?.ok_or_else(|| {
            Error::Interface("a published weight was not found under its own key".into())
        })
    }

    /// Reserves `length` bytes at `at` (or the first free aligned offset) in a shared pack
    /// allocation, allocating a new granularity-sized storage from the server when none fits.
    fn reserve_pack(
        &self,
        state: &mut State,
        length: usize,
        at: Option<usize>,
    ) -> Result<(usize, usize)> {
        let allocation = self.granularity;

        let found = state.packs.iter().enumerate().find_map(|(index, pack)| {
            packed_offset(&pack.taken, length, at, allocation).map(|offset| (index, offset))
        });
        let (index, offset) = match found {
            Some(found) => found,
            None => {
                let offset = packed_offset(&[], length, at, allocation).ok_or_else(|| {
                    Error::Invariant(format!(
                        "a weight of {length} bytes at {at:?} does not fit an empty allocation \
                         of {allocation} bytes"
                    ))
                })?;
                // The server creates the shared allocation now and the GPU's quota counts it
                // from here on; the put of its weights names it at the load's end
                // ([`Self::finish`]).
                let (storage, record, descriptor) = self.allocate(
                    "creating an allocation of packed weights",
                    allocation as u64,
                )?;
                let written = Storage::map_device(
                    &descriptor,
                    record.bytes as usize,
                    self.device,
                    &[],
                    Protection::ReadWrite,
                )?;

                state.packs.push(Pack {
                    storage,
                    written,
                    descriptor,
                    taken: Vec::new(),
                    tensors: Vec::new(),
                });
                state.packed_allocations += 1;
                (state.packs.len() - 1, offset)
            }
        };
        state.packs[index].taken.push(offset..offset + length);
        Ok((index, offset))
    }

    /// Maps a reserved range of `state.packs[index]` read-only and records its tensor for
    /// [`Self::finish`] to publish.
    fn finish_packed(
        &self,
        state: &mut State,
        index: usize,
        key: Key,
        offset: usize,
        length: usize,
    ) -> Result<Mapping> {
        let allocation = self.granularity;
        let pack = &mut state.packs[index];
        // The weight's own read-only mapping of the allocation: the writable one is the pack's
        // until it is published, and a replacement rebinds this one alone.
        let storage = Storage::map_device(
            &pack.descriptor,
            allocation,
            self.device,
            &[],
            Protection::ReadOnly,
        )?;
        pack.tensors.push(byte_tensor(
            key,
            weight_name(&key),
            offset as u64,
            length as u64,
            Sharing::Shared,
        ));

        Ok(Mapping::new(storage, offset as u64, length as u64))
    }

    /// Reserves an aligned range of `length` bytes inside an unpublished shared Storage Server
    /// allocation for a read-only store (`WeightStore::new_readonly`).
    fn reserve_ephemeral_pack(&self, state: &mut State, length: usize) -> Result<(usize, usize)> {
        let allocation = self.granularity;
        let found = state
            .ephemeral_packs
            .iter()
            .enumerate()
            .find_map(|(index, pack)| {
                packed_offset(&pack.taken, length, None, allocation).map(|offset| (index, offset))
            });
        let (index, offset) = match found {
            Some(found) => found,
            None => {
                let offset = packed_offset(&[], length, None, allocation).ok_or_else(|| {
                    Error::Invariant(format!(
                        "a weight of {length} bytes does not fit an empty allocation of \
                         {allocation} bytes"
                    ))
                })?;
                let (storage, record, descriptor) = self.allocate(
                    "creating an ephemeral sanitizer weight pack",
                    allocation as u64,
                )?;
                let written = match Storage::map_device(
                    &descriptor,
                    record.bytes as usize,
                    self.device,
                    &[],
                    Protection::ReadWrite,
                ) {
                    Ok(written) => written,
                    Err(error) => {
                        let _ = self.free_storages(vec![storage]);
                        return Err(error);
                    }
                };
                state.ephemeral_packs.push(EphemeralPack {
                    storage,
                    written,
                    descriptor,
                    taken: Vec::new(),
                    keys: BTreeSet::new(),
                });
                (state.ephemeral_packs.len() - 1, offset)
            }
        };
        state.ephemeral_packs[index]
            .taken
            .push(offset..offset + length);
        Ok((index, offset))
    }

    /// Maps a reserved range of `state.ephemeral_packs[index]` read-only and tracks `key` so
    /// [`Self::forget`] frees the backing Storage Server allocation once its last key is dropped.
    fn finish_ephemeral_packed(
        &self,
        state: &mut State,
        index: usize,
        key: Key,
        offset: usize,
        length: usize,
    ) -> Result<Mapping> {
        let allocation = self.granularity;
        let pack = &mut state.ephemeral_packs[index];
        let storage = Storage::map_device(
            &pack.descriptor,
            allocation,
            self.device,
            &[],
            Protection::ReadOnly,
        )?;
        pack.keys.insert(key);
        Ok(Mapping::new(storage, offset as u64, length as u64))
    }

    /// Allocates an unpublished whole-granularity Storage Server allocation for a read-only store
    /// and maps it writable so the caller can populate it before re-mapping read-only.
    fn allocate_ephemeral_own(&self, length: usize) -> Result<(u64, OwnedFd, usize, Arc<Storage>)> {
        let allocation = rounded_allocation_bytes(length, self.granularity).ok_or_else(|| {
            Error::Invalid(format!(
                "a weight of {length} bytes has no allocation of whole multiples of {}",
                self.granularity
            ))
        })?;
        let (storage, record, descriptor) = self.allocate(
            "creating an ephemeral sanitizer weight's storage",
            allocation as u64,
        )?;
        let bytes = record.bytes as usize;
        let written = match Storage::map_device(
            &descriptor,
            bytes,
            self.device,
            &[],
            Protection::ReadWrite,
        ) {
            Ok(written) => written,
            Err(error) => {
                let _ = self.free_storages(vec![storage]);
                return Err(error);
            }
        };
        Ok((storage, descriptor, bytes, written))
    }

    /// Places a weight of `length` bytes in an allocation shared with other weights smaller
    /// than the granularity, at `at` or the first free aligned offset, has `write` copy its
    /// bytes in and maps it read-only. The allocation is published by [`Self::finish`].
    fn pack(
        &self,
        state: &mut State,
        key: Key,
        length: usize,
        at: Option<usize>,
        write: impl FnOnce(&platform::Lease, &Stream) -> Result<()>,
    ) -> Result<Mapping> {
        let (index, offset) = self.reserve_pack(state, length, at)?;
        write(
            &state.packs[index]
                .written
                .lease()
                .slice(offset as u64, length as u64)?,
            &self.stream,
        )?;
        self.stream.synchronize()?;
        self.finish_packed(state, index, key, offset, length)
    }

    /// Retains a group of device-computed weights (`outputs`), placed as `replaced` states when
    /// replacing serving weights in place.
    ///
    /// When the store or the Storage Server already retains every output of the group, `write` is
    /// not called and their read-only mappings are returned directly. Otherwise writable storage
    /// is allocated and zeroed for each output, `write` runs without holding the store lock, the
    /// active execution stream is synchronized, and each newly created output is published and
    /// mapped read-only.
    pub(crate) fn derive_replacing(
        &self,
        outputs: &[(&WeightKey, &Shape)],
        replaced: &[Option<&WeightKey>],
        write: &mut dyn FnMut(&[Tensor]) -> weights::Result<()>,
    ) -> weights::Result<Vec<Tensor>> {
        if outputs.is_empty() {
            return Ok(Vec::new());
        }
        for (key, _) in outputs {
            if self.offload.get().is_some_and(|layers| layers.strays(key)) {
                return Err(refusal(
                    key,
                    Error::Unsupported(
                        "the rank keeps its layer stack in host storage, and this load derives \
                         weights outside what it holds there"
                            .into(),
                    ),
                ));
            }
        }

        let storage_keys: Vec<Key> = outputs.iter().map(|(key, _)| self.key(key)).collect();
        let lengths: Vec<usize> = outputs
            .iter()
            .map(|(key, shape)| {
                let bytes = byte_length(key, shape).map_err(|error| refusal(key, error))?;
                let length = usize::try_from(bytes).map_err(|_| {
                    refusal(
                        key,
                        Error::Invalid(format!("{:?} elements overflow a length", shape.dims())),
                    )
                })?;
                if length == 0 {
                    return Err(refusal(
                        key,
                        Error::Invalid(format!("the weight {key} holds no bytes")),
                    ));
                }
                Ok(length)
            })
            .collect::<weights::Result<Vec<_>>>()?;

        let mut state = lock(&self.state);
        let mut existing: Vec<Option<Mapping>> = Vec::with_capacity(outputs.len());
        let mut all_hit = true;
        for (index, &storage_key) in storage_keys.iter().enumerate() {
            let mapping = self
                .mapping(&mut state, storage_key)
                .map_err(|error| refusal(outputs[index].0, error))?;
            if mapping.is_none() {
                all_hit = false;
            }
            existing.push(mapping);
        }

        if all_hit {
            let mut tensors = Vec::with_capacity(outputs.len());
            for (index, ((key, shape), mapping)) in outputs.iter().zip(existing).enumerate() {
                let mapping = mapping.ok_or_else(|| {
                    refusal(
                        outputs[index].0,
                        Error::Invariant("hit derived output missing mapping".into()),
                    )
                })?;
                tensors.push(
                    self.tensor(&mapping, key, shape)
                        .map_err(|error| refusal(key, error))?,
                );
            }
            for (key, _) in outputs {
                state.order.push(((*key).clone(), false));
            }
            return Ok(tensors);
        }

        // Cache miss on at least one output of the group.
        enum Target {
            /// Output was already retained; write into private scratch so read-only storage is
            /// never written, then keep the existing mapping.
            Existing {
                mapping: Mapping,
                scratch: Arc<Storage>,
            },
            /// Read-only store small output (< granularity): reserved in an unpublished shared
            /// Storage Server pack and mapped read-only on completion.
            ReadOnlyPacked {
                pack_index: usize,
                offset: usize,
                written: Arc<Storage>,
                storage_key: Key,
                length: usize,
            },
            /// Read-only store whole-granularity output: allocated as an unpublished Storage
            /// Server allocation and mapped read-only after synchronization.
            ReadOnlyOwn {
                storage_id: u64,
                descriptor: OwnedFd,
                alloc_bytes: usize,
                written: Arc<Storage>,
                storage_key: Key,
                length: usize,
            },
            /// Small output (< granularity): reserved in a shared pack allocation published on
            /// `WeightStore::finish`.
            Packed {
                pack_index: usize,
                offset: usize,
                written: Arc<Storage>,
                storage_key: Key,
                length: usize,
            },
            /// Whole-granularity output: allocated directly from the Storage Server and published
            /// immediately after synchronization.
            Own {
                storage: u64,
                written: Arc<Storage>,
                storage_key: Key,
                length: usize,
            },
        }

        impl Target {
            fn write_lease(&self, length: usize) -> Result<platform::Lease> {
                let len = length as u64;
                match self {
                    Self::Existing { scratch, .. } => Ok(scratch.lease().slice(0, len)?),
                    Self::ReadOnlyPacked {
                        written, offset, ..
                    } => Ok(written.lease().slice(*offset as u64, len)?),
                    Self::ReadOnlyOwn { written, .. } => Ok(written.lease().slice(0, len)?),
                    Self::Packed {
                        written, offset, ..
                    } => Ok(written.lease().slice(*offset as u64, len)?),
                    Self::Own { written, .. } => Ok(written.lease().slice(0, len)?),
                }
            }
        }

        // Reserve packed offsets under the store lock first, then drop the lock before any large
        // Storage Server allocation (`RoomAsk`), zeroing, or GPU kernel launch.
        let mut packed_slots: Vec<Option<(usize, usize, Arc<Storage>)>> = vec![None; outputs.len()];
        let mut ephemeral_packed_slots: Vec<Option<(usize, usize, Arc<Storage>)>> =
            vec![None; outputs.len()];
        if self.readonly.is_none() {
            for index in 0..outputs.len() {
                if existing[index].is_some() || !self.packs(lengths[index] as u64) {
                    continue;
                }
                let at = replaced
                    .get(index)
                    .copied()
                    .flatten()
                    .and_then(|old| state.mapped.get(&self.key(old)))
                    .filter(|old| self.packs(old.length))
                    .map(|old| old.offset as usize);
                let (pack_index, offset) = self
                    .reserve_pack(&mut state, lengths[index], at)
                    .map_err(|error| refusal(outputs[index].0, error))?;
                let written = Arc::clone(&state.packs[pack_index].written);
                packed_slots[index] = Some((pack_index, offset, written));
            }
        } else {
            for index in 0..outputs.len() {
                if existing[index].is_some() || !self.packs(lengths[index] as u64) {
                    continue;
                }
                let (pack_index, offset) = self
                    .reserve_ephemeral_pack(&mut state, lengths[index])
                    .map_err(|error| refusal(outputs[index].0, error))?;
                let written = Arc::clone(&state.ephemeral_packs[pack_index].written);
                ephemeral_packed_slots[index] = Some((pack_index, offset, written));
            }
        }
        drop(state);

        let release_ephemeral_targets = |targets: Vec<Target>| {
            let mut freed = Vec::new();
            for target in targets {
                if let Target::ReadOnlyOwn {
                    storage_id,
                    written,
                    ..
                } = target
                {
                    drop(written);
                    freed.push(storage_id);
                }
            }
            if !freed.is_empty() {
                let _ = platform::reclaim::flush();
                let _ = self.free_storages(freed);
            }
        };

        let cuda_device = ops::cuda(self.device.0 as usize);
        let mut targets: Vec<Target> = Vec::with_capacity(outputs.len());
        for (index, ((key, _), existing_mapping)) in outputs.iter().zip(existing).enumerate() {
            let length = lengths[index];
            let storage_key = storage_keys[index];
            let built: weights::Result<Target> = if let Some(mapping) = existing_mapping {
                Storage::linear(self.device, length)
                    .map(|scratch| Target::Existing { mapping, scratch })
                    .map_err(|error| refusal(key, error))
            } else if let Some((pack_index, offset, written)) = ephemeral_packed_slots[index].take()
            {
                Ok(Target::ReadOnlyPacked {
                    pack_index,
                    offset,
                    written,
                    storage_key,
                    length,
                })
            } else if self.readonly.is_some() {
                self.allocate_ephemeral_own(length)
                    .map(
                        |(storage_id, descriptor, alloc_bytes, written)| Target::ReadOnlyOwn {
                            storage_id,
                            descriptor,
                            alloc_bytes,
                            written,
                            storage_key,
                            length,
                        },
                    )
                    .map_err(|error| refusal(key, error))
            } else if let Some((pack_index, offset, written)) = packed_slots[index].take() {
                Ok(Target::Packed {
                    pack_index,
                    offset,
                    written,
                    storage_key,
                    length,
                })
            } else {
                rounded_allocation_bytes(length, self.granularity)
                    .ok_or_else(|| {
                        refusal(
                            key,
                            Error::Invalid(format!(
                                "a weight of {length} bytes has no allocation of whole multiples \
                                 of {}",
                                self.granularity
                            )),
                        )
                    })
                    .and_then(|allocation| {
                        let (storage, record, descriptor) = self
                            .allocate("creating a retained weight's storage", allocation as u64)
                            .map_err(|error| refusal(key, error))?;
                        let written = Storage::map_device(
                            &descriptor,
                            record.bytes as usize,
                            self.device,
                            &[],
                            Protection::ReadWrite,
                        )
                        .map_err(|error| refusal(key, error))?;
                        Ok(Target::Own {
                            storage,
                            written,
                            storage_key,
                            length,
                        })
                    })
            };
            match built {
                Ok(target) => targets.push(target),
                Err(error) => {
                    release_ephemeral_targets(targets);
                    return Err(error);
                }
            }
        }

        // Zero-initialize all writable targets on the store stream and wait before `write`
        // runs on the active execution stream so kernels observe clean zeroed memory.
        let prepared = (|| -> weights::Result<()> {
            let mut fills = Vec::with_capacity(targets.len());
            for (index, target) in targets.iter().enumerate() {
                let lease = target
                    .write_lease(lengths[index])
                    .map_err(|error| refusal(outputs[index].0, error))?;
                fills.push(
                    platform::fill_u8(&lease, 0, &self.stream)
                        .map_err(|error| refusal(outputs[index].0, Error::Cuda(error)))?,
                );
            }
            for (index, fill) in fills.into_iter().enumerate() {
                fill.wait()
                    .map_err(|error| refusal(outputs[index].0, Error::Cuda(error)))?;
            }

            let writable_tensors: Vec<Tensor> = targets
                .iter()
                .zip(outputs.iter())
                .zip(lengths.iter())
                .map(|((target, (key, shape)), &length)| {
                    let lease = target
                        .write_lease(length)
                        .map_err(|error| refusal(key, error))?;
                    Ok(ops::retained(
                        &lease,
                        (*shape).clone(),
                        key.dtype,
                        &cuda_device,
                    )?)
                })
                .collect::<weights::Result<Vec<_>>>()?;

            write(&writable_tensors)?;
            drop(writable_tensors);

            // Synchronize both the active execution context's stream (where `write` launched
            // kernels) and the store's own stream so no reader can ever map partly-written
            // storage.
            if ops::compute::device().ok().flatten().is_some() {
                cuda_device.synchronize()?;
            }
            self.stream
                .synchronize()
                .map_err(|error| refusal(outputs[0].0, Error::Cuda(error)))?;
            Ok(())
        })();
        if let Err(error) = prepared {
            release_ephemeral_targets(targets);
            return Err(error);
        }

        // Publish whole-allocation outputs to the Storage Server before re-acquiring `state`.
        let mut resolved: Vec<Option<Mapping>> = vec![None; outputs.len()];
        let mut published_own: Vec<(Key, Mapping)> = Vec::new();
        for (index, target) in targets.iter_mut().enumerate() {
            if let Target::Own {
                storage,
                storage_key,
                length,
                ..
            } = target
            {
                let key = outputs[index].0;
                let tensor = byte_tensor(
                    *storage_key,
                    weight_name(storage_key),
                    0,
                    *length as u64,
                    Sharing::Shared,
                );
                self.client
                    .call("publishing a retained weight", |client| {
                        client.put(vec![*storage], vec![tensor])
                    })
                    .map_err(|error| refusal(key, error))?;
                self.client.record_retained([*storage_key]);
            }
        }
        // Drop writable mappings for `Own` / `ReadOnlyOwn` targets before fetching / mapping
        // read-only mappings.
        let mut own_keys: Vec<(usize, Key)> = Vec::new();
        let mut packed_finish: Vec<(usize, usize, Key, usize, usize)> = Vec::new();
        let mut readonly_packed_finish: Vec<(usize, usize, Key, usize, usize)> = Vec::new();
        let mut readonly_own_finish: Vec<(usize, Key, u64, Mapping)> = Vec::new();
        let mut iter = targets.into_iter().enumerate();
        while let Some((index, target)) = iter.next() {
            match target {
                Target::Existing { mapping, scratch } => {
                    drop(scratch);
                    resolved[index] = Some(mapping);
                }
                Target::ReadOnlyPacked {
                    pack_index,
                    offset,
                    written,
                    storage_key,
                    length,
                } => {
                    drop(written);
                    readonly_packed_finish.push((index, pack_index, storage_key, offset, length));
                }
                Target::ReadOnlyOwn {
                    storage_id,
                    descriptor,
                    alloc_bytes,
                    written,
                    storage_key,
                    length,
                } => {
                    drop(written);
                    let ro = match Storage::map_device(
                        &descriptor,
                        alloc_bytes,
                        self.device,
                        &[],
                        Protection::ReadOnly,
                    ) {
                        Ok(ro) => ro,
                        Err(error) => {
                            let mut freed = vec![storage_id];
                            for (_, _, id, mapping) in readonly_own_finish {
                                drop(mapping);
                                freed.push(id);
                            }
                            for (_, rem) in iter {
                                if let Target::ReadOnlyOwn {
                                    storage_id,
                                    written,
                                    ..
                                } = rem
                                {
                                    drop(written);
                                    freed.push(storage_id);
                                }
                            }
                            let _ = platform::reclaim::flush();
                            let _ = self.free_storages(freed);
                            return Err(refusal(outputs[index].0, error));
                        }
                    };
                    readonly_own_finish.push((
                        index,
                        storage_key,
                        storage_id,
                        Mapping::new(ro, 0, length as u64),
                    ));
                }
                Target::Packed {
                    pack_index,
                    offset,
                    written,
                    storage_key,
                    length,
                } => {
                    drop(written);
                    packed_finish.push((index, pack_index, storage_key, offset, length));
                }
                Target::Own {
                    written,
                    storage_key,
                    ..
                } => {
                    drop(written);
                    own_keys.push((index, storage_key));
                }
            }
        }
        for (index, storage_key) in own_keys {
            let key = outputs[index].0;
            let mapping = self
                .fetch(storage_key)
                .map_err(|error| refusal(key, error))?
                .ok_or_else(|| {
                    refusal(
                        key,
                        Error::Interface(
                            "a published derived weight was not found under its own key".into(),
                        ),
                    )
                })?;
            published_own.push((storage_key, mapping.clone()));
            resolved[index] = Some(mapping);
        }

        let mut state = lock(&self.state);
        for (storage_key, mapping) in published_own {
            let _ = self.insert_mapped(&mut state, storage_key, mapping);
            state.published += 1;
        }
        for (index, pack_index, storage_key, offset, length) in packed_finish {
            let key = outputs[index].0;
            let mapping = self
                .finish_packed(&mut state, pack_index, storage_key, offset, length)
                .map_err(|error| refusal(key, error))?;
            state.packed += 1;
            state.published += 1;
            let mapping = self.insert_mapped(&mut state, storage_key, mapping);
            resolved[index] = Some(mapping);
        }
        for (index, pack_index, storage_key, offset, length) in readonly_packed_finish {
            let key = outputs[index].0;
            let mapping = self
                .finish_ephemeral_packed(&mut state, pack_index, storage_key, offset, length)
                .map_err(|error| refusal(key, error))?;
            let mapping = self.insert_mapped(&mut state, storage_key, mapping);
            resolved[index] = Some(mapping);
        }
        for (index, storage_key, storage_id, mapping) in readonly_own_finish {
            let mapping = self.insert_mapped(&mut state, storage_key, mapping);
            state.ephemeral_storages.insert(storage_key, storage_id);
            resolved[index] = Some(mapping);
        }

        let mut tensors = Vec::with_capacity(outputs.len());
        for (index, ((key, shape), mapping)) in outputs.iter().zip(resolved).enumerate() {
            let mapping = mapping.ok_or_else(|| {
                refusal(
                    outputs[index].0,
                    Error::Invariant("derived output missing finalized mapping".into()),
                )
            })?;
            tensors.push(
                self.tensor(&mapping, key, shape)
                    .map_err(|error| refusal(key, error))?,
            );
        }
        for (key, _) in outputs {
            state.order.push(((*key).clone(), false));
        }
        Ok(tensors)
    }

    /// The weight retained under `key` as a tensor, when the store or the server holds it.
    fn find(&self, key: &WeightKey, shape: &Shape) -> Result<Option<Tensor>> {
        let mut state = lock(&self.state);

        let Some(mapping) = self.mapping(&mut state, self.key(key))? else {
            return Ok(None);
        };
        let tensor = self.tensor(&mapping, key, shape)?;
        state.order.push((key.clone(), false));
        Ok(Some(tensor))
    }

    /// A table of `shape` elements, all zero, in device storage of this process that kernels
    /// may write: the device zeroes it, so no host bytes are produced or copied for it.
    fn table(&self, key: &WeightKey, shape: &Shape) -> Result<Tensor> {
        let length = usize::try_from(byte_length(key, shape)?).map_err(|_| {
            Error::Invalid(format!("{:?} elements overflow a length", shape.dims()))
        })?;

        let storage = Storage::linear(self.device, length)?;
        let zeroed = storage.lease().slice(0, length as u64)?;
        platform::fill_u8(&zeroed, 0, &self.stream)?.wait()?;

        let tensor = ops::retained(
            &storage.lease(),
            shape.clone(),
            key.dtype,
            &ops::cuda(self.device.0 as usize),
        )?;

        let mut state = lock(&self.state);
        state.order.push((key.clone(), true));
        state.loading_tables.push(Written {
            key: key.clone(),
            storage,
            length,
        });
        Ok(tensor)
    }
}

impl Drop for WeightStore {
    /// One line when the store goes: what this rank's loads read back and what they published.
    ///
    /// A reader looking at the Storage Server's size after a key change cannot tell a rank that
    /// reused its weights from one that grew the store; these two figures do, once per store
    /// because the question is about the store and not about a weight.
    fn drop(&mut self) {
        let (dropped_mappings, dropped_packs, freed_ephemeral) = {
            let mut state = lock(&self.state);
            if state.from_store > 0 || state.published > 0 {
                tracing::info!(
                    device = %self.device,
                    mapped = state.mapped.len(),
                    from_store = state.from_store,
                    published = state.published,
                    packed = state.packed,
                    packed_allocations = state.packed_allocations,
                    "the rank's retained weights: what it mapped, read back and published"
                );
            }
            let mut freed = Vec::new();
            let mut dropped_mappings = Vec::new();
            let mut dropped_packs = Vec::new();
            for (key, storage) in std::mem::take(&mut state.ephemeral_storages) {
                if let Some(mapping) = state.mapped.remove(&key) {
                    dropped_mappings.push(mapping);
                }
                freed.push(storage);
            }
            for pack in std::mem::take(&mut state.ephemeral_packs) {
                for key in &pack.keys {
                    if let Some(mapping) = state.mapped.remove(key) {
                        dropped_mappings.push(mapping);
                    }
                }
                freed.push(pack.storage);
                dropped_packs.push(pack);
            }
            (dropped_mappings, dropped_packs, freed)
        };
        drop(dropped_mappings);
        drop(dropped_packs);
        if !freed_ephemeral.is_empty() {
            let client = Arc::clone(&self.client);
            crate::reaper::run(move || {
                let _ = platform::reclaim::flush();
                let _ = client.call("freeing unpublished candidate weight storages", |client| {
                    client.put(freed_ephemeral.clone(), Vec::new())
                });
            });
        }
    }
}

impl RetainedWeights for WeightStore {
    fn retained(&self, key: &WeightKey, shape: &Shape) -> weights::Result<Option<Tensor>> {
        if let Some(layers) = self.offloaded(key) {
            let found = layers
                .retained(key, shape)
                .map_err(|error| refusal(key, error))?;
            if found.is_some() {
                lock(&self.state).order.push((key.clone(), false));
            }
            return Ok(found);
        }
        self.find(key, shape).map_err(|error| refusal(key, error))
    }

    fn publish(&self, key: &WeightKey, shape: &Shape, bytes: &[u8]) -> weights::Result<Tensor> {
        // The bytes a load publishes are the ones it read and converted from the checkpoint,
        // except a computed weight's (one with a provenance), which no checkpoint read gave.
        if key.provenance.is_none() {
            lock(&self.state).checkpoint_bytes += bytes.len() as u64;
        }
        if let Some(layers) = self.offloaded(key) {
            let tensor = layers
                .publish(key, shape, bytes)
                .map_err(|error| refusal(key, error))?;
            lock(&self.state).order.push((key.clone(), false));
            return Ok(tensor);
        }
        // A load of other weights of the stack than the ones its host storage holds would read
        // them from device storage beside it, without the slots: a rank serves the stack it
        // started with.
        if self.offload.get().is_some_and(|layers| layers.strays(key)) {
            return Err(refusal(
                key,
                Error::Unsupported(
                    "the rank keeps its layer stack in host storage, and this load reads other \
                     weights of the stack than the ones it holds there"
                        .into(),
                ),
            ));
        }
        self.publish_bytes(key, shape, bytes, None)
            .map_err(|error| refusal(key, error))
    }

    /// The table lives in this process alone and is not retained: the launch that fills it
    /// runs in every load.
    fn writable(&self, key: &WeightKey, shape: &Shape) -> weights::Result<Tensor> {
        self.table(key, shape).map_err(|error| refusal(key, error))
    }

    fn derive(
        &self,
        outputs: &[(&WeightKey, &Shape)],
        write: &mut dyn FnMut(&[Tensor]) -> weights::Result<()>,
    ) -> weights::Result<Vec<Tensor>> {
        self.derive_replacing(outputs, &[], write)
    }
}

#[cfg(test)]
mod tests;
