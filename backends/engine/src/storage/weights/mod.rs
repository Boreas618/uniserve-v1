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
mod derive;
mod layout;
mod publish;
mod tables;

use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;
use std::os::fd::OwnedFd;
use std::os::unix::fs::FileExt;
use std::sync::{Arc, Mutex, OnceLock, Weak};

use platform::{Background, DeviceId, HandleType, Protection, Quiet, Stream};
use serde::{Deserialize, Serialize};
use service::lock;
use storage::protocol::Sharing;
use storage::{Key, Location, Mode, StorageRecord, TensorRecord};
use weights::{RetainedWeights, Shape, Tensor, WeightKey};

use self::convert::Converter;
pub(crate) use self::layout::refusal;
use self::tables::TableStaging;
use crate::error::{Error, Result};
use crate::storage::allocation::Storage;
use crate::storage::client::{StorageClient, byte_tensor};
use crate::storage::manifest;
use crate::storage::offload::{HostLayers, Plan, Scope};
use crate::storage::pool::local_copy::BufferRegistration;
pub(crate) use crate::storage::storage_key;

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
    /// RAII registration in the host-owned [`DeviceBufferRegistry`] so co-resident epochs
    /// resolve this weight's live VA directly for zero-IPC P2P derivation. Declared BEFORE
    /// `storage` so dropping a mapping unregisters before its storage drops.
    registration: Option<Arc<BufferRegistration>>,
    storage: Arc<Storage>,
    /// The weight's first byte in the allocation.
    offset: u64,
    /// The weight's length in bytes, as its record states it.
    length: u64,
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

/// Whether a shared pack allocation holds retained weights published on [`WeightStore::finish`]
/// or unpublished candidate-only weights freed once every key in it is forgotten or the store ends.
enum PackEntries {
    Retained(Vec<TensorRecord>),
    Ephemeral(BTreeSet<Key>),
}

impl PackEntries {
    /// Removes any forgotten keys from this pack; returns `true` when an ephemeral pack is now
    /// empty and its backing Storage Server allocation should be freed.
    fn retain_unforgotten(&mut self, released: &BTreeSet<Key>) -> bool {
        match self {
            Self::Retained(tensors) => {
                tensors.retain(|tensor| !released.contains(&tensor.key));
                false
            }
            Self::Ephemeral(keys) => {
                keys.retain(|key| !released.contains(key));
                keys.is_empty()
            }
        }
    }
}

/// A shared granularity-sized Storage Server allocation small (`< granularity`) weights are
/// packed into, parameterized by [`PackEntries`] across retained and read-only ephemeral stores.
struct Pack {
    /// The number the Storage Server gave the allocation it created.
    storage: u64,
    /// The allocation's writable mapping, which weights are copied in through.
    written: Arc<Storage>,
    /// The descriptor the server granted the allocation with, shared across read-only weight
    /// mappings created outside `WeightStore::state`.
    descriptor: Arc<OwnedFd>,
    /// The byte ranges its weights take.
    taken: Vec<Range<usize>>,
    /// Retained tensor records awaiting `finish()` or ephemeral keys awaiting `forget()`/`close()`.
    entries: PackEntries,
}

impl Pack {
    fn is_retained(&self) -> bool {
        matches!(self.entries, PackEntries::Retained(_))
    }

    fn retain_unforgotten(&mut self, released: &BTreeSet<Key>) -> bool {
        self.entries.retain_unforgotten(released)
    }
}

/// A reserved byte slot inside a shared [`Pack`] allocation, carrying cloned handles so writes,
/// stream synchronization, and read-only VMM mapping execute without holding `WeightStore::state`.
///
/// Implements [`Drop`] rollback: if dropped without being committed via
/// [`WeightStore::commit_packed_mapping`], removes its reserved byte range from `pack.taken` and
/// frees the pack's backing storage if the pack is otherwise empty.
struct ReservedPackSlot {
    storage: u64,
    offset: usize,
    length: usize,
    written: Arc<Storage>,
    descriptor: Arc<OwnedFd>,
    rollback: Option<(Arc<Mutex<State>>, Arc<StorageClient>)>,
}

impl Drop for ReservedPackSlot {
    fn drop(&mut self) {
        let Some((state, client)) = self.rollback.take() else {
            return;
        };
        let range = self.offset..self.offset + self.length;
        let freed_pack = {
            let mut state = lock(&state);
            let mut emptied = None;
            if let Some(index) = state.packs.iter().position(|p| p.storage == self.storage) {
                let pack = &mut state.packs[index];
                if let Some(pos) = pack.taken.iter().position(|r| *r == range) {
                    pack.taken.remove(pos);
                }
                let has_entries = match &pack.entries {
                    PackEntries::Retained(tensors) => !tensors.is_empty(),
                    PackEntries::Ephemeral(keys) => !keys.is_empty(),
                };
                if pack.taken.is_empty() && !has_entries {
                    let removed = state.packs.remove(index);
                    if removed.is_retained() {
                        state.metrics.packed_allocations =
                            state.metrics.packed_allocations.saturating_sub(1);
                    }
                    emptied = Some(removed);
                }
            }
            emptied
        };
        if let Some(pack) = freed_pack {
            let storage_id = pack.storage;
            drop(pack);
            crate::reaper::run(move |background| {
                let _ = platform::reclaim::flush(background);
                let _ = client.put(
                    "freeing rolled-back weight pack storage",
                    vec![storage_id],
                    Vec::new(),
                );
            });
        }
    }
}

/// A newly allocated whole-granularity Storage Server allocation mapped writable for population.
struct WritableAllocation {
    storage: u64,
    descriptor: OwnedFd,
    bytes: usize,
    written: Arc<Storage>,
}

/// Read-only load accounting counters held inside [`State`].
#[derive(Default)]
struct LoadMetrics {
    /// How many weights this rank read back from the Storage Server instead of converting.
    from_store: usize,
    /// How many weights this rank published.
    published: usize,
    /// The bytes of the weights it published from its load's checkpoint reads
    /// ([`WeightStore::publish`]); a computed weight's bytes are not among them.
    checkpoint_bytes: u64,
    /// The bytes of the weights the Storage Server derived on its GPU for it from copies of
    /// weights the host's GPUs retain ([`crate::storage::derive`]).
    derived_bytes: u64,
    /// Of the weights published, how many were packed, and the allocations they share.
    packed: usize,
    packed_allocations: usize,
}

/// What a [`WeightStore`] changes while it serves loads.
#[derive(Default)]
struct State {
    /// Every weight this rank has mapped on the device, by the key of the device's copy.
    mapped: BTreeMap<Key, Mapping>,
    /// Shared granularity-sized allocations for small (`< granularity`) weights: retained packs
    /// awaiting [`WeightStore::finish`], or ephemeral packs for read-only stores.
    packs: Vec<Pack>,
    /// Unpublished Storage Server allocations backing whole-granularity candidate-only weights
    /// loaded into a read-only store (`WeightStore::new_readonly`).
    ephemeral_storages: BTreeMap<Key, u64>,
    /// Writable model-table staging across initial load, serving, and replacement commit/rollback.
    tables: TableStaging,
    /// The weights the load in progress reached, in its order, each with whether the model
    /// writes it after the load.
    order: Vec<(WeightKey, bool)>,
    /// Load accounting counters reported on drop and queries.
    metrics: LoadMetrics,
    /// The key of the weights manifest the store retains for its device's weights
    /// ([`WeightStore::finish`]).
    manifest: Option<Key>,
    /// Weak cancellation and stream-scope handles of colocated read-only stores (e.g. in-process
    /// sanitizers) currently borrowing immutable [`Mapping`]s from this store. Before
    /// [`WeightStore::rebind`] remaps any VMM VA in place during expert redistribution, every live
    /// borrower is cancelled and its stream scope quiesced on `self.device`.
    rebind_watchers: Vec<(
        Weak<crate::process::control::host::CancelSignal>,
        Option<platform::StreamScope>,
    )>,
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
    /// The UUID of the device's GPU, where its retained and ephemeral weight allocations live.
    gpu: [u8; 16],
    /// The host NUMA node local to `device`, queried once at store creation for zero-copy
    /// host-mapped weights (`Location::Host { numa_node }`).
    numa_node: Option<u32>,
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
    state: Arc<Mutex<State>>,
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
        let numa_node = device.host_numa_node()?;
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
            numa_node,
            granularity,
            stream: Stream::with_transfer_priority(device)?,
            offload: OnceLock::new(),
            readonly: None,
            converter: None,
            state: Arc::new(Mutex::new(State::default())),
        })
    }

    /// A store over `client` that maps on `device` the weights the Storage Server retains on that
    /// same device read-only (zero-copy over local HBM), and never changes what the server retains
    /// or what its quota holds.
    ///
    /// When a colocated serving epoch inside this process already holds mapped read-only
    /// [`WeightStore`] entries on `device` (`ActiveEpochs`), those live `Arc<Storage>` mappings
    /// are seeded directly into `state.mapped` (0 Storage Server `Get` IPCs, 0
    /// `cuMemImportFromShareableHandle`, 0 `cuMemMap`, 0 `cuMemSetAccess`). Any weight absent from
    /// the seeded set falls back to Storage Server `Get` on `device` or ephemeral allocation.
    ///
    /// # Errors
    ///
    /// As [`Self::new`], or a listing the server refuses.
    pub(crate) fn new_readonly(
        client: Arc<StorageClient>,
        device: DeviceId,
        serving: &[Arc<Self>],
        stream_scope: Option<platform::StreamScope>,
    ) -> Result<Self> {
        let mut store = Self::new(client, device)?;
        if !serving.is_empty() {
            let reused = store.seed_from_serving(serving, store.client.cancel(), stream_scope);
            if reused > 0 {
                tracing::info!(
                    device = %device,
                    shared_mappings = reused,
                    "colocated read-only weight store reused live serving mappings with zero driver remap"
                );
            }
        }
        let listing = store
            .client
            .list("listing the weights the sanitizer maps")?;
        store.readonly = Some(listing.tensors.iter().map(|tensor| tensor.key).collect());
        Ok(store)
    }

    /// Seeds this read-only store's `state.mapped` directly from already-mapped live serving
    /// stores on the exact same device (`self.device == source.device && self.gpu == source.gpu`),
    /// cloning each [`Mapping`]'s `Arc<Storage>`, `offset`, and `length` with `registration: None`
    /// so dropping the borrower never unregisters the serving store's `DeviceBufferRegistry` entry.
    ///
    /// Registers `(cancel, stream_scope)` as a rebind watcher on every source store that supplied
    /// at least one mapping so [`Self::rebind`] cancels the borrower, holds off its launches
    /// ([`crate::process::control::host::RemapGate`]) and quiesces its streams before remapping a
    /// shared VA in place. A borrower without both a cancel signal and a stream scope could not be
    /// held off or drained, so it shares nothing and maps its own copies. Returns the total number
    /// of distinct weight mappings seeded.
    pub(crate) fn seed_from_serving(
        &self,
        sources: &[Arc<Self>],
        cancel: Option<&Arc<crate::process::control::host::CancelSignal>>,
        stream_scope: Option<platform::StreamScope>,
    ) -> usize {
        let (Some(cancel), Some(stream_scope)) = (cancel, stream_scope) else {
            return 0;
        };
        let mut seeded = 0_usize;
        for source in sources {
            if std::ptr::eq(self, source.as_ref())
                || source.device != self.device
                || source.gpu != self.gpu
            {
                continue;
            }
            let cloned: Vec<(Key, Mapping)> = {
                let mut src_state = lock(&source.state);
                src_state
                    .rebind_watchers
                    .retain(|(weak, _)| weak.strong_count() > 0);
                let items: Vec<(Key, Mapping)> = src_state
                    .mapped
                    .iter()
                    .map(|(&key, mapping)| {
                        (
                            key,
                            Mapping::new(
                                Arc::clone(&mapping.storage),
                                mapping.offset,
                                mapping.length,
                            ),
                        )
                    })
                    .collect();
                if !items.is_empty() {
                    src_state
                        .rebind_watchers
                        .push((Arc::downgrade(cancel), Some(stream_scope.clone())));
                }
                items
            };
            if cloned.is_empty() {
                continue;
            }
            let mut dst_state = lock(&self.state);
            for (key, mapping) in cloned {
                if let std::collections::btree_map::Entry::Vacant(slot) =
                    dst_state.mapped.entry(key)
                {
                    slot.insert(mapping);
                    seeded += 1;
                }
            }
        }
        seeded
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
        background: &Background,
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
            background,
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
        background: &Background,
        key: Key,
        read: impl FnOnce(&platform::Lease) -> Result<T>,
    ) -> Result<Option<T>> {
        let Some(mapping) = self.fetch(background, key)? else {
            return Ok(None);
        };
        let lease = mapping.lease()?;
        let read = read(&lease);
        drop(lease);
        // A read that failed may have left device work behind: its mapping goes through the
        // reclaimer, which a drop defers to, and only a completed read's goes at once.
        match &read {
            Ok(_) => mapping.storage.release_mapping(background)?,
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
        self.client.allocate(what, location, bytes, None)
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
    /// so callers with optional staging can fall back to the minimum staging floor or drop it.
    pub(crate) fn try_allocate_batch(
        &self,
        what: &str,
        sizes: &[u64],
    ) -> Result<std::result::Result<Vec<BatchEntry>, String>> {
        let total: u64 = sizes.iter().copied().fold(0_u64, u64::saturating_add);
        let location = Location::Device { gpu: self.gpu };
        match self
            .client
            .allocate_batch_within_quota(what, location, sizes.to_vec())?
        {
            Ok(granted) => Ok(Ok(granted)),
            Err(refused) => Ok(Err(format!(
                "{what}: the GPU's quota refused {total} bytes ({refused})"
            ))),
        }
    }

    /// Maps an allocated device descriptor writable on this store's GPU.
    pub(crate) fn map_writable(
        &self,
        background: &Background,
        descriptor: &OwnedFd,
        bytes: usize,
    ) -> Result<Arc<Storage>> {
        Storage::map_device(
            background,
            descriptor,
            bytes,
            self.device,
            &[],
            Protection::ReadWrite,
        )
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
        self.client.put(what, storages, tensors)?;
        self.client.record_retained(keys);
        Ok(())
    }

    /// Frees unpublished storages allocated by this rank via an empty `Request::Put`.
    pub(crate) fn free_storages(&self, storages: Vec<u64>) -> Result<()> {
        if storages.is_empty() {
            return Ok(());
        }
        self.client
            .put("freeing unpublished weight storages", storages, Vec::new())
    }
    /// Ends the load: publishes the shared allocations of the weights packed since the last
    /// call and returns the weights the load reached, in its order, each with whether the
    /// model writes it after the load. All Storage Server IPC, GPU stream synchronization,
    /// readback, and launch-fingerprint registration execute outside `self.state`.
    ///
    /// A packed weight is retained only from here on: until its allocation is published, a
    /// reader of another process misses it.
    ///
    /// # Errors
    ///
    /// When the Storage Server refuses a put: its weights are not retained, and the load fails.
    pub fn finish(&self, background: &Background) -> Result<Vec<(WeightKey, bool)>> {
        // The offloaded weights this load wrote are put before the device weights: every weight
        // of the load is retained once its order is returned.
        if let Some(layers) = self.offload.get() {
            layers.finish(background)?;
        }

        let (retained_packs, loaded_tables, serving_tables, order, manifest_entries, prev_manifest) = {
            let mut state = lock(&self.state);
            let mut retained_packs = Vec::new();
            let mut remaining_packs = Vec::new();
            for pack in std::mem::take(&mut state.packs) {
                if pack.is_retained() {
                    retained_packs.push(pack);
                } else {
                    remaining_packs.push(pack);
                }
            }
            state.packs = remaining_packs;

            let loaded_tables = std::mem::take(&mut state.tables.loading);
            let serving_tables = state.tables.serving.clone();
            let order = std::mem::take(&mut state.order);
            let manifest_entries = if self.readonly.is_none() {
                let mut listed = BTreeSet::new();
                let mut retained = Vec::new();
                for (key, writable) in &order {
                    if *writable
                        || self.offloaded(key).is_some()
                        || key.residency == weights::Residency::HostMapped
                    {
                        continue;
                    }
                    let record = self.key(key);
                    if !state.mapped.contains_key(&record) {
                        continue;
                    }
                    if listed.insert(record) {
                        retained.push((key.clone(), record));
                    }
                }
                retained
            } else {
                Vec::new()
            };
            let prev_manifest = state.manifest;
            (
                retained_packs,
                loaded_tables,
                serving_tables,
                order,
                manifest_entries,
                prev_manifest,
            )
        };

        // Each retained pack's storage was created, and counted by the GPU's quota, when the pack
        // began ([`Self::reserve_pack_slot`]); the put names it, and an empty pack is given back.
        for pack in retained_packs {
            if let PackEntries::Retained(tensors) = pack.entries {
                let keys: Vec<Key> = tensors.iter().map(|tensor| tensor.key).collect();
                self.client.put(
                    "publishing an allocation of packed weights",
                    vec![pack.storage],
                    tensors,
                )?;
                self.client.record_retained(keys);
            }
        }

        self.equate(background, &loaded_tables, serving_tables.as_deref())?;
        let new_manifest = self.prepare_manifest(prev_manifest, &manifest_entries)?;

        let superseded_manifest = {
            let mut state = lock(&self.state);
            if state.tables.serving.is_none() {
                state.tables.serving = Some(loaded_tables);
            } else {
                state.tables.staged = Some(loaded_tables);
            }
            new_manifest.and_then(|key| state.manifest.replace(key))
        };
        if let Some(previous) = superseded_manifest {
            self.client.end_retention(
                &BTreeSet::from([previous]),
                "releasing a superseded weights manifest",
            )?;
        }

        Ok(order)
    }

    /// Retains or publishes the weights manifest for `retained` without holding `self.state`,
    /// returning `Some(key)` when the active manifest key changed from `prev_manifest`.
    fn prepare_manifest(
        &self,
        prev_manifest: Option<Key>,
        retained: &[(WeightKey, Key)],
    ) -> Result<Option<Key>> {
        if self.readonly.is_some() || retained.is_empty() {
            return Ok(None);
        }

        // The manifest's key follows from the records alone (`manifest::key`), so the manifest
        // of weights an earlier epoch retained as they are (an epoch that maps the weights of
        // the one it replaces) is found by its key and retained for this store's epoch by the
        // get, without stating the layout of every weight again.
        let key = manifest::key(retained.iter().map(|(_, record)| *record));
        if prev_manifest == Some(key) {
            return Ok(None);
        }
        let host = Location::Host { numa_node: None };
        let (found, _) = self.client.get(
            "retaining an earlier epoch's weights manifest",
            vec![key],
            Mode::Read,
            vec![host],
        )?;
        if found.tensors.iter().any(|tensor| tensor.key == key) {
            self.client.record_retained([key]);
        } else {
            self.publish_manifest(key, retained)?;
        }
        Ok(Some(key))
    }

    /// Publishes the manifest of the weights `retained` (each its key and the record its copy on
    /// this store's GPU is retained under) as host bytes under `key`, which this store's epoch
    /// retains from then on.
    ///
    /// # Errors
    ///
    /// When a weight's layout cannot be stated, or the Storage Server refuses the manifest's
    /// storage or its put.
    fn publish_manifest(&self, key: Key, retained: &[(WeightKey, Key)]) -> Result<()> {
        let storages = retained
            .iter()
            .map(|(weight, record)| Ok((weight, manifest::storage(weight, *record)?)))
            .collect::<Result<Vec<_>>>()?;
        let text = manifest::text(&storages)?;

        let length = text.len() as u64;
        let (storage, _, descriptor) = self.client.allocate(
            "creating the host storage of the weights manifest",
            Location::Host { numa_node: None },
            length,
            None,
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
        self.client.put(
            "publishing the weights manifest",
            vec![storage],
            vec![record],
        )?;
        self.client.record_retained([key]);
        Ok(())
    }

    /// Ends a load that will not serve: returns the weights it reached, in its order, for the
    /// caller to [`forget`](Self::forget). The shared allocations it packed stay unpublished and
    /// any writable tables allocated during the load are released immediately.
    pub(crate) fn abandon(&self) -> Vec<(WeightKey, bool)> {
        let mut state = lock(&self.state);
        state.tables.loading.clear();
        std::mem::take(&mut state.order)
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
        lock(&self.state).metrics.from_store
    }

    /// The bytes of the weights this rank published from what its load read from the
    /// checkpoint: zero for a load whose every weight the Storage Server already held, mapped in
    /// place or derived from another epoch's copies ([`super::derive`]).
    pub fn checkpoint_bytes(&self) -> u64 {
        lock(&self.state).metrics.checkpoint_bytes
    }

    /// The bytes of the weights the Storage Server derived on this rank's GPU for its loads from
    /// copies of weights the host's GPUs retain ([`super::derive`]), which no checkpoint read
    /// gave.
    pub fn derived_bytes(&self) -> u64 {
        lock(&self.state).metrics.derived_bytes
    }

    /// Counts `bytes` of a weight derived for this store's loads.
    pub(crate) fn note_derived(&self, bytes: u64) {
        lock(&self.state).metrics.derived_bytes += bytes;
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
        lock(&self.state).metrics.published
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
    pub fn rebind(
        &self,
        background: &Background,
        pairs: &[(WeightKey, WeightKey)],
        quiet: &Quiet,
    ) -> Result<usize> {
        // Validate every pair and extract the mappings under one brief lock so a refusal changes
        // nothing, then execute CUDA VMM rebinds, buffer registration, and Storage Server IPC
        // outside `self.state`.
        let (planned, watchers) = {
            let mut state = lock(&self.state);
            let mut named = BTreeSet::new();
            for (serving, replacement) in pairs {
                let (serving_key, replacement_key) = (self.key(serving), self.key(replacement));
                if !named.insert(serving_key) || !named.insert(replacement_key) {
                    return Err(Error::Invariant(format!(
                        "the weight {serving} or its replacement {replacement} is named by two \
                         pairs"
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
                if (target.offset, target.storage.bytes())
                    != (source.offset, source.storage.bytes())
                {
                    return Err(Error::Invariant(format!(
                        "the weight {serving} lies at byte {} of {} and its replacement at byte \
                         {} of {}",
                        target.offset,
                        target.storage.bytes(),
                        source.offset,
                        source.storage.bytes()
                    )));
                }
            }

            let mut planned = Vec::with_capacity(pairs.len());
            for (serving, replacement) in pairs {
                let (serving_key, replacement_key) = (self.key(serving), self.key(replacement));
                let (Some(target), Some(source)) = (
                    state.mapped.remove(&serving_key),
                    state.mapped.remove(&replacement_key),
                ) else {
                    return Err(Error::Invariant(format!(
                        "the weight {serving} or its replacement {replacement} left the store \
                         while it moved"
                    )));
                };
                planned.push((serving_key, replacement_key, target, source));
            }
            let watchers = std::mem::take(&mut state.rebind_watchers);
            (planned, watchers)
        };

        // Cancel every live colocated read-only borrower (such as an in-process sanitizer sharing
        // these mappings), admit none of its launches and drain those already admitted, then
        // quiesce its streams strictly BEFORE `Storage::rebind` unmaps and remaps any target VA
        // in place. The permits hold its launches off until every address is mapped again.
        let remapping = notify_rebind_watchers(background, watchers, self.device);

        let mut rebound = Vec::with_capacity(planned.len());
        let mut released = BTreeSet::new();
        for (serving_key, replacement_key, mut target, source) in planned {
            // Unregister `serving_key` from `DeviceBufferRegistry` and drain any active local
            // copy/derivation lease BEFORE `Storage::rebind` unmaps `target.storage`'s VA.
            if let Some(reg) = target.registration.take() {
                reg.unregister_and_drain(self.client.cancel().map(Arc::as_ref))
                    .map_err(|active| {
                        Error::Invalid(format!(
                            "{active} active in-process copies still lease weight {serving_key:?} \
                             being rebound"
                        ))
                    })?;
            }
            target.storage.rebind(background, &source.storage, quiet)?;
            // The mapping the replacement was published through ends with `source`: its address
            // is one nothing reads, and the allocation lives on behind the serving address.
            // Register under `replacement_key` at the serving address and drop `source` (any
            // in-flight copy lease still pins `source.storage` until `CopyTicket::wait()` ends).
            let mapping = self.with_live_buffer(
                replacement_key,
                Mapping::new(target.storage, target.offset, source.length),
            );
            drop(source);
            rebound.push((replacement_key, mapping));
            released.insert(serving_key);
        }
        // Every target address is mapped again: borrowers may submit once more.
        drop(remapping);

        let superseded = {
            let mut state = lock(&self.state);
            let mut superseded = Vec::new();
            for (replacement_key, mapping) in rebound {
                if let Some(old) = state.mapped.insert(replacement_key, mapping) {
                    superseded.push(old);
                }
            }
            superseded
        };
        drop(superseded);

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
            // An offloaded or zero-copy host-mapped weight lies in host storage and takes no
            // device HBM of its own.
            if self.offloaded(key).is_some() || key.residency == weights::Residency::HostMapped {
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
    pub(crate) fn forget(&self, background: &Background, keys: &[WeightKey]) -> Result<()> {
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

            let mut freed_ephemeral = Vec::new();
            let mut dropped_packs = Vec::new();
            if self.readonly.is_some() {
                for key in &released {
                    if let Some(storage) = state.ephemeral_storages.remove(key) {
                        freed_ephemeral.push(storage);
                    }
                }
            }
            // Retained packs drop unpublished tensor records for forgotten weights; ephemeral
            // packs are freed once their last key is forgotten.
            let mut kept_packs = Vec::with_capacity(state.packs.len());
            for mut pack in std::mem::take(&mut state.packs) {
                if pack.retain_unforgotten(&released) {
                    freed_ephemeral.push(pack.storage);
                    dropped_packs.push(pack);
                } else {
                    kept_packs.push(pack);
                }
            }
            state.packs = kept_packs;
            (released, dropped_mappings, dropped_packs, freed_ephemeral)
        };

        drop(dropped_mappings);
        drop(dropped_packs);

        // A read-only store retains no published keys at the server; release any unpublished
        // ephemeral Storage Server allocations backing forgotten candidate-only weights.
        if self.readonly.is_some() {
            if !freed_ephemeral.is_empty() {
                let _ = platform::reclaim::flush(background);
                self.free_storages(freed_ephemeral)?;
            }
            return Ok(());
        }
        self.client
            .end_retention(&released, "releasing an abandoned weight load")
    }

    /// Explicitly drains and frees any unpublished ephemeral Storage Server allocations held by
    /// this store, returning any transport or server error synchronously instead of deferring to
    /// background teardown in [`Drop`]. Safe to call multiple times or on retained stores.
    pub fn close(&self, background: &Background) -> Result<()> {
        let (dropped_mappings, dropped_packs, freed_ephemeral) = self.drain_ephemeral();
        drop(dropped_mappings);
        drop(dropped_packs);
        if !freed_ephemeral.is_empty() {
            let _ = platform::reclaim::flush(background);
            self.free_storages(freed_ephemeral)?;
        }
        Ok(())
    }

    /// Removes all remaining unpublished ephemeral storages and packs from `self.state`.
    fn drain_ephemeral(&self) -> (Vec<Mapping>, Vec<Pack>, Vec<u64>) {
        let mut state = lock(&self.state);
        let mut freed = Vec::new();
        let mut dropped_mappings = Vec::new();
        let mut dropped_packs = Vec::new();
        for (key, storage) in std::mem::take(&mut state.ephemeral_storages) {
            if let Some(mapping) = state.mapped.remove(&key) {
                dropped_mappings.push(mapping);
            }
            freed.push(storage);
        }
        let mut kept_packs = Vec::new();
        for pack in std::mem::take(&mut state.packs) {
            match &pack.entries {
                PackEntries::Ephemeral(keys) => {
                    for key in keys {
                        if let Some(mapping) = state.mapped.remove(key) {
                            dropped_mappings.push(mapping);
                        }
                    }
                    freed.push(pack.storage);
                    dropped_packs.push(pack);
                }
                PackEntries::Retained(_) => kept_packs.push(pack),
            }
        }
        state.packs = kept_packs;
        (dropped_mappings, dropped_packs, freed)
    }
}

impl Drop for WeightStore {
    /// One line when the store goes: what this rank's loads read back and what they published.
    ///
    /// A reader looking at the Storage Server's size after a key change cannot tell a rank that
    /// reused its weights from one that grew the store; these two figures do, once per store
    /// because the question is about the store and not about a weight.
    fn drop(&mut self) {
        {
            let state = lock(&self.state);
            if state.metrics.from_store > 0 || state.metrics.published > 0 {
                tracing::info!(
                    device = %self.device,
                    mapped = state.mapped.len(),
                    from_store = state.metrics.from_store,
                    published = state.metrics.published,
                    packed = state.metrics.packed,
                    packed_allocations = state.metrics.packed_allocations,
                    "the rank's retained weights: what it mapped, read back and published"
                );
            }
        }
        let (dropped_mappings, dropped_packs, freed_ephemeral) = self.drain_ephemeral();
        drop(dropped_mappings);
        drop(dropped_packs);
        if !freed_ephemeral.is_empty() {
            let client = Arc::clone(&self.client);
            crate::reaper::run(move |background| {
                let _ = platform::reclaim::flush(background);
                let _ = client.put(
                    "freeing unpublished candidate weight storages",
                    freed_ephemeral,
                    Vec::new(),
                );
            });
        }
    }
}

/// A [`WeightStore`] lent to a load by a thread that holds the capability of background work:
/// what the load maps, publishes and allocates enters the driver with that thread's capability,
/// so a load of weights runs only where such a thread lends the store ([`WeightStore::bound`]).
///
/// It is the store's [`RetainedWeights`]: a load passes it to `weights::CheckpointLoader` as
/// a rank's model load does, and a caller outside the engine (a test or a tool) loads through
/// the same implementation. It borrows the store and the capability and owns neither, so it
/// lives no longer than the thread's lend of the capability, and the store keeps what the load
/// mapped and published once it is dropped ([`WeightStore::finish`] ends the load).
pub struct BoundStore<'a> {
    pub(crate) store: &'a WeightStore,
    pub(crate) background: &'a Background,
}

impl WeightStore {
    /// The store as a load on the calling thread reads and publishes through it.
    ///
    /// `background` is the capability of the calling thread (`platform::background`): every
    /// mapping, publication and allocation the load makes through the returned
    /// [`BoundStore`] is a driver call admitted with it, so only a thread that holds one can
    /// load weights, and a thread that launches online steps, which holds none, cannot. The
    /// returned store borrows `self` and `background` for `'a` and holds nothing past that
    /// borrow; a load may bind the store again with the same capability as often as it needs.
    pub fn bound<'a>(&'a self, background: &'a Background) -> BoundStore<'a> {
        BoundStore {
            store: self,
            background,
        }
    }
}

impl RetainedWeights for BoundStore<'_> {
    fn retained(&self, key: &WeightKey, shape: &Shape) -> weights::Result<Option<Tensor>> {
        if let Some(layers) = self.store.offloaded(key) {
            let found = layers
                .retained(key, shape)
                .map_err(|error| refusal(key, error))?;
            if found.is_some() {
                lock(&self.store.state).order.push((key.clone(), false));
            }
            return Ok(found);
        }
        self.store
            .find(self.background, key, shape)
            .map_err(|error| refusal(key, error))
    }

    fn publish(&self, key: &WeightKey, shape: &Shape, bytes: &[u8]) -> weights::Result<Tensor> {
        // The bytes a load publishes are the ones it read and converted from the checkpoint,
        // except a computed weight's (one with a provenance), which no checkpoint read gave.
        if key.provenance.is_none() {
            lock(&self.store.state).metrics.checkpoint_bytes += bytes.len() as u64;
        }
        if let Some(layers) = self.store.offloaded(key) {
            let tensor = layers
                .publish(key, shape, bytes)
                .map_err(|error| refusal(key, error))?;
            lock(&self.store.state).order.push((key.clone(), false));
            return Ok(tensor);
        }
        // A load of other weights of the stack than the ones its host storage holds would read
        // them from device storage beside it, without the slots: a rank serves the stack it
        // started with.
        if self
            .store
            .offload
            .get()
            .is_some_and(|layers| layers.strays(key))
        {
            return Err(refusal(
                key,
                Error::Unsupported(
                    "the rank keeps its layer stack in host storage, and this load reads other \
                     weights of the stack than the ones it holds there"
                        .into(),
                ),
            ));
        }
        self.store
            .publish_bytes(self.background, key, shape, bytes, None)
            .map_err(|error| refusal(key, error))
    }

    /// The table lives in this process alone and is not retained: the launch that fills it
    /// runs in every load.
    fn writable(&self, key: &WeightKey, shape: &Shape) -> weights::Result<Tensor> {
        self.store
            .table(self.background, key, shape)
            .map_err(|error| refusal(key, error))
    }

    fn derive(
        &self,
        outputs: &[(&WeightKey, &Shape)],
        write: &mut dyn FnMut(&[Tensor]) -> weights::Result<()>,
    ) -> weights::Result<Vec<Tensor>> {
        self.store
            .derive_replacing(self.background, outputs, &[], write)
    }
}

#[cfg(test)]
mod tests;

/// Cancels every live colocated read-only borrower registered on a serving [`WeightStore`],
/// starts a remap on its [`RemapGate`](crate::process::control::host::RemapGate) (admitting no
/// new borrower launch and waiting for admitted ones to finish submitting), and quiesces its
/// stream scope on `device`, before an in-place `Storage::rebind` unmaps and remaps target virtual
/// addresses. The caller holds the returned permits until every address is mapped again.
fn notify_rebind_watchers(
    background: &Background,
    watchers: Vec<(
        Weak<crate::process::control::host::CancelSignal>,
        Option<platform::StreamScope>,
    )>,
    device: DeviceId,
) -> Vec<crate::process::control::host::RemapPermit> {
    let mut remapping = Vec::with_capacity(watchers.len());
    for (weak_cancel, scope) in watchers {
        if let Some(cancel) = weak_cancel.upgrade() {
            cancel.trigger();
            remapping.push(cancel.remap_gate().remap());
            if let Some(scope) = scope {
                let _ = scope.quiesce(background, device);
            }
        }
    }
    remapping
}
