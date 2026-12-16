//! Resident mapping resolution, Storage Server fetch, small-weight packing, writable storage
//! allocation, and replacement publication.

use std::collections::BTreeSet;
use std::os::fd::{AsRawFd, OwnedFd};
use std::sync::Arc;

use platform::{Background, HostRegistration, Protection, Stream};
use service::lock;
use storage::protocol::Sharing;
use storage::{Key, Location, Mode};
use weights::{Residency, Shape, Tensor, WeightKey};

use super::layout::{byte_length, packed_offset, rounded_allocation_bytes, weight_name};
use super::{
    Mapping, Pack, PackEntries, ReservedPackSlot, WeightStore, WritableAllocation, storage_key,
};
use crate::error::{Error, Result};
use crate::storage::allocation::Storage;
use crate::storage::client::byte_tensor;
use crate::storage::pool::local_copy::LiveDeviceBuffer;

impl WeightStore {
    /// The device bytes a replacement of the weight under `key` takes beside it: the weight's
    /// own length when it shares an allocation, else its whole allocation.
    ///
    /// # Errors
    ///
    /// When this rank maps no weight under `key` and the Storage Server holds none.
    pub(crate) fn replacement_bytes(
        &self,
        background: &Background,
        key: &WeightKey,
    ) -> Result<u64> {
        let mapping = self
            .resolve_mapping(background, self.key(key))?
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
        background: &Background,
        key: &WeightKey,
        shape: &Shape,
        bytes: &[u8],
        replaced: &WeightKey,
    ) -> Result<Tensor> {
        // The bytes a reload publishes are the ones it read from the checkpoint, as a first
        // load's are.
        lock(&self.state).metrics.checkpoint_bytes += bytes.len() as u64;
        self.publish_bytes(background, key, shape, bytes, Some(replaced))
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
        background: &Background,
        key: &WeightKey,
        shape: &Shape,
        replaced: &WeightKey,
        slots: &[usize],
    ) -> Result<Option<Tensor>> {
        let length = byte_length(key, shape)?;
        let Some(source) = self.resolve_mapping(background, self.key(replaced))? else {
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
            background,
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

    /// The key this rank's retained copy of `weight` is filed under: on the GPU for device
    /// weights, or on the GPU's host NUMA domain for zero-copy host-mapped weights.
    pub(super) fn key(&self, weight: &WeightKey) -> Key {
        match weight.residency {
            Residency::Device => storage::key::device_weight(&storage_key(weight), &self.gpu),
            Residency::HostMapped => {
                storage::key::host_weight(&storage_key(weight), self.numa_node)
            }
        }
    }

    /// Whether a weight of `length` bytes shares an allocation with other weights rather than
    /// taking one of its own.
    pub(super) fn packs(&self, length: u64) -> bool {
        length < self.granularity as u64
    }

    /// The tensor of `shape` elements of `key`'s element type over `mapping`.
    pub(super) fn tensor(
        &self,
        mapping: &Mapping,
        key: &WeightKey,
        shape: &Shape,
    ) -> Result<Tensor> {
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

    /// The rank's mapping of the weight retained under `key`, mapped outside `self.state` when
    /// the rank has not mapped it yet; `None` when the Storage Server holds nothing under the
    /// key. A miss is not remembered: another rank of the deployment may publish the weight while
    /// this one serves.
    pub(super) fn resolve_mapping(
        &self,
        background: &Background,
        key: Key,
    ) -> Result<Option<Mapping>> {
        if let Some(mapping) = lock(&self.state).mapped.get(&key).cloned() {
            return Ok(Some(mapping));
        }

        let Some(fetched) = self.fetch(background, key)? else {
            return Ok(None);
        };
        let fetched = self.with_live_buffer(key, fetched);
        let (mapping, unused) = {
            let mut state = lock(&self.state);
            if let Some(existing) = state.mapped.get(&key) {
                (existing.clone(), Some(fetched))
            } else {
                let cloned = fetched.clone();
                state.mapped.insert(key, fetched);
                state.metrics.from_store += 1;
                (cloned, None)
            }
        };
        drop(unused);
        Ok(Some(mapping))
    }

    /// Registers `mapping` in the host-owned [`DeviceBufferRegistry`] outside `self.state` when
    /// it backs live serving device memory (for zero-IPC intra-host weight derivation).
    /// Read-only sanitizer stores skip registration so ephemeral verifier mappings never shadow
    /// a serving epoch's live entries.
    pub(super) fn with_live_buffer(&self, key: Key, mut mapping: Mapping) -> Mapping {
        if self.readonly.is_none() && mapping.length > 0 && mapping.storage.device().is_some() {
            let reg = self.client.device_buffers().register(
                key,
                LiveDeviceBuffer::from_storage(
                    self.device,
                    self.gpu,
                    Arc::downgrade(&mapping.storage),
                    mapping.offset,
                    mapping.length,
                    false,
                    false,
                ),
            );
            mapping.registration = Some(Arc::new(reg));
        }
        mapping
    }

    /// Maps `key` read-only on this device if the Storage Server holds it; returns `None` when no
    /// epoch has published it there.
    pub(super) fn fetch(&self, background: &Background, key: Key) -> Result<Option<Mapping>> {
        // A read-only store maps only what the server retained when it was made.
        if self
            .readonly
            .as_ref()
            .is_some_and(|retained| !retained.contains(&key))
        {
            return Ok(None);
        }
        let (got, descriptors) = self.client.get(
            "taking a retained weight",
            vec![key],
            Mode::Read,
            Vec::new(),
        )?;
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
            background,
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

    /// Resolves `weight`'s read-only mapping on the device or in zero-copy device-mapped host
    /// memory according to `weight.residency`.
    pub(super) fn resolve_mapping_for(
        &self,
        background: &Background,
        weight: &WeightKey,
    ) -> Result<Option<Mapping>> {
        let key = self.key(weight);
        if let Some(mapping) = lock(&self.state).mapped.get(&key).cloned() {
            return Ok(Some(mapping));
        }

        let fetched = match weight.residency {
            Residency::Device => self.fetch(background, key)?,
            Residency::HostMapped => self.fetch_host_mapped(background, key)?,
        };
        let Some(fetched) = fetched else {
            return Ok(None);
        };
        let fetched = self.with_live_buffer(key, fetched);
        let (mapping, unused) = {
            let mut state = lock(&self.state);
            if let Some(existing) = state.mapped.get(&key) {
                (existing.clone(), Some(fetched))
            } else {
                let cloned = fetched.clone();
                state.mapped.insert(key, fetched);
                state.metrics.from_store += 1;
                (cloned, None)
            }
        };
        drop(unused);
        Ok(Some(mapping))
    }

    /// Maps a zero-copy host-mapped weight retained under `key` read-only into `self.device`'s
    /// GPU address space (`Storage::map_host_device_mapped`); returns `None` when the Storage
    /// Server holds nothing under `key`.
    fn fetch_host_mapped(&self, background: &Background, key: Key) -> Result<Option<Mapping>> {
        if self
            .readonly
            .as_ref()
            .is_some_and(|retained| !retained.contains(&key))
        {
            return Ok(None);
        }
        let (got, descriptors) = self.client.get(
            "taking a retained host-mapped weight",
            vec![key],
            Mode::Read,
            vec![Location::Host {
                numa_node: self.numa_node,
            }],
        )?;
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
            .ok_or_else(|| {
                Error::Interface("a retained host-mapped weight names no storage".into())
            })?;

        if !matches!(record.location, Location::Host { .. }) {
            return Err(Error::Interface(format!(
                "the host-mapped weight {} lies outside host storage ({:?})",
                key.hex(),
                record.location
            )));
        }
        let storage = Storage::map_host_device_mapped(
            background,
            &descriptor,
            record.bytes as usize,
            self.device,
        )?;

        let length = tensor.shape.iter().product::<u64>();
        let inside = tensor
            .offset
            .checked_add(length)
            .is_some_and(|end| end <= storage.bytes() as u64);
        if !inside {
            return Err(Error::Interface(format!(
                "the host-mapped weight {} is recorded as {length} bytes at byte {} of an \
                 allocation of {}",
                key.hex(),
                tensor.offset,
                storage.bytes()
            )));
        }

        Ok(Some(Mapping::new(storage, tensor.offset, length)))
    }

    /// Publishes the host bytes `bytes` under `key`, placed as `replaced` lies when it names a
    /// weight this rank maps.
    pub(super) fn publish_bytes(
        &self,
        background: &Background,
        key: &WeightKey,
        shape: &Shape,
        bytes: &[u8],
        replaced: Option<&WeightKey>,
    ) -> Result<Tensor> {
        if key.residency == Residency::HostMapped {
            return self.publish_host_mapped(background, key, shape, bytes);
        }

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

        self.publish_with(
            background,
            key,
            shape,
            bytes.len(),
            replaced,
            |target, stream| {
                // `target` is the weight's writable device bytes of the mapping this publication
                // created; the copy is waited for before the weight is mapped read-only.
                platform::copy_from_host(background, target, bytes, stream)?.wait()?;
                Ok(())
            },
        )
    }

    /// Publishes `bytes` into a NUMA-affine Storage Server host `memfd` (`Location::Host`), maps
    /// it read-only for zero-copy GPU kernel reads (`Storage::map_host_device_mapped`), and
    /// returns the retained tensor over its device-mapped UVA pointer.
    fn publish_host_mapped(
        &self,
        background: &Background,
        key: &WeightKey,
        shape: &Shape,
        bytes: &[u8],
    ) -> Result<Tensor> {
        let expected = byte_length(key, shape)?;
        if bytes.len() as u64 != expected {
            return Err(Error::Invalid(format!(
                "{:?} of {} is {expected} bytes, not {}",
                shape.dims(),
                ops::abi::name(key.dtype),
                bytes.len()
            )));
        }
        if bytes.is_empty() {
            return Err(Error::Invalid(format!("the weight {key} holds no bytes")));
        }
        if !HostRegistration::can_map_host_memory(self.device)? {
            return Err(Error::Unsupported(format!(
                "{} does not support zero-copy device-mapped host memory \
                 (CU_DEVICE_ATTRIBUTE_CAN_MAP_HOST_MEMORY == 0)",
                self.device
            )));
        }

        let storage_key = self.key(key);
        {
            let mut state = lock(&self.state);
            state.order.push((key.clone(), false));
            if let Some(mapping) = state.mapped.get(&storage_key).cloned() {
                drop(state);
                return self.tensor(&mapping, key, shape);
            }
        }

        let what = if self.readonly.is_some() {
            "creating an ephemeral host-mapped weight's storage"
        } else {
            "creating a retained host-mapped weight's storage"
        };
        let (storage_id, record, descriptor) = self.client.allocate(
            what,
            Location::Host {
                numa_node: self.numa_node,
            },
            bytes.len() as u64,
            None,
        )?;
        let alloc_bytes = usize::try_from(record.bytes)
            .map_err(|_| Error::Resource("host-mapped weight allocation size exceeds usize"))?;
        if let Err(error) = write_host_memfd(&descriptor, alloc_bytes, bytes) {
            drop(descriptor);
            let _ = self.free_storages(vec![storage_id]);
            return Err(error);
        }

        if self.readonly.is_some() {
            let ro = match Storage::map_host_device_mapped(
                background,
                &descriptor,
                alloc_bytes,
                self.device,
            ) {
                Ok(ro) => ro,
                Err(error) => {
                    drop(descriptor);
                    let _ = self.free_storages(vec![storage_id]);
                    return Err(error);
                }
            };
            drop(descriptor);
            let mapping = Mapping::new(ro, 0, bytes.len() as u64);
            let superseded = {
                let mut state = lock(&self.state);
                state.ephemeral_storages.insert(storage_key, storage_id);
                state.mapped.insert(storage_key, mapping.clone())
            };
            drop(superseded);
            return self.tensor(&mapping, key, shape);
        }

        drop(descriptor);
        let tensor = byte_tensor(
            storage_key,
            weight_name(&storage_key),
            0,
            bytes.len() as u64,
            Sharing::Shared,
        );
        if let Err(error) = self.client.put(
            "publishing a retained host-mapped weight",
            vec![storage_id],
            vec![tensor],
        ) {
            let _ = self.free_storages(vec![storage_id]);
            return Err(error);
        }
        self.client.record_retained([storage_key]);

        // Map as any reader maps it: if another rank on the same NUMA node raced and published the
        // same key first, the server kept that allocation and both ranks share one physical memfd.
        let mapping = self
            .fetch_host_mapped(background, storage_key)?
            .ok_or_else(|| {
                Error::Interface(
                    "a published host-mapped weight was not found under its own key".into(),
                )
            })?;
        let superseded = {
            let mut state = lock(&self.state);
            state.metrics.published += 1;
            state.mapped.insert(storage_key, mapping.clone())
        };
        drop(superseded);
        self.tensor(&mapping, key, shape)
    }

    /// Publishes a weight of `length` bytes under `key`, whose bytes `write` copies on the
    /// device, and returns the tensor over its read-only mapping. All Storage Server IPC, CUDA
    /// VMM mapping, writes, stream synchronization, and buffer registration run outside
    /// `self.state`.
    ///
    /// `write` is given the device address of the weight's first byte in a writable mapping
    /// and the store's stream to issue its copies on; the stream is waited for before the
    /// weight's record is published, so no reader maps a weight that is partly written.
    fn publish_with(
        &self,
        background: &Background,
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

        let at = {
            let mut state = lock(&self.state);
            state.order.push((key.clone(), false));

            // Publishing a key this rank already mapped returns the tensor over the mapping it
            // holds: the bytes are the same weight.
            if let Some(mapping) = state.mapped.get(&storage_key).cloned() {
                drop(state);
                return self.tensor(&mapping, key, shape);
            }

            if self.readonly.is_none() && self.packs(length as u64) {
                // The replacement of a packed weight lies at that weight's offset of a shared
                // allocation of its own, which the rebind then maps at the serving address.
                replaced
                    .and_then(|replaced| state.mapped.get(&self.key(replaced)))
                    .filter(|replaced| self.packs(replaced.length))
                    .map(|replaced| replaced.offset as usize)
            } else {
                None
            }
        };

        let mapping = if self.packs(length as u64) {
            let slot = self.reserve_pack_slot(background, length, at)?;
            write(
                &slot
                    .written
                    .lease()
                    .slice(slot.offset as u64, length as u64)?,
                &self.stream,
            )?;
            self.stream.synchronize()?;
            self.commit_packed_mapping(background, slot, storage_key, length)?
        } else {
            self.publish_own(background, storage_key, length, write)?
        };
        self.tensor(&mapping, key, shape)
    }

    /// Allocates a whole-granularity Storage Server allocation and maps it writable, freeing the
    /// server allocation if VMM mapping fails so no allocation leaks.
    pub(super) fn allocate_writable_storage(
        &self,
        background: &Background,
        what: &str,
        length: usize,
    ) -> Result<WritableAllocation> {
        let allocation = rounded_allocation_bytes(length, self.granularity).ok_or_else(|| {
            Error::Invalid(format!(
                "a weight of {length} bytes has no allocation of whole multiples of {}",
                self.granularity
            ))
        })?;
        let (storage, record, descriptor) = self.allocate(what, allocation as u64)?;
        let bytes = record.bytes as usize;
        let written = match Storage::map_device(
            background,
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
        Ok(WritableAllocation {
            storage,
            descriptor,
            bytes,
            written,
        })
    }

    /// Publishes (or, on a read-only store, maps ephemerally) a whole-granularity weight of
    /// `length` bytes in its own allocation outside `self.state`.
    fn publish_own(
        &self,
        background: &Background,
        key: Key,
        length: usize,
        write: impl FnOnce(&platform::Lease, &Stream) -> Result<()>,
    ) -> Result<Mapping> {
        let what = if self.readonly.is_some() {
            "creating an ephemeral sanitizer weight's storage"
        } else {
            "creating a retained weight's storage"
        };
        let alloc = self.allocate_writable_storage(background, what, length)?;
        let write_result = (|| -> Result<()> {
            write(
                &alloc.written.lease().slice(0, length as u64)?,
                &self.stream,
            )?;
            self.stream.synchronize()?;
            Ok(())
        })();
        if let Err(error) = write_result {
            drop(alloc.written);
            let _ = platform::reclaim::flush(background);
            let _ = self.free_storages(vec![alloc.storage]);
            return Err(error);
        }

        if self.readonly.is_some() {
            drop(alloc.written);
            let ro = match Storage::map_device(
                background,
                &alloc.descriptor,
                alloc.bytes,
                self.device,
                &[],
                Protection::ReadOnly,
            ) {
                Ok(ro) => ro,
                Err(error) => {
                    let _ = platform::reclaim::flush(background);
                    let _ = self.free_storages(vec![alloc.storage]);
                    return Err(error);
                }
            };
            let mapping = self.with_live_buffer(key, Mapping::new(ro, 0, length as u64));
            let superseded = {
                let mut state = lock(&self.state);
                state.ephemeral_storages.insert(key, alloc.storage);
                state.mapped.insert(key, mapping.clone())
            };
            drop(superseded);
            return Ok(mapping);
        }

        let tensor = byte_tensor(key, weight_name(&key), 0, length as u64, Sharing::Shared);
        if let Err(error) = self.client.put(
            "publishing a retained weight",
            vec![alloc.storage],
            vec![tensor],
        ) {
            drop(alloc.written);
            let _ = platform::reclaim::flush(background);
            let _ = self.free_storages(vec![alloc.storage]);
            return Err(error);
        }
        self.client.record_retained([key]);
        drop(alloc.written);

        // The weight is mapped as any reader maps it. When another rank published the key first,
        // the server kept that allocation, and this is the one both read.
        let fetched = self.fetch(background, key)?.ok_or_else(|| {
            Error::Interface("a published weight was not found under its own key".into())
        })?;
        let mapping = self.with_live_buffer(key, fetched);
        let superseded = {
            let mut state = lock(&self.state);
            state.metrics.published += 1;
            state.mapped.insert(key, mapping.clone())
        };
        drop(superseded);
        Ok(mapping)
    }

    /// Reserves `length` bytes at `at` (or the first free aligned offset) inside a shared pack
    /// allocation, allocating a new granularity-sized storage outside `self.state` when none fits.
    pub(super) fn reserve_pack_slot(
        &self,
        background: &Background,
        length: usize,
        at: Option<usize>,
    ) -> Result<ReservedPackSlot> {
        let allocation = self.granularity;
        {
            let mut state = lock(&self.state);
            let found = state.packs.iter().enumerate().find_map(|(index, pack)| {
                packed_offset(&pack.taken, length, at, allocation).map(|offset| (index, offset))
            });
            if let Some((index, offset)) = found {
                let pack = &mut state.packs[index];
                pack.taken.push(offset..offset + length);
                return Ok(ReservedPackSlot {
                    storage: pack.storage,
                    offset,
                    length,
                    written: Arc::clone(&pack.written),
                    descriptor: Arc::clone(&pack.descriptor),
                    rollback: Some((Arc::clone(&self.state), Arc::clone(&self.client))),
                });
            }
        }

        let offset = packed_offset(&[], length, at, allocation).ok_or_else(|| {
            Error::Invariant(format!(
                "a weight of {length} bytes at {at:?} does not fit an empty allocation of \
                 {allocation} bytes"
            ))
        })?;
        let what = if self.readonly.is_some() {
            "creating an ephemeral sanitizer weight pack"
        } else {
            "creating an allocation of packed weights"
        };
        let alloc = self.allocate_writable_storage(background, what, allocation)?;
        let descriptor = Arc::new(alloc.descriptor);
        let entries = if self.readonly.is_some() {
            PackEntries::Ephemeral(BTreeSet::new())
        } else {
            PackEntries::Retained(Vec::new())
        };
        let slot = ReservedPackSlot {
            storage: alloc.storage,
            offset,
            length,
            written: Arc::clone(&alloc.written),
            descriptor: Arc::clone(&descriptor),
            rollback: Some((Arc::clone(&self.state), Arc::clone(&self.client))),
        };
        let first_range = offset..offset + length;
        let mut state = lock(&self.state);
        state.packs.push(Pack {
            storage: alloc.storage,
            written: alloc.written,
            descriptor,
            taken: vec![first_range],
            entries,
        });
        if self.readonly.is_none() {
            state.metrics.packed_allocations += 1;
        }
        Ok(slot)
    }

    /// Maps a populated [`ReservedPackSlot`] read-only and registers its live buffer outside
    /// `self.state`, then records the weight in its pack and `state.mapped` under a brief lock.
    pub(super) fn commit_packed_mapping(
        &self,
        background: &Background,
        mut slot: ReservedPackSlot,
        key: Key,
        length: usize,
    ) -> Result<Mapping> {
        let storage = Storage::map_device(
            background,
            &slot.descriptor,
            self.granularity,
            self.device,
            &[],
            Protection::ReadOnly,
        )?;
        let mapping = self.with_live_buffer(
            key,
            Mapping::new(storage, slot.offset as u64, length as u64),
        );
        let superseded = {
            let mut state = lock(&self.state);
            let pack = state
                .packs
                .iter_mut()
                .find(|pack| pack.storage == slot.storage)
                .ok_or_else(|| {
                    Error::Invariant(format!(
                        "shared weight pack {} disappeared before commit",
                        slot.storage
                    ))
                })?;
            match &mut pack.entries {
                PackEntries::Retained(tensors) => {
                    tensors.push(byte_tensor(
                        key,
                        weight_name(&key),
                        slot.offset as u64,
                        length as u64,
                        Sharing::Shared,
                    ));
                    state.metrics.packed += 1;
                    state.metrics.published += 1;
                }
                PackEntries::Ephemeral(keys) => {
                    keys.insert(key);
                }
            }
            slot.rollback = None;
            state.mapped.insert(key, mapping.clone())
        };
        drop(superseded);
        Ok(mapping)
    }

    /// The weight retained under `key` as a tensor, when the store or the server holds it.
    pub(super) fn find(
        &self,
        background: &Background,
        key: &WeightKey,
        shape: &Shape,
    ) -> Result<Option<Tensor>> {
        let Some(mapping) = self.resolve_mapping_for(background, key)? else {
            return Ok(None);
        };
        let tensor = self.tensor(&mapping, key, shape)?;
        lock(&self.state).order.push((key.clone(), false));
        Ok(Some(tensor))
    }
}

/// Copies `bytes` into the start of a Storage Server host `memfd` via a temporary `MAP_SHARED`
/// writable mapping so both hugepage-backed (`MFD_HUGETLB`, which rejects `pwrite`) and standard
/// `memfd` allocations fault physical pages directly onto the memfd's `MPOL_PREFERRED` NUMA node.
pub(super) fn write_host_memfd(
    descriptor: &OwnedFd,
    alloc_bytes: usize,
    bytes: &[u8],
) -> Result<()> {
    if bytes.len() > alloc_bytes {
        return Err(Error::Invariant(format!(
            "host-mapped weight payload ({} bytes) exceeds allocated memfd ({alloc_bytes} bytes)",
            bytes.len()
        )));
    }
    if bytes.is_empty() {
        return Ok(());
    }
    // SAFETY: temporary `MAP_SHARED` writable view of `descriptor`, unmapped on drop below.
    let ptr = unsafe {
        libc::mmap(
            std::ptr::null_mut(),
            alloc_bytes,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_SHARED,
            descriptor.as_raw_fd(),
            0,
        )
    };
    if ptr == libc::MAP_FAILED {
        return Err(Error::transport_source(
            "mapping host-mapped weight memfd for population",
            std::io::Error::last_os_error(),
        ));
    }

    struct UnmapGuard(*mut libc::c_void, usize);
    impl Drop for UnmapGuard {
        fn drop(&mut self) {
            // SAFETY: `self.0` was returned by `mmap` with length `self.1`.
            unsafe { libc::munmap(self.0, self.1) };
        }
    }
    let _guard = UnmapGuard(ptr, alloc_bytes);

    // SAFETY: `[ptr, ptr + bytes.len())` lies inside the live `alloc_bytes`-byte writable mapping
    // and does not overlap `bytes`.
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr.cast::<u8>(), bytes.len());
    }
    Ok(())
}
