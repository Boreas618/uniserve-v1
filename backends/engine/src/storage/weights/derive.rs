//! On-device weight derivation and in-place replacement via Storage Server transfers and
//! user-supplied device write callbacks.

use std::sync::Arc;

use platform::{Background, Protection};
use service::lock;
use storage::protocol::Sharing;
use storage::{Key, Location, TensorRecord};
use weights::{Shape, Tensor, WeightKey};

use super::layout::{byte_length, refusal, weight_name};
use super::{Mapping, ReservedPackSlot, WeightStore, WritableAllocation};
use crate::error::{Error, Result};
use crate::storage::allocation::Storage;
use crate::storage::client::byte_tensor;

/// One output target prepared for [`WeightStore::derive_replacing`].
enum DeriveTarget {
    /// Output was already retained; write into private scratch so read-only storage is never
    /// written, then keep the existing mapping.
    Existing {
        mapping: Mapping,
        scratch: Arc<Storage>,
    },
    /// Small output (`< granularity`) reserved inside a shared [`Pack`] (retained or ephemeral).
    Packed {
        slot: ReservedPackSlot,
        storage_key: Key,
        length: usize,
    },
    /// Whole-granularity output backed by its own [`WritableAllocation`] (retained or ephemeral).
    Own {
        alloc: WritableAllocation,
        storage_key: Key,
        length: usize,
    },
}

impl DeriveTarget {
    fn write_lease(&self, length: usize) -> Result<platform::Lease> {
        let len = length as u64;
        match self {
            Self::Existing { scratch, .. } => Ok(scratch.lease().slice(0, len)?),
            Self::Packed { slot, .. } => Ok(slot.written.lease().slice(slot.offset as u64, len)?),
            Self::Own { alloc, .. } => Ok(alloc.written.lease().slice(0, len)?),
        }
    }
}

impl WeightStore {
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
    /// after server-side `ReclaimQueue` admission, so bounded-staging callers can fall back to
    /// single-conversion waves without losing typed quota-refusal distinction.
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
            .derive_within_quota(what, tensors, spans, rounds)?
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
        let (task, bytes, status) =
            self.client
                .copy_and_wait(what, spans, storage::protocol::Priority::Background, 0)?;
        match status {
            storage::protocol::TaskStatus::Complete => Ok(bytes),
            storage::protocol::TaskStatus::Cancelled => Err(Error::transport_source(
                what,
                storage::Error::Server {
                    kind: storage::protocol::ErrorKind::Invalid,
                    message: format!("transfer task {task} was cancelled"),
                },
            )),
            storage::protocol::TaskStatus::Failed { failure, message } => {
                Err(Error::transport_source(
                    what,
                    storage::Error::Server {
                        kind: storage::protocol::ErrorKind::Unavailable,
                        message: format!("transfer task {task} failed ({failure:?}): {message}"),
                    },
                ))
            }
            storage::protocol::TaskStatus::Lost { message } => Err(Error::transport_source(
                what,
                storage::Error::Server {
                    kind: storage::protocol::ErrorKind::Unavailable,
                    message: format!("transfer task {task} lost: {message}"),
                },
            )),
        }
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
        background: &Background,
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

        let mut existing: Vec<Option<Mapping>> = Vec::with_capacity(outputs.len());
        let mut all_hit = true;
        for (index, &storage_key) in storage_keys.iter().enumerate() {
            let mapping = self
                .resolve_mapping(background, storage_key)
                .map_err(|error| refusal(outputs[index].0, error))?;
            if mapping.is_none() {
                all_hit = false;
            }
            existing.push(mapping);
        }

        if all_hit {
            let tensors = self.tensors_from_mappings(outputs, existing)?;
            let mut state = lock(&self.state);
            for (key, _) in outputs {
                state.order.push(((*key).clone(), false));
            }
            return Ok(tensors);
        }

        let targets = self.build_derive_targets(
            background,
            outputs,
            replaced,
            &storage_keys,
            &lengths,
            existing,
        )?;
        if let Err(error) = self.execute_derive_write(outputs, &lengths, &targets, write) {
            self.release_unpublished_targets(background, targets);
            return Err(error);
        }
        let resolved = self.finalize_derive_targets(background, outputs, targets)?;
        let tensors = self.tensors_from_mappings(outputs, resolved)?;

        let mut state = lock(&self.state);
        for (key, _) in outputs {
            state.order.push(((*key).clone(), false));
        }
        Ok(tensors)
    }

    fn tensors_from_mappings(
        &self,
        outputs: &[(&WeightKey, &Shape)],
        mappings: Vec<Option<Mapping>>,
    ) -> weights::Result<Vec<Tensor>> {
        let mut tensors = Vec::with_capacity(outputs.len());
        for ((key, shape), mapping) in outputs.iter().zip(mappings) {
            let mapping = mapping.ok_or_else(|| {
                refusal(
                    key,
                    Error::Invariant("derived output missing mapping".into()),
                )
            })?;
            tensors.push(
                self.tensor(&mapping, key, shape)
                    .map_err(|error| refusal(key, error))?,
            );
        }
        Ok(tensors)
    }

    fn release_unpublished_targets(&self, background: &Background, targets: Vec<DeriveTarget>) {
        let mut freed = Vec::new();
        for target in targets {
            if let DeriveTarget::Own { alloc, .. } = target {
                drop(alloc.written);
                freed.push(alloc.storage);
            }
        }
        if !freed.is_empty() {
            let _ = platform::reclaim::flush(background);
            let _ = self.free_storages(freed);
        }
    }

    fn build_derive_targets(
        &self,
        background: &Background,
        outputs: &[(&WeightKey, &Shape)],
        replaced: &[Option<&WeightKey>],
        storage_keys: &[Key],
        lengths: &[usize],
        existing: Vec<Option<Mapping>>,
    ) -> weights::Result<Vec<DeriveTarget>> {
        let pack_offsets: Vec<Option<usize>> = if self.readonly.is_none() {
            let state = lock(&self.state);
            (0..outputs.len())
                .map(|index| {
                    replaced
                        .get(index)
                        .copied()
                        .flatten()
                        .and_then(|old| state.mapped.get(&self.key(old)))
                        .filter(|old| self.packs(old.length))
                        .map(|old| old.offset as usize)
                })
                .collect()
        } else {
            vec![None; outputs.len()]
        };

        let own_what = if self.readonly.is_some() {
            "creating an ephemeral sanitizer weight's storage"
        } else {
            "creating a retained weight's storage"
        };
        let mut targets = Vec::with_capacity(outputs.len());
        for (index, ((key, _), existing_mapping)) in outputs.iter().zip(existing).enumerate() {
            let length = lengths[index];
            let storage_key = storage_keys[index];
            let built: weights::Result<DeriveTarget> = if let Some(mapping) = existing_mapping {
                Storage::linear(background, self.device, length)
                    .map(|scratch| DeriveTarget::Existing { mapping, scratch })
                    .map_err(|error| refusal(key, error))
            } else if self.packs(length as u64) {
                self.reserve_pack_slot(background, length, pack_offsets[index])
                    .map(|slot| DeriveTarget::Packed {
                        slot,
                        storage_key,
                        length,
                    })
                    .map_err(|error| refusal(key, error))
            } else {
                self.allocate_writable_storage(background, own_what, length)
                    .map(|alloc| DeriveTarget::Own {
                        alloc,
                        storage_key,
                        length,
                    })
                    .map_err(|error| refusal(key, error))
            };
            match built {
                Ok(target) => targets.push(target),
                Err(error) => {
                    self.release_unpublished_targets(background, targets);
                    return Err(error);
                }
            }
        }
        Ok(targets)
    }

    fn execute_derive_write(
        &self,
        outputs: &[(&WeightKey, &Shape)],
        lengths: &[usize],
        targets: &[DeriveTarget],
        write: &mut dyn FnMut(&[Tensor]) -> weights::Result<()>,
    ) -> weights::Result<()> {
        let cuda_device = ops::cuda(self.device.0 as usize);
        // Zero-initialize all writable targets on the store stream in one joined wait before
        // `write` runs on the active execution stream so kernels observe clean zeroed memory.
        let mut zeroed = platform::Event::recording(&self.stream);
        for (index, target) in targets.iter().enumerate() {
            let lease = target
                .write_lease(lengths[index])
                .map_err(|error| refusal(outputs[index].0, error))?;
            let fill = platform::fill_u8(&lease, 0, &self.stream)
                .map_err(|error| refusal(outputs[index].0, Error::Cuda(error)))?;
            zeroed
                .join(fill)
                .map_err(|error| refusal(outputs[index].0, Error::Cuda(error)))?;
        }
        zeroed
            .wait()
            .map_err(|error| refusal(outputs[0].0, Error::Cuda(error)))?;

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

        // Synchronize the active execution stream (falling back to device sync when no explicit
        // stream is bound) and the store's own stream so no reader maps partly-written storage.
        if let Some(stream) = ops::context::current_stream() {
            stream
                .synchronize()
                .map_err(|error| refusal(outputs[0].0, Error::Cuda(error)))?;
        } else if ops::compute::device().ok().flatten().is_some() {
            cuda_device.synchronize()?;
        }
        self.stream
            .synchronize()
            .map_err(|error| refusal(outputs[0].0, Error::Cuda(error)))?;
        Ok(())
    }

    fn finalize_derive_targets(
        &self,
        background: &Background,
        outputs: &[(&WeightKey, &Shape)],
        targets: Vec<DeriveTarget>,
    ) -> weights::Result<Vec<Option<Mapping>>> {
        let mut resolved: Vec<Option<Mapping>> = vec![None; outputs.len()];
        let mut newly_mapped_own: Vec<(Key, Mapping, Option<u64>)> = Vec::new();
        let cleanup_own =
            |extra_id: Option<u64>,
             mapped: Vec<(Key, Mapping, Option<u64>)>,
             remaining: &mut dyn Iterator<Item = (usize, DeriveTarget)>| {
                let mut freed = Vec::new();
                if let Some(id) = extra_id {
                    freed.push(id);
                }
                for (_, mapping, id) in mapped {
                    drop(mapping);
                    if let Some(id) = id {
                        freed.push(id);
                    }
                }
                for (_, rem) in remaining {
                    if let DeriveTarget::Own { alloc, .. } = rem {
                        drop(alloc.written);
                        freed.push(alloc.storage);
                    }
                }
                if !freed.is_empty() {
                    let _ = platform::reclaim::flush(background);
                    let _ = self.free_storages(freed);
                }
            };

        let mut iter = targets.into_iter().enumerate();
        while let Some((index, target)) = iter.next() {
            let key = outputs[index].0;
            match target {
                DeriveTarget::Existing { mapping, scratch } => {
                    drop(scratch);
                    resolved[index] = Some(mapping);
                }
                DeriveTarget::Packed {
                    slot,
                    storage_key,
                    length,
                } => match self.commit_packed_mapping(background, slot, storage_key, length) {
                    Ok(mapping) => resolved[index] = Some(mapping),
                    Err(error) => {
                        cleanup_own(None, newly_mapped_own, &mut iter);
                        return Err(refusal(key, error));
                    }
                },
                DeriveTarget::Own {
                    alloc,
                    storage_key,
                    length,
                } => {
                    let storage_id = alloc.storage;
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
                                cleanup_own(Some(storage_id), newly_mapped_own, &mut iter);
                                return Err(refusal(key, error));
                            }
                        };
                        let mapping =
                            self.with_live_buffer(storage_key, Mapping::new(ro, 0, length as u64));
                        newly_mapped_own.push((storage_key, mapping.clone(), Some(storage_id)));
                        resolved[index] = Some(mapping);
                    } else {
                        let tensor = byte_tensor(
                            storage_key,
                            weight_name(&storage_key),
                            0,
                            length as u64,
                            Sharing::Shared,
                        );
                        if let Err(error) = self.client.put(
                            "publishing a retained weight",
                            vec![storage_id],
                            vec![tensor],
                        ) {
                            drop(alloc.written);
                            cleanup_own(Some(storage_id), newly_mapped_own, &mut iter);
                            return Err(refusal(key, error));
                        }
                        self.client.record_retained([storage_key]);
                        drop(alloc.written);
                        let fetched = match self.fetch(background, storage_key) {
                            Ok(Some(fetched)) => fetched,
                            Ok(None) => {
                                cleanup_own(None, newly_mapped_own, &mut iter);
                                return Err(refusal(
                                    key,
                                    Error::Interface(
                                        "a published derived weight was not found under its own \
                                         key"
                                        .into(),
                                    ),
                                ));
                            }
                            Err(error) => {
                                cleanup_own(None, newly_mapped_own, &mut iter);
                                return Err(refusal(key, error));
                            }
                        };
                        let mapping = self.with_live_buffer(storage_key, fetched);
                        newly_mapped_own.push((storage_key, mapping.clone(), None));
                        resolved[index] = Some(mapping);
                    }
                }
            }
        }

        if !newly_mapped_own.is_empty() {
            let superseded = {
                let mut state = lock(&self.state);
                let mut superseded = Vec::new();
                for (storage_key, mapping, ephemeral_id) in newly_mapped_own {
                    if let Some(id) = ephemeral_id {
                        state.ephemeral_storages.insert(storage_key, id);
                    } else {
                        state.metrics.published += 1;
                    }
                    if let Some(old) = state.mapped.insert(storage_key, mapping) {
                        superseded.push(old);
                    }
                }
                superseded
            };
            drop(superseded);
        }

        Ok(resolved)
    }
}
