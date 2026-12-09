//! Single-host in-process `CopyEngine` weight derivation (`try_derive_local_copy`) and source
//! descriptor retention (`retain_sources`).

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::os::fd::OwnedFd;
use std::sync::Arc;

use storage::manifest::Gpu;
use storage::protocol::{Region, Span, StorageRecord, TensorRecord};
use storage::{Key, Location, Mode};

use super::UnpublishedStorages;
use crate::error::{Error, Result};
use crate::storage::weights::WeightStore;

/// Retained source tensor descriptors returned by [`retain_sources`] so single-host in-process
/// weight derivation can copy directly through [`platform::runtime::CopyEngine`] without invoking
/// the Transfer Server.
pub(super) struct RetainedSourceBatch {
    /// Backing `(StorageRecord, OwnedFd)` entries per source GPU.
    storages: Vec<(Gpu, StorageRecord, OwnedFd)>,
    /// Maps `(key, src_gpu)` -> `(storage_index_in_storages, byte_offset, byte_len)`.
    tensors: HashMap<(Key, Gpu), (usize, u64, u64)>,
}

/// Attempts to derive all `tensors` from `spans` directly inside this resident `EngineHost` via
/// `DeviceRuntime::copy_engine().submit_ops(..., CopyPriority::Background)`, skipping the Transfer
/// Server entirely.
///
/// Returns:
/// - `Ok(Some(allocated_bytes))` once every copy completed and every target tensor was published
///   atomically via `Request::Put`;
/// - `Ok(None)` when any source/destination GPU is non-local, any span is remote/host, or the
///   Storage Server speaks a protocol below `AllocateBatch` (v53), letting the caller fall back
///   cleanly to `WeightStore::derive_tensor`.
pub(super) fn try_derive_local_copy(
    store: &WeightStore,
    tensors: &[(Location, TensorRecord)],
    spans: &[Span],
    sources: &RetainedSourceBatch,
) -> Result<Option<u64>> {
    let Some(runtime) = crate::process::control::host::current_runtime() else {
        return Ok(None);
    };

    // Map local GPU UUIDs to their `DeviceId` in this process.
    let mut gpu_to_device: HashMap<Gpu, platform::DeviceId> = HashMap::new();
    gpu_to_device.insert(store.gpu(), store.device());
    for &device in runtime.devices() {
        if let Ok(uuid) = device.uuid() {
            gpu_to_device.entry(uuid.0).or_insert(device);
        }
    }

    // Verify every target and every span stays strictly on local GPUs of this host.
    let mut dst_by_gpu: BTreeMap<Gpu, Vec<(usize, u64)>> = BTreeMap::new();
    let mut dst_index: HashMap<(Key, Gpu), (usize, platform::DeviceId, u64)> =
        HashMap::with_capacity(tensors.len());
    for (idx, (location, record)) in tensors.iter().enumerate() {
        let Location::Device { gpu } = *location else {
            return Ok(None);
        };
        if record.bytes == 0 {
            return Ok(None);
        }
        let Some(&device) = gpu_to_device.get(&gpu) else {
            return Ok(None);
        };
        dst_by_gpu.entry(gpu).or_default().push((idx, record.bytes));
        dst_index.insert((record.key, gpu), (idx, device, record.bytes));
    }

    let mut needed_sources: BTreeSet<(Key, Gpu)> = BTreeSet::new();
    for span in spans {
        let (
            Region::Tensor {
                key: src_key,
                at: Some(Location::Device { gpu: src_gpu }),
            },
            Region::Tensor {
                key: dst_key,
                at: Some(Location::Device { gpu: dst_gpu }),
            },
        ) = (&span.source, &span.destination)
        else {
            return Ok(None);
        };
        if !gpu_to_device.contains_key(src_gpu) || !dst_index.contains_key(&(*dst_key, *dst_gpu)) {
            return Ok(None);
        }
        needed_sources.insert((*src_key, *src_gpu));
    }

    // Resolve every needed source either from the host's `DeviceBufferRegistry` (zero import) or
    // by importing its retained `OwnedFd` read-only on `src_device` for the duration of the copy.
    let registry = store.client().device_buffers();
    let mut live_sources: HashMap<(Key, Gpu), (platform::DeviceId, u64, u64)> =
        HashMap::with_capacity(needed_sources.len());
    let mut live_keepalives: Vec<crate::storage::pool::local_copy::LiveDeviceBuffer> = Vec::new();
    let mut imported_source_storages: HashMap<usize, Arc<crate::storage::allocation::Storage>> =
        HashMap::new();

    for (src_key, src_gpu) in needed_sources {
        if let Some(live) = registry.get(src_key, src_gpu) {
            live_sources.insert(
                (src_key, src_gpu),
                (live.device, live.read_ptr(), live.bytes),
            );
            live_keepalives.push(live);
            continue;
        }
        let Some(&(storage_idx, offset, bytes)) = sources.tensors.get(&(src_key, src_gpu)) else {
            return Ok(None);
        };
        let &src_device = gpu_to_device
            .get(&src_gpu)
            .ok_or_else(|| Error::Invariant("verified source GPU missing from map".into()))?;
        let storage = match imported_source_storages.get(&storage_idx) {
            Some(existing) => Arc::clone(existing),
            None => {
                let (_, record, descriptor) = &sources.storages[storage_idx];
                let mapped = crate::storage::allocation::Storage::map_device(
                    descriptor,
                    record.bytes as usize,
                    src_device,
                    &[],
                    platform::Protection::ReadOnly,
                )?;
                imported_source_storages.insert(storage_idx, Arc::clone(&mapped));
                mapped
            }
        };
        live_sources.insert(
            (src_key, src_gpu),
            (src_device, storage.address().saturating_add(offset), bytes),
        );
    }

    // Allocate all target storages per destination GPU via `AllocateBatch`, guarded so any error
    // before `Request::Put` returns them cleanly.
    let client = store.client();
    let mut all_storage_ids: Vec<u64> = vec![0; tensors.len()];
    let mut all_allocated: Vec<(usize, platform::DeviceId, u64, StorageRecord, OwnedFd)> =
        Vec::with_capacity(tensors.len());
    let mut allocated_ids_so_far: Vec<u64> = Vec::with_capacity(tensors.len());
    let mut total_allocated_bytes = 0u64;

    for (gpu, entries) in dst_by_gpu {
        let device = gpu_to_device[&gpu];
        let sizes: Vec<u64> = entries.iter().map(|(_, bytes)| *bytes).collect();
        let batch = match client.allocate_batch(
            "allocating target weight storages for local P2P derive",
            Location::Device { gpu },
            sizes.clone(),
        ) {
            Ok(batch) => batch,
            Err(error) => {
                if !allocated_ids_so_far.is_empty() {
                    let _ = store.free_storages(allocated_ids_so_far);
                }
                for mapping in imported_source_storages.into_values() {
                    let _ = mapping.release_mapping();
                }
                return Err(error);
            }
        };
        for ((tensor_idx, _), (storage_id, record, descriptor)) in entries.into_iter().zip(batch) {
            allocated_ids_so_far.push(storage_id);
            all_storage_ids[tensor_idx] = storage_id;
            total_allocated_bytes = total_allocated_bytes.saturating_add(record.bytes);
            all_allocated.push((tensor_idx, device, storage_id, record, descriptor));
        }
    }

    let mut unpublished = UnpublishedStorages::new(store, allocated_ids_so_far, None);
    let mut dst_mappings: Vec<Option<Arc<crate::storage::allocation::Storage>>> =
        vec![None; tensors.len()];
    let mut dst_addrs: Vec<(platform::DeviceId, u64, u64)> =
        vec![(platform::DeviceId(0), 0, 0); tensors.len()];

    let copy_outcome: Result<usize> = (|| {
        for (tensor_idx, device, _, record, descriptor) in &all_allocated {
            let mapped = crate::storage::allocation::Storage::map_device(
                descriptor,
                record.bytes as usize,
                *device,
                &[],
                platform::Protection::ReadWrite,
            )?;
            dst_addrs[*tensor_idx] = (*device, mapped.address(), tensors[*tensor_idx].1.bytes);
            dst_mappings[*tensor_idx] = Some(mapped);
        }

        let mut ops: Vec<platform::runtime::CopyOp> = Vec::with_capacity(spans.len());
        for span in spans {
            let (
                Region::Tensor {
                    key: src_key,
                    at: Some(Location::Device { gpu: src_gpu }),
                },
                Region::Tensor {
                    key: dst_key,
                    at: Some(Location::Device { gpu: dst_gpu }),
                },
            ) = (&span.source, &span.destination)
            else {
                return Err(Error::Invariant("verified device span changed kind".into()));
            };
            let &(src_device, src_base, src_len) = live_sources
                .get(&(*src_key, *src_gpu))
                .ok_or_else(|| Error::Invariant("verified source tensor missing".into()))?;
            let &(dst_idx, _, _) = dst_index
                .get(&(*dst_key, *dst_gpu))
                .ok_or_else(|| Error::Invariant("verified target tensor missing".into()))?;
            let (dst_device, dst_base, dst_len) = dst_addrs[dst_idx];
            let row_bytes = usize::try_from(span.bytes)
                .map_err(|_| Error::Invalid("derive copy span exceeds address space".into()))?;
            if row_bytes == 0 {
                continue;
            }
            if span.rows == 0 {
                let src_end = span
                    .source_offset
                    .checked_add(span.bytes)
                    .ok_or_else(|| Error::Invalid("derive source offset overflow".into()))?;
                let dst_end = span
                    .destination_offset
                    .checked_add(span.bytes)
                    .ok_or_else(|| Error::Invalid("derive destination offset overflow".into()))?;
                if src_end > src_len || dst_end > dst_len {
                    return Err(Error::Invalid(format!(
                        "derive span out of bounds (src {src_end}/{src_len}, dst {dst_end}/{dst_len})"
                    )));
                }
                ops.push(platform::runtime::CopyOp::linear(
                    src_device,
                    src_base + span.source_offset,
                    dst_device,
                    dst_base + span.destination_offset,
                    row_bytes,
                ));
            } else {
                let rows = usize::try_from(span.rows).map_err(|_| {
                    Error::Invalid("derive pitched rows exceed address space".into())
                })?;
                let src_pitch = usize::try_from(span.source_pitch).map_err(|_| {
                    Error::Invalid("derive pitched source_pitch exceeds address space".into())
                })?;
                let dst_pitch = usize::try_from(span.destination_pitch).map_err(|_| {
                    Error::Invalid("derive pitched destination_pitch exceeds address space".into())
                })?;
                if rows > 1 && (src_pitch < row_bytes || dst_pitch < row_bytes) {
                    return Err(Error::Invalid(format!(
                        "derive pitched row_bytes {row_bytes} exceeds pitches (src {src_pitch}, dst {dst_pitch})"
                    )));
                }
                let last_row = span.rows - 1;
                let src_span = last_row
                    .checked_mul(span.source_pitch)
                    .and_then(|v| v.checked_add(span.bytes))
                    .and_then(|v| span.source_offset.checked_add(v))
                    .ok_or_else(|| Error::Invalid("derive pitched source overflow".into()))?;
                let dst_span = last_row
                    .checked_mul(span.destination_pitch)
                    .and_then(|v| v.checked_add(span.bytes))
                    .and_then(|v| span.destination_offset.checked_add(v))
                    .ok_or_else(|| Error::Invalid("derive pitched destination overflow".into()))?;
                if src_span > src_len || dst_span > dst_len {
                    return Err(Error::Invalid(format!(
                        "derive pitched span out of bounds (src {src_span}/{src_len}, dst {dst_span}/{dst_len})"
                    )));
                }
                // Submit one native 2D strided CopyOp (executed via `cuMemcpy3DBatchAsync_v2` or
                // `cuMemcpy3DPeerAsync`) instead of unrolling thousands of per-row 1D copies,
                // collapsing tightly packed spans to a single 1D linear copy.
                let src_ptr = src_base + span.source_offset;
                let dst_ptr = dst_base + span.destination_offset;
                let copy_op = if row_bytes == 0 || rows == 0 {
                    platform::runtime::CopyOp::linear(src_device, src_ptr, dst_device, dst_ptr, 0)
                } else if rows == 1 {
                    platform::runtime::CopyOp::linear(
                        src_device, src_ptr, dst_device, dst_ptr, row_bytes,
                    )
                } else if src_pitch == row_bytes
                    && dst_pitch == row_bytes
                    && let Some(total) = row_bytes.checked_mul(rows)
                {
                    platform::runtime::CopyOp::linear(
                        src_device, src_ptr, dst_device, dst_ptr, total,
                    )
                } else {
                    platform::runtime::CopyOp {
                        src_device,
                        src_ptr,
                        dst_device,
                        dst_ptr,
                        row_bytes,
                        rows,
                        src_pitch,
                        dst_pitch,
                    }
                };
                ops.push(copy_op);
            }
        }

        let op_count = ops.len();
        // SAFETY: `live_keepalives`, `imported_source_storages`, and `dst_mappings` keep every
        // source and destination mapping alive across `submit_ops` and `ticket.wait()`, and every
        // span offset/length was bounds-checked above.
        let ticket = unsafe {
            runtime
                .copy_engine()
                .submit_ops(&ops, platform::runtime::CopyPriority::Background)
        }?;
        ticket.wait()?;
        Ok(op_count)
    })();

    // Synchronously release every writable target mapping and temporary source mapping BEFORE
    // publishing read-only tensors via `Request::Put`.
    let mut unmap_result: Result<()> = Ok(());
    for mapping in dst_mappings.into_iter().flatten() {
        if let Err(error) = mapping.release_mapping()
            && unmap_result.is_ok()
        {
            unmap_result = Err(error);
        }
    }
    for mapping in imported_source_storages.into_values() {
        if let Err(error) = mapping.release_mapping()
            && unmap_result.is_ok()
        {
            unmap_result = Err(error);
        }
    }
    drop(live_keepalives);
    let submitted_ops = copy_outcome?;
    unmap_result?;

    let published_tensors: Vec<TensorRecord> = tensors
        .iter()
        .enumerate()
        .map(|(idx, (_, record))| {
            let mut rec = record.clone();
            rec.storage = idx as u32;
            rec
        })
        .collect();
    let _ = unpublished.take_all();
    if let Err(error) = client.put(
        "publishing locally derived weights",
        all_storage_ids.clone(),
        published_tensors.clone(),
    ) {
        let _ = store.free_storages(all_storage_ids);
        return Err(error);
    }

    tracing::info!(
        tensors = tensors.len(),
        spans = spans.len(),
        ops = submitted_ops,
        bytes = total_allocated_bytes,
        "derived local host weights directly via in-process CopyEngine (0 Transfer Server hops)"
    );
    Ok(Some(total_allocated_bytes))
}

/// Has the epoch of `store`'s rank retain every source of `read` at its location (a get), so the
/// copies read retained bytes, noting each retained key in `retained` as it is retained and
/// returning the fetched descriptors for optional in-process local P2P copy.
///
/// # Errors
///
/// When a get fails, or a source is not retained where the manifest found it.
pub(super) fn retain_sources(
    store: &WeightStore,
    read: &BTreeMap<Location, BTreeSet<Key>>,
    retained: &mut BTreeSet<Key>,
) -> Result<RetainedSourceBatch> {
    let client = store.client();
    let mut batch = RetainedSourceBatch {
        storages: Vec::new(),
        tensors: HashMap::new(),
    };
    for (at, keys) in read {
        let (found, descriptors) = client.get(
            "retaining the sources of the weights' derivations",
            keys.iter().copied().collect(),
            Mode::Read,
            vec![*at],
        )?;
        let got: BTreeSet<Key> = found.tensors.iter().map(|tensor| tensor.key).collect();
        // The client keeps what the epoch retains and where: an end of another retention
        // restates it, so a source it did not record there would be released before its copies
        // read it.
        client.record_retained_at(got.iter().copied(), *at);
        retained.extend(got.iter().copied());
        // Every source is a read-only tensor the server retains there: one the get does not
        // find is no source, which the manifest named from the host's listing.
        let lacking: Vec<String> = keys
            .iter()
            .filter(|key| !got.contains(key))
            .map(Key::hex)
            .collect();
        if !lacking.is_empty() {
            return Err(Error::Invalid(format!(
                "{} of the {} sources at {at:?} are not retained there: {}",
                lacking.len(),
                keys.len(),
                lacking.join(", ")
            )));
        }
        if let Location::Device { gpu } = *at {
            let base_idx = batch.storages.len();
            for (record, fd) in found.storages.into_iter().zip(descriptors) {
                batch.storages.push((gpu, record, fd));
            }
            for tensor in found.tensors {
                let storage_idx = base_idx + tensor.storage as usize;
                if storage_idx < batch.storages.len() {
                    batch.tensors.insert(
                        (tensor.key, gpu),
                        (storage_idx, tensor.offset, tensor.bytes),
                    );
                }
            }
        }
    }
    Ok(batch)
}
