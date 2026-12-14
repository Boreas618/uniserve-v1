//! Single-host in-process `CopyEngine` weight derivation (`try_derive_local_copy`) and source
//! descriptor retention (`retain_sources`).

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::os::fd::OwnedFd;
use std::sync::Arc;

use platform::Background;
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

/// Target storages to allocate on one destination GPU during local P2P weight derivation.
struct GpuBatchJob {
    gpu: Gpu,
    device: platform::DeviceId,
    entries: Vec<(usize, u64)>,
}

/// Per-GPU outcome from [`allocate_gpu_batch`], carrying any storages already allocated before
/// an error so the caller can roll back every GPU atomically.
type GpuBatchOutcome = (
    platform::DeviceId,
    Vec<(usize, u64, StorageRecord, OwnedFd)>,
    Option<Error>,
);

/// Allocates all target weight storages for one destination `gpu` via `AllocateBatch`, chunked by
/// `service::frame::MAX_DESCRIPTORS` (`SCM_MAX_FD`). On any chunk failure, returns the storages
/// granted by earlier chunks alongside the error so the caller frees them atomically.
fn allocate_gpu_batch(
    client: &crate::storage::client::StorageClient,
    job: GpuBatchJob,
) -> GpuBatchOutcome {
    let mut granted = Vec::with_capacity(job.entries.len());
    for chunk in job.entries.chunks(service::frame::MAX_DESCRIPTORS) {
        let sizes: Vec<u64> = chunk.iter().map(|&(_, bytes)| bytes).collect();
        match client.allocate_batch(
            "allocating target weight storages for local P2P derive",
            Location::Device { gpu: job.gpu },
            sizes,
        ) {
            Ok(batch) => {
                for (&(tensor_idx, _), (storage_id, record, descriptor)) in chunk.iter().zip(batch)
                {
                    granted.push((tensor_idx, storage_id, record, descriptor));
                }
            }
            Err(error) => return (job.device, granted, Some(error)),
        }
    }
    (job.device, granted, None)
}

/// Attempts to derive all `tensors` from `spans` directly inside this resident `hlse engine` host via
/// `DeviceRuntime::copy_engine().submit(..., CopyPriority::Background)`, skipping the Transfer
/// Server entirely.
///
/// Returns:
/// - `Ok(Some(allocated_bytes))` once every copy completed and every target tensor was published
///   atomically via `Request::Put`;
/// - `Ok(None)` when any source/destination GPU is non-local or any span is remote/host, letting
///   the caller fall back cleanly to `WeightStore::derive_tensor`.
pub(super) fn try_derive_local_copy(
    background: &Background,
    store: &WeightStore,
    tensors: &[(Location, TensorRecord)],
    spans: &[Span],
    sources: &RetainedSourceBatch,
) -> Result<Option<u64>> {
    let Some(runtime) = store.client().runtime() else {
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

    let mut source_readers: BTreeMap<(Key, Gpu), BTreeSet<platform::DeviceId>> = BTreeMap::new();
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
        let Some(&(_, dst_device, _)) = dst_index.get(&(*dst_key, *dst_gpu)) else {
            return Ok(None);
        };
        if !gpu_to_device.contains_key(src_gpu) {
            return Ok(None);
        }
        source_readers
            .entry((*src_key, *src_gpu))
            .or_default()
            .insert(dst_device);
    }

    // Resolve every needed source either from the host's `DeviceBufferRegistry` (zero import when
    // already accessible from every P2P-capable reader GPU) or by importing its retained `OwnedFd`
    // read-only on `src_device` with VMM peer read access for its cross-GPU readers. Granting peer
    // access on the temporary read-only mapping lets `CopyEngine::submit_background` execute all
    // cross-GPU spans via batched `cuMemcpyBatchAsync_v2` with
    // `CU_MEMCPY_FLAG_PREFER_OVERLAP_WITH_COMPUTE` instead of falling back to serial unbatched
    // `cuMemcpyPeerAsync` loops that hold `driver_gate` Side B against live serving collectives.
    enum DeriveSource {
        Pinned(crate::storage::pool::local_copy::PinnedDeviceBuffer),
        Imported {
            device: platform::DeviceId,
            storage_idx: usize,
            offset: u64,
            bytes: u64,
        },
    }

    let registry = store.client().device_buffers();
    let mut peer_can_access: HashMap<(platform::DeviceId, platform::DeviceId), bool> =
        HashMap::new();
    let mut live_sources: HashMap<(Key, Gpu), DeriveSource> =
        HashMap::with_capacity(source_readers.len());
    let mut imported_storage_peers: HashMap<
        usize,
        (platform::DeviceId, BTreeSet<platform::DeviceId>),
    > = HashMap::new();

    for ((src_key, src_gpu), readers) in source_readers {
        let &src_device = gpu_to_device
            .get(&src_gpu)
            .ok_or_else(|| Error::Invariant("verified source GPU missing from map".into()))?;
        let p2p_peers = collect_p2p_peers(src_device, &readers, |dst, src| {
            *peer_can_access
                .entry((dst, src))
                .or_insert_with(|| dst.can_access_peer(src).unwrap_or(false))
        });

        let retained = sources.tensors.get(&(src_key, src_gpu)).copied();
        if let Some(live) = registry.get(src_key, src_gpu) {
            let all_p2p_accessible = p2p_peers.iter().all(|&peer| live.is_accessible_from(peer));
            if should_use_pinned_source(all_p2p_accessible, retained.is_some()) {
                live_sources.insert((src_key, src_gpu), DeriveSource::Pinned(live));
                continue;
            }
        }
        let Some((storage_idx, offset, bytes)) = retained else {
            return Ok(None);
        };
        let entry = imported_storage_peers
            .entry(storage_idx)
            .or_insert_with(|| (src_device, BTreeSet::new()));
        entry.1.extend(p2p_peers);
        live_sources.insert(
            (src_key, src_gpu),
            DeriveSource::Imported {
                device: src_device,
                storage_idx,
                offset,
                bytes,
            },
        );
    }

    let mut imported_source_storages: HashMap<usize, Arc<crate::storage::allocation::Storage>> =
        HashMap::with_capacity(imported_storage_peers.len());
    for (storage_idx, (src_device, peers)) in imported_storage_peers {
        let (_, record, descriptor) = &sources.storages[storage_idx];
        let access: Vec<platform::DeviceId> = peers.into_iter().collect();
        let mapped = match crate::storage::allocation::Storage::map_device(
            background,
            descriptor,
            record.bytes as usize,
            src_device,
            &access,
            platform::Protection::ReadOnly,
        ) {
            Ok(mapped) => mapped,
            Err(error) => {
                for existing in imported_source_storages.into_values() {
                    let _ = existing.release_mapping(background);
                }
                return Err(error);
            }
        };
        imported_source_storages.insert(storage_idx, mapped);
    }

    // Allocate target storages per destination GPU via `AllocateBatch` concurrently across GPUs
    // over the multiplexed `StorageClient` UDS connection so Transfer Server's per-GPU allocator
    // workers run in parallel. Guarded so any error across any GPU frees every allocated storage
    // before returning.
    let client = store.client();
    let mut all_storage_ids: Vec<u64> = vec![0; tensors.len()];
    let mut all_allocated: Vec<(usize, platform::DeviceId, u64, StorageRecord, OwnedFd)> =
        Vec::with_capacity(tensors.len());
    let mut allocated_ids_so_far: Vec<u64> = Vec::with_capacity(tensors.len());
    let mut total_allocated_bytes = 0u64;

    let gpu_jobs: Vec<GpuBatchJob> = dst_by_gpu
        .into_iter()
        .map(|(gpu, entries)| GpuBatchJob {
            gpu,
            device: gpu_to_device[&gpu],
            entries,
        })
        .collect();
    let outcomes: Vec<Result<GpuBatchOutcome>> = if gpu_jobs.len() <= 1 {
        gpu_jobs
            .into_iter()
            .map(|job| Ok(allocate_gpu_batch(client, job)))
            .collect()
    } else {
        std::thread::scope(|scope| {
            let handles: Vec<_> = gpu_jobs
                .into_iter()
                .map(|job| scope.spawn(move || allocate_gpu_batch(client, job)))
                .collect();
            handles
                .into_iter()
                .map(|handle| {
                    handle.join().map_err(|_| {
                        Error::Invariant("local derive allocate_batch worker panicked".into())
                    })
                })
                .collect()
        })
    };

    let mut first_error: Option<Error> = None;
    for outcome in outcomes {
        match outcome {
            Ok((device, granted, err)) => {
                for (tensor_idx, storage_id, record, descriptor) in granted {
                    allocated_ids_so_far.push(storage_id);
                    all_storage_ids[tensor_idx] = storage_id;
                    total_allocated_bytes = total_allocated_bytes.saturating_add(record.bytes);
                    all_allocated.push((tensor_idx, device, storage_id, record, descriptor));
                }
                if first_error.is_none() {
                    first_error = err;
                }
            }
            Err(error) => {
                if first_error.is_none() {
                    first_error = Some(error);
                }
            }
        }
    }
    if let Some(error) = first_error {
        if !allocated_ids_so_far.is_empty() {
            let _ = store.free_storages(allocated_ids_so_far);
        }
        for mapping in imported_source_storages.into_values() {
            let _ = mapping.release_mapping(background);
        }
        return Err(error);
    }

    let mut unpublished = UnpublishedStorages::new(store, allocated_ids_so_far, None);
    let mut dst_mappings: Vec<
        Option<(
            platform::DeviceId,
            Arc<crate::storage::allocation::Storage>,
            u64,
        )>,
    > = vec![None; tensors.len()];

    let copy_outcome: Result<usize> = (|| {
        for (tensor_idx, device, _, record, descriptor) in &all_allocated {
            let mapped = crate::storage::allocation::Storage::map_device(
                background,
                descriptor,
                record.bytes as usize,
                *device,
                &[],
                platform::Protection::ReadWrite,
            )?;
            dst_mappings[*tensor_idx] = Some((*device, mapped, tensors[*tensor_idx].1.bytes));
        }

        let mut ops: Vec<(platform::DeviceId, platform::DeviceId, platform::Pitched)> =
            Vec::with_capacity(spans.len());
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
            let src = live_sources
                .get(&(*src_key, *src_gpu))
                .ok_or_else(|| Error::Invariant("verified source tensor missing".into()))?;
            let &(dst_idx, _, _) = dst_index
                .get(&(*dst_key, *dst_gpu))
                .ok_or_else(|| Error::Invariant("verified target tensor missing".into()))?;
            let (dst_device, dst_storage, dst_len) = dst_mappings[dst_idx]
                .as_ref()
                .ok_or_else(|| Error::Invariant("verified target mapping missing".into()))?;
            let (src_device, src_len) = match src {
                DeriveSource::Pinned(pinned) => (pinned.device, pinned.bytes),
                DeriveSource::Imported { device, bytes, .. } => (*device, *bytes),
            };
            let Some(validated) =
                crate::storage::pool::local_copy::validate_span_bounds(span, src_len, *dst_len)?
            else {
                continue;
            };
            let src_lease = match src {
                DeriveSource::Pinned(pinned) => {
                    pinned.slice_lease(span.source_offset, validated.src_extent)?
                }
                DeriveSource::Imported {
                    storage_idx,
                    offset,
                    ..
                } => {
                    let storage = imported_source_storages.get(storage_idx).ok_or_else(|| {
                        Error::Invariant("verified imported storage missing".into())
                    })?;
                    let start = offset
                        .checked_add(span.source_offset)
                        .ok_or_else(|| Error::Invalid("derive source offset overflow".into()))?;
                    storage.lease().slice(start, validated.src_extent)?
                }
            };
            let dst_lease = dst_storage
                .lease()
                .slice(span.destination_offset, validated.dst_extent)?;
            ops.push((
                src_device,
                *dst_device,
                validated.into_pitched(src_lease, dst_lease)?,
            ));
        }

        let op_count = ops.len();
        let ticket = runtime.copy_engine().submit_background(background, &ops)?;
        // Drop local `Pitched` lease clones before waiting so `CopyTicket::wait()` releases the
        // sole remaining `Arc<Storage>` references prior to synchronous `release_mapping()`.
        drop(ops);
        ticket.wait()?;
        Ok(op_count)
    })();

    // Drop `live_sources` before releasing `imported_source_storages` and `dst_mappings` so every
    // temporary `Storage` has unique ownership for synchronous `release_mapping()`.
    drop(live_sources);
    // Synchronously release every writable target mapping and temporary source mapping BEFORE
    // publishing read-only tensors via `Request::Put`.
    let mut unmap_result: Result<()> = Ok(());
    for (_, mapping, _) in dst_mappings.into_iter().flatten() {
        if let Err(error) = mapping.release_mapping(background)
            && unmap_result.is_ok()
        {
            unmap_result = Err(error);
        }
    }
    for mapping in imported_source_storages.into_values() {
        if let Err(error) = mapping.release_mapping(background)
            && unmap_result.is_ok()
        {
            unmap_result = Err(error);
        }
    }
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
        if let Some(message) = format_missing_sources(*at, keys, &got) {
            return Err(Error::Invalid(message));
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

/// Selects the distinct remote reader GPUs for `src_device` that support P2P access and should
/// therefore be granted read-only VMM peer access on temporary local-derive source imports.
fn collect_p2p_peers(
    src_device: platform::DeviceId,
    readers: &BTreeSet<platform::DeviceId>,
    mut can_access_peer: impl FnMut(platform::DeviceId, platform::DeviceId) -> bool,
) -> Vec<platform::DeviceId> {
    readers
        .iter()
        .copied()
        .filter(|&dst| dst != src_device && can_access_peer(dst, src_device))
        .collect()
}

/// Decides whether an existing `DeviceBufferRegistry` pinned buffer should be reused directly or
/// whether local derivation should import the retained descriptor with peer read access so
/// cross-GPU spans execute via batched `cuMemcpyBatchAsync_v2` rather than `cuMemcpyPeerAsync`.
const fn should_use_pinned_source(all_p2p_accessible: bool, has_retained_descriptor: bool) -> bool {
    all_p2p_accessible || !has_retained_descriptor
}

/// Formats an O(1)-bounded error naming how many required derivation sources at `at` were not
/// retained by the Storage Server and identifying the first missing key. Keeping the returned
/// error independent of the total key count ensures the failure always fits in one daemon control
/// frame even when an entire epoch's weight manifest is missing.
pub(super) fn format_missing_sources(
    at: Location,
    keys: &BTreeSet<Key>,
    got: &BTreeSet<Key>,
) -> Option<String> {
    let mut missing = keys.iter().filter(|key| !got.contains(key));
    let first = missing.next()?;
    let lacking_count = 1 + missing.count();
    tracing::warn!(
        at = ?at,
        lacking = lacking_count,
        total = keys.len(),
        first = %first.hex(),
        "weight derivation sources are not retained at location"
    );
    Some(format!(
        "{lacking_count} of the {} sources at {at:?} are not retained there; first missing is {}",
        keys.len(),
        first.hex()
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn collect_p2p_peers_excludes_self_and_non_p2p_readers() {
        let src = platform::DeviceId(0);
        let readers = BTreeSet::from([
            platform::DeviceId(0),
            platform::DeviceId(1),
            platform::DeviceId(2),
            platform::DeviceId(3),
        ]);
        let peers = collect_p2p_peers(src, &readers, |dst, s| {
            assert_eq!(s, src);
            dst != platform::DeviceId(2)
        });
        assert_eq!(peers, vec![platform::DeviceId(1), platform::DeviceId(3)]);
    }

    #[test]
    fn should_use_pinned_source_imports_peer_mapping_when_pinned_lacks_p2p_access() {
        assert!(should_use_pinned_source(true, true));
        assert!(should_use_pinned_source(true, false));
        assert!(should_use_pinned_source(false, false));
        assert!(
            !should_use_pinned_source(false, true),
            "pinned source lacking P2P access must use retained peer-mapped import for batched copy"
        );
    }
}
