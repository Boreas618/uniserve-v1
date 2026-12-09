//! Host-coordinated multi-GB conversion waves, small-weight blob unpacking, and reusable wave
//! staging management.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::os::fd::OwnedFd;
use std::sync::Arc;

use storage::protocol::{Region, Sharing, Span, StorageRecord, TensorRecord};
use storage::{Key, Location, Mode};
use weights::WeightKey;

use super::local::retain_sources;
use super::{
    Derived, RetainedRecordGuard, SmallBlob, WAVE_STAGING_BUDGET, converted, host,
    is_resource_refusal, temp_key,
};
use crate::error::{Error, Result};
use crate::storage::client::byte_tensor;
use crate::storage::weights::WeightStore;
use crate::storage::weights::convert::{Converter, DeviceRuns};

/// RAII guard that frees any unpublished storage IDs allocated by this rank if an error occurs
/// before `Request::Put` takes ownership of them.
pub(super) struct UnpublishedStorages {
    client: Arc<crate::storage::client::StorageClient>,
    ids: Vec<Option<u64>>,
    extra: Option<u64>,
}

impl UnpublishedStorages {
    pub(super) fn new(store: &WeightStore, ids: Vec<u64>, extra: Option<u64>) -> Self {
        Self {
            client: Arc::clone(store.client()),
            ids: ids.into_iter().map(Some).collect(),
            extra,
        }
    }

    pub(super) fn take_all(&mut self) -> Vec<u64> {
        self.ids.iter_mut().filter_map(Option::take).collect()
    }

    fn take_extra(&mut self) -> Option<u64> {
        self.extra.take()
    }
}

impl Drop for UnpublishedStorages {
    fn drop(&mut self) {
        let mut remaining: Vec<u64> = self.ids.iter_mut().filter_map(Option::take).collect();
        if let Some(extra) = self.extra.take() {
            remaining.push(extra);
        }
        if !remaining.is_empty() {
            let client = Arc::clone(&self.client);
            crate::reaper::run(move || {
                let _ = client.put("freeing unpublished weight storages", remaining, Vec::new());
            });
        }
    }
}

/// RAII guard for a rank's pre-allocated `Sharing::Private` reusable wave staging tensor.
/// Releases the device mapping before ending Storage Server retention on normal exit or error.
struct ReusableStaging {
    client: Arc<crate::storage::client::StorageClient>,
    key: Key,
    capacity: u64,
    mapping: Option<Arc<crate::storage::allocation::Storage>>,
    retained: bool,
}

impl ReusableStaging {
    fn new(
        store: &WeightStore,
        key: Key,
        capacity: u64,
        mapping: Arc<crate::storage::allocation::Storage>,
    ) -> Self {
        Self {
            client: Arc::clone(store.client()),
            key,
            capacity,
            mapping: Some(mapping),
            retained: true,
        }
    }

    fn lease(&self) -> Result<platform::Lease> {
        self.mapping
            .as_ref()
            .ok_or_else(|| Error::Invariant("reusable wave staging already unmapped".into()))
            .map(|mapping| mapping.lease())
    }

    fn release(mut self, synchronous_unmap: bool) -> Result<()> {
        let unmapped = if let Some(mapping) = self.mapping.take() {
            if synchronous_unmap {
                mapping.release_mapping()
            } else {
                drop(mapping);
                Ok(())
            }
        } else {
            Ok(())
        };
        let ended = if self.retained {
            self.retained = false;
            self.client.end_retention(
                &BTreeSet::from([self.key]),
                "releasing reusable conversion wave staging",
            )
        } else {
            Ok(())
        };
        unmapped?;
        ended
    }
}

impl Drop for ReusableStaging {
    fn drop(&mut self) {
        drop(self.mapping.take());
        if self.retained {
            self.retained = false;
            let client = Arc::clone(&self.client);
            let key = self.key;
            crate::reaper::run(move || {
                let _ = client.end_retention(
                    &BTreeSet::from([key]),
                    "releasing reusable conversion wave staging on drop",
                );
            });
        }
    }
}

/// Whether a Storage Server refusal text indicates the pending reclaim already timed out or the
/// update was explicitly cancelled (`ReclaimRefusal::Deadline`), so halving optional wave staging
/// and re-submitting would only waste another full 30 s reclaim deadline rather than fitting.
fn is_reclaim_terminal_refusal(reason: &str) -> bool {
    reason.contains("reclaim deadline expired") || reason.contains("update cancelled")
}

/// Bin-packs a rank's small direct weights (`< granularity`) into `gran`-sized pack storages
/// matching [`WeightStore::pack`]'s alignment so `WeightStore::rebind` stays compatible.
fn plan_small_packs(blob: &SmallBlob, gran: u64) -> Vec<Vec<(usize, u64, u64, u64)>> {
    let align = ops::allocator::ALIGNMENT;
    let mut packs: Vec<Vec<(usize, u64, u64, u64)>> = Vec::new();
    let mut pack_cursors: Vec<u64> = Vec::new();
    for &(target_pos, blob_offset, length) in &blob.entries {
        let placed = pack_cursors
            .iter_mut()
            .enumerate()
            .find_map(|(pack_idx, cursor)| {
                let offset = cursor.next_multiple_of(align);
                (offset + length <= gran).then(|| {
                    *cursor = offset + length;
                    (pack_idx, offset)
                })
            });
        let (pack_idx, pack_offset) = match placed {
            Some(found) => found,
            None => {
                packs.push(Vec::new());
                pack_cursors.push(length);
                (packs.len() - 1, 0)
            }
        };
        packs[pack_idx].push((target_pos, blob_offset, pack_offset, length));
    }
    packs
}

/// Unpacks a rank's temporary contiguous `SmallBlob` into pre-allocated pack storages, publishes
/// all unpacked weights in one `Request::Put`, and releases `blob.key`.
fn finish_small_packs(
    store: &WeightStore,
    blob: &SmallBlob,
    blob_guard: Option<&mut RetainedRecordGuard>,
    targets: &[(&WeightKey, Key, storage::manifest::Storage)],
    packs: &[Vec<(usize, u64, u64, u64)>],
    allocated: Vec<(u64, StorageRecord, OwnedFd)>,
    outcome: &mut Derived,
) -> Result<()> {
    let started = std::time::Instant::now();
    let mut guard =
        UnpublishedStorages::new(store, allocated.iter().map(|(id, ..)| *id).collect(), None);
    let mut mappings = Vec::with_capacity(allocated.len());
    for (_, record, descriptor) in &allocated {
        mappings.push(store.map_writable(descriptor, record.bytes as usize)?);
    }

    let copied = store.with_record(blob.key, |src_lease| {
        if src_lease.bytes() < blob.bytes {
            return Err(Error::Interface(format!(
                "small weight blob ({} bytes) is shorter than expected {} bytes",
                src_lease.bytes(),
                blob.bytes
            )));
        }
        let stream = store.stream();
        let mut issued = platform::Event::recording(stream);
        for (pack_idx, entries) in packs.iter().enumerate() {
            let dst_base = mappings[pack_idx].lease();
            for &(_, blob_offset, pack_offset, length) in entries {
                let dst = dst_base.slice(pack_offset, length)?;
                let src = src_lease.slice(blob_offset, length)?;
                issued.join(platform::copy(&dst, &src, stream)?)?;
            }
        }
        issued.wait()?;
        Ok(())
    })?;
    // `with_record` returned `Ok`, so it either already ended retention of `blob.key` (`Some`) or
    // the server did not retain it (`None`); disarm the outer error-path guard.
    if let Some(record_guard) = blob_guard {
        record_guard.disarm();
    }
    if copied.is_none() {
        return Err(Error::Interface(format!(
            "packed small direct weight blob {} is not retained",
            blob.key.hex()
        )));
    }

    for mapping in mappings {
        mapping.release_mapping()?;
    }

    let mut tensors = Vec::with_capacity(blob.entries.len());
    for (pack_idx, entries) in packs.iter().enumerate() {
        for &(target_pos, _, pack_offset, length) in entries {
            let record_key = targets[target_pos].1;
            let mut tensor = byte_tensor(
                record_key,
                format!("weight-{}", record_key.hex()),
                pack_offset,
                length,
                Sharing::Shared,
            );
            tensor.storage = pack_idx as u32;
            tensors.push(tensor);
        }
    }
    let storage_ids = guard.take_all();
    store.publish_batch(
        "publishing unpacked small direct weights",
        storage_ids,
        tensors,
    )?;

    outcome.derived += blob.entries.len();
    outcome.bytes += blob.bytes;
    store.note_derived(blob.bytes);
    tracing::info!(
        device = %store.device(),
        small_weights = blob.entries.len(),
        packs = packs.len(),
        bytes = blob.bytes,
        unpack_seconds = started.elapsed().as_secs_f64(),
        "unpacked small direct weights into shared pack allocations"
    );
    Ok(())
}

/// Unpacks a rank's temporary contiguous `SmallBlob` of `< granularity` direct weights when the
/// rank has no conversion waves to bundle its pack allocations into.
pub(super) fn unpack_small_blob(
    store: &WeightStore,
    blob: &SmallBlob,
    blob_guard: Option<&mut RetainedRecordGuard>,
    targets: &[(&WeightKey, Key, storage::manifest::Storage)],
    outcome: &mut Derived,
) -> Result<()> {
    let gran = store.granularity();
    let packs = plan_small_packs(blob, gran);
    let sizes = vec![gran; packs.len()];
    let allocated = store.allocate_batch("allocating packed direct weight storages", &sizes)?;
    finish_small_packs(store, blob, blob_guard, targets, &packs, allocated, outcome)
}

/// What the server holds of the local sources `spans` read, for a refused derivation's error:
/// whether each is listed, read-only, and retained by this rank's epoch.
pub(super) fn held(store: &WeightStore, spans: &[Span]) -> String {
    let listing = store
        .client()
        .list("listing a refused derivation's sources");
    let sources: BTreeSet<(Key, Location)> = spans
        .iter()
        .filter_map(|span| match span.source {
            Region::Tensor { key, at: Some(at) } => Some((key, at)),
            _ => None,
        })
        .collect();
    let held: Vec<String> = sources
        .iter()
        .map(|(key, at)| match &listing {
            Ok(listing) => {
                let found = listing
                    .tensors
                    .iter()
                    .find(|tensor| tensor.key == *key && tensor.location == *at);
                match found {
                    Some(tensor) => format!(
                        "{} at {at:?}: {:?}, retained by {:?}",
                        key.hex(),
                        tensor.access,
                        tensor.retainers
                    ),
                    None => format!("{} at {at:?}: not listed", key.hex()),
                }
            }
            Err(error) => format!("{} at {at:?}: {error}", key.hex()),
        })
        .collect();
    held.join("; ")
}

/// Computes the exact peak 16-byte-aligned staging byte capacity required by any single wave of
/// `conversions` under `budget`, so reusable wave staging never over-allocates past actual wave
/// demand.
fn exact_wave_staging_capacity(conversions: &[converted::Converted], budget: u64) -> u64 {
    let mut peak = 0_u64;
    let mut idx = 0_usize;
    while idx < conversions.len() {
        let mut used = 0_u64;
        let start = idx;
        while idx < conversions.len() {
            let aligned = conversions[idx].staging.next_multiple_of(16);
            if idx > start && used.saturating_add(aligned) > budget {
                break;
            }
            used = used.saturating_add(aligned);
            idx += 1;
        }
        peak = peak.max(used);
    }
    peak
}

/// Bound gather-run launcher for one rank's conversion wave.
struct WaveConverter<'a> {
    converter: &'a Converter,
    uploaded_runs: &'a HashMap<usize, DeviceRuns>,
    conversions: &'a [converted::Converted],
    range_start: usize,
    target_mappings: &'a [Arc<crate::storage::allocation::Storage>],
}

impl WaveConverter<'_> {
    /// Launches gather-run conversions on `stream` for every `(conv_idx, blob_offset)` packed
    /// inside `src_lease`, writing into `target_mappings[conv_idx - range_start]`.
    fn launch_packed(
        &self,
        src_lease: &platform::Lease,
        packed_items: &[(usize, u64)],
        stream: &platform::Stream,
    ) -> Result<()> {
        for &(conv_idx, blob_offset) in packed_items {
            let weight = &self.conversions[conv_idx];
            let dst_base = self.target_mappings[conv_idx - self.range_start].lease();
            for part_slice in &weight.slices {
                let src_slice = src_lease.slice(
                    blob_offset + part_slice.staging_offset,
                    weight.staging - part_slice.staging_offset,
                )?;
                let dst_len = part_slice.matrices * part_slice.runs.output() as u64;
                let dst_slice = dst_base.slice(part_slice.output_offset, dst_len)?;
                let dev_runs = self
                    .uploaded_runs
                    .get(&(Arc::as_ptr(&part_slice.runs) as usize))
                    .ok_or_else(|| {
                        Error::Invariant("missing uploaded gather runs for conversion".into())
                    })?;
                self.converter.convert(
                    dev_runs,
                    (&src_slice, &dst_slice),
                    part_slice.matrices,
                    stream,
                )?;
            }
        }
        Ok(())
    }
}

/// Converts every weight in `shared.parts[rank].conversions` (and unpacks any bundled `small_blob`)
/// using:
/// 1. One atomic `AllocateBatch` per GPU for any small-direct pack storages, all conversion target
///    storages, one reusable gather-index scratch storage, and (when every conversion source is
///    local) one reusable `Sharing::Private` wave staging storage;
/// 2. One-time upload of deduplicated single-matrix `weights::Runs` tables into the reusable scratch;
/// 3. Pre-Wave-0 negotiation of reusable staging: if any rank fell back to per-wave derivation,
///    ranks holding an unused reusable staging release it synchronously before Wave 0 allocates;
/// 4. Host-coordinated multi-GB waves (`Request::Submit` into reusable staging, or
///    `Request::Derive` fallback with strictly monotonic budget halving on capacity refusal);
/// 5. Async `gather_runs` launches per wave with one stream sync per wave, and one final
///    `Request::Put` publishing all converted target weights together.
pub(super) fn convert_host_waves(
    (store, here): (&WeightStore, Location),
    (rank, shared): (usize, &host::Plan),
    small_blob: Option<(&SmallBlob, Option<&mut RetainedRecordGuard>)>,
    targets: &[(&WeightKey, Key, storage::manifest::Storage)],
    wave_guard: host::WaveParticipant,
    outcome: &mut Derived,
) -> Result<()> {
    let (small_blob, small_blob_guard) = match small_blob {
        Some((blob, guard)) => (Some(blob), guard),
        None => (None, None),
    };
    let started = std::time::Instant::now();
    let client = store.client();
    let conversions = &shared.parts[rank].conversions;
    let converter = store.converter().ok_or_else(|| {
        Error::Invariant("a conversion was planned on a store that compiles no kernel".into())
    })?;

    // Deduplicate `Arc<weights::Runs>` by pointer identity across slices and layers and compute
    // 256-byte-aligned offsets in one shared index scratch storage.
    let mut unique_runs: Vec<(usize, &Arc<weights::Runs>, u64)> = Vec::new();
    let mut seen_runs: HashMap<usize, usize> = HashMap::new();
    let mut index_bytes = 0_u64;
    for weight in conversions {
        for slice in &weight.slices {
            let ptr = Arc::as_ptr(&slice.runs) as usize;
            if let std::collections::hash_map::Entry::Vacant(entry) = seen_runs.entry(ptr) {
                let offset = index_bytes.next_multiple_of(256);
                let bytes = Converter::index_bytes(&slice.runs);
                entry.insert(unique_runs.len());
                unique_runs.push((ptr, &slice.runs, offset));
                index_bytes = offset + bytes;
            }
        }
    }
    let index_scratch_bytes = index_bytes.max(256);

    let all_local = shared.parts.iter().all(|part| {
        part.conversions.iter().all(|weight| {
            weight.reads.iter().all(|read| {
                matches!(
                    read.source,
                    Region::Tensor {
                        at: Some(Location::Device { .. }),
                        ..
                    }
                )
            })
        })
    });
    let min_staging = conversions
        .iter()
        .map(|weight| weight.staging.next_multiple_of(16))
        .max()
        .unwrap_or(0);

    let gran = store.granularity();
    let small_packs = small_blob.map(|blob| plan_small_packs(blob, gran));
    let small_pack_count = small_packs.as_ref().map_or(0, Vec::len);

    // Pre-allocate small-direct packs + conversion target storages + gather index scratch +
    // reusable wave staging (when all sources are local) in one atomic `AllocateBatch` RPC.
    let alloc_started = std::time::Instant::now();
    let mut base_sizes: Vec<u64> = Vec::with_capacity(small_pack_count + conversions.len() + 2);
    base_sizes.extend(std::iter::repeat_n(gran, small_pack_count));
    for weight in conversions {
        let length = targets[weight.storage as usize].2.layout.bytes;
        base_sizes.push(length.max(1));
    }
    base_sizes.push(index_scratch_bytes);

    let (mut allocated, reusable_cap) = if all_local && min_staging > 0 {
        let mut try_budget = WAVE_STAGING_BUDGET;
        loop {
            let cap = exact_wave_staging_capacity(conversions, try_budget);
            let mut sizes = base_sizes.clone();
            sizes.push(cap);
            let attempt = store.try_allocate_batch(
                "allocating conversion targets, index scratch, and reusable wave staging",
                &sizes,
            );
            let refusal = match attempt {
                Ok(Ok(batch)) => break (batch, Some(cap)),
                Ok(Err(reason)) => {
                    if is_reclaim_terminal_refusal(&reason) {
                        return Err(Error::Unsupported(reason));
                    }
                    reason
                }
                Err(error) if is_resource_refusal(&error) => {
                    let report = crate::error::report(&error);
                    if is_reclaim_terminal_refusal(&report) {
                        return Err(error);
                    }
                    report
                }
                Err(error) => return Err(error),
            };
            let next_budget = (try_budget / 2).max(min_staging);
            if cap > min_staging && next_budget < try_budget {
                tracing::info!(
                    device = %store.device(),
                    previous_cap = cap,
                    next_budget,
                    reason = %refusal,
                    "halving reusable wave staging allocation after capacity refusal"
                );
                try_budget = next_budget;
            } else {
                tracing::info!(
                    device = %store.device(),
                    min_staging,
                    reason = %refusal,
                    "reusable wave staging did not fit alongside targets; falling back to \
                     per-wave derived staging"
                );
                let batch = store.allocate_batch(
                    "allocating conversion target weights and gather index",
                    &base_sizes,
                )?;
                break (batch, None);
            }
        }
    } else {
        let batch = store.allocate_batch(
            "allocating conversion target weights and gather index",
            &base_sizes,
        )?;
        (batch, None)
    };

    let reusable_alloc = reusable_cap.and_then(|cap| allocated.pop().map(|alloc| (alloc, cap)));
    let (index_storage_id, index_record, index_descriptor) = allocated
        .pop()
        .ok_or_else(|| Error::Invariant("batch allocation omitted gather index storage".into()))?;
    let small_allocs: Vec<(u64, StorageRecord, OwnedFd)> =
        allocated.drain(..small_pack_count).collect();
    let mut target_guard = UnpublishedStorages::new(
        store,
        allocated.iter().map(|(id, ..)| *id).collect(),
        Some(index_storage_id),
    );
    let target_allocs: Vec<(StorageRecord, OwnedFd)> = allocated
        .into_iter()
        .map(|(_, record, fd)| (record, fd))
        .collect();

    // Publish and map reusable wave staging once (`Sharing::Private`) before negotiating Wave 0.
    let mut reusable_staging =
        if let Some(((staging_id, staging_record, staging_fd), cap)) = reusable_alloc {
            let mut staging_id_guard = UnpublishedStorages::new(store, vec![staging_id], None);
            let staging_mapping = store.map_writable(&staging_fd, staging_record.bytes as usize)?;
            let gpu = shared.request.target.ranks[rank]
                .gpu
                .ok_or_else(|| Error::Invariant("target rank missing GPU UUID".into()))?;
            let staging_key = temp_key(
                b"hlse/conversion-reusable-staging",
                client.epoch(),
                &gpu,
                &[rank as u64],
            );
            let tensor = byte_tensor(
                staging_key,
                format!("reusable-wave-staging-{}", staging_key.hex()),
                0,
                cap,
                Sharing::Private,
            );
            let ids = staging_id_guard.take_all();
            store.publish_batch(
                "publishing reusable conversion wave staging",
                ids,
                vec![tensor],
            )?;
            Some(ReusableStaging::new(
                store,
                staging_key,
                cap,
                staging_mapping,
            ))
        } else {
            None
        };
    let alloc_seconds = alloc_started.elapsed().as_secs_f64();

    // Unpack any bundled small direct weights now that their pack storages are allocated, freeing
    // `small_blob` before conversion waves start.
    if let (Some(blob), Some(packs)) = (small_blob, small_packs.as_deref()) {
        finish_small_packs(
            store,
            blob,
            small_blob_guard,
            targets,
            packs,
            small_allocs,
            outcome,
        )?;
    }

    // Map the reusable index scratch once and upload every unique `weights::Runs` table once
    // with a single batched stream wait.
    let index_mapping = store.map_writable(&index_descriptor, index_record.bytes as usize)?;
    let mut uploaded_runs: HashMap<usize, DeviceRuns> = HashMap::with_capacity(unique_runs.len());
    {
        let base = index_mapping.lease();
        let mut pending = platform::Event::recording(store.stream());
        for (ptr, runs, offset) in &unique_runs {
            let slice = base.slice(*offset, Converter::index_bytes(runs))?;
            let (device_runs, copy_event) = converter.upload_async(runs, &slice, store.stream())?;
            if let Some(event) = copy_event {
                pending.join(event)?;
            }
            uploaded_runs.insert(*ptr, device_runs);
        }
        pending.wait()?;
    }

    // Negotiate reusable staging across all converting ranks BEFORE Wave 0. If any rank fell back
    // to per-wave derivation, synchronously release unused reusable staging now so Wave 0 never
    // runs with leaked staging VRAM on peer GPUs.
    let reusable_map = shared.waves.negotiate_staging(
        rank,
        reusable_staging
            .as_ref()
            .map(|staging| (staging.key, staging.capacity)),
    )?;
    if reusable_map.is_none()
        && let Some(staging) = reusable_staging.take()
    {
        staging.release(true)?;
    }

    // The designated wave driver retains every local conversion source tensor across all ranks
    // once before Wave 0 and releases copy-only sources once after all waves finish.
    let driver_rank = shared.waves.driver_rank();
    let is_driver = rank == driver_rank;
    let mut retained_sources: BTreeSet<Key> = BTreeSet::new();
    if is_driver {
        let mut all_read: BTreeMap<Location, BTreeSet<Key>> = BTreeMap::new();
        for part in &shared.parts {
            for weight in &part.conversions {
                for source in &weight.reads {
                    if let Region::Tensor { key, at: Some(at) } = source.source {
                        all_read.entry(at).or_default().insert(key);
                    }
                }
            }
        }
        retain_sources(store, &all_read, &mut retained_sources)?;
    }

    let waves_started = std::time::Instant::now();
    // Isolate co-resident weight-conversion kernels inside a dedicated 8-SM background CUDA Green
    // Context (least stream priority, falling back gracefully to a least-priority primary-context
    // stream on older drivers/GPUs) so active serving decode retains full SM priority. Never used
    // for CUDA graph capture.
    let conversion_stream = platform::Stream::with_background_green_context(store.device()).ok();
    let mut converted_bytes = 0_u64;
    let mut wave_count = 0_usize;
    let mut budget = WAVE_STAGING_BUDGET;
    let reusable_mode = reusable_map.is_some();
    let wave_result: Result<()> = (|| {
        let mut cursor = 0_usize;
        let mut wave_seq = 0_usize;
        loop {
            let step = shared.waves.step(rank, wave_seq, cursor, |cursors| {
                if let Some(stagings) = &reusable_map {
                    submit_conversion_wave(store, shared, cursors, stagings)
                } else {
                    derive_conversion_wave(store, shared, cursors, &mut budget)
                }
            })?;
            match step {
                host::WaveStep::AllDone => break,
                host::WaveStep::Run { slice, decision } => {
                    if let Some(slice) = slice {
                        wave_count += 1;

                        // Map this wave's pre-allocated target storages writable.
                        let range = slice.range.clone();
                        let mut target_mappings = Vec::with_capacity(range.len());
                        for idx in range.clone() {
                            let (record, fd) = &target_allocs[idx];
                            target_mappings.push(store.map_writable(fd, record.bytes as usize)?);
                        }

                        if decision.is_reusable() {
                            let staging = reusable_staging.as_ref().ok_or_else(|| {
                                Error::Invariant(
                                    "reusable wave scheduled without rank staging mapping".into(),
                                )
                            })?;
                            let src_lease = staging.lease()?;
                            let stream =
                                conversion_stream.as_ref().unwrap_or_else(|| store.stream());
                            let launcher = WaveConverter {
                                converter,
                                uploaded_runs: &uploaded_runs,
                                conversions,
                                range_start: range.start,
                                target_mappings: &target_mappings,
                            };
                            for (_, packed_items) in &slice.stagings {
                                launcher.launch_packed(&src_lease, packed_items, stream)?;
                            }
                            stream.synchronize()?;
                        } else {
                            struct EndLenderOnDrop<'a>(&'a host::WaveDecision, usize, bool);
                            impl Drop for EndLenderOnDrop<'_> {
                                fn drop(&mut self) {
                                    if self.2 {
                                        self.0.end_lender_retention(self.1);
                                    }
                                }
                            }
                            let mut end_lender = EndLenderOnDrop(&decision, rank, !is_driver);

                            if !is_driver {
                                let staging_keys: Vec<Key> =
                                    slice.stagings.iter().map(|(key, _)| *key).collect();
                                if !staging_keys.is_empty() {
                                    let (found, _) = client.get(
                                        "retaining wave conversion staging",
                                        staging_keys.clone(),
                                        Mode::Read,
                                        vec![here],
                                    )?;
                                    if found.tensors.len() != staging_keys.len() {
                                        return Err(Error::Invalid(format!(
                                            "wave {wave_seq} staging published {} of {} records",
                                            found.tensors.len(),
                                            staging_keys.len()
                                        )));
                                    }
                                    client.record_retained(staging_keys);
                                }
                                decision.end_lender_retention(rank);
                                end_lender.2 = false;
                            }

                            // Launch every conversion slice in the wave asynchronously and sync
                            // once per staging blob; `with_record` releases staging synchronously.
                            let launcher = WaveConverter {
                                converter,
                                uploaded_runs: &uploaded_runs,
                                conversions,
                                range_start: range.start,
                                target_mappings: &target_mappings,
                            };
                            for (staging_key, packed_items) in &slice.stagings {
                                let ran = store.with_record(*staging_key, |src_lease| {
                                    let stream = conversion_stream
                                        .as_ref()
                                        .unwrap_or_else(|| store.stream());
                                    launcher.launch_packed(src_lease, packed_items, stream)?;
                                    stream.synchronize()?;
                                    Ok(())
                                })?;
                                if ran.is_none() {
                                    return Err(Error::Interface(format!(
                                        "wave {wave_seq} staging {} is not retained",
                                        staging_key.hex()
                                    )));
                                }
                            }
                        }

                        for mapping in target_mappings {
                            mapping.release_mapping()?;
                        }
                        cursor = range.end;
                    }
                    wave_seq += 1;
                }
            }
        }

        // Publish every converted target weight in one single `Request::Put`.
        let storage_ids = target_guard.take_all();
        let mut all_tensors = Vec::with_capacity(conversions.len());
        for (slot, weight) in conversions.iter().enumerate() {
            let (_, record_key, storage) = &targets[weight.storage as usize];
            let length = storage.layout.bytes;
            let mut tensor = byte_tensor(
                *record_key,
                format!("weight-{}", record_key.hex()),
                0,
                length,
                Sharing::Shared,
            );
            tensor.storage = slot as u32;
            all_tensors.push(tensor);
            converted_bytes += length;
        }
        store.publish_batch(
            "publishing converted rank weights",
            storage_ids,
            all_tensors,
        )?;
        outcome.derived += conversions.len();
        outcome.bytes += converted_bytes;
        store.note_derived(converted_bytes);
        Ok(())
    })();

    // Release reusable wave staging, uploaded index sub-leases, and index scratch before exit.
    let staging_released = match reusable_staging {
        Some(staging) => staging.release(wave_result.is_ok()),
        None => Ok(()),
    };
    drop(uploaded_runs);
    let index_unmapped = match &wave_result {
        Ok(()) => index_mapping.release_mapping(),
        Err(_) => {
            drop(index_mapping);
            Ok(())
        }
    };
    let index_freed = match target_guard.take_extra() {
        Some(id) => store.free_storages(vec![id]),
        None => Ok(()),
    };

    // Release driver's copy-only conversion source retentions even on error.
    let sources_ended = if is_driver && !retained_sources.is_empty() {
        let copy_only: BTreeSet<Key> = retained_sources
            .into_iter()
            .filter(|key| !store.maps(*key))
            .collect();
        client.end_retention(
            &copy_only,
            "releasing the sources of the host's conversion waves",
        )
    } else {
        Ok(())
    };

    wave_result?;
    wave_guard.finish();
    staging_released?;
    index_unmapped?;
    index_freed?;
    sources_ended?;

    let wave_seconds = waves_started.elapsed().as_secs_f64();
    let total_seconds = started.elapsed().as_secs_f64();
    tracing::info!(
        device = %store.device(),
        conversions = conversions.len(),
        unique_run_shapes = unique_runs.len(),
        index_scratch_bytes,
        reusable_staging = reusable_mode,
        green_ctx_sms = conversion_stream
            .as_ref()
            .and_then(platform::Stream::green_context_sms),
        waves = wave_count,
        bytes = converted_bytes,
        alloc_seconds,
        wave_seconds,
        conversion_seconds = total_seconds,
        effective_gbps = if total_seconds > 0.0 {
            converted_bytes as f64 / total_seconds / 1e9
        } else {
            0.0
        },
        "converted the rank's weights in host-coordinated waves"
    );
    Ok(())
}

/// Copies one host-wide conversion wave directly into each participating rank's pre-allocated,
/// already-mapped `Sharing::Private` reusable staging tensor via one `Request::Submit`,
/// avoiding per-wave VMM allocation, export/import, mapping, publication, and release.
fn submit_conversion_wave(
    store: &WeightStore,
    shared: &host::Plan,
    cursors: &BTreeMap<usize, usize>,
    reusable_stagings: &BTreeMap<usize, (Key, u64)>,
) -> Result<Option<host::WaveDecision>> {
    let any_remaining = cursors
        .iter()
        .any(|(&r, &c)| c < shared.parts[r].conversions.len());
    if !any_remaining {
        return Ok(None);
    }

    let mut wave_spans: Vec<Span> = Vec::new();
    let mut slices: BTreeMap<usize, host::WaveRankSlice> = BTreeMap::new();

    for (&r, &start) in cursors {
        let convs = &shared.parts[r].conversions;
        if start >= convs.len() {
            continue;
        }
        let &(staging_key, capacity) = reusable_stagings
            .get(&r)
            .ok_or_else(|| Error::Invariant("missing reusable staging entry for rank".into()))?;
        let gpu = shared.request.target.ranks[r]
            .gpu
            .ok_or_else(|| Error::Invariant("target rank missing GPU UUID".into()))?;
        let here = Location::Device { gpu };

        let mut end = start;
        let mut blob_cursor = 0_u64;
        let mut packed_items: Vec<(usize, u64)> = Vec::new();
        while end < convs.len() {
            let aligned = convs[end].staging.next_multiple_of(16);
            if end > start && blob_cursor.saturating_add(aligned) > capacity {
                break;
            }
            if blob_cursor.saturating_add(aligned) > capacity {
                return Err(Error::Invariant(format!(
                    "conversion {end} staging ({aligned} bytes) exceeds reusable staging capacity \
                     ({capacity} bytes)"
                )));
            }
            let blob_offset = blob_cursor;
            for read in &convs[end].reads {
                wave_spans.push(Span {
                    source: read.source.clone(),
                    source_offset: read.offset,
                    destination: Region::Tensor {
                        key: staging_key,
                        at: Some(here),
                    },
                    destination_offset: blob_offset + read.at,
                    bytes: read.bytes,
                    rows: 1,
                    source_pitch: read.bytes,
                    destination_pitch: read.bytes,
                });
            }
            packed_items.push((end, blob_offset));
            blob_cursor += aligned;
            end += 1;
        }

        slices.insert(
            r,
            host::WaveRankSlice {
                range: start..end,
                stagings: vec![(staging_key, packed_items)],
            },
        );
    }

    store
        .copy_spans(
            "copying host conversion wave into reusable staging",
            wave_spans,
        )
        .map_err(|error| {
            Error::Invalid(format!(
                "copying conversion wave into reusable staging: {}",
                crate::error::report(&error)
            ))
        })?;

    Ok(Some(host::WaveDecision::reusable(slices)))
}

/// Builds and derives one host-wide conversion staging wave covering all converting ranks that
/// still have remaining conversions (`cursors[r] < parts[r].conversions.len()`), packing each
/// GPU's 16-byte-aligned conversions into a single contiguous staging blob and scheduling all
/// spans across GPUs in permutation `Rounds`. Automatically halves `budget` strictly monotonically
/// on quota or resource refusal whenever any rank in the wave holds more than one conversion.
fn derive_conversion_wave(
    store: &WeightStore,
    shared: &host::Plan,
    cursors: &BTreeMap<usize, usize>,
    budget: &mut u64,
) -> Result<Option<host::WaveDecision>> {
    let any_remaining = cursors
        .iter()
        .any(|(&r, &c)| c < shared.parts[r].conversions.len());
    if !any_remaining {
        return Ok(None);
    }

    let client = store.client();
    let epoch = client.epoch();
    let driver_rank = shared.waves.driver_rank();

    loop {
        let mut wave_tensors: Vec<(Location, TensorRecord)> = Vec::new();
        let mut wave_spans: Vec<Span> = Vec::new();
        let mut slices: BTreeMap<usize, host::WaveRankSlice> = BTreeMap::new();
        let mut can_halve = false;

        for (&r, &start) in cursors {
            let convs = &shared.parts[r].conversions;
            if start >= convs.len() {
                continue;
            }
            let gpu = shared.request.target.ranks[r]
                .gpu
                .ok_or_else(|| Error::Invariant("target rank missing GPU UUID".into()))?;
            let here = Location::Device { gpu };

            // Always advance by at least 1 conversion; pack more while total staging <= budget.
            let mut end = start;
            let mut staged = 0_u64;
            while end < convs.len() {
                let next_bytes = convs[end].staging;
                if end > start && staged.saturating_add(next_bytes) > *budget {
                    break;
                }
                staged = staged.saturating_add(next_bytes);
                end += 1;
            }
            if end - start > 1 {
                can_halve = true;
            }

            // Pack all gapless 16-byte-aligned conversions into one contiguous blob per GPU so
            // TransferServer creates/imports one multi-GB staging storage per GPU per wave.
            let mut packed_items: Vec<(usize, u64)> = Vec::new();
            let mut blob_cursor = 0_u64;
            let mut standalone: Vec<usize> = Vec::new();
            for (conv_idx, weight) in convs.iter().enumerate().take(end).skip(start) {
                if weight.staging > 0 && weight.staging.is_multiple_of(16) {
                    packed_items.push((conv_idx, blob_cursor));
                    blob_cursor += weight.staging;
                } else {
                    standalone.push(conv_idx);
                }
            }

            let mut rank_stagings: Vec<(Key, Vec<(usize, u64)>)> = Vec::new();
            if !packed_items.is_empty() {
                let blob_key = temp_key(
                    b"hlse/conversion-wave-staging",
                    epoch,
                    &gpu,
                    &[r as u64, start as u64, end as u64],
                );
                for &(conv_idx, blob_offset) in &packed_items {
                    for read in &convs[conv_idx].reads {
                        wave_spans.push(Span {
                            source: read.source.clone(),
                            source_offset: read.offset,
                            destination: Region::Tensor {
                                key: blob_key,
                                at: Some(here),
                            },
                            destination_offset: blob_offset + read.at,
                            bytes: read.bytes,
                            rows: 1,
                            source_pitch: read.bytes,
                            destination_pitch: read.bytes,
                        });
                    }
                }
                wave_tensors.push((
                    here,
                    byte_tensor(
                        blob_key,
                        format!("wave-staging-{}", blob_key.hex()),
                        0,
                        blob_cursor,
                        Sharing::Shared,
                    ),
                ));
                rank_stagings.push((blob_key, packed_items));
            }

            for conv_idx in standalone {
                let weight = &convs[conv_idx];
                let key = temp_key(
                    b"hlse/conversion-staging",
                    epoch,
                    &gpu,
                    &[r as u64, conv_idx as u64],
                );
                for read in &weight.reads {
                    wave_spans.push(Span {
                        source: read.source.clone(),
                        source_offset: read.offset,
                        destination: Region::Tensor {
                            key,
                            at: Some(here),
                        },
                        destination_offset: read.at,
                        bytes: read.bytes,
                        rows: 1,
                        source_pitch: read.bytes,
                        destination_pitch: read.bytes,
                    });
                }
                wave_tensors.push((
                    here,
                    byte_tensor(
                        key,
                        format!("staging-{}", key.hex()),
                        0,
                        weight.staging,
                        Sharing::Shared,
                    ),
                ));
                rank_stagings.push((key, vec![(conv_idx, 0)]));
            }

            slices.insert(
                r,
                host::WaveRankSlice {
                    range: start..end,
                    stagings: rank_stagings,
                },
            );
        }

        let (ordered_spans, rounds) = storage::manifest::schedule_spans(
            wave_spans,
            &shared.request.links,
            &shared.request.ends,
        );
        let attempt = store.try_derive_within_room(
            "deriving host conversion wave staging",
            wave_tensors.clone(),
            (ordered_spans.clone(), rounds),
        );
        let refusal = match attempt {
            Ok(Ok(_)) => {
                for (at, tensor) in &wave_tensors {
                    client.record_retained_at([tensor.key], *at);
                }
                return Ok(Some(host::WaveDecision::derived(
                    Arc::clone(client),
                    driver_rank,
                    slices,
                )));
            }
            Ok(Err(reason)) => {
                if is_reclaim_terminal_refusal(&reason) {
                    return Err(Error::Invalid(format!(
                        "deriving conversion wave staging ({} tensors): {}; sources: {}",
                        wave_tensors.len(),
                        reason,
                        held(store, &ordered_spans)
                    )));
                }
                reason
            }
            Err(error) if is_resource_refusal(&error) => {
                let report = crate::error::report(&error);
                if is_reclaim_terminal_refusal(&report) {
                    return Err(Error::Invalid(format!(
                        "deriving conversion wave staging ({} tensors): {}; sources: {}",
                        wave_tensors.len(),
                        report,
                        held(store, &ordered_spans)
                    )));
                }
                report
            }
            Err(error) => {
                return Err(Error::Invalid(format!(
                    "deriving conversion wave staging ({} tensors): {}; sources: {}",
                    wave_tensors.len(),
                    crate::error::report(&error),
                    held(store, &ordered_spans)
                )));
            }
        };
        let next_budget = *budget / 2;
        if can_halve && next_budget > 0 {
            tracing::info!(
                previous_budget = *budget,
                next_budget,
                reason = %refusal,
                "halving conversion wave staging budget after capacity refusal"
            );
            *budget = next_budget;
        } else {
            return Err(Error::Invalid(format!(
                "deriving conversion wave staging ({} tensors): {}; sources: {}",
                wave_tensors.len(),
                refusal,
                held(store, &ordered_spans)
            )));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::is_reclaim_terminal_refusal;

    #[test]
    fn reclaim_deadline_and_cancellation_stop_staging_halving_while_capacity_refusals_retry() {
        assert!(is_reclaim_terminal_refusal(
            "allocating batch of 52 storages (40 GiB) (reclaim deadline expired or update cancelled)"
        ));
        assert!(is_reclaim_terminal_refusal(
            "deriving 4 tensors (update cancelled)"
        ));
        assert!(!is_reclaim_terminal_refusal(
            "allocating batch of 52 storages (40 GiB) (all reclaimable epochs exhausted)"
        ));
        assert!(!is_reclaim_terminal_refusal(
            "device memory exceeded on GPU 0"
        ));
    }
}
