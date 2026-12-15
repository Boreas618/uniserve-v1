//! [`ExclusiveStorage`] implementation over [`StorageClient`] for cache planes and segmented
//! VMM-backed buffer pool regions.

use std::collections::{BTreeMap, BTreeSet};
use std::os::fd::OwnedFd;
use std::sync::{Arc, Weak};

use platform::{Background, DeviceId, PendingRelease, Protection, StreamFence};
use service::lock;
use storage::protocol::Sharing;
use storage::{Key, Location, Mode, Scope, StorageRecord};

use super::{StorageClient, byte_tensor, storage_error};
use crate::error::{Error, Result};
use crate::storage::allocation::{Storage, await_returned};
use crate::storage::exclusive::{ExclusiveConfig, ExclusiveStorage, SegmentedConfig};

/// The storages of a cache's planes are the memory of a buffer pool region: they are taken
/// with `Mode::Standby`, which maps them without making the rank their writer and shoots no
/// other process down, so every epoch that names the region maps them (writable, as the rank
/// maps them itself) at once; the buffer pool, not a writer, keeps their blocks apart. The rank
/// is recorded as a standby of each, so a new claim of the deployment fences it.
impl ExclusiveStorage for StorageClient {
    fn exclusive(
        &self,
        background: &Background,
        configs: &[ExclusiveConfig<'_>],
    ) -> Result<Vec<(Arc<Storage>, bool)>> {
        let mut keyed = Vec::with_capacity(configs.len());
        for config in configs {
            let gpu = self.gpu(config.device)?;
            keyed.push((self.exclusive_key(config, &gpu)?, gpu));
        }
        let keys: Vec<Key> = keyed.iter().map(|(key, _)| *key).collect();

        let (got, descriptors) =
            self.get("taking exclusive storages", keys, Mode::Standby, Vec::new())?;
        if !got.missing.is_empty() {
            let taking = got.tensors.iter().map(|tensor| tensor.key).collect();
            self.release_untaken(&taking, None)?;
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
        let mut newly_recorded = Vec::with_capacity(configs.len());
        for (config, (key, gpu)) in configs.iter().zip(&keyed) {
            let (storage, created) = match found.remove(key) {
                Some((record, descriptor)) => {
                    let storage = match record.location {
                        Location::Host { .. } => Storage::map_host(
                            background,
                            descriptor,
                            record.bytes as usize,
                            config.device,
                            true,
                        )?,
                        Location::Device { .. } => Storage::map_device(
                            background,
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
                    let (storage_id, record, descriptor) = self.allocate(
                        "creating an exclusive storage",
                        Location::Device { gpu: *gpu },
                        config.bytes as u64,
                        None,
                    )?;
                    let storage = Storage::map_device(
                        background,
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

                    self.put(
                        "publishing an exclusive storage",
                        vec![storage_id],
                        vec![tensor],
                    )?;
                    (storage, true)
                }
            };

            newly_recorded.push(*key);
            taken.push((storage, created));
        }

        {
            let mut local = lock(&self.inner.local);
            local.taken.extend(newly_recorded.iter().copied());
            local.retained.extend(newly_recorded);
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

    fn pre_reclaim(&self, device: DeviceId, bytes: u64) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        let gpu = self.gpu(device)?;
        let usage = self
            .usage_raw(vec![gpu])
            .map_err(|error| storage_error("reading GPU usage before reclaim", error))?;
        let quota = self.of_deployment(gpu, usage.quotas);
        if let Some(limit) = quota.limit {
            let free = limit.saturating_sub(quota.usage());
            let deficit = bytes.saturating_sub(free);
            if deficit > 0 {
                self.inner
                    .transport
                    .request_reclaim(gpu, deficit)
                    .map_err(|error| storage_error("requesting reclaim room", error))?;
            }
        }
        Ok(())
    }

    fn segmented(
        &self,
        background: &Background,
        config: &SegmentedConfig<'_>,
    ) -> Result<(Arc<Storage>, Vec<bool>)> {
        let mut results = self.segmented_many(background, std::slice::from_ref(config))?;
        results
            .pop()
            .ok_or_else(|| Error::Invariant("segmented_many returned no storage".into()))
    }

    fn segmented_many(
        &self,
        background: &Background,
        configs: &[SegmentedConfig<'_>],
    ) -> Result<Vec<(Arc<Storage>, Vec<bool>)>> {
        if configs.is_empty() {
            return Ok(Vec::new());
        }

        // Phase 1: fetch descriptors for all retained planes/parts from the Storage Server.
        let t_fetch = std::time::Instant::now();
        struct Fetched {
            keys: Vec<Option<Key>>,
            found: BTreeMap<Key, OwnedFd>,
        }
        let mut fetched = Vec::with_capacity(configs.len());
        let mut total_found = 0usize;
        for config in configs {
            let gpu = self.gpu(config.device)?;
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
            let (got, descriptors) = self.take_parts(config, &keys)?;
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
        let fetch_ms = t_fetch.elapsed().as_millis() as u64;

        // Phase 2: reserve `DualMapping` VA ranges and import existing VMM segments in parallel
        // across planes.
        let t_import = std::time::Instant::now();
        // The reservation runs on each plane's own thread, which hands its own capability.
        let reserve =
            |background: &Background, config: &SegmentedConfig<'_>| -> Result<Arc<Storage>> {
                Storage::segmented(
                    background,
                    config.device,
                    &config.segments(),
                    config.access,
                    self.runtime().cloned(),
                    self.cancel().cloned(),
                )
            };
        let imported: Vec<(Arc<Storage>, Vec<bool>)> = if configs.len() == 1 {
            let config = &configs[0];
            let item = fetched
                .pop()
                .ok_or_else(|| Error::Invariant("segmented_many fetched no plane".into()))?;
            let keys = item.keys;
            let storage = reserve(background, config)?;
            let mapped = import_found(background, &storage, &keys, item.found)?;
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
                    // Each plane maps its parts on a thread of its own, with a capability admitted
                    // as the caller's is.
                    let handle = background
                        .spawn_scoped(
                            std::thread::Builder::new().name("plane-import".into()),
                            scope,
                            move |background| -> Result<(Arc<Storage>, Vec<bool>)> {
                                let storage = reserve(background, config)?;
                                let mapped = import_found(background, &storage, keys, found)?;
                                Ok((storage, mapped))
                            },
                        )
                        .map_err(|error| {
                            Error::Invariant(format!("starting a plane import thread: {error}"))
                        })?;
                    handles.push(handle);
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

        // Phase 3: allocate any missing process-local parts, then allocate, map, and publish all
        // missing retained parts in one atomic `put` (zero lock held across RPCs or VMM calls).
        let t_create = std::time::Instant::now();
        let mut created_flags: Vec<Vec<bool>> = Vec::with_capacity(configs.len());
        let mut missing = Vec::new();
        for (plane_idx, ((config, item), (storage, mapped))) in
            configs.iter().zip(&fetched).zip(&imported).enumerate()
        {
            let mut flags = vec![false; item.keys.len()];
            for (part_idx, key) in item.keys.iter().enumerate() {
                let part = &config.parts[part_idx];
                if mapped[part_idx]
                    || !part.create
                    || part.kind == platform::SegmentKind::Guard
                    || (part.segment.epoch != self.inner.epoch && key.is_some())
                {
                    continue;
                }
                if let Some(key) = key {
                    missing.push((plane_idx, part_idx, part_idx, *key));
                } else {
                    storage.create_segment_local_pooled(
                        background,
                        part_idx,
                        self.inner.epoch,
                        part.length,
                    )?;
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
        if missing.len() > 1 {
            let mut by_gpu: BTreeMap<[u8; 16], u64> = BTreeMap::new();
            for &(plane_idx, part_idx, _, _) in &missing {
                let gpu = self.gpu(configs[plane_idx].device)?;
                let bytes = configs[plane_idx].parts[part_idx].length as u64;
                let entry = by_gpu.entry(gpu).or_insert(0);
                *entry = entry.saturating_add(bytes);
            }
            let gpus: Vec<[u8; 16]> = by_gpu.keys().copied().collect();
            if let Ok(usage) = self.usage_raw(gpus) {
                for (gpu, batch_bytes) in by_gpu {
                    let quota = self.of_deployment(gpu, usage.quotas.clone());
                    if let Some(limit) = quota.limit {
                        let free = limit.saturating_sub(quota.usage());
                        let deficit = batch_bytes.saturating_sub(free);
                        if deficit > 0 {
                            let _ = self.inner.transport.request_reclaim(gpu, deficit);
                        }
                    }
                }
            }
        }
        self.create_and_publish_segments(background, &plane_refs, &missing)?;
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

        let mut gpus_by_plane = Vec::with_capacity(configs.len());
        for config in configs {
            gpus_by_plane.push(self.gpu(config.device)?);
        }

        let mut out = Vec::with_capacity(configs.len());
        let mut registrations = Vec::new();
        {
            let mut local = lock(&self.inner.local);
            for (((config, item), ((storage, _), created)), gpu) in configs
                .iter()
                .zip(fetched)
                .zip(imported.into_iter().zip(created_flags))
                .zip(gpus_by_plane)
            {
                local
                    .storages
                    .insert(storage.address(), Arc::downgrade(&storage));
                for (index, key) in item.keys.iter().enumerate() {
                    let part = &config.parts[index];
                    let part_len = part.length as u64;
                    if let Some(key) = key
                        && storage.segment_mapped(index)?
                    {
                        local.taken.insert(*key);
                        local.retained.insert(*key);
                        registrations.push((Arc::clone(&storage), index, *key, gpu, part_len));
                    }
                }
                out.push((storage, created));
            }
        }
        for (storage, index, key, gpu, bytes) in registrations {
            storage.register_segment_buffer(&self.inner.buffers, index, key, gpu, bytes);
        }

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

    fn release_segments(
        &self,
        background: &Background,
        config: &SegmentedConfig<'_>,
        storage: &Storage,
        segments: &[usize],
        fence: &StreamFence,
    ) -> Result<()> {
        self.release_many(background, &[(config, storage)], segments, fence)
    }

    fn release_segments_with_keys(
        &self,
        background: &Background,
        config: &SegmentedConfig<'_>,
        storage: &Storage,
        segments: &[usize],
        key_parts: &[usize],
        fence: &StreamFence,
    ) -> Result<()> {
        if segments.is_empty() && key_parts.is_empty() {
            return Ok(());
        }
        let gpu = self.gpu(config.device)?;
        let mut given = BTreeSet::new();
        for &index in key_parts {
            let Some(part) = config.parts.get(index) else {
                continue;
            };
            if !part.is_retained() {
                continue;
            }
            given.insert(self.part_key(config.name, part, &gpu)?);
        }

        let unmapped = std::time::Instant::now();
        let pending_keys = if segments.is_empty() {
            PendingRelease::ready(given)
        } else {
            // `Storage::prepare_unmap` verifies `fence`, detaches every retiring segment from
            // `DeviceBufferRegistry`, and drains all active in-process `LocalCopy` leases BEFORE
            // `Storage::release_segments` executes `cuMemUnmap`.
            let permit = storage.prepare_unmap(segments.to_vec(), true, fence)?;
            storage
                .release_segments(background, permit)?
                .with_payload(given)
        };
        let unmapping = unmapped.elapsed();

        // The Storage Server frees a part once its last retention ends and admits the requests
        // waiting for those bytes: `PendingRelease<BTreeSet<Key>>` withholds `given` at compile
        // time until `cuMemRelease` completes on `cuda-reclaim` and private accounting flushes.
        let releasing = std::time::Instant::now();
        let given = await_returned(background, pending_keys)?;
        let release_ms = releasing.elapsed().as_millis() as u64;

        let retaining = std::time::Instant::now();
        // Release Storage Server retentions BEFORE forgetting keys in `local.taken` so a failed
        // unretain RPC never orphans retained segments in the local ledger.
        self.release_keys(&given, "giving back segments")?;
        let retain_ms = retaining.elapsed().as_millis() as u64;

        let began = std::time::Instant::now();
        {
            let mut local = lock(&self.inner.local);
            for key in &given {
                local.taken.remove(key);
            }
        }
        let locked = began.elapsed();

        tracing::info!(
            segments = segments.len(),
            parked_keys = key_parts.len(),
            planes = 1usize,
            lock_ms = locked.as_millis() as u64,
            unmap_ms = unmapping.as_millis() as u64,
            release_ms,
            retain_ms,
            "the stages of a give-back of segments"
        );
        Ok(())
    }

    fn detach_segments_with_keys(
        &self,
        _background: &Background,
        config: &SegmentedConfig<'_>,
        storage: &Arc<Storage>,
        (segments, key_parts): (&[usize], &[usize]),
        parked_returned: Option<PendingRelease<usize>>,
        fence: &StreamFence,
    ) -> Result<crate::storage::exclusive::PendingKeyRelease> {
        if segments.is_empty() && key_parts.is_empty() && parked_returned.is_none() {
            return Ok(crate::storage::exclusive::PendingKeyRelease::ready());
        }
        let gpu = self.gpu(config.device)?;
        let mut given = BTreeSet::new();
        for &index in key_parts {
            let Some(part) = config.parts.get(index) else {
                continue;
            };
            if !part.is_retained() {
                continue;
            }
            given.insert(self.part_key(config.name, part, &gpu)?);
        }
        let detached = if segments.is_empty() {
            None
        } else {
            let permit = storage.prepare_unmap(segments.to_vec(), true, fence)?;
            Some(storage.detach_release_segments(permit)?)
        };
        let guard = super::InFlightReleaseGuard::enter(self);
        let client = self.clone();
        let seg_count = segments.len();
        let parked_key_count = key_parts.len();
        Ok(crate::storage::exclusive::PendingKeyRelease::deferred(
            move |background| {
                let _guard = guard;
                let unmapped = std::time::Instant::now();
                let pending_keys = match detached {
                    Some(detached) => detached
                        .execute_and_release(background)?
                        .with_payload(given),
                    None => PendingRelease::ready(given),
                };
                let unmapping = unmapped.elapsed();

                let releasing = std::time::Instant::now();
                if let Some(parked_returned) = parked_returned {
                    let _ = await_returned(background, parked_returned)?;
                }
                let given = await_returned(background, pending_keys)?;
                let release_ms = releasing.elapsed().as_millis() as u64;

                let retaining = std::time::Instant::now();
                client.release_keys(&given, "giving back segments")?;
                let retain_ms = retaining.elapsed().as_millis() as u64;

                let began = std::time::Instant::now();
                {
                    let mut local = lock(&client.inner.local);
                    for key in &given {
                        local.taken.remove(key);
                    }
                }
                let locked = began.elapsed();

                tracing::info!(
                    segments = seg_count,
                    parked_keys = parked_key_count,
                    planes = 1usize,
                    lock_ms = locked.as_millis() as u64,
                    unmap_ms = unmapping.as_millis() as u64,
                    release_ms,
                    retain_ms,
                    "the stages of a give-back of segments"
                );
                Ok(())
            },
        ))
    }

    fn release_many(
        &self,
        background: &Background,
        releases: &[(&SegmentedConfig<'_>, &Storage)],
        segments: &[usize],
        fence: &StreamFence,
    ) -> Result<()> {
        if releases.is_empty() || segments.is_empty() {
            return Ok(());
        }
        let mut gpus = Vec::with_capacity(releases.len());
        for &(config, _) in releases {
            gpus.push(self.gpu(config.device)?);
        }
        let mut given = BTreeSet::new();
        for (&(config, _), gpu) in releases.iter().zip(&gpus) {
            for &index in segments {
                let part = &config.parts[index];
                if !part.is_retained() {
                    continue;
                }
                given.insert(self.part_key(config.name, part, gpu)?);
            }
        }

        let mut unmapping = std::time::Duration::ZERO;
        let mut returned = Vec::with_capacity(releases.len());
        for &(_, storage) in releases {
            let unmapped = std::time::Instant::now();
            // Detaches segment registrations and drains active `LocalCopy` leases BEFORE unmap.
            let permit = storage.prepare_unmap(segments.to_vec(), true, fence)?;
            returned.push(storage.release_segments(background, permit)?);
            unmapping += unmapped.elapsed();
        }

        // As in `release_segments_with_keys`: `PendingRelease::combine` withholds `given` until
        // every plane's `cuMemRelease` has completed on `cuda-reclaim`.
        let releasing = std::time::Instant::now();
        let given = await_returned(background, PendingRelease::combine(returned, given))?;
        let release_ms = releasing.elapsed().as_millis() as u64;

        let retaining = std::time::Instant::now();
        self.release_keys(&given, "giving back segments")?;
        let retain_ms = retaining.elapsed().as_millis() as u64;

        let began = std::time::Instant::now();
        {
            let mut local = lock(&self.inner.local);
            for key in &given {
                local.taken.remove(key);
            }
        }
        let locked = began.elapsed();

        tracing::info!(
            segments = segments.len(),
            planes = releases.len(),
            lock_ms = locked.as_millis() as u64,
            unmap_ms = unmapping.as_millis() as u64,
            release_ms,
            retain_ms,
            "the stages of a give-back of segments"
        );
        Ok(())
    }

    fn restore_segments_at(
        &self,
        background: &Background,
        config: &SegmentedConfig<'_>,
        storage: &Storage,
        pairs: &[(usize, usize)],
    ) -> Result<()> {
        self.restore_many_at(background, &[(config, storage)], pairs)
    }

    fn restore_many(
        &self,
        background: &Background,
        restores: &[(&SegmentedConfig<'_>, &Storage)],
        segments: &[usize],
    ) -> Result<()> {
        let pairs: Vec<(usize, usize)> = segments.iter().map(|&idx| (idx, idx)).collect();
        self.restore_many_at(background, restores, &pairs)
    }
    fn import_existing_segments(
        &self,
        background: &Background,
        config: &SegmentedConfig<'_>,
        storage: &Storage,
        segments: &[usize],
    ) -> Result<usize> {
        if segments.is_empty() {
            return Ok(0);
        }
        let gpu = self.gpu(config.device)?;
        let mut wanted_keys: Vec<(usize, Key)> = Vec::with_capacity(segments.len());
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
        self.wait_in_flight_releases();
        let (got, descriptors) = self.get(
            "importing shared cache segments",
            keys,
            Mode::Standby,
            Vec::new(),
        )?;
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

        // Keep only the contiguous leading prefix so mapped segments never contain a gap.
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
            if let Err(error) = storage.import_segments(background, &refs) {
                let drop_keys: BTreeSet<Key> = kept_keys.into_iter().chain(skipped_keys).collect();
                let _ = self.release_keys(&drop_keys, "undoing failed shared import");
                return Err(error);
            }
        }
        let mut registrations = Vec::with_capacity(imports.len());
        {
            let mut local = lock(&self.inner.local);
            let arc_storage = local
                .storages
                .get(&storage.address())
                .and_then(Weak::upgrade);
            if let Some(arc_storage) = arc_storage {
                for &(part_idx, _) in &imports {
                    if let Some((_, key)) = wanted_keys.iter().find(|(idx, _)| *idx == part_idx) {
                        let part_len = config.parts[part_idx].length as u64;
                        registrations.push((
                            Arc::clone(&arc_storage),
                            part_idx,
                            *key,
                            gpu,
                            part_len,
                        ));
                    }
                }
            }
            local.taken.extend(kept_keys.iter().copied());
            local.retained.extend(kept_keys);
        }
        for (storage, index, key, gpu, bytes) in registrations {
            storage.register_segment_buffer(&self.inner.buffers, index, key, gpu, bytes);
        }
        if !skipped_keys.is_empty() {
            let _ = self.release_keys(&skipped_keys, "releasing non-contiguous shared segments");
        }
        Ok(mapped_count)
    }
}

impl StorageClient {
    fn restore_many_at(
        &self,
        background: &Background,
        restores: &[(&SegmentedConfig<'_>, &Storage)],
        pairs: &[(usize, usize)],
    ) -> Result<()> {
        if restores.is_empty() || pairs.is_empty() {
            return Ok(());
        }

        // Validate retained segment epochs and intra-batch ordinal uniqueness before allocating
        // any local segments or touching CUDA so fresh `Allocate`/`Put` calls can never publish
        // under a predecessor epoch or duplicate an ordinal (`ExclusivePutExists` / `Repeated`).
        for &(config, _) in restores {
            let mut batch_ordinals = BTreeSet::new();
            for &(part_idx, _) in pairs {
                let part = config.parts.get(part_idx).ok_or_else(|| {
                    Error::Invariant(format!(
                        "restore_many for {} referenced out-of-bounds part {part_idx} (parts={})",
                        config.name,
                        config.parts.len()
                    ))
                })?;
                if part.kind == platform::SegmentKind::Guard || !part.is_retained() {
                    continue;
                }
                if part.segment.epoch != self.inner.epoch {
                    return Err(Error::Invariant(format!(
                        "refusing to publish fresh segment {} (part {part_idx}, ordinal {}) \
                         under foreign epoch {} from epoch {}",
                        config.name, part.segment.ordinal, part.segment.epoch, self.inner.epoch
                    )));
                }
                if !batch_ordinals.insert((part.column, part.segment.ordinal)) {
                    return Err(Error::Invariant(format!(
                        "refusing to publish duplicate segment {}#{} / ordinal {} (part \
                         {part_idx}) within one restore batch in epoch {}",
                        config.name, part.column, part.segment.ordinal, self.inner.epoch
                    )));
                }
            }
        }

        let mut local_txn = restore_local_segments_with(
            restores,
            pairs,
            |storage, vmm_slot, length| {
                storage.create_segment_local_pooled(background, vmm_slot, self.inner.epoch, length)
            },
            |storage, vmm_slots| {
                if let Some(device) = storage.device() {
                    let unexposed = StreamFence::unexposed(device);
                    if let Ok(permit) = storage.prepare_unmap(vmm_slots, true, &unexposed)
                        && let Ok(pending) = storage.release_segments(background, permit)
                    {
                        pending.into_detached();
                    }
                }
            },
        )?;

        let mut gpus = Vec::with_capacity(restores.len());
        let mut requests = Vec::with_capacity(restores.len() * pairs.len());
        let mut keys = Vec::with_capacity(restores.len() * pairs.len());
        for (plane_idx, &(config, _)) in restores.iter().enumerate() {
            let gpu = self.gpu(config.device)?;
            gpus.push(gpu);
            for &(part_idx, vmm_slot) in pairs {
                let part = &config.parts[part_idx];
                if part.kind == platform::SegmentKind::Guard || !part.is_retained() {
                    continue;
                }
                let key = self.part_key(config.name, part, &gpu)?;
                requests.push((plane_idx, part_idx, vmm_slot, key));
                keys.push(key);
            }
        }
        if !requests.is_empty() {
            self.wait_in_flight_releases();
            // After all deferred releases finish, `local.taken` holds the exact set of exclusive
            // keys still retained by this rank; refuse any collision before issuing `Allocate`/`Put`
            // so Storage Server never sees an invalid `ExclusivePutExists`.
            let local = lock(&self.inner.local);
            for &(plane_idx, part_idx, _, key) in &requests {
                if local.taken.contains(&key) {
                    let (config, _) = restores[plane_idx];
                    let part = &config.parts[part_idx];
                    return Err(Error::Invariant(format!(
                        "refusing to publish already-retained segment {}#{}/{} (part {part_idx}, \
                         epoch {})",
                        config.name, part.column, part.segment.ordinal, part.segment.epoch
                    )));
                }
            }
        }
        self.create_and_publish_segments(background, restores, &requests)?;

        let mut registrations = Vec::with_capacity(requests.len());
        {
            let mut local = lock(&self.inner.local);
            for &(plane_idx, part_idx, vmm_slot, key) in &requests {
                let (config, storage) = restores[plane_idx];
                let gpu = gpus[plane_idx];
                if let Some(arc_storage) = local
                    .storages
                    .get(&storage.address())
                    .and_then(Weak::upgrade)
                {
                    let part_len = config.parts[part_idx].length as u64;
                    registrations.push((arc_storage, vmm_slot, key, gpu, part_len));
                }
            }
            local.taken.extend(keys.iter().copied());
            local.retained.extend(keys);
        }
        local_txn.committed = true;
        for (storage, vmm_slot, key, gpu, bytes) in registrations {
            storage.register_segment_buffer(&self.inner.buffers, vmm_slot, key, gpu, bytes);
        }
        Ok(())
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
    background: &Background,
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
    storage.import_segments(background, &lent)?;

    let mut imported = vec![false; keys.len()];
    for (index, _) in &imports {
        imported[*index] = true;
    }
    Ok(imported)
}

/// RAII transaction tracking non-retained local device segments created across one or more planes
/// in `restore_many`; dropping uncommitted rolls back every segment created so far, including
/// prefix segments `0..k` created before a mid-plane failure on segment `k`.
struct LocalSegmentsTxn<'a, S, FRelease: FnMut(&'a S, Vec<usize>)> {
    created: Vec<(&'a S, Vec<usize>)>,
    release: FRelease,
    committed: bool,
}

impl<'a, S, FRelease: FnMut(&'a S, Vec<usize>)> Drop for LocalSegmentsTxn<'a, S, FRelease> {
    fn drop(&mut self) {
        if self.committed {
            return;
        }
        for (storage, parts) in self.created.drain(..) {
            if !parts.is_empty() {
                (self.release)(storage, parts);
            }
        }
    }
}

/// Allocates non-retained local segments for `restores` at `segments`, recording each created
/// segment index into [`LocalSegmentsTxn`] immediately so any mid-plane failure rolls back every
/// already-created segment in `0..k`.
fn restore_local_segments_with<'a, S, FCreate, FRelease>(
    restores: &[(&SegmentedConfig<'_>, &'a S)],
    pairs: &[(usize, usize)],
    mut create: FCreate,
    release: FRelease,
) -> Result<LocalSegmentsTxn<'a, S, FRelease>>
where
    FCreate: FnMut(&'a S, usize, usize) -> Result<()>,
    FRelease: FnMut(&'a S, Vec<usize>),
{
    let mut local_txn = LocalSegmentsTxn {
        created: Vec::with_capacity(restores.len()),
        release,
        committed: false,
    };
    for &(config, storage) in restores {
        let entry_idx = local_txn.created.len();
        local_txn.created.push((storage, Vec::new()));
        for &(part_idx, vmm_slot) in pairs {
            let part = &config.parts[part_idx];
            if part.kind == platform::SegmentKind::Guard || part.is_retained() {
                continue;
            }
            create(storage, vmm_slot, part.length)?;
            local_txn.created[entry_idx].1.push(vmm_slot);
        }
    }
    Ok(local_txn)
}

/// Bytes of exclusive tensors on `gpu` retained exclusively by `(scope, epoch)` that this rank
/// has not yet taken.
///
/// Uses each tensor's own byte span (`shape` product for `uint8` byte tensors) rather than
/// `tensor.storage_bytes`, because packed KV segments place multiple exclusive tensors inside one
/// shared physical VMM allocation; summing `storage_bytes` across them would overcount by the
/// number of parts per segment.
pub(super) fn untaken_device_bytes(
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

#[cfg(test)]
mod tests {
    use std::cell::RefCell;

    use platform::{DeviceId, SegmentKind};

    use super::restore_local_segments_with;
    use crate::error::Error;
    use crate::storage::exclusive::{CacheSegment, SegmentPart, SegmentedConfig};

    fn local_parts(count: usize) -> Vec<SegmentPart> {
        (0..count)
            .map(|i| SegmentPart {
                length: 2 << 20,
                column: 3,
                segment: CacheSegment {
                    epoch: 1,
                    ordinal: i as u32,
                    units: 16,
                },
                create: true,
                kind: SegmentKind::ReadWrite,
                local: true,
            })
            .collect()
    }

    /// Verifies `#2212` P0-4: when `restore_local_segments_with` fails mid-plane at segment
    /// `k > 0` (e.g. `Quota` during `try_grow_private_rw`), RAII `LocalSegmentsTxn::drop`
    /// immediately releases prefix segments `0..k` (and every earlier plane's created segments) so
    /// subsequent single-segment retry never hits `"segment N is mapped already"`.
    #[test]
    fn local_segments_txn_rolls_back_mid_plane_prefix_on_failure() {
        let parts0 = local_parts(4);
        let parts1 = local_parts(4);
        let cfg0 = SegmentedConfig {
            name: "plane0",
            device: DeviceId(0),
            parts: &parts0,
            access: &[],
            spares: &[],
        };
        let cfg1 = SegmentedConfig {
            name: "plane1",
            device: DeviceId(0),
            parts: &parts1,
            access: &[],
            spares: &[],
        };
        let plane0 = 0usize;
        let plane1 = 1usize;

        // Case 1: single-plane mid-loop failure at index 2 rolls back [0, 1].
        let released: RefCell<Vec<(usize, Vec<usize>)>> = RefCell::new(Vec::new());
        let err = restore_local_segments_with(
            &[(&cfg0, &plane0)],
            &[(0, 0), (1, 1), (2, 2), (3, 3)],
            |_, idx, _| {
                if idx == 2 {
                    Err(Error::State("simulated quota exhausted at seg 2"))
                } else {
                    Ok(())
                }
            },
            |&plane, parts| released.borrow_mut().push((plane, parts)),
        )
        .err()
        .expect("segment 2 failure must abort restore");
        assert!(err.to_string().contains("simulated quota exhausted"));
        assert_eq!(*released.borrow(), vec![(0, vec![0, 1])]);

        // Case 2: two-plane mid-loop failure on plane 1 index 1 rolls back plane 0 [0, 1, 2]
        // AND plane 1 [0].
        let released: RefCell<Vec<(usize, Vec<usize>)>> = RefCell::new(Vec::new());
        let err = restore_local_segments_with(
            &[(&cfg0, &plane0), (&cfg1, &plane1)],
            &[(0, 0), (1, 1), (2, 2)],
            |&plane, idx, _| {
                if plane == 1 && idx == 1 {
                    Err(Error::State("simulated quota exhausted on plane 1 seg 1"))
                } else {
                    Ok(())
                }
            },
            |&plane, parts| released.borrow_mut().push((plane, parts)),
        )
        .err()
        .expect("plane 1 seg 1 failure must abort restore");
        assert!(err.to_string().contains("plane 1 seg 1"));
        assert_eq!(*released.borrow(), vec![(0, vec![0, 1, 2]), (1, vec![0])]);

        // Case 3: committed transaction releases nothing on drop.
        let released: RefCell<Vec<(usize, Vec<usize>)>> = RefCell::new(Vec::new());
        {
            let mut txn = restore_local_segments_with(
                &[(&cfg0, &plane0)],
                &[(0, 0), (1, 1)],
                |_, _, _| Ok(()),
                |&plane, parts| released.borrow_mut().push((plane, parts)),
            )
            .expect("all segments succeed");
            txn.committed = true;
        }
        assert!(released.borrow().is_empty());
    }
}
