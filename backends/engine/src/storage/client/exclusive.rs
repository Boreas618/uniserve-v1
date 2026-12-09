//! [`ExclusiveStorage`] implementation over [`StorageClient`] for cache planes and segmented
//! VMM-backed buffer pool regions.

use std::collections::{BTreeMap, BTreeSet};
use std::os::fd::OwnedFd;
use std::sync::{Arc, Weak};

use platform::{DeviceId, Protection};
use service::lock;
use storage::protocol::Sharing;
use storage::{Key, Location, Mode, Scope, StorageRecord};

use super::{StorageClient, byte_tensor};
use crate::error::{Error, Result};
use crate::storage::allocation::Storage;
use crate::storage::exclusive::{ExclusiveConfig, ExclusiveStorage, SegmentedConfig};

/// The storages of a cache's planes are the memory of a buffer pool region: they are taken
/// with `Mode::Standby`, which maps them without making the rank their writer and shoots no
/// other process down, so every epoch that names the region maps them (writable, as the rank
/// maps them itself) at once; the buffer pool, not a writer, keeps their blocks apart. The rank
/// is recorded as a standby of each, so a new claim of the deployment fences it.
impl ExclusiveStorage for StorageClient {
    fn exclusive(&self, configs: &[ExclusiveConfig<'_>]) -> Result<Vec<(Arc<Storage>, bool)>> {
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
                            descriptor,
                            record.bytes as usize,
                            config.device,
                            true,
                        )?,
                        Location::Device { .. } => Storage::map_device(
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
        if let Ok(usage) = self.usage_raw(vec![gpu]) {
            let quota = self.of_deployment(gpu, usage.quotas);
            if let Some(limit) = quota.limit {
                let free = limit.saturating_sub(quota.usage());
                let deficit = bytes.saturating_sub(free);
                if deficit > 0 {
                    let _ = self.inner.transport.request_reclaim(gpu, deficit);
                }
            }
        }
        Ok(())
    }

    fn segmented(&self, config: &SegmentedConfig<'_>) -> Result<(Arc<Storage>, Vec<bool>)> {
        let mut results = self.segmented_many(std::slice::from_ref(config))?;
        results
            .pop()
            .ok_or_else(|| Error::Invariant("segmented_many returned no storage".into()))
    }

    fn segmented_many(
        &self,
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

        // Phase 2: reserve VA ranges (`DualMapping` when `config.dual`, `SegmentedMapping`
        // otherwise) and import existing VMM segments in parallel across planes.
        let t_import = std::time::Instant::now();
        let reserve = |config: &SegmentedConfig<'_>| -> Result<Arc<Storage>> {
            if config.dual {
                Storage::dual_segmented(config.device, &config.dual_segments(), config.access)
            } else {
                Storage::segmented(config.device, &config.lengths(), config.access)
            }
        };
        let imported: Vec<(Arc<Storage>, Vec<bool>)> = if configs.len() == 1 {
            let config = &configs[0];
            let item = fetched
                .pop()
                .ok_or_else(|| Error::Invariant("segmented_many fetched no plane".into()))?;
            let keys = item.keys;
            let storage = reserve(config)?;
            let mapped = import_found(&storage, &keys, item.found)?;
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
                    handles.push(scope.spawn(move || -> Result<(Arc<Storage>, Vec<bool>)> {
                        let storage = reserve(config)?;
                        let mapped = import_found(&storage, keys, found)?;
                        Ok((storage, mapped))
                    }));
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
                    missing.push((plane_idx, part_idx, *key));
                } else if config.dual {
                    storage.create_segment_local_pooled(part_idx, self.inner.epoch, part.length)?;
                } else {
                    storage.create_segment(part_idx)?;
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
            for &(plane_idx, part_idx, _) in &missing {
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
        self.create_and_publish_segments(&plane_refs, &missing)?;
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
        let mut registrations: Vec<PendingSegmentRegistration> = Vec::new();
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
                        registrations.push(PendingSegmentRegistration {
                            storage: Arc::clone(&storage),
                            index,
                            key: *key,
                            gpu,
                            bytes: part_len,
                        });
                    }
                }
                out.push((storage, created));
            }
        }
        for reg in registrations {
            reg.storage.register_segment_buffer(
                &self.inner.buffers,
                reg.index,
                reg.key,
                reg.gpu,
                reg.bytes,
            );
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
        config: &SegmentedConfig<'_>,
        storage: &Storage,
        segments: &[usize],
    ) -> Result<()> {
        self.release_many(&[(config, storage)], segments)
    }

    fn release_segments_with_keys(
        &self,
        config: &SegmentedConfig<'_>,
        storage: &Storage,
        segments: &[usize],
        key_parts: &[usize],
    ) -> Result<()> {
        if segments.is_empty() && key_parts.is_empty() {
            return Ok(());
        }
        let unmapped = std::time::Instant::now();
        if !segments.is_empty() {
            // `Storage::release_segments` detaches every retiring segment from
            // `DeviceBufferRegistry` and drains all active in-process `LocalCopy` leases BEFORE
            // executing `cuMemUnmap`.
            storage.release_segments(segments)?;
        }
        let unmapping = unmapped.elapsed();

        let gpu = self.gpu(config.device)?;
        let began = std::time::Instant::now();
        let mut given = BTreeSet::new();
        {
            let mut local = lock(&self.inner.local);
            for &index in key_parts {
                let Some(part) = config.parts.get(index) else {
                    continue;
                };
                if !part.is_retained() {
                    continue;
                }
                let key = self.part_key(config.name, part, &gpu)?;
                local.taken.remove(&key);
                given.insert(key);
            }
        }
        let locked = began.elapsed();

        let retaining = std::time::Instant::now();
        let released = self.release_keys(&given, "giving back segments");
        tracing::info!(
            segments = segments.len(),
            parked_keys = key_parts.len(),
            planes = 1usize,
            lock_ms = locked.as_millis() as u64,
            unmap_ms = unmapping.as_millis() as u64,
            retain_ms = retaining.elapsed().as_millis() as u64,
            "the stages of a give-back of segments"
        );
        released
    }

    fn release_many(
        &self,
        releases: &[(&SegmentedConfig<'_>, &Storage)],
        segments: &[usize],
    ) -> Result<()> {
        if releases.is_empty() || segments.is_empty() {
            return Ok(());
        }
        let mut unmapping = std::time::Duration::ZERO;
        for &(_, storage) in releases {
            let unmapped = std::time::Instant::now();
            // Detaches segment registrations and drains active `LocalCopy` leases BEFORE unmap.
            storage.release_segments(segments)?;
            unmapping += unmapped.elapsed();
        }

        let mut gpus = Vec::with_capacity(releases.len());
        for &(config, _) in releases {
            gpus.push(self.gpu(config.device)?);
        }

        let began = std::time::Instant::now();
        let mut given = BTreeSet::new();
        {
            let mut local = lock(&self.inner.local);
            for (&(config, _), gpu) in releases.iter().zip(gpus) {
                for &index in segments {
                    let part = &config.parts[index];
                    if !part.is_retained() {
                        continue;
                    }
                    let key = self.part_key(config.name, part, &gpu)?;
                    local.taken.remove(&key);
                    given.insert(key);
                }
            }
        }
        let locked = began.elapsed();

        let retaining = std::time::Instant::now();
        let released = self.release_keys(&given, "giving back segments");
        tracing::info!(
            segments = segments.len(),
            planes = releases.len(),
            lock_ms = locked.as_millis() as u64,
            unmap_ms = unmapping.as_millis() as u64,
            retain_ms = retaining.elapsed().as_millis() as u64,
            "the stages of a give-back of segments"
        );
        released
    }

    fn restore_segments(
        &self,
        config: &SegmentedConfig<'_>,
        storage: &Storage,
        segments: &[usize],
    ) -> Result<()> {
        self.restore_many(&[(config, storage)], segments)
    }

    fn restore_many(
        &self,
        restores: &[(&SegmentedConfig<'_>, &Storage)],
        segments: &[usize],
    ) -> Result<()> {
        if restores.is_empty() || segments.is_empty() {
            return Ok(());
        }
        let mut created_local: Vec<(&Storage, Vec<usize>)> = Vec::new();
        let local_result: Result<()> = (|| {
            for &(config, storage) in restores {
                let mut local_parts = Vec::new();
                for &part_idx in segments {
                    let part = &config.parts[part_idx];
                    if part.kind == platform::SegmentKind::Guard || part.is_retained() {
                        continue;
                    }
                    if config.dual {
                        storage.create_segment_local_pooled(
                            part_idx,
                            self.inner.epoch,
                            part.length,
                        )?;
                    } else {
                        storage.create_segment(part_idx)?;
                    }
                    local_parts.push(part_idx);
                }
                if !local_parts.is_empty() {
                    created_local.push((storage, local_parts));
                }
            }
            Ok(())
        })();
        if let Err(error) = local_result {
            for (storage, parts) in created_local {
                let _ = storage.release_segments(&parts);
            }
            return Err(error);
        }

        let retained_result: Result<()> = (|| {
            let mut gpus = Vec::with_capacity(restores.len());
            let mut requests = Vec::with_capacity(restores.len() * segments.len());
            let mut keys = Vec::with_capacity(restores.len() * segments.len());
            for (plane_idx, &(config, _)) in restores.iter().enumerate() {
                let gpu = self.gpu(config.device)?;
                gpus.push(gpu);
                for &part_idx in segments {
                    let part = &config.parts[part_idx];
                    if part.kind == platform::SegmentKind::Guard || !part.is_retained() {
                        continue;
                    }
                    let key = self.part_key(config.name, part, &gpu)?;
                    requests.push((plane_idx, part_idx, key));
                    keys.push(key);
                }
            }
            self.create_and_publish_segments(restores, &requests)?;

            let mut registrations: Vec<PendingSegmentRegistration> =
                Vec::with_capacity(requests.len());
            {
                let mut local = lock(&self.inner.local);
                for &(plane_idx, part_idx, key) in &requests {
                    let (config, storage) = restores[plane_idx];
                    let gpu = gpus[plane_idx];
                    if let Some(arc_storage) = local
                        .storages
                        .get(&storage.address())
                        .and_then(Weak::upgrade)
                    {
                        let part_len = config.parts[part_idx].length as u64;
                        registrations.push(PendingSegmentRegistration {
                            storage: arc_storage,
                            index: part_idx,
                            key,
                            gpu,
                            bytes: part_len,
                        });
                    }
                }
                local.taken.extend(keys.iter().copied());
                local.retained.extend(keys);
            }
            for reg in registrations {
                reg.storage.register_segment_buffer(
                    &self.inner.buffers,
                    reg.index,
                    reg.key,
                    reg.gpu,
                    reg.bytes,
                );
            }
            Ok(())
        })();
        if let Err(error) = retained_result {
            for (storage, parts) in created_local {
                let _ = storage.release_segments(&parts);
            }
            return Err(error);
        }
        Ok(())
    }

    fn import_existing_segments(
        &self,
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
            if let Err(error) = storage.import_segments(&refs) {
                let drop_keys: BTreeSet<Key> = kept_keys.into_iter().chain(skipped_keys).collect();
                let _ = self.release_keys(&drop_keys, "undoing failed shared import");
                return Err(error);
            }
        }
        let mut registrations: Vec<PendingSegmentRegistration> = Vec::with_capacity(imports.len());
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
                        registrations.push(PendingSegmentRegistration {
                            storage: Arc::clone(&arc_storage),
                            index: part_idx,
                            key: *key,
                            gpu,
                            bytes: part_len,
                        });
                    }
                }
            }
            local.taken.extend(kept_keys.iter().copied());
            local.retained.extend(kept_keys);
        }
        for reg in registrations {
            reg.storage.register_segment_buffer(
                &self.inner.buffers,
                reg.index,
                reg.key,
                reg.gpu,
                reg.bytes,
            );
        }
        if !skipped_keys.is_empty() {
            let _ = self.release_keys(&skipped_keys, "releasing non-contiguous shared segments");
        }
        Ok(mapped_count)
    }
}

/// Segment registration deferred until `StorageClient::inner.local` is unlocked so lock ordering
/// stays strictly acyclic (`local` never calls into `Storage::mapping` or `DeviceBufferRegistry`).
struct PendingSegmentRegistration {
    storage: Arc<Storage>,
    index: usize,
    key: Key,
    gpu: [u8; 16],
    bytes: u64,
}

/// Maps into `storage`, a segmented storage whose retained part `index` is named by
/// `keys[index]`, every part `found` holds the descriptor of, all at once
/// (`Storage::import_segments`), and returns which parts were mapped.
///
/// # Errors
///
/// What the device refuses of a mapping.
fn import_found(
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
    storage.import_segments(&lent)?;

    let mut imported = vec![false; keys.len()];
    for (index, _) in &imports {
        imported[*index] = true;
    }
    Ok(imported)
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
