//! KV data-plane page moves, recurrent-state restores, host-tier mapping, temporary switch-time
//! host offload attachment, and device-host block transfers.

use std::sync::Arc;

use platform::{CopyBatch, DeviceId, Event, Lease, Pending, ReadWrite, SmCopyBatch, Stream};
use storage::runtime::Page;

use super::KvStorage;
use super::host::{HostCache, MappedTemporaryHost};
use super::host_pages::{self, HostParts};
use super::layout;
use super::per_page::push_matching_moves;
use crate::error::{Error, Result};
use crate::storage::client::StorageClient;

impl KvStorage {
    /// Copies each page of `moves` to its new place, `(from, to)` across the arena's sub-region(s),
    /// with the per-page state of every page in an appended class's block, on `stream` (using the
    /// shared batched SM copy kernel in protected mode, never `cuMemcpyBatchAsync_v2`).
    ///
    /// Enforces the uncommitted-trial isolation barrier: while [`Self::begin_trial`] is active,
    /// any cross-subregion move publishing into `ImmutableArena` is refused before any GPU work is
    /// issued.
    pub fn move_pages(
        &mut self,
        moves: &[(Page, Page)],
        stream: Option<&Stream>,
    ) -> Result<Option<Event<Pending>>> {
        let (arena_rw, arena_ro) = self.region_ids();
        let trial_active = self.publisher.is_trial_active();
        let mut translated = Vec::with_capacity(moves.len());
        for (from, to) in moves {
            if from.bytes != to.bytes {
                return Err(Error::Invalid(format!(
                    "a move of {} bytes from byte {} to {} bytes at byte {}",
                    from.bytes, from.offset, to.bytes, to.offset
                )));
            }
            let dst_is_ro = self.arena.is_dual() && arena_ro == Some(to.arena);
            if trial_active && dst_is_ro && arena_ro != Some(from.arena) {
                return Err(Error::State(
                    "trial blocks must stay in MutableArena and never publish to ImmutableArena \
                     before generation::commit",
                ));
            }
            let from_off = self.arena.translate_page(from, arena_rw, arena_ro)?;
            let to_off = self.arena.translate_page(to, arena_rw, arena_ro)?;
            translated.push((from_off, to_off, from.bytes, dst_is_ro));
        }
        let Some(stream) = stream else {
            return Ok(None);
        };
        self.reclaim_work()?;

        // The memory trace states each move as a read of its source and a write of its target
        // on the batch's stream.
        for (from, to) in moves {
            platform::trace::try_issue(
                stream.raw(),
                self.traced_arena(from),
                (false, false),
                true,
                0,
            )?;
            platform::trace::try_issue(stream.raw(), self.traced_arena(to), (true, true), true, 0)?;
        }

        if self.publisher.copier_mut().is_some() {
            let mut batch = SmCopyBatch::new();
            for &(from_off, to_off, bytes, dst_is_ro) in &translated {
                let src = self.arena.range(from_off, bytes)?;
                if dst_is_ro {
                    batch.push(self.arena.write_lease_at(to_off, bytes)?, src)?;
                } else {
                    batch.push(self.arena.range(to_off, bytes)?, src)?;
                }
                push_matching_moves(
                    &self.config.layout,
                    &self.per_page,
                    None,
                    (from_off, to_off, bytes),
                    |meta, target, source, count| {
                        meta.push_sm_move_range(&mut batch, target, source, count)
                    },
                )?;
            }
            if let Some(copier) = self.publisher.copier_mut() {
                return Ok(Some(copier.submit(&batch, stream)?.record()?));
            }
        }

        let mut batch = CopyBatch::new();
        for &(from_off, to_off, bytes, dst_is_ro) in &translated {
            let src = self.arena.range(from_off, bytes)?;
            if dst_is_ro {
                batch.push(self.arena.write_lease_at(to_off, bytes)?, src)?;
            } else {
                batch.push(self.arena.range(to_off, bytes)?, src)?;
            }
            push_matching_moves(
                &self.config.layout,
                &self.per_page,
                None,
                (from_off, to_off, bytes),
                |meta, target, source, count| {
                    meta.push_move_range(&mut batch, target, source, count)
                },
            )?;
        }
        Ok(Some(batch.submit(stream)?.record()?))
    }

    /// Issues `restores`, a batch's state restores, each the pages of a checkpoint (which may live
    /// in `ImmutableArena` or `MutableArena`) and the live pages of the request that continues
    /// from it (in `MutableArena` / main arena), field by field.
    pub(crate) fn copy_states(
        &mut self,
        restores: &[(Vec<Page>, Vec<Page>)],
        stream: Option<&Stream>,
    ) -> Result<()> {
        let (arena_rw, arena_ro) = self.region_ids();
        let mut pairs = Vec::new();
        for (from, to) in restores {
            if from.len() != to.len() {
                return Err(Error::Invalid(format!(
                    "a restore of {} pages into {}",
                    from.len(),
                    to.len()
                )));
            }
            for (source, target) in from.iter().zip(to) {
                if source.bytes != target.bytes {
                    return Err(Error::Invalid(format!(
                        "a restore of {} bytes into {} bytes",
                        source.bytes, target.bytes
                    )));
                }
                let src_off = self.arena.translate_page(source, arena_rw, arena_ro)?;
                let dst_off = self.arena.translate_page(target, arena_rw, arena_ro)?;
                if src_off == dst_off {
                    return Err(Error::Invalid(format!(
                        "a restore of the page at unified byte {src_off} into itself"
                    )));
                }
                let dst_is_ro = self.arena.is_dual() && arena_ro == Some(target.arena);
                pairs.push((*source, *target, src_off, dst_off, dst_is_ro));
            }
        }
        let Some(stream) = stream else {
            return Ok(());
        };

        for (source, target, _, _, _) in &pairs {
            platform::trace::try_issue(
                stream.raw(),
                self.traced_arena(source),
                (false, false),
                false,
                0,
            )?;
            platform::trace::try_issue(
                stream.raw(),
                self.traced_arena(target),
                (true, true),
                false,
                0,
            )?;
        }
        if self.publisher.copier_mut().is_some() {
            let mut batch = SmCopyBatch::new();
            for (source, _, src_off, dst_off, dst_is_ro) in pairs {
                let src = self.arena.range(src_off, source.bytes)?;
                if dst_is_ro {
                    batch.push(self.arena.write_lease_at(dst_off, source.bytes)?, src)?;
                } else {
                    batch.push(self.arena.range(dst_off, source.bytes)?, src)?;
                }
            }
            if let Some(copier) = self.publisher.copier_mut() {
                let issued = copier.submit(&batch, stream)?;
                self.retain_work(issued)?;
                return Ok(());
            }
            return Err(Error::State(
                "publisher SmCopier missing during copy_states",
            ));
        }
        let mut batch = CopyBatch::new();
        for (source, _, src_off, dst_off, dst_is_ro) in pairs {
            let src = self.arena.range(src_off, source.bytes)?;
            if dst_is_ro {
                batch.push(self.arena.write_lease_at(dst_off, source.bytes)?, src)?;
            } else {
                batch.push(self.arena.range(dst_off, source.bytes)?, src)?;
            }
        }
        let issued = batch.submit(stream)?;
        self.retain_work(issued)?;
        Ok(())
    }

    /// Takes the rank's part `part` of each class's host region (`regions`, by class: the
    /// region's name and the bytes of the rank's part of a unit, `None` for a class with no host
    /// copy) from the process's mappings `mapped`, which map a part through `client` when no
    /// rank of the process mapped it before; the copies run on `stream`.
    ///
    /// # Errors
    ///
    /// An arena that holds no device, the server's refusal of a part, or a part the process
    /// mapped with other bytes of a unit.
    pub(crate) fn map_host_parts(
        &mut self,
        (mapped, client): (&HostParts, &StorageClient),
        (regions, part): (&[Option<(&str, u64)>], u32),
        stream: Stream,
    ) -> Result<()> {
        let device = self.arena.device_id().ok_or(Error::State(
            "the arena holds no device to copy host pages with",
        ))?;
        let mut host = HostCache::map((mapped, client), device, (regions, part), stream)?;
        if let Some(stated) = &self.regions {
            host.numbered(&stated.host);
        }
        self.host = Some(host);
        Ok(())
    }

    /// Returns `(device, needs_host_stream)` so the caller can map temporary switch-time host
    /// parts and construct a host copy stream outside `KvStorage`'s mutex.
    pub(crate) fn temporary_host_attach_info(&self) -> Option<(DeviceId, bool)> {
        self.arena
            .device_id()
            .map(|device| (device, self.host.is_none()))
    }

    /// Whether temporary switch-time host region `region_number` is already installed in this
    /// rank's host tier (pure prefix growth needs only `HostPart::register_through` and can skip
    /// re-locking `KvStorage` and re-submitting `worker.attach_host_regions`).
    pub(crate) fn has_temporary_host_region(&self, region_number: u8) -> bool {
        self.host
            .as_ref()
            .is_some_and(|host| host.has_temporary_region(region_number))
    }

    /// Installs already-mapped temporary switch-time host parts into this rank's host tier
    /// without performing any I/O or CUDA registration while holding the cache mutex.
    pub(crate) fn install_temporary_host_parts(
        &mut self,
        mapped: Vec<MappedTemporaryHost>,
        stream: Option<Stream>,
    ) -> Result<()> {
        let Some(device) = self.arena.device_id() else {
            return Ok(());
        };
        let classes = self.config.layout.classes.len();
        let host = match &mut self.host {
            Some(host) => host,
            None => {
                let stream = match stream {
                    Some(stream) => stream,
                    None => Stream::with_least_priority(device)?,
                };
                self.host.insert(HostCache::empty(classes, stream))
            }
        };
        let numbers: Vec<(u8, u8)> = mapped
            .iter()
            .map(|entry| (entry.class, entry.region))
            .collect();
        host.install_temporary(mapped);
        if let Some(regions) = &mut self.regions {
            for (class, region_number) in numbers {
                if let Some(slot) = regions.host.get_mut(usize::from(class)) {
                    *slot = Some(region_number);
                }
            }
        }
        Ok(())
    }

    /// Detaches temporary switch-time host regions named in `names` (or all temporary regions when
    /// empty) from this rank's lookup tables and clears their region numbers from
    /// [`CacheRegions::host`], returning `(detached_region_numbers, removed_names, dropped_parts)`
    /// so the caller removes those regions from `PageTable` and releases pinned host mappings
    /// (`cuMemHostUnregister`) AFTER dropping the cache mutex.
    pub(crate) fn detach_temporary_host_parts(
        &mut self,
        names: &[String],
    ) -> (Vec<u8>, Vec<String>, Vec<Arc<host_pages::HostPart>>) {
        let Some(host) = &mut self.host else {
            return (Vec::new(), Vec::new(), Vec::new());
        };
        let (detached, removed_names, dropped_parts) = host.detach_temporary(names);
        if let Some(regions) = &mut self.regions {
            for slot in &mut regions.host {
                if slot.is_some_and(|num| detached.contains(&num)) {
                    *slot = None;
                }
            }
        }
        if host.is_empty() {
            self.host = None;
        }
        (detached, removed_names, dropped_parts)
    }

    /// Issues `copies`, each from a page to a page of as many bytes, between the arena's region
    /// and the host tier or inside the region, on the host tier's copy stream (or `stream` for
    /// copies inside the arena), and returns the copies behind their points, which the batch's
    /// end waits for. A copy writes
    /// only its destination, which no table entry names until the copy is reported done, and
    /// reads a source the buffer pool holds until then: nothing orders it against the forwards of
    /// the batch.
    ///
    /// # Errors
    ///
    /// An arena whose regions are not stated; a copy between regions that are no memory of the
    /// arena, or of pages of other bytes; a host copy on an arena that maps no host tier, or of an
    /// arena that stores a field in E4M3, whose scales a page's bytes do not carry; a stream
    /// stated for an arena that holds no device, or the reverse; the driver's refusal.
    pub(crate) fn copy(
        &mut self,
        copies: &[(Page, Page)],
        stream: Option<&Stream>,
    ) -> Result<Vec<Event<Pending>>> {
        if copies.is_empty() {
            return Ok(Vec::new());
        }
        if self.arena.device_id().is_some() != stream.is_some() {
            return Err(Error::Invalid(
                "an arena's copies are issued on a stream exactly when it is on a device".into(),
            ));
        }
        let regions = self.regions.as_ref().ok_or(Error::State(
            "the regions of the arena's memory are not stated: no copy names its pages",
        ))?;
        let arena_rw = u32::from(regions.arena);
        let arena_ro = regions.arena_ro.map(u32::from);
        let is_device = |arena: u32| arena == arena_rw || arena_ro == Some(arena);
        let region_is_scaled = |arena: u32| -> bool {
            let Ok(region_num) = u8::try_from(arena) else {
                return false;
            };
            regions
                .host
                .iter()
                .enumerate()
                .filter(|(_, host_region)| **host_region == Some(region_num))
                .any(|(class, _)| {
                    matches!(
                        self.config.layout.classes.get(class),
                        Some(layout::Class::Appended(appended))
                            if appended.parts.iter().any(layout::Part::scaled)
                    )
                })
        };

        enum CopyDst {
            Lease(Lease),
            Write(Lease<ReadWrite>),
        }

        // Every copy as `(destination, source, inside the arena)`.
        let mut issued = Vec::with_capacity(copies.len());
        for (from, to) in copies {
            if from.bytes != to.bytes {
                return Err(Error::Invalid(format!(
                    "a copy of {} bytes into {}",
                    from.bytes, to.bytes
                )));
            }
            let place_src = |page: &Page| -> Result<Lease> {
                if is_device(page.arena) {
                    let unified = self.arena.translate_page(page, Some(arena_rw), arena_ro)?;
                    return self.arena.range(unified, page.bytes);
                }
                if region_is_scaled(page.arena) {
                    return Err(Error::Unsupported(format!(
                        "a host copy of region {} whose class stores a field in E4M3, whose \
                         scales a page's bytes do not carry",
                        page.arena
                    )));
                }
                let host = self.host.as_ref().ok_or(Error::State(
                    "the arena maps no host tier to copy host pages through",
                ))?;
                host.address(page)
            };
            let place_dst = |page: &Page| -> Result<CopyDst> {
                if self.arena.is_dual() && arena_ro == Some(page.arena) {
                    let unified = self.arena.translate_page(page, Some(arena_rw), arena_ro)?;
                    return Ok(CopyDst::Write(
                        self.arena.write_lease_at(unified, page.bytes)?,
                    ));
                }
                Ok(CopyDst::Lease(place_src(page)?))
            };
            let inside = is_device(from.arena) && is_device(to.arena);
            issued.push((place_dst(to)?, place_src(from)?, inside));
        }
        let Some(stream) = stream else {
            return Ok(Vec::new());
        };

        let copy_stream = match &self.host {
            Some(host) => host.stream(),
            None => stream,
        };
        let mut events = Vec::with_capacity(2);
        for (inside, on) in [(true, stream), (false, copy_stream)] {
            // Copies inside the arena join device storage; the others have a page of the host
            // tier, page-locked, at one end, which their leases state.
            let mut batch = CopyBatch::new();
            for (to, from, held) in &issued {
                if *held == inside {
                    match to {
                        CopyDst::Lease(dst) => batch.push(dst.clone(), from.clone())?,
                        CopyDst::Write(dst) => batch.push(dst.clone(), from.clone())?,
                    }
                }
            }
            if batch.is_empty() {
                continue;
            }
            for (from, to) in copies {
                if (is_device(from.arena) && is_device(to.arena)) == inside {
                    platform::trace::try_issue(
                        on.raw(),
                        self.traced_page(from),
                        (false, false),
                        false,
                        0,
                    )?;
                    platform::trace::try_issue(
                        on.raw(),
                        self.traced_page(to),
                        (true, true),
                        false,
                        0,
                    )?;
                }
            }
            let result = (|| -> Result<Event<Pending>> {
                // The host tier's copy stream is timed by events around each issue
                // (`profiling::copies`): CUPTI records no batch of copies.
                let timed = (!inside).then(crate::profiling::copies::take_pair);
                if let Some((started, _)) = &timed {
                    started.record(on)?;
                }
                // The destinations are written by these copies alone until they are reported.
                let submitted = batch.submit(on)?;
                if let Some((started, ended)) = timed {
                    ended.record(on)?;
                    crate::profiling::copies::record(started, ended);
                }
                Ok(submitted.record()?)
            })();
            match result {
                Ok(copied) => events.push(copied),
                Err(error) => {
                    // The copies issued before the failure end before it is reported.
                    for copied in events {
                        let _ = copied.wait();
                    }
                    return Err(error);
                }
            }
        }
        Ok(events)
    }
}
