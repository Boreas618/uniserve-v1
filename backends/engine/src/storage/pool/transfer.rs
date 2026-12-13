//! KV data-plane page moves, recurrent-state restores, host-tier mapping, and device-host block
//! transfers.

use std::sync::{Arc, Mutex};

use platform::{
    Background, CopyBatch, CudaEvent, Event, EventFlags, Lease, Pending, Pitched, PitchedBatch,
    ReadWrite, SmCopyBatch, Stream,
};
use service::lock;
use storage::runtime::Page;

use super::host::{HostCache, HostRegionConfig};
use super::host_pages::HostParts;
use super::layout;
use super::per_page::push_matching_moves;
use super::{BlockCopy, KvStorage};
use crate::error::{Error, Result};
use crate::profiling::copies::{CopyTiming, TimedCopy};
use crate::storage::client::StorageClient;

impl KvStorage {
    /// Copies each page of `moves` to its new place, `(from, to)` across the arena's sub-region(s),
    /// with the per-page state of every page in an appended class's block, on `stream` (using the
    /// shared batched SM copy kernel in protected mode, never `cuMemcpyBatchAsync_v2`).
    pub fn move_pages(
        &mut self,
        moves: &[(Page, Page)],
        stream: Option<&Stream>,
    ) -> Result<Option<Event<Pending>>> {
        let (arena_rw, arena_ro) = self.region_ids();
        let mut translated = Vec::with_capacity(moves.len());
        for (from, to) in moves {
            if from.bytes != to.bytes {
                return Err(Error::Invalid(format!(
                    "a move of {} bytes from byte {} to {} bytes at byte {}",
                    from.bytes, from.offset, to.bytes, to.offset
                )));
            }
            let alias = self.arena.is_alias_move(from, to, arena_rw, arena_ro);
            let dst_is_ro = self.arena.is_dual() && arena_ro == Some(to.arena);
            let from_off = self.arena.translate_page(from, arena_rw, arena_ro)?;
            let to_off = self.arena.translate_page(to, arena_rw, arena_ro)?;
            translated.push((from_off, to_off, from.bytes, dst_is_ro, alias));
        }
        let Some(stream) = stream else {
            return Ok(None);
        };
        self.reclaim_work()?;

        // The memory trace states each non-alias move as a read of its source and a write of its
        // target on the batch's stream.
        for ((from, to), &(_, _, _, _, alias)) in moves.iter().zip(&translated) {
            if alias {
                continue;
            }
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
            for &(from_off, to_off, bytes, dst_is_ro, alias) in &translated {
                if !alias {
                    let src = self.arena.range(from_off, bytes)?;
                    if dst_is_ro {
                        batch.push(self.arena.write_lease_at(to_off, bytes)?, src)?;
                    } else {
                        batch.push(self.arena.range(to_off, bytes)?, src)?;
                    }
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
            if batch.is_empty() {
                return Ok(None);
            }
            if let Some(copier) = self.publisher.copier_mut() {
                return Ok(Some(copier.submit(&batch, stream)?.record()?));
            }
        }

        let mut batch = CopyBatch::new();
        for &(from_off, to_off, bytes, dst_is_ro, alias) in &translated {
            if !alias {
                let src = self.arena.range(from_off, bytes)?;
                if dst_is_ro {
                    batch.push(self.arena.write_lease_at(to_off, bytes)?, src)?;
                } else {
                    batch.push(self.arena.range(to_off, bytes)?, src)?;
                }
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
        if batch.is_empty() {
            return Ok(None);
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
        background: &Background,
        (mapped, client): (&HostParts, &StorageClient),
        (regions, part): (&[Option<HostRegionConfig<'_>>], u32),
        stream: Stream,
    ) -> Result<()> {
        let device = self.arena.device_id().ok_or(Error::State(
            "the arena holds no device to copy host pages with",
        ))?;
        let mut host = HostCache::map(
            background,
            (mapped, client),
            device,
            (regions, part),
            stream,
        )?;
        if let Some(stated) = &self.regions {
            host.numbered(&stated.host);
        }
        self.host = Some(host);
        Ok(())
    }

    /// Issues `copies`, each from a page to a page, between the arena's region and the host tier
    /// or inside the region, on the host tier's copy stream (or `stream` for copies inside the
    /// arena), and returns the copies behind their points, which the batch's end waits for. A
    /// copy writes only its destination, which no table entry names until the copy is reported
    /// done, and reads a source the buffer pool holds until then: nothing orders it against the
    /// forwards of the batch.
    ///
    /// A copy between a block of the arena and a unit of its class's host region copies the
    /// block whole ([`layout::Class::host_bytes`]): its bytes, and the scale of each layer's page
    /// of each field the class stores in E4M3, between the field's scale plane and the unit's
    /// scales after the block's bytes, one pitched copy per field. Every other copy is between
    /// pages of as many bytes.
    ///
    /// # Errors
    ///
    /// An arena whose regions are not stated; a copy between regions that are no memory of the
    /// arena; a copy between a block and a host unit whose bytes are not the class's block and
    /// host copy, or between other pages of other bytes; a host copy on an arena that maps no
    /// host tier; a stream stated for an arena that holds no device, or the reverse; the driver's
    /// refusal.
    pub(crate) fn copy(
        &mut self,
        copies: &[(Page, Page)],
        stream: Option<&Stream>,
        mut timing: Option<(&CopyTiming, &mut Vec<TimedCopy>)>,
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
        // The class whose blocks a host region holds copies of: each class copies through a
        // region of its own.
        let hosted_class = |arena: u32| -> Option<usize> {
            let region = u8::try_from(arena).ok()?;
            regions.host.iter().position(|held| *held == Some(region))
        };

        enum CopyDst {
            Lease(Lease),
            Write(Lease<ReadWrite>),
        }

        let place_src = |page: &Page| -> Result<Lease> {
            if is_device(page.arena) {
                let unified = self.arena.translate_page(page, Some(arena_rw), arena_ro)?;
                return self.arena.range(unified, page.bytes);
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

        // Every copy of bytes as `(destination, source, inside the arena)`, and the copies of the
        // scales of blocks that move between the arena and the host tier.
        let mut issued = Vec::with_capacity(copies.len());
        let mut scales = PitchedBatch::new();
        for (from, to) in copies {
            let inside = is_device(from.arena) && is_device(to.arena);
            // A block of the arena and a unit of its class's host region, when the copy moves
            // one between them.
            let block = match (is_device(from.arena), is_device(to.arena)) {
                (true, false) => hosted_class(to.arena).map(|class| (class, from, to, true)),
                (false, true) => hosted_class(from.arena).map(|class| (class, to, from, false)),
                _ => None,
            };
            let scaled = block.and_then(|(class, device, host, stored)| {
                match self.config.layout.classes.get(class)? {
                    layout::Class::Appended(appended) if appended.scaled().next().is_some() => {
                        Some((class, appended, device, host, stored))
                    }
                    _ => None,
                }
            });

            let Some((class, appended, device, host, stored)) = scaled else {
                if from.bytes != to.bytes {
                    return Err(Error::Invalid(format!(
                        "a copy of {} bytes into {}",
                        from.bytes, to.bytes
                    )));
                }
                issued.push((place_dst(to)?, place_src(from)?, inside));
                continue;
            };

            // A block whose fields stored in E4M3 keep their scales beside its pages: its bytes
            // go to the front of the unit, its scales after them.
            let host_bytes = self.config.layout.classes[class].host_bytes();
            if device.bytes != appended.block_bytes() || host.bytes != host_bytes {
                return Err(Error::Invalid(format!(
                    "a copy between a block of {} bytes and a host unit of {} bytes of class {class}, \
                     whose blocks take {} bytes and their host copies {host_bytes}",
                    device.bytes,
                    host.bytes,
                    appended.block_bytes()
                )));
            }
            let pages = Page {
                bytes: device.bytes,
                ..*host
            };
            let (pages_to, pages_from) = match stored {
                true => (&pages, device),
                false => (device, &pages),
            };
            issued.push((place_dst(pages_to)?, place_src(pages_from)?, false));

            // Each scaled field's scales, one F32 row per layer, between its plane and the unit.
            let unified = self
                .arena
                .translate_page(device, Some(arena_rw), arena_ro)?;
            let per_page = self.per_page(u8::try_from(class).unwrap_or(u8::MAX))?;
            for rows in appended.scale_rows(unified) {
                let (first, stride) = rows.plane;
                let Some(plane) = per_page.scale_rows(rows.part, (first, stride, rows.rows))?
                else {
                    continue;
                };
                let (at, pitch) = rows.host;
                let unit = place_src(&Page {
                    arena: host.arena,
                    offset: host.offset + at,
                    bytes: (rows.rows - 1) * pitch + 4,
                })?;
                let (plane_pitch, unit_pitch) = (4 * stride as usize, pitch as usize);
                let ((destination, destination_pitch), (source, source_pitch)) = match stored {
                    true => ((unit, unit_pitch), (plane, plane_pitch)),
                    false => ((plane, plane_pitch), (unit, unit_pitch)),
                };
                scales.push(Pitched {
                    destination,
                    destination_pitch,
                    destination_layer: 1,
                    source,
                    source_pitch,
                    source_layer: 1,
                    width: 4,
                    height: rows.rows as usize,
                    depth: 1,
                })?;
            }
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
            // The scales of the blocks between the arena and the host tier go with their bytes.
            let scaled = !inside && !scales.is_empty();
            if batch.is_empty() && !scaled {
                continue;
            }
            if platform::trace::wants("issue") {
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
            }
            let result = (|| -> Result<Event<Pending>> {
                // `PageTable::moved` repoints queued and carried host-tier copies to pages whose
                // `move_pages` copy was just enqueued on `stream` (the compute stream). Order
                // `host.stream()` behind `stream` on the device before starting host-tier DMA so
                // D2H copies never read a promoted `kv_ro` destination before `move_pages` writes
                // it.
                if !inside && self.host.is_some() {
                    let compute_ready = CudaEvent::new(EventFlags::default());
                    compute_ready.record(stream)?;
                    on.wait_event(&compute_ready)?;
                }
                // The host tier's copy stream is timed by events around each issue
                // (`profiling::copies`): CUPTI records no batch of copies.
                let started = if !inside {
                    match &timing {
                        Some((timing, _)) => Some(timing.start(on)?),
                        None => None,
                    }
                } else {
                    None
                };
                // The destinations are written by these copies alone until they are reported.
                let mut submitted = batch.submit(on)?;
                if scaled {
                    submitted.join(scales.submit(on)?)?;
                }
                let finished = match started {
                    Some(started) => Some(started.finish(on)?),
                    None => None,
                };
                let pending = submitted.record()?;
                if let (Some(pair), Some((_, timed))) = (finished, timing.as_mut()) {
                    timed.push(pair);
                }
                Ok(pending)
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

    /// Partitions `copies` into intra-arena device copies (which execute ordered on the batch's
    /// compute stream) and host-tier copies (which execute on the host copy stream, ordered on the
    /// device behind work already enqueued on the compute stream such as `carry_moves` page moves).
    pub(crate) fn split_copy_pages(
        &self,
        copies: &[(Page, Page)],
    ) -> Result<(PageCopies, PageCopies)> {
        let regions = self.regions.as_ref().ok_or(Error::State(
            "the regions of the arena's memory are not stated: no copy names its pages",
        ))?;
        let arena_rw = u32::from(regions.arena);
        let arena_ro = regions.arena_ro.map(u32::from);
        let is_device = |arena: u32| arena == arena_rw || arena_ro == Some(arena);

        let mut device = Vec::new();
        let mut host = Vec::new();
        for &(from, to) in copies {
            if is_device(from.arena) && is_device(to.arena) {
                device.push((from, to));
            } else {
                host.push((from, to));
            }
        }
        Ok((device, host))
    }

    /// Plans a runner's block `copies` against `cache_arc`: intra-arena device copies issue
    /// immediately on `stream` into `copied`, while host-tier copies are deferred onto the rank's
    /// copy lander (`worker-{rank}-copies`) so bulk `cuMemcpyAsync` loops and timing live off
    /// `hlse.worker.execute`. When `stream` is `None` (meta/CPU mode), copies validate and apply
    /// directly without device work.
    pub(crate) fn plan_block_copies(
        cache_arc: &Arc<Mutex<Self>>,
        copies: &[BlockCopy],
        stream: Option<&Stream>,
        copied: &mut Event<Pending>,
        deferred: &mut Vec<crate::runner::DeferredCopy>,
    ) -> Result<()> {
        // The arena copies a page's bytes as its own layout holds them: a copy of another
        // encoding is refused, and the worker reports it failed.
        if let Some(copy) = copies.iter().find(|copy| copy.encodings.is_some()) {
            return Err(Error::Unsupported(format!(
                "the copies of request {} read a block of another encoding, which the arena does \
                 not convert",
                copy.request.0
            )));
        }
        let pages: Vec<(Page, Page)> = copies
            .iter()
            .flat_map(|copy| copy.pages.iter().copied())
            .collect();

        let mut cache = lock(cache_arc);
        let Some(fallback_stream) = stream else {
            for issued in cache.copy(&pages, None, None)? {
                copied.join(issued);
            }
            return Ok(());
        };

        let (device_pages, mut host_pages) = cache.split_copy_pages(&pages)?;
        if !device_pages.is_empty() {
            for issued in cache.copy(&device_pages, Some(fallback_stream), None)? {
                copied.join(issued);
            }
        }
        // Record a GPU-side fence on `fallback_stream` (the compute stream) synchronously on the
        // worker thread before releasing `cache` and deferring host-tier DMA onto `host.stream()`.
        // `worker/thread.rs` runs `carry_moves` (`move_pages` on `fallback_stream`, followed by
        // `PageTable::moved` repointing queued/carried copies from `from` to `to`) immediately
        // ahead of `start_copies`. Without `cuStreamWaitEvent` on `host.stream()`, a D2H copy
        // (`SwapOut` / `Store`) can race ahead of an in-flight `kv_rw -> kv_ro` promotion copy on
        // `fallback_stream` and read stale recycled bytes from `to`.
        let mut compute_ready = if !host_pages.is_empty() && cache.host.is_some() {
            let ready = CudaEvent::new(EventFlags::default());
            ready.record(fallback_stream)?;
            Some(ready)
        } else {
            None
        };
        drop(cache);

        if !host_pages.is_empty() {
            let cache_ref = Arc::clone(cache_arc);
            let fallback = fallback_stream.clone();
            deferred.push(Box::new(move |timing, timed| {
                // Sort by destination/source offsets so adjacent blocks land in the same chunk
                // and coalesce into contiguous DMA transfers.
                host_pages.sort_unstable_by_key(|(from, to)| {
                    (from.arena, to.arena, to.offset, from.offset)
                });
                let mut all = Event::empty();
                for chunk in host_pages.chunks(platform::COPY_BATCH_CAPACITY) {
                    let prepared = {
                        let guard = lock(&cache_ref);
                        guard.prepare_host_copy_chunk(chunk, &fallback)
                    };
                    let Some(prepared) = (match prepared {
                        Ok(prepared) => prepared,
                        Err(error) => {
                            let _ = all.wait();
                            return Err(error);
                        }
                    }) else {
                        continue;
                    };
                    if let Some(ready) = compute_ready.take()
                        && let Err(error) = prepared.wait_event(&ready)
                    {
                        let _ = all.wait();
                        return Err(error);
                    }
                    match prepared.submit(timing, timed) {
                        Ok(event) => all.join(event),
                        Err(error) => {
                            let _ = all.wait();
                            return Err(error);
                        }
                    }
                }
                Ok(all)
            }));
        }
        Ok(())
    }

    /// Resolves leases, scale transfers, and the copy stream for one chunk of host-tier `copies`
    /// under `&self` so the caller can release `Mutex<KvStorage>` before issuing CUDA `cuMemcpyAsync`
    /// calls on the host copy stream.
    pub(crate) fn prepare_host_copy_chunk(
        &self,
        copies: &[(Page, Page)],
        fallback_stream: &Stream,
    ) -> Result<Option<PreparedHostCopy>> {
        if copies.is_empty() {
            return Ok(None);
        }
        if self.arena.device_id().is_none() {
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
        let hosted_class = |arena: u32| -> Option<usize> {
            let region = u8::try_from(arena).ok()?;
            regions.host.iter().position(|held| *held == Some(region))
        };

        let place_src = |page: &Page| -> Result<Lease> {
            if is_device(page.arena) {
                let unified = self.arena.translate_page(page, Some(arena_rw), arena_ro)?;
                return self.arena.range(unified, page.bytes);
            }
            let host = self.host.as_ref().ok_or(Error::State(
                "the arena maps no host tier to copy host pages through",
            ))?;
            host.address(page)
        };

        let mut batch = CopyBatch::new();
        let mut scales = PitchedBatch::new();
        for (from, to) in copies {
            let block = match (is_device(from.arena), is_device(to.arena)) {
                (true, false) => hosted_class(to.arena).map(|class| (class, from, to, true)),
                (false, true) => hosted_class(from.arena).map(|class| (class, to, from, false)),
                _ => None,
            };
            let scaled = block.and_then(|(class, device, host, stored)| {
                match self.config.layout.classes.get(class)? {
                    layout::Class::Appended(appended) if appended.scaled().next().is_some() => {
                        Some((class, appended, device, host, stored))
                    }
                    _ => None,
                }
            });

            let Some((class, appended, device, host, stored)) = scaled else {
                if from.bytes != to.bytes {
                    return Err(Error::Invalid(format!(
                        "a copy of {} bytes into {}",
                        from.bytes, to.bytes
                    )));
                }
                if self.arena.is_dual() && arena_ro == Some(to.arena) {
                    let unified = self.arena.translate_page(to, Some(arena_rw), arena_ro)?;
                    batch.push(
                        self.arena.write_lease_at(unified, to.bytes)?,
                        place_src(from)?,
                    )?;
                } else {
                    batch.push(place_src(to)?, place_src(from)?)?;
                }
                continue;
            };

            let host_bytes = self.config.layout.classes[class].host_bytes();
            if device.bytes != appended.block_bytes() || host.bytes != host_bytes {
                return Err(Error::Invalid(format!(
                    "a copy between a block of {} bytes and a host unit of {} bytes of class {class}, \
                     whose blocks take {} bytes and their host copies {host_bytes}",
                    device.bytes,
                    host.bytes,
                    appended.block_bytes()
                )));
            }
            let pages = Page {
                bytes: device.bytes,
                ..*host
            };
            let (pages_to, pages_from) = match stored {
                true => (&pages, device),
                false => (device, &pages),
            };
            if self.arena.is_dual() && arena_ro == Some(pages_to.arena) {
                let unified = self
                    .arena
                    .translate_page(pages_to, Some(arena_rw), arena_ro)?;
                batch.push(
                    self.arena.write_lease_at(unified, pages_to.bytes)?,
                    place_src(pages_from)?,
                )?;
            } else {
                batch.push(place_src(pages_to)?, place_src(pages_from)?)?;
            }

            let unified = self
                .arena
                .translate_page(device, Some(arena_rw), arena_ro)?;
            let per_page = self.per_page(u8::try_from(class).unwrap_or(u8::MAX))?;
            for rows in appended.scale_rows(unified) {
                let (first, stride) = rows.plane;
                let Some(plane) = per_page.scale_rows(rows.part, (first, stride, rows.rows))?
                else {
                    continue;
                };
                let (at, pitch) = rows.host;
                let unit = place_src(&Page {
                    arena: host.arena,
                    offset: host.offset + at,
                    bytes: (rows.rows - 1) * pitch + 4,
                })?;
                let (plane_pitch, unit_pitch) = (4 * stride as usize, pitch as usize);
                let ((destination, destination_pitch), (source, source_pitch)) = match stored {
                    true => ((unit, unit_pitch), (plane, plane_pitch)),
                    false => ((plane, plane_pitch), (unit, unit_pitch)),
                };
                scales.push(Pitched {
                    destination,
                    destination_pitch,
                    destination_layer: 1,
                    source,
                    source_pitch,
                    source_layer: 1,
                    width: 4,
                    height: rows.rows as usize,
                    depth: 1,
                })?;
            }
        }

        if batch.is_empty() && scales.is_empty() {
            return Ok(None);
        }

        let stream = match &self.host {
            Some(host) => host.stream().clone(),
            None => fallback_stream.clone(),
        };
        let traced = if platform::trace::wants("issue") {
            copies
                .iter()
                .map(|(from, to)| (self.traced_page(from), self.traced_page(to)))
                .collect()
        } else {
            Vec::new()
        };

        Ok(Some(PreparedHostCopy {
            batch,
            scales,
            stream,
            traced,
        }))
    }
}

/// Source/destination page pairs queued for a block-copy transfer.
pub(crate) type PageCopies = Vec<(Page, Page)>;

/// One resolved chunk of host-tier block copies ready to submit outside `Mutex<KvStorage>`.
pub(crate) struct PreparedHostCopy {
    batch: CopyBatch,
    scales: PitchedBatch,
    stream: Stream,
    traced: Vec<(platform::trace::Range, platform::trace::Range)>,
}

impl PreparedHostCopy {
    /// Orders this host-tier copy chunk's stream behind `ready` on the device (`cuStreamWaitEvent`)
    /// without blocking the host thread.
    pub(crate) fn wait_event(&self, ready: &CudaEvent) -> Result<()> {
        self.stream.wait_event(ready)?;
        Ok(())
    }

    /// Submits the resolved host-tier chunk onto its copy stream, bracketing it with a linear
    /// [`StartedCopy`] -> [`TimedCopy`] pair from `timing` and appending the pair to `timed` once
    /// submission succeeds, and returns the recorded completion [`Event<Pending>`] holding all
    /// operand leases.
    pub(crate) fn submit(
        self,
        timing: &CopyTiming,
        timed: &mut Vec<TimedCopy>,
    ) -> Result<Event<Pending>> {
        for (from, to) in self.traced {
            platform::trace::try_issue(self.stream.raw(), from, (false, false), false, 0)?;
            platform::trace::try_issue(self.stream.raw(), to, (true, true), false, 0)?;
        }
        let started = timing.start(&self.stream)?;
        let mut submitted = self.batch.submit(&self.stream)?;
        if !self.scales.is_empty() {
            submitted.join(self.scales.submit(&self.stream)?)?;
        }
        let finished = started.finish(&self.stream)?;
        let pending = submitted.record()?;
        timed.push(finished);
        Ok(pending)
    }
}
