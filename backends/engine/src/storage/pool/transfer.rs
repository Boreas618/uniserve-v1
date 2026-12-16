//! KV data-plane page moves, recurrent-state restores, host-tier mapping, and device-host block
//! transfers.

use std::sync::{Arc, Mutex};

use platform::{
    CopyBatch, CudaEvent, Event, EventFlags, Lease, Pending, Pitched, PitchedBatch, SmCopyBatch,
    Stream,
};
use service::lock;
use storage::runtime::Page;

use super::host::HostCache;
use super::layout;
use super::per_page::push_matching_moves;
use super::{BlockCopy, KvStorage};
use crate::error::{Error, Result};
use crate::profiling::copies::{CopyTiming, TimedCopy};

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

        // Build and validate all copy leases before emitting `Range::Page` trace issues so a
        // lease/bounds error never leaves unobserved uses on `stream`.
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
            // The memory trace states each move (including zero-copy alias repoints) as a read of
            // its source and a filling write of its target on the batch's stream so `DeviceModel`
            // enforces `Rule::Unwritten` and cross-stream `Rule::Order` on `from` and marks `to`
            // written in `Range::Page` space.
            for (from, to) in moves {
                platform::trace::try_issue(
                    stream.raw(),
                    self.traced_arena(from),
                    (false, false),
                    true,
                    0,
                )?;
                platform::trace::try_issue(
                    stream.raw(),
                    self.traced_arena(to),
                    (true, true),
                    true,
                    0,
                )?;
            }
            if batch.is_empty() {
                return Ok(None);
            }
            if let Some(copier) = self.publisher.copier_mut() {
                return Ok(Some(copier.submit_paged(&batch, stream)?.record()?));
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
        if batch.is_empty() {
            return Ok(None);
        }
        Ok(Some(batch.submit_paged(stream)?.record()?))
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

        if self.publisher.copier_mut().is_some() {
            let mut batch = SmCopyBatch::new();
            for &(source, _, src_off, dst_off, dst_is_ro) in &pairs {
                let src = self.arena.range(src_off, source.bytes)?;
                if dst_is_ro {
                    batch.push(self.arena.write_lease_at(dst_off, source.bytes)?, src)?;
                } else {
                    batch.push(self.arena.range(dst_off, source.bytes)?, src)?;
                }
            }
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
            if let Some(copier) = self.publisher.copier_mut() {
                let issued = copier.submit_paged(&batch, stream)?;
                self.retain_work(issued)?;
                return Ok(());
            }
            return Err(Error::State(
                "publisher SmCopier missing during copy_states",
            ));
        }
        let mut batch = CopyBatch::new();
        for &(source, _, src_off, dst_off, dst_is_ro) in &pairs {
            let src = self.arena.range(src_off, source.bytes)?;
            if dst_is_ro {
                batch.push(self.arena.write_lease_at(dst_off, source.bytes)?, src)?;
            } else {
                batch.push(self.arena.range(dst_off, source.bytes)?, src)?;
            }
        }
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
        let issued = batch.submit_paged(stream)?;
        self.retain_work(issued)?;
        Ok(())
    }

    /// Installs a pre-admitted and CUDA-registered [`HostCache`] onto this rank's arena without
    /// running Storage Server RPCs or `cuMemHostRegister_v2` under `Mutex<KvStorage>`.
    pub(crate) fn install_host_cache(&mut self, mut host: HostCache) {
        if let Some(stated) = &self.regions {
            host.numbered(&stated.host);
        }
        self.host = Some(host);
    }

    /// Issues `copies`, each from a page to a page, between the arena's region and the host tier
    /// or inside the region, on the host tier's copy stream (or `stream` for copies inside the
    /// arena), and returns the copies behind their points, which the batch's end waits for. A
    /// copy writes only its destination, which no table entry names until the copy is reported
    /// done, and reads a source the buffer pool holds until then: nothing orders it against the
    /// forwards of the batch.
    ///
    /// - A copy **inside the device arena** (`Request::Clone`) copies the block's bytes together
    ///   with its appended class's per-page `written` flags and E4M3 `scales` (using the shared
    ///   `SmCopier` in protected dual-arena mode, matching [`Self::move_pages`]).
    /// - A copy **between a block of the arena and a unit of its class's host region** copies the
    ///   block whole ([`layout::Class::host_bytes`]): its bytes, and the scale of each layer's
    ///   page of each field the class stores in E4M3 between the field's scale plane and the
    ///   unit's scales after the block's bytes, one pitched copy per field; on host-to-device
    ///   readback (`Request::Load` / `Request::Restore`) of an appended class, it also raises the
    ///   destination pages' `written` flags (`1u8`) on the same copy stream before recording the
    ///   returned completion event.
    ///
    /// # Errors
    ///
    /// An arena whose regions are not stated; a copy between regions that are no memory of the
    /// arena; a misaligned appended block; a copy between a block and a host unit whose bytes are
    /// not the class's block and host copy, or between other pages of other bytes; a host copy on
    /// an arena that maps no host tier; a stream stated for an arena that holds no device, or the
    /// reverse; the driver's refusal.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn copy(
        &mut self,
        copies: &[(Page, Page)],
        stream: Option<&Stream>,
        timing: Option<(&CopyTiming, &mut Vec<TimedCopy>)>,
    ) -> Result<Vec<Event<Pending>>> {
        let classified: Vec<(Page, Page, Option<u8>)> =
            copies.iter().map(|&(from, to)| (from, to, None)).collect();
        self.copy_classified(&classified, stream, timing)
    }

    /// Like [`Self::copy`], carrying each copy's explicit context class (`Some(class)` for
    /// `Request::Clone` / `Request::Load`, `None` for untyped copies) so intra-arena per-page
    /// metadata routing never collides across classes sharing a block byte size and alignment.
    pub(crate) fn copy_classified(
        &mut self,
        copies: &[(Page, Page, Option<u8>)],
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
        let (arena_rw, arena_ro) = {
            let regions = self.regions.as_ref().ok_or(Error::State(
                "the regions of the arena's memory are not stated: no copy names its pages",
            ))?;
            (u32::from(regions.arena), regions.arena_ro.map(u32::from))
        };
        let is_device = |arena: u32| arena == arena_rw || arena_ro == Some(arena);

        let mut device_copies = Vec::new();
        let mut host_copies = Vec::new();
        for &(from, to, class) in copies {
            if is_device(from.arena) && is_device(to.arena) {
                if from.bytes != to.bytes {
                    return Err(Error::Invalid(format!(
                        "a copy of {} bytes into {}",
                        from.bytes, to.bytes
                    )));
                }
                let from_off = self.arena.translate_page(&from, Some(arena_rw), arena_ro)?;
                let to_off = self.arena.translate_page(&to, Some(arena_rw), arena_ro)?;
                let dst_is_ro = self.arena.is_dual() && arena_ro == Some(to.arena);
                device_copies.push((from, to, from_off, to_off, dst_is_ro, class));
            } else {
                host_copies.push((from, to));
            }
        }

        // Validate host-tier copies and resolve their device/host leases before issuing any work.
        let mut host_batch = CopyBatch::new();
        let mut host_scales = PitchedBatch::new();
        let mut host_written_raises = Vec::new();
        if !host_copies.is_empty() {
            self.resolve_host_copies(
                &host_copies,
                stream.is_some(),
                &mut host_batch,
                &mut host_scales,
                &mut host_written_raises,
            )?;
        }

        // Validate intra-arena per-page metadata ranges even in meta mode (`stream == None`).
        let Some(stream) = stream else {
            for &(from, _, from_off, to_off, _, class) in &device_copies {
                push_matching_moves(
                    &self.config.layout,
                    &self.per_page,
                    class,
                    (from_off, to_off, from.bytes),
                    |meta, target, source, count| {
                        meta.layout.check_range(source, count, "copy source")?;
                        meta.layout.check_range(target, count, "copy target")
                    },
                )?;
            }
            return Ok(Vec::new());
        };

        let mut events = Vec::with_capacity(2);

        // 1. Intra-arena device-to-device copies (`Request::Clone`) on the batch's compute stream,
        //    copying KV data bytes together with per-page `written` flags and E4M3 `scales`.
        if !device_copies.is_empty() {
            self.reclaim_work()?;
            let copied = if self.publisher.copier_mut().is_some() {
                let mut batch = SmCopyBatch::new();
                for &(from, _, from_off, to_off, dst_is_ro, class) in &device_copies {
                    let src = self.arena.range(from_off, from.bytes)?;
                    if dst_is_ro {
                        batch.push(self.arena.write_lease_at(to_off, from.bytes)?, src)?;
                    } else {
                        batch.push(self.arena.range(to_off, from.bytes)?, src)?;
                    }
                    push_matching_moves(
                        &self.config.layout,
                        &self.per_page,
                        class,
                        (from_off, to_off, from.bytes),
                        |meta, target, source, count| {
                            meta.push_sm_move_range(&mut batch, target, source, count)
                        },
                    )?;
                }
                if platform::trace::wants("issue") {
                    for &(from, to, ..) in &device_copies {
                        platform::trace::try_issue(
                            stream.raw(),
                            self.traced_page(&from),
                            (false, false),
                            false,
                            0,
                        )?;
                        platform::trace::try_issue(
                            stream.raw(),
                            self.traced_page(&to),
                            (true, true),
                            false,
                            0,
                        )?;
                    }
                }
                if !batch.is_empty() {
                    if let Some(copier) = self.publisher.copier_mut() {
                        Some(copier.submit_paged(&batch, stream)?.record()?)
                    } else {
                        None
                    }
                } else {
                    None
                }
            } else {
                let mut batch = CopyBatch::new();
                for &(from, _, from_off, to_off, dst_is_ro, class) in &device_copies {
                    let src = self.arena.range(from_off, from.bytes)?;
                    if dst_is_ro {
                        batch.push(self.arena.write_lease_at(to_off, from.bytes)?, src)?;
                    } else {
                        batch.push(self.arena.range(to_off, from.bytes)?, src)?;
                    }
                    push_matching_moves(
                        &self.config.layout,
                        &self.per_page,
                        class,
                        (from_off, to_off, from.bytes),
                        |meta, target, source, count| {
                            meta.push_move_range(&mut batch, target, source, count)
                        },
                    )?;
                }
                if platform::trace::wants("issue") {
                    for &(from, to, ..) in &device_copies {
                        platform::trace::try_issue(
                            stream.raw(),
                            self.traced_page(&from),
                            (false, false),
                            false,
                            0,
                        )?;
                        platform::trace::try_issue(
                            stream.raw(),
                            self.traced_page(&to),
                            (true, true),
                            false,
                            0,
                        )?;
                    }
                }
                if !batch.is_empty() {
                    Some(batch.submit_paged(stream)?.record()?)
                } else {
                    None
                }
            };
            if let Some(event) = copied {
                events.push(event);
            }
        }

        // 2. Host-tier copies (`Store` / `SwapOut` / `Load` / `Save` / `Restore`) on the host copy
        //    stream, ordered behind the compute stream on the device.
        if !host_batch.is_empty() || !host_scales.is_empty() || !host_written_raises.is_empty() {
            let copy_stream = match &self.host {
                Some(host) => host.stream(),
                None => stream,
            };
            if platform::trace::wants("issue") {
                for &(from, to) in &host_copies {
                    platform::trace::try_issue(
                        copy_stream.raw(),
                        self.traced_page(&from),
                        (false, false),
                        false,
                        0,
                    )?;
                    platform::trace::try_issue(
                        copy_stream.raw(),
                        self.traced_page(&to),
                        (true, true),
                        false,
                        0,
                    )?;
                }
            }
            let result = (|| -> Result<Event<Pending>> {
                // `PageTable::moved` repoints queued and carried host-tier copies to pages whose
                // `move_pages` copy was just enqueued on `stream` (the compute stream). Order
                // `host.stream()` behind `stream` on the device before starting host-tier DMA so
                // D2H copies never read a promoted `kv_ro` destination before `move_pages` writes
                // it.
                if self.host.is_some() {
                    let compute_ready = CudaEvent::new(EventFlags::default());
                    compute_ready.record(stream)?;
                    copy_stream.wait_event(&compute_ready)?;
                }
                // The host tier's copy stream is timed by events around each issue
                // (`profiling::copies`): CUPTI records no batch of copies.
                let started = match &timing {
                    Some((timing, _)) => Some(timing.start(copy_stream)?),
                    None => None,
                };
                // The destinations are written by these copies alone until they are reported.
                let mut submitted = host_batch.submit_paged(copy_stream)?;
                if !host_scales.is_empty() {
                    submitted.join(host_scales.submit_paged(copy_stream)?)?;
                }
                for flags in &host_written_raises {
                    submitted.join(platform::fill_u8(flags, 1, copy_stream)?)?;
                }
                let finished = match started {
                    Some(started) => Some(started.finish(copy_stream)?),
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

    /// Resolves leases, E4M3 scale transfers, and H2D `written` flag raises for host-tier
    /// `copies`, shared between [`Self::copy_classified`] and [`Self::prepare_host_copy_chunk`].
    ///
    /// When `on_device` is `false` (meta mode), validates byte lengths, alignment, and per-page
    /// ranges without acquiring device leases.
    fn resolve_host_copies(
        &self,
        copies: &[(Page, Page)],
        on_device: bool,
        batch: &mut CopyBatch,
        scales: &mut PitchedBatch,
        written_raises: &mut Vec<Lease>,
    ) -> Result<()> {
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
        let push_data = |batch: &mut CopyBatch, dst: &Page, src: &Page| -> Result<()> {
            if self.arena.is_dual() && arena_ro == Some(dst.arena) {
                let unified = self.arena.translate_page(dst, Some(arena_rw), arena_ro)?;
                batch.push(
                    self.arena.write_lease_at(unified, dst.bytes)?,
                    place_src(src)?,
                )?;
            } else {
                batch.push(place_src(dst)?, place_src(src)?)?;
            }
            Ok(())
        };

        for (from, to) in copies {
            let block = match (is_device(from.arena), is_device(to.arena)) {
                (true, false) => hosted_class(to.arena).map(|class| (class, from, to, true)),
                (false, true) => hosted_class(from.arena).map(|class| (class, to, from, false)),
                _ => None,
            };
            let appended_block = block.and_then(|(class, device, host, stored)| {
                match self.config.layout.classes.get(class)? {
                    layout::Class::Appended(appended) => {
                        Some((class, appended, device, host, stored))
                    }
                    layout::Class::Overwritten(_) => None,
                }
            });

            if let Some((class, appended, device, host, stored)) = appended_block
                && appended.scaled().next().is_some()
            {
                // A block whose fields stored in E4M3 keep their scales beside its pages: its
                // bytes go to the front of the unit, its scales after them.
                let host_bytes = self.config.layout.classes[class].host_bytes();
                if device.bytes != appended.block_bytes() || host.bytes != host_bytes {
                    return Err(Error::Invalid(format!(
                        "a copy between a block of {} bytes and a host unit of {} bytes of class \
                         {class}, whose blocks take {} bytes and their host copies {host_bytes}",
                        device.bytes,
                        host.bytes,
                        appended.block_bytes()
                    )));
                }
                let unified = self
                    .arena
                    .translate_page(device, Some(arena_rw), arena_ro)?;
                if !unified.is_multiple_of(appended.align) {
                    return Err(Error::Invalid(format!(
                        "scaled block byte offset {unified} of class {class} is not aligned to {}",
                        appended.align
                    )));
                }
                let per_page = self.per_page(u8::try_from(class).unwrap_or(u8::MAX))?;
                if on_device {
                    let pages = Page {
                        bytes: device.bytes,
                        ..*host
                    };
                    let (pages_to, pages_from) = match stored {
                        true => (&pages, device),
                        false => (device, &pages),
                    };
                    push_data(batch, pages_to, pages_from)?;

                    // Each scaled field's scales, one F32 row per layer, between its plane and
                    // the unit.
                    for rows in appended.scale_rows(unified) {
                        let (first, stride) = rows.plane;
                        let Some(plane) =
                            per_page.scale_rows(rows.part, (first, stride, rows.rows))?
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
                        let ((destination, destination_pitch), (source, source_pitch)) =
                            match stored {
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
                    if !stored {
                        per_page.push_block_written_leases(appended, unified, written_raises)?;
                    }
                } else {
                    for rows in appended.scale_rows(unified) {
                        let (first, stride) = rows.plane;
                        let spanned = rows
                            .rows
                            .checked_sub(1)
                            .and_then(|last| last.checked_mul(stride))
                            .and_then(|last| last.checked_add(1))
                            .ok_or_else(|| {
                                Error::Invalid("a scale rows span of no page overflows".into())
                            })?;
                        per_page.layout.check_range(first, spanned, "scale rows")?;
                    }
                    if !stored {
                        per_page.push_block_written_leases(appended, unified, written_raises)?;
                    }
                    if self.host.is_none() {
                        return Err(Error::State(
                            "the arena maps no host tier to copy host pages through",
                        ));
                    }
                }
                continue;
            }

            if from.bytes != to.bytes {
                return Err(Error::Invalid(format!(
                    "a copy of {} bytes into {}",
                    from.bytes, to.bytes
                )));
            }
            // Raise `written = 1` on H2D load/restore of an unscaled appended block as well so
            // every populated appended page maintains the `written` invariant uniformly.
            if let Some((class, appended, device, _, false)) = appended_block
                && device.bytes == appended.block_bytes()
            {
                let unified = self
                    .arena
                    .translate_page(device, Some(arena_rw), arena_ro)?;
                let per_page = self.per_page(u8::try_from(class).unwrap_or(u8::MAX))?;
                per_page.push_block_written_leases(appended, unified, written_raises)?;
            }
            if on_device {
                push_data(batch, to, from)?;
            } else if self.host.is_none() {
                return Err(Error::State(
                    "the arena maps no host tier to copy host pages through",
                ));
            }
        }
        Ok(())
    }

    /// Partitions `copies` into intra-arena device copies (which execute ordered on the batch's
    /// compute stream) and host-tier copies (which execute on the host copy stream, ordered on the
    /// device behind work already enqueued on the compute stream such as `carry_moves` page moves).
    pub(crate) fn split_copy_pages(
        &self,
        copies: &[(Page, Page, Option<u8>)],
    ) -> Result<(ClassifiedPageCopies, PageCopies)> {
        let regions = self.regions.as_ref().ok_or(Error::State(
            "the regions of the arena's memory are not stated: no copy names its pages",
        ))?;
        let arena_rw = u32::from(regions.arena);
        let arena_ro = regions.arena_ro.map(u32::from);
        let is_device = |arena: u32| arena == arena_rw || arena_ro == Some(arena);

        let mut device = Vec::new();
        let mut host = Vec::new();
        for &(from, to, class) in copies {
            if is_device(from.arena) && is_device(to.arena) {
                device.push((from, to, class));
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
        let pages: ClassifiedPageCopies = copies
            .iter()
            .flat_map(|copy| {
                copy.pages
                    .iter()
                    .copied()
                    .map(|(from, to)| (from, to, copy.class))
            })
            .collect();

        let mut cache = lock(cache_arc);
        let Some(fallback_stream) = stream else {
            for issued in cache.copy_classified(&pages, None, None)? {
                copied.join(issued);
            }
            return Ok(());
        };

        let (device_pages, mut host_pages) = cache.split_copy_pages(&pages)?;
        if !device_pages.is_empty() {
            for issued in cache.copy_classified(&device_pages, Some(fallback_stream), None)? {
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

    /// Resolves leases, scale transfers, H2D `written` flag raises, and the copy stream for one
    /// chunk of host-tier `copies` under `&self` so the caller can release `Mutex<KvStorage>`
    /// before issuing CUDA `cuMemcpyAsync` calls on the host copy stream.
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

        let mut batch = CopyBatch::new();
        let mut scales = PitchedBatch::new();
        let mut written_raises = Vec::new();
        self.resolve_host_copies(copies, true, &mut batch, &mut scales, &mut written_raises)?;

        if batch.is_empty() && scales.is_empty() && written_raises.is_empty() {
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
            written_raises,
            stream,
            traced,
        }))
    }
}

/// Source/destination page pairs queued for a host-tier block-copy transfer.
pub(crate) type PageCopies = Vec<(Page, Page)>;

/// Source/destination page pairs tagged with their optional explicit context class.
pub(crate) type ClassifiedPageCopies = Vec<(Page, Page, Option<u8>)>;

/// One resolved chunk of host-tier block copies ready to submit outside `Mutex<KvStorage>`.
pub(crate) struct PreparedHostCopy {
    batch: CopyBatch,
    scales: PitchedBatch,
    written_raises: Vec<Lease>,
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
        let mut submitted = self.batch.submit_paged(&self.stream)?;
        if !self.scales.is_empty() {
            submitted.join(self.scales.submit_paged(&self.stream)?)?;
        }
        for flags in &self.written_raises {
            submitted.join(platform::fill_u8(flags, 1, &self.stream)?)?;
        }
        let finished = started.finish(&self.stream)?;
        let pending = submitted.record()?;
        timed.push(finished);
        Ok(pending)
    }
}
