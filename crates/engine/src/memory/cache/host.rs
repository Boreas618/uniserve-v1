//! The host tier of the rank's KV cache: the host regions its pages are copied through.
//!
//! Each cache group copies its pages through a host region of the buffer pool, the
//! deployment's on the host: the Storage Server keeps one memfd per rank index, the rank's part
//! of every unit, which every epoch that names the region maps. The rank maps its part of each
//! group's region writable and registers it for device copies ([`HostPart`]). The buffer pool
//! names a host copy of a block as a run of the group's host region, whose unit `u` is page `u`
//! of the group on every rank, at unit `u` of the rank's part; the copies a completion queues
//! ([`HostPage`]) run on the rank's copy stream with the batch that takes them.
//!
//! A host page is one page of one group on this rank, plane by plane: the key planes of every
//! unit and column of the page, in unit then column order, the value planes in the same order,
//! and for an FP8 cache the scales `[2, planes]` as F32. One layer of one attention page fills
//! exactly one plane, so an attention page is layer-major:
//!
//! 1. keys `[layers, block_size, kv_heads, head_dim]`;
//! 2. values, in the same shape;
//! 3. for an FP8 cache, the scales `[2, layers]` as F32;
//! 4. for a cache that keeps index keys, the index keys `[layers, block_size / ratio, width]`.
//!
//! The state group's page is one unit of the state region: every recurrent layer's checkpoint,
//! the unit's planes in their order (`CacheLayout::state_bytes`), copied in one piece, and no
//! key, value or scale.

use std::collections::BTreeMap;
use std::ops::Range;

use ::storage::Key;
use ::storage::protocol::PageShape;
use platform::{CopyBatch, DeviceId, Event, EventFlags, SourceOrder, Stream};
use tensor::DType;

use super::layout::{CacheLayout, GroupLayout};
use super::planes::Planes;
use super::states::StateUnits;
use crate::memory::client::StorageClient;
use crate::memory::host_pages::{self, HostPart};
use crate::worker::{Error, Result};

/// The page encoding above, as the layout and content digests describe it beside the group's
/// shape: pages encoded otherwise are described otherwise, and so are another layout and
/// another content.
const PAGE_ENCODING: &str = "keys, then values, each field's planes in unit then column order; \
                             then scales [2, planes] float32; then index keys";

/// The bytes of one host page of `group` of a cache of `layout`.
fn page_bytes(layout: &CacheLayout, group: &GroupLayout) -> u64 {
    if group.state() {
        return layout.state_bytes();
    }
    let planes = layout.page_planes(group);

    let scales = if layout.quantized { 2 * planes * 4 } else { 0 };
    2 * planes * layout.plane_bytes + scales + planes * layout.index_bytes()
}

/// The spelling of a stored element type inside a page layout digest. The digest names the
/// host region of a group's pages, which every epoch of the deployment on a host shares
/// whatever build of the engine it runs, so the spellings are fixed here and do not follow a
/// library's.
fn stored_name(dtype: DType) -> &'static str {
    match dtype {
        DType::F16 => "float16",
        DType::BF16 => "bfloat16",
        DType::F32 => "float32",
        DType::F8E4M3 => "float8_e4m3fn",
        other => ops::abi::name(other),
    }
}

/// Adds what the logical content of `group`'s pages is to `digest`: the group's window, block
/// size, layers and heads, and the shape of the index keys its layers keep.
fn content_of(digest: &mut ::storage::key::Digest, group: &GroupLayout) {
    digest.number(u64::from(group.kind.window().unwrap_or(0)));
    digest.number(u64::from(group.block_size));

    let layers: Vec<u64> = group
        .layer_ids
        .iter()
        .map(|&layer| u64::from(layer))
        .collect();
    digest.numbers(&layers);
    digest.number(u64::from(group.total_kv_heads));
    digest.number(u64::from(group.head_dim));

    // A group that keeps none adds nothing, so its pages keep the digest they had.
    if let Some(keys) = group.index_keys {
        digest.text("index_keys");
        digest.number(u64::from(keys.width));
        digest.number(u64::from(keys.ratio));
    }
}

/// Adds the shape of a state page to `digest`: one unit of the state region, its checkpoint
/// planes back to back.
fn state_of(digest: &mut ::storage::key::Digest, layout: &CacheLayout, group: &GroupLayout) {
    if group.state() {
        digest.text("state-unit");
        digest.number(u64::from(layout.checkpoint_planes()));
    }
}

/// The digest of the byte layout of `group`'s host pages: the page encoding, the stored
/// representation and the group's shape and logical layers. It names the group's host region
/// (`PageShape::layout`).
fn layout_digest(layout: &CacheLayout, group: &GroupLayout) -> [u8; 32] {
    let mut digest = ::storage::key::Digest::new(b"uniserve-page-layout");
    digest.text(PAGE_ENCODING);
    digest.number(u64::from(layout.quantized));
    digest.number(layout.plane_bytes);
    digest.number(u64::from(layout.columns));
    content_of(&mut digest, group);
    digest.text(stored_name(group.dtype));

    // The index keys are stored in the layers' compute type, whatever the planes store; a
    // group that keeps none adds nothing.
    if group.index_keys.is_some() {
        digest.text(stored_name(group.compute_dtype));
    }
    state_of(&mut digest, layout, group);
    digest.finish()
}

/// The digest of the logical content of `group`'s pages: the page encoding and the group's
/// shape and logical layers, without the representation [`layout_digest`] adds. Pages of one
/// prompt computed by one model in two representations hold the same logical content.
fn content_digest(layout: &CacheLayout, group: &GroupLayout) -> [u8; 32] {
    let mut digest = ::storage::key::Digest::new(b"uniserve-page-content-layout");
    digest.text(PAGE_ENCODING);
    content_of(&mut digest, group);
    state_of(&mut digest, layout, group);
    digest.finish()
}

/// The shape of the host pages of group `group` of a cache of `layout`: their layout digest,
/// the rank's head slice and their bytes.
///
/// # Errors
///
/// For a group the layout does not hold.
pub(crate) fn page_shape(layout: &CacheLayout, group: usize) -> Result<PageShape> {
    let entry = layout
        .groups
        .get(group)
        .ok_or_else(|| Error::Invalid(format!("the cache holds no group {group}")))?;

    Ok(PageShape {
        layout: Key(layout_digest(layout, entry)),
        kv_head_offset: entry.kv_head_offset,
        kv_head_count: entry.num_kv_heads,
        page_bytes: page_bytes(layout, entry),
    })
}

/// The digests the buffer pool's class of `group` states for a cache of `layout` split over
/// `ranks` tensor ranks (`storage::runtime::Class::{tensors, encoding}`): the logical content of
/// its pages ([`content_digest`]), and its byte layout on every rank ([`layout_digest`]) with the
/// number of ranks a block's units are split over. A host copy of another layout is responded to with
/// both encodings and is not converted, so it counts as a miss.
///
/// # Errors
///
/// For a group the layout does not hold.
pub(crate) fn class_digests(
    layout: &CacheLayout,
    group: usize,
    ranks: u32,
) -> Result<([u8; 32], [u8; 32])> {
    let entry = layout
        .groups
        .get(group)
        .ok_or_else(|| Error::Invalid(format!("the cache holds no group {group}")))?;

    let mut encoding = ::storage::key::Digest::new(b"uniserve-page-class-encoding");
    encoding.bytes(&layout_digest(layout, entry));
    encoding.number(u64::from(ranks));
    Ok((content_digest(layout, entry), encoding.finish()))
}

/// The page identity of each of `layout`'s groups for a model whose weights are `fingerprint`
/// (`PrefixCacheInfo::identities`): the digest of the weights' identity and the group's logical
/// page content ([`content_digest`]). The scheduler seeds the group's page keys at every tier
/// from it (`storage::key::page_seed`), so a page computed by other weights or of another shape
/// is another page. The representation is not part of it: the same page in another stored type
/// has the same key, and the host regions of each representation stay apart by their layout
/// digest.
pub(crate) fn page_identities(layout: &CacheLayout, fingerprint: &str) -> Vec<Key> {
    layout
        .groups
        .iter()
        .map(|group| {
            let mut identity = ::storage::key::Digest::new(b"uniserve-page-identity");
            identity.text(fingerprint);
            identity.bytes(&content_digest(layout, group));
            identity.key()
        })
        .collect()
}

/// One page's copy between the host tier and the units of the pool: the cache group, the page
/// of the group's host region, and the units of the block on the device.
pub(crate) type HostPage = (u32, u64, Range<u32>);

/// The rank's parts of the cache groups' host regions, by cache group, and the stream its page
/// copies run on.
pub(crate) struct HostTier {
    /// Each group's part with the planes of one field a page of the group spans; a group whose
    /// pages have no host copy has none.
    parts: BTreeMap<u32, (HostPart, u32)>,
    /// The copy stream: page copies run on it beside the forwards on a batch's stream.
    stream: Stream,
}

impl HostTier {
    /// Maps part `part` (the rank's index in its worker group) of the host region `regions` names
    /// for each cache group of `layout` at the rank's host's Storage Server, registered with
    /// `device`: one page of the group a unit. A group named `None` has no host copy. The copies
    /// run on `stream`.
    ///
    /// # Errors
    ///
    /// The server's refusal of a part, or a part of no page.
    pub(crate) fn map(
        client: &StorageClient,
        layout: &CacheLayout,
        device: DeviceId,
        (regions, part): (&[Option<&str>], u32),
        stream: Stream,
    ) -> Result<Self> {
        // A part the device's rank index creates lies on the host NUMA node closest to the
        // device, so the copies between them cross no link between nodes.
        let numa_node = host_pages::numa_node(device);

        let mut parts = BTreeMap::new();
        for (index, group) in layout.groups.iter().enumerate() {
            let Some(Some(region)) = regions.get(index) else {
                continue;
            };

            let shape = page_shape(layout, index)?;
            let held = HostPart::map(client, device, region, part, shape.page_bytes, numa_node)?;
            parts.insert(index as u32, (held, layout.page_planes(group) as u32));
        }

        Ok(Self { parts, stream })
    }

    /// The host tier of `layout` over parts of `pages` pages in this process's own memory,
    /// registered with `device` ([`HostPart::local`]), whose copies run on `stream`: what a test
    /// of the host tier's copies copies through.
    #[cfg(test)]
    pub(crate) fn local(
        layout: &CacheLayout,
        device: DeviceId,
        pages: u32,
        stream: Stream,
    ) -> Result<Self> {
        let mut parts = BTreeMap::new();
        for (index, group) in layout.groups.iter().enumerate() {
            let shape = page_shape(layout, index)?;
            let part = HostPart::local(device, pages, shape.page_bytes)?;
            parts.insert(index as u32, (part, layout.page_planes(group) as u32));
        }

        Ok(Self { parts, stream })
    }

    /// Issues the copies a batch runs between the host tier and the units on the copy stream:
    /// `loads` from their host pages into their units, and `stores` from their units into their
    /// host pages; a page of the state
    /// group is a unit of `states`. Returns the event recorded behind them, which the batch's end
    /// waits on; `None` when there is none.
    ///
    /// No forward reads or writes what these copies write before they end: a loaded block
    /// becomes an entry of its owner's table only once the copy is reported done, and a stored
    /// block is shared, which no batch writes. Their sources are held by the buffer pool until
    /// then. So the copy stream waits for nothing of the batch's stream.
    ///
    /// Every page is checked before anything is issued. When an issue fails after others were
    /// issued, the copy stream is waited for before the failure returns, so whatever was issued
    /// has ended.
    ///
    /// # Errors
    ///
    /// A page of a group that has no host region or outside the rank's part of it; the driver's
    /// refusal.
    pub(crate) fn copy(
        &self,
        layout: &CacheLayout,
        (planes, states): (&Planes, Option<&StateUnits>),
        loads: &[HostPage],
        stores: &[HostPage],
    ) -> Result<Option<Event>> {
        if loads.is_empty() && stores.is_empty() {
            return Ok(None);
        }
        let memory = (planes, states);
        for copy in loads.iter().chain(stores) {
            self.runs(layout, memory, copy)?;
        }

        // Timing events bracket the issue: the copy stream's device time is theirs
        // (`profiling::copies`), as CUPTI records no batch of copies.
        let timing = EventFlags {
            timing: true,
            ..EventFlags::default()
        };
        let issued = || -> Result<Event> {
            let started = Event::new(timing);
            started.record(&self.stream)?;
            self.load(layout, memory, loads, &self.stream)?;
            self.store(layout, memory, stores, &self.stream)?;

            let ended = Event::new(timing);
            ended.record(&self.stream)?;
            crate::profiling::copies::record(started, ended);

            let copied = Event::new(EventFlags::default());
            copied.record(&self.stream)?;
            Ok(copied)
        };

        match issued() {
            Ok(copied) => Ok(Some(copied)),
            Err(error) => {
                // The copies issued before the failure end before it is reported; a stream
                // that cannot be waited for has failed with the device.
                if let Err(waited) = self.stream.synchronize() {
                    tracing::error!(%waited, "the copy stream failed after a copy failed");
                }
                Err(error)
            }
        }
    }

    /// One page's copies between its host page and its units, as `(device, host, bytes)`: every
    /// field and plane, then every scale, then every index-key plane; for the state group, the
    /// one state unit whole.
    fn runs(
        &self,
        layout: &CacheLayout,
        (planes, states): (&Planes, Option<&StateUnits>),
        copy: &HostPage,
    ) -> Result<Vec<(u64, u64, usize)>> {
        let (group, page, units) = copy;
        let (part, page_planes) = self
            .parts
            .get(group)
            .ok_or_else(|| Error::Invalid(format!("cache group {group} has no host region")))?;
        let page_planes = *page_planes;

        let state = layout
            .groups
            .get(*group as usize)
            .is_some_and(GroupLayout::state);
        if state {
            // A state page is one unit of the state region, its planes back to back on both
            // sides.
            let states =
                states.ok_or_else(|| Error::Invalid("the cache keeps no state units".into()))?;
            if units.len() != 1 {
                return Err(Error::Invalid(format!(
                    "a checkpoint's page is one state unit, not units {}..{}",
                    units.start, units.end
                )));
            }
            let bytes = states.unit_bytes();
            return Ok(vec![(
                states.address(units.start)?,
                part.address(*page)?,
                bytes as usize,
            )]);
        }

        let columns = layout.columns;
        if units.len() as u32 * columns != page_planes {
            return Err(Error::Invalid(format!(
                "a page of {page_planes} planes spans {} units of {columns} columns, not {}",
                page_planes.div_ceil(columns),
                units.len()
            )));
        }

        let plane = layout.plane_bytes;
        let host = part.address(*page)?;
        let count = u64::from(page_planes);
        let unit = |index: u32| units.start + index / columns;

        let mut runs = Vec::with_capacity(4 * page_planes as usize);
        for field in 0..2 {
            for index in 0..page_planes {
                let device = planes.plane_address(field, index % columns, unit(index))?;
                let host = host + (field as u64 * count + u64::from(index)) * plane;
                runs.push((device, host, plane as usize));
            }
        }
        if layout.quantized {
            for field in 0..2 {
                for index in 0..page_planes {
                    let device = planes.scale_address(field, index % columns, unit(index))?;
                    let host =
                        host + 2 * count * plane + (field as u64 * count + u64::from(index)) * 4;
                    runs.push((device, host, 4));
                }
            }
        }

        let index_bytes = layout.index_bytes();
        if index_bytes > 0 {
            let scales = if layout.quantized { 2 * count * 4 } else { 0 };

            for index in 0..page_planes {
                let device = planes.index_address(index % columns, unit(index))?;
                let host = host + 2 * count * plane + scales + u64::from(index) * index_bytes;
                runs.push((device, host, index_bytes as usize));
            }
        }
        Ok(runs)
    }

    /// Loads the units of `loads` from their host pages in `stream` order. The copies overwrite
    /// every column of both fields, an FP8 cache's scales and the index keys of a cache that
    /// keeps them; an FP8 cache then raises the units' initialization flags.
    pub(crate) fn load(
        &self,
        layout: &CacheLayout,
        memory: (&Planes, Option<&StateUnits>),
        loads: &[HostPage],
        stream: &Stream,
    ) -> Result<()> {
        let Some((_, first_page, first_units)) = loads.first() else {
            return Ok(());
        };

        let mut batch = CopyBatch::new(SourceOrder::Stream);
        for copy in loads {
            for (device, host, bytes) in self.runs(layout, memory, copy)? {
                batch.push(device, host, bytes);
            }
        }
        tracing::debug!(
            pages = loads.len(),
            first_page,
            first_unit = first_units.start,
            "loading pages from the host KV tier"
        );

        // One copy per plane: a load of a long prompt's pages is thousands of scattered
        // host-to-device copies, on which one `cuMemcpyBatchAsync_v2` faults inside the driver
        // and corrupts the device's command stream (`CopyBatch::submit_each`).
        // SAFETY: the buffer pool holds the host pages and gives the units to this copy alone
        // until it is reported done, which is after the batch that runs it has ended.
        unsafe { batch.submit_each(stream) }?;

        // The flags are the pool's: a state unit has none.
        if layout.quantized {
            let state = layout
                .state_group()
                .and_then(|group| u32::try_from(group).ok());
            let units: Vec<u32> = loads
                .iter()
                .filter(|(group, _, _)| Some(*group) != state)
                .flat_map(|(_, _, units)| units.clone())
                .collect();
            memory.0.mark_initialized(&units, stream)?;
        }
        Ok(())
    }

    /// Stores the units of `stores` into their host pages in `stream` order.
    pub(crate) fn store(
        &self,
        layout: &CacheLayout,
        memory: (&Planes, Option<&StateUnits>),
        stores: &[HostPage],
        stream: &Stream,
    ) -> Result<()> {
        let Some((_, first_page, first_units)) = stores.first() else {
            return Ok(());
        };

        let mut batch = CopyBatch::new(SourceOrder::Stream);
        for copy in stores {
            for (device, host, bytes) in self.runs(layout, memory, copy)? {
                batch.push(host, device, bytes);
            }
        }
        tracing::debug!(
            pages = stores.len(),
            first_page,
            first_unit = first_units.start,
            "storing pages to the host KV tier"
        );

        // One copy per plane, as a load's: a store of a long prompt's pages is as many scattered
        // copies, and the batched form's fault on loads leaves no batch of this shape safe.
        // SAFETY: the buffer pool gives the host pages to this copy alone until it is reported
        // done, and the units hold a shared block, which no batch writes.
        unsafe { batch.submit_each(stream) }?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use proto::request::PrefixCacheDtype;

    use super::*;

    /// 64-token pages of four layers of two 128-wide heads.
    fn layout(dtype: PrefixCacheDtype) -> CacheLayout {
        CacheLayout::dense(64, 4, 2, 128, dtype)
            .validated()
            .expect("a dense layout")
    }

    /// A dense page is both fields of every layer; an FP8 page stores a byte per element and one
    /// F32 scale per field and layer.
    #[test]
    fn a_host_page_holds_both_fields_of_every_layer() -> Result<()> {
        let plane = 64 * 2 * 128 * 2;
        assert_eq!(
            page_shape(&layout(PrefixCacheDtype::BFloat16), 0)?.page_bytes,
            2 * 4 * plane
        );
        assert_eq!(
            page_shape(&layout(PrefixCacheDtype::Float8E4m3Fn), 0)?.page_bytes,
            2 * 4 * (plane / 2) + 2 * 4 * 4
        );
        assert!(page_shape(&layout(PrefixCacheDtype::BFloat16), 1).is_err());
        Ok(())
    }

    /// A page of a cache that keeps index keys holds each layer's index-key plane after its
    /// fields, sixteen keys of 128 BF16 elements for 64 tokens, and is no page of the cache
    /// that keeps none.
    #[test]
    fn a_host_page_holds_the_index_keys_of_every_layer() -> Result<()> {
        let plain = layout(PrefixCacheDtype::BFloat16);
        let keyed = plain
            .clone()
            .with_index_keys(crate::memory::context::IndexKeys {
                width: 128,
                ratio: 4,
            })?;

        let (plain, keyed) = (page_shape(&plain, 0)?, page_shape(&keyed, 0)?);
        assert_eq!(keyed.page_bytes, plain.page_bytes + 4 * (16 * 128 * 2));
        assert_ne!(keyed.layout, plain.layout);
        Ok(())
    }

    /// A page's identity names the weights and the page's logical content, not its
    /// representation: the same page stored as FP8 and as BF16 has one key, and other weights
    /// or another page shape make another.
    #[test]
    fn a_page_identity_is_the_weights_and_the_logical_content() {
        let bf16 = page_identities(&layout(PrefixCacheDtype::BFloat16), "weights-a");
        let fp8 = page_identities(&layout(PrefixCacheDtype::Float8E4m3Fn), "weights-a");

        assert_eq!(bf16.len(), 1);
        assert_eq!(bf16, fp8);

        let other_weights = page_identities(&layout(PrefixCacheDtype::BFloat16), "weights-b");
        assert_ne!(bf16, other_weights);

        let wider = CacheLayout::dense(128, 4, 2, 128, PrefixCacheDtype::BFloat16);
        assert_ne!(bf16, page_identities(&wider, "weights-a"));
    }

    /// A long prompt's pages go to the host tier and come back whole: thousands of pages of
    /// eight planes each, scattered over the units and the host pages as a 433,272-token
    /// prompt's 5,934 pages were when they were loaded back (two runs of units, the host pages
    /// taken from the top down). Every plane of every page lands where the page encoding puts
    /// it, load after load, and a store of the loaded units gives the pages back byte for byte.
    /// A load of this shape issued as one `cuMemcpyBatchAsync_v2` faults inside the driver
    /// (libcuda 580.82.07) and leaves the device's command stream corrupt.
    #[test]
    #[ignore = "requires a GPU"]
    fn a_long_prompt_s_pages_go_to_the_host_tier_and_come_back_whole() -> Result<()> {
        use std::sync::Arc;

        use crate::memory::cache::segments;
        use crate::memory::exclusive::LocalStorage;

        const LOADS: usize = 10;
        let device = DeviceId(0);
        let stream = Stream::new(device)?;

        // 64-token pages of four layers of one 72-wide BF16 head: eight planes of 9,216 bytes a
        // page, in segments of multiples of the allocation granularity as a device cache's planes are.
        let layout =
            Arc::new(CacheLayout::dense(64, 4, 1, 72, PrefixCacheDtype::BFloat16).validated()?);
        let granularity = platform::DeviceAllocation::granularity(device)? as u64;
        let units = segments::segmented_units_above(16_384, layout.plane_bytes, granularity);
        let parts = segments::own(1, units, layout.plane_bytes, granularity)
            .expect("a cache of whole segments");
        let planes = Planes::open(
            Arc::clone(&layout),
            units,
            Some(&parts),
            (device, &[]),
            &LocalStorage,
            &stream,
        )?;

        // The captured load's units, and host pages from the top of the first half down; the
        // stores go to the second half.
        let loaded: Vec<u32> = (6_928..7_952).chain(7_956..12_866).collect();
        let count = loaded.len() as u64;
        let tier = HostTier::local(&layout, device, 2 * count as u32, Stream::new(device)?)?;
        let pages = |first: u64| -> Vec<HostPage> {
            loaded
                .iter()
                .enumerate()
                .map(|(index, &unit)| (0, first + count - 1 - index as u64, unit..unit + 1))
                .collect()
        };
        let (loads, stores) = (pages(0), pages(count));

        // Every byte of a source page states its page and offset.
        let page_bytes = page_shape(&layout, 0)?.page_bytes as usize;
        let part = &tier.parts[&0].0;
        let page = |index: u64| -> Result<&mut [u8]> {
            let address = part.address(index)?;
            // SAFETY: one page of the part, a mapping the tier holds for as long as the test;
            // no copy reads or writes it while the slice lives.
            Ok(unsafe { std::slice::from_raw_parts_mut(address as *mut u8, page_bytes) })
        };
        for index in 0..count {
            for (offset, byte) in page(index)?.iter_mut().enumerate() {
                *byte = (index as usize * 131 + offset * 7 + offset / 251) as u8;
            }
        }

        for _ in 0..LOADS {
            if let Some(copied) = tier.copy(&layout, (&planes, None), &loads, &[])? {
                copied.synchronize()?;
            }
        }
        if let Some(copied) = tier.copy(&layout, (&planes, None), &[], &stores)? {
            copied.synchronize()?;
        }

        // The page loaded into a unit is the page stored from it.
        for ((_, from, _), (_, to, _)) in loads.iter().zip(&stores) {
            let source = page(*from)?.to_vec();
            assert!(
                page(*to)? == source.as_slice(),
                "host page {from} came back as page {to} otherwise"
            );
        }
        Ok(())
    }
}
