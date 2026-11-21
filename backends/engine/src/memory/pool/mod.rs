//! The rank's KV cache: the memory a causal forward reads and writes its keys and values in.
//!
//! "KV cache" is the reference engines' word for it (vLLM's `KVCacheManager`, SGLang's token to
//! KV pool); the scheduler's side allocates its pages and indexes them by prefix, and this
//! module is the rank's side. [`KvCacheMemory`] owns:
//!
//! - the **planes** ([`planes`]): the unit pool's exclusive storage at the host's Storage
//!   Server, the memory of the cache's buffer pool region, with each plane's initialization
//!   flag and, for an FP8 cache, its scale, and the index keys of a model whose attention reads
//!   the tokens an indexer selects;
//! - the **pooled page tables** ([`tables`]): one per attention group, the device copy of the
//!   group's entries of the rank's device block table, which a forward gathers its rows from;
//! - the **attention workspace**, which the paged-attention kernel uses during a forward;
//! - the **host tier** ([`host`]): the rank's parts of the host regions of the cache groups'
//!   pages, which pages are loaded from and stored to on the rank's copy stream;
//! - the **scratch pages** ([`scratch`]) a shadow forward writes.
//!
//! A model that keeps a recurrent state keeps it in the same pool: a block of the state group is
//! units of it, over whose cells every field of every recurrent layer lies
//! ([`CacheLayout::state`]). A request's live state is such a block and so is every checkpoint
//! of it, one numbering with the pages ([`KvCacheMemory::state_views`]).
//!
//! A model reads and writes none of this directly: the runner that holds the cache lends it for
//! a forward as the blocks of the model's appended context ([`Blocks`]): every layer's planes,
//! external tensors over this memory, and the rows' block tables; and as the views of its
//! overwritten contexts' fields, which the batch's state columns address by block.
//!
//! ## Two forms
//!
//! [`KvCacheMemory::open`] takes the cache's storage on a device. [`KvCacheMemory::meta`] makes
//! a cache that holds none: every tensor it lends is a meta tensor of the same shape and
//! element type, the page tables are kept on the host alone, and what needs a device is a
//! refusal. A profile run and the host tests compute over the second form.
//!
//! ## A batch's cache work
//!
//! The buffer pool's completions reach the rank's device block table
//! ([`BlockTables`](crate::memory::tables::BlockTables)), whose runs name the cache's memory by
//! region ([`CacheRegions`]). The runner that holds the cache issues a batch's cache work on
//! the worker thread, before the batch's forward, in this order:
//!
//! 1. [`KvCacheMemory::apply`]: the block table's changes since the last batch, on the batch's
//!    stream: the units the buffer pool allocated are reset, and the pooled tables' rows that
//!    changed are written;
//! 2. [`KvCacheMemory::copy`]: the copies the batch takes, between runs of the units and of
//!    the host tier, whose event the batch's end waits for;
//! 3. the batch's state copies ([`KvCacheMemory::copy_states`]): a checkpoint block copied into
//!    the live block of the request that continues from it, then the forward.
//!
//! The class of cache group `g` is class `g` of the buffer pool, and the classes past the
//! cache groups are no cache's. Every cache group's class takes its blocks from the pool.
//!
//! ## Two epochs of one region
//!
//! Every storage of the planes is keyed by the region's memory, so a cache that another epoch
//! opens from the region's segment table ([`segments::of_table`]) addresses the same cells:
//! values, flags, scales and index keys. Nothing of the cache is copied or passed
//! over at an epoch switch: the buffer pool keeps the two epochs'
//! blocks apart, and the units it gives an epoch are reset by that epoch's
//! [`KvCacheMemory::apply`] before a batch writes them.
//!
//! ## Index tensors
//!
//! Page tables and unit ids are `u32`. A pooled table never holds `nn::NO_SLOT`: a page a row
//! does not hold names unit 0, the padding unit, because a table entry feeds a gather. The slot
//! column of a shadow forward, which its runner numbers over the scratch set's pages, holds
//! `nn::NO_SLOT` where a token writes nothing, as the slot column of a served batch does.

mod blocks;
pub(crate) mod host;
pub(crate) mod info;
pub(crate) mod layout;
mod planes;
pub(crate) mod scratch;
pub mod segments;
mod tables;

use std::sync::Arc;

use self::info::PrefixCacheInfo;
use platform::{DeviceId, Event, Stream};
use storage::runtime::Run;
use tensor::{DType, Tensor};

pub use self::blocks::Blocks;
use self::host::{HostPage, HostTier};
pub use self::layout::{CacheLayout, GroupLayout, StateCells};
use self::planes::Planes;
pub(crate) use self::planes::{SplitRelease, SplitRestore};
use self::scratch::ScratchPages;
pub(crate) use self::scratch::bytes as scratch_bytes;
pub(crate) use self::segments::PlaneSegment;
use self::tables::PageTables;
use crate::error::{Error, Result};
use crate::memory::allocation::Storage;
use crate::memory::client::StorageClient;
use crate::memory::exclusive::ExclusiveStorage;
use crate::memory::lend;
use crate::memory::tables::Change;

/// The bytes the trtllm-gen paged-attention kernel takes as its workspace: what
/// [`KvCacheConfig::workspace_bytes`] is for a model that attends through it.
pub(crate) const ATTENTION_WORKSPACE_BYTES: u64 = 512 << 20;

/// A rank's KV cache as it is opened: the model's layout and the capacity the rank resolved
/// for it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KvCacheConfig {
    /// The cache's layout, validated ([`CacheLayout::validated`]).
    pub layout: Arc<CacheLayout>,
    /// Units of the pool, the padding unit included.
    pub units: u32,
    /// Request slots: slots `1..=slots` own a row of every pooled table.
    pub slots: u32,
    /// Pages per row of a pooled table: the pages a request of the model's length holds.
    pub width: u32,
    /// The segments the value planes are made of on a device ([`segments`]), which hold `units`
    /// units; `None` for planes that are not split.
    pub segments: Option<Vec<PlaneSegment>>,
    /// The bytes of the attention workspace a forward is lent.
    pub workspace_bytes: u64,
}

impl KvCacheConfig {
    /// The device bytes the cache holds beside its planes: the pooled page tables and the
    /// attention workspace.
    pub(crate) fn fixed_bytes(&self) -> u64 {
        PageTables::device_bytes(&self.layout, self.slots, self.width) + self.workspace_bytes
    }

    /// Checks what the cache's tensors rely on: a workspace, at least one attention group, each
    /// of pages of one unit that fill a plane, and a pool that holds a state block when the
    /// layout keeps a state group.
    fn check(&self) -> Result<()> {
        if self.layout.attention_groups() == 0 {
            return Err(Error::Invalid("a KV cache needs an attention group".into()));
        }
        // A state block takes units past the padding unit.
        if self.layout.state_units() >= self.units {
            return Err(Error::Invalid(format!(
                "a pool of {} units holds no state block of {} units",
                self.units,
                self.layout.state_units()
            )));
        }
        if self.workspace_bytes == 0 {
            return Err(Error::Invalid(
                "a KV cache needs the attention workspace a forward is lent".into(),
            ));
        }

        self.layout.check_attention_pages()
    }
}

/// The numbers the buffer pool gave the regions the cache's memory is (the response to `Open`):
/// what tells a run a completion states, `(region, first unit, count)`, as units of the pool
/// or pages of the host tier.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct CacheRegions {
    /// The region of the pool's units on the device: unit `u` of it is the pool's unit `u`.
    pub units: u8,
    /// Per cache group, the host region of the group's pages: unit `u` of it is the group's host
    /// page `u`. `None` for a group whose pages have no host copy.
    pub host: Vec<Option<u8>>,
}

/// The KV cache of one rank: its planes, page tables, workspace, host tier and scratch pages.
pub struct KvCacheMemory {
    config: KvCacheConfig,
    planes: Planes,
    tables: PageTables,
    /// The regions of the cache's memory, once the buffer pool numbered them
    /// ([`Self::set_regions`]).
    regions: Option<CacheRegions>,
    /// The attention workspace on the device; `None` for a cache that holds no device.
    workspace: Option<Arc<Storage>>,
    /// The host tier, once the rank's parts of the host regions are mapped
    /// ([`Self::map_host_parts`]).
    host: Option<HostTier>,
    /// The scratch pages of shadow forwards, once opened ([`Self::open_scratch`]).
    scratch: Option<ScratchPages>,
    /// Per-unit flag indicating that a pool unit may contain raw state bytes whose dtype differs
    /// from the attention cache's element type and therefore must have its value planes zeroed
    /// once before reuse as an attention KV page. Always empty when
    /// `config.layout.state_may_poison_attention()` is `false`.
    dirty_values: Vec<bool>,
}

impl KvCacheMemory {
    /// Request slots configured for this cache.
    pub fn slots(&self) -> u32 {
        self.config.slots
    }

    /// Pool units configured for this cache, including the padding unit.
    pub fn units(&self) -> u32 {
        self.config.units
    }

    /// Page-table row width configured for this cache.
    pub fn width(&self) -> u32 {
        self.config.width
    }

    /// The plane segments configured for this cache, if any.
    #[cfg(test)]
    pub(crate) fn plane_segments(&self) -> Option<&[PlaneSegment]> {
        self.config.segments.as_deref()
    }

    /// A cache that holds no device: its tensors are meta tensors of the shapes and element
    /// types the cache of `config` has, its page tables are on the host alone, and its device
    /// work is refused or does nothing.
    ///
    /// # Errors
    ///
    /// A config whose layout the cache's tensors cannot state.
    pub(crate) fn meta(config: KvCacheConfig) -> Result<Self> {
        config.check()?;

        Ok(Self {
            planes: Planes::meta(Arc::clone(&config.layout), config.units)?,
            tables: PageTables::meta(
                Arc::clone(&config.layout),
                config.slots,
                config.width,
                config.units,
            )?,
            workspace: None,
            regions: None,
            host: None,
            scratch: None,
            dirty_values: if config.layout.state_may_poison_attention() {
                vec![true; config.units as usize]
            } else {
                Vec::new()
            },
            config,
        })
    }

    /// Opens the cache of `config` on `device`: takes its planes from
    /// `owner` (the rank's Storage Server client, or storage local to the process), addressed by
    /// `device` and each of `peers` (`Storage::peers`), allocates its page tables and workspace,
    /// and resets what was created of the planes for this rank on `stream`, which is synchronized
    /// before returning.
    ///
    /// # Errors
    ///
    /// A config whose layout the cache's tensors cannot state, segments that do not hold the
    /// config's units, or a storage `owner` or the device refuses.
    pub fn open(
        config: KvCacheConfig,
        (device, peers): (DeviceId, &[DeviceId]),
        owner: &dyn ExclusiveStorage,
        stream: &Stream,
    ) -> Result<Self> {
        config.check()?;

        let planes = Planes::open(
            Arc::clone(&config.layout),
            config.units,
            config.segments.as_deref(),
            (device, peers),
            owner,
            stream,
        )?;
        let tables = PageTables::open(
            Arc::clone(&config.layout),
            config.slots,
            config.width,
            config.units,
            device,
            stream,
        )?;
        let workspace = Storage::linear(device, config.workspace_bytes as usize)?;

        let dirty_values = if config.layout.state_may_poison_attention() {
            vec![true; config.units as usize]
        } else {
            Vec::new()
        };

        Ok(Self {
            config,
            planes,
            tables,
            workspace: Some(workspace),
            regions: None,
            host: None,
            scratch: None,
            dirty_values,
        })
    }

    /// The cache's layout.
    pub(crate) fn layout(&self) -> &Arc<CacheLayout> {
        &self.config.layout
    }

    /// The attention group `group`'s layout.
    fn attention(&self, group: usize) -> Result<&GroupLayout> {
        self.config.layout.attention_group(group)
    }

    /// The pooled page table of attention group `group`, `[slots + 1, width]` U32: row `s - 1`
    /// of request slot `s` names the unit of each of its logical pages, and the last row, the
    /// padding row, and every page a slot does not hold name unit 0. A forward gathers its
    /// batch's rows from it.
    ///
    /// # Errors
    ///
    /// A group that is no attention group of the cache.
    pub(crate) fn page_table(&self, group: usize) -> Result<Tensor> {
        self.attention(group)?;
        self.tables.table(group)
    }

    /// The writable bits of attention group `group`'s pooled page table, `[slots + 1, width]`
    /// U32 (`PageTables::writable_table`): what a kernel that computes write positions on the
    /// device from the table reads before it writes an entry's block.
    ///
    /// # Errors
    ///
    /// A group that is no attention group of the cache.
    pub(crate) fn writable_table(&self, group: usize) -> Result<Tensor> {
        self.attention(group)?;
        self.tables.writable_table(group)
    }

    /// The pooled page table of attention group `group` as the host holds it,
    /// `[slots + 1, width]` row-major: what the device's table holds once the changes applied
    /// so far completed.
    ///
    /// # Errors
    ///
    /// A group that is no attention group of the cache.
    ///
    /// The tests' view of the device's tables: no serving path reads it, and a meta cache's
    /// tables hold no device bytes to read instead.
    #[cfg(test)]
    pub(crate) fn host_table(&self, group: usize) -> Result<&[u32]> {
        self.tables.host_table(group)
    }

    /// The attention workspace, `[workspace_bytes]` U8.
    pub(crate) fn workspace(&self) -> Result<Tensor> {
        let shape = [self.config.workspace_bytes as usize];

        match &self.workspace {
            // SAFETY: the cache owns the workspace for as long as it lives, and only the
            // forwards of the runner that holds the cache, one at a time, address it.
            Some(storage) => unsafe { storage.external(0, shape.as_slice(), DType::U8) },
            // SAFETY: a meta tensor has no data and its address is never read.
            None => unsafe { lend(0, shape.as_slice(), DType::U8, None) },
        }
    }

    /// Attention group `group` as a forward is lent it ([`Blocks`]): every layer's planes over
    /// the group's blocks, a block being a unit, with `tables`, the group's pooled table
    /// ([`Self::page_table`], `[slots + 1, width]` U32) a step gathers its rows of, their
    /// writable bits ([`Self::writable_table`]), and the attention workspace.
    ///
    /// The planes are over the cache's memory: they are used only while the cache lives.
    ///
    /// # Errors
    ///
    /// A group that is no attention group of the cache.
    pub fn lend(&self, group: usize, tables: Tensor) -> Result<Blocks> {
        let layout = self.attention(group)?;
        let writable = self.writable_table(group)?;
        self.planes
            .blocks(layout, (tables, writable), self.workspace()?)
    }

    /// The cache as the rank reports it to the engine: its layout, units, plane runs and
    /// segments.
    pub fn info(&self) -> PrefixCacheInfo {
        PrefixCacheInfo {
            plane_runs: self.planes.runs().to_vec(),
            segments: self
                .planes
                .segments()
                .map(<[_]>::to_vec)
                .unwrap_or_default(),
            held_segments: self.planes.held_segments(),
            ..self.config.layout.info(self.config.units)
        }
    }

    /// The segments the value planes are made of, in unit order; `None` for planes that are not
    /// split.
    pub fn segments(&self) -> Option<&[crate::memory::pool::info::CacheSegment]> {
        self.planes.segments()
    }

    /// The bytes the planes map on the device; a sleeping rank's segments are not in it.
    pub(crate) fn mapped_bytes(&self) -> u64 {
        self.planes.mapped_bytes()
    }

    /// Whether `region` is the pool's region, as [`Self::set_regions`] stated it.
    fn is_units(&self, region: u8) -> bool {
        self.regions
            .as_ref()
            .is_some_and(|regions| regions.units == region)
    }

    /// The segment table of the device region `region` as this rank holds it, with the device
    /// bytes one unit of its split memory takes, which a segment gives back per unit: the pool's
    /// value planes (`CacheLayout::split_bytes`). `None` for a region that is none of the
    /// cache's or whose memory is not split.
    pub(crate) fn segment_table(
        &self,
        region: u8,
    ) -> Option<(crate::memory::pool::info::CacheTable, u64)> {
        if !self.is_units(region) {
            return None;
        }
        let (segments, held, unit_bytes) = (
            self.planes.segments()?,
            self.planes.held_segments(),
            self.planes.unit_bytes(),
        );
        let table = crate::memory::pool::info::CacheTable {
            segments: segments.to_vec(),
            held,
        };
        Some((table, unit_bytes))
    }

    /// The device bytes one unit of the pool's planes takes, which a segment gives back per unit
    /// (`CacheLayout::split_bytes`).
    pub(crate) fn unit_bytes(&self) -> u64 {
        self.planes.unit_bytes()
    }

    /// The device regions of the cache whose memory is split into segments, by number: the
    /// pool's. Empty before [`Self::set_regions`].
    pub(crate) fn split_regions(&self) -> Vec<u8> {
        match &self.regions {
            Some(regions) if self.planes.segments().is_some() => vec![regions.units],
            _ => Vec::new(),
        }
    }

    /// States the regions of the cache's memory, as the buffer pool numbered them in its
    /// response to `Open`: what [`Self::copy`] tells the runs of a copy by. They are the same
    /// for the life of the session.
    ///
    /// # Errors
    ///
    /// Regions stated for another number of cache groups than the layout's.
    pub(crate) fn set_regions(&mut self, regions: CacheRegions) -> Result<()> {
        let groups = self.config.layout.group_count();
        if regions.host.len() != groups {
            return Err(Error::Invalid(format!(
                "host regions stated for {} cache groups of a cache of {groups}",
                regions.host.len()
            )));
        }
        self.regions = Some(regions);
        Ok(())
    }

    /// Whether `region` is memory of the cache, as [`Self::set_regions`] stated it: its units
    /// or a cache group's host pages. A cache whose regions are not stated holds none.
    pub(crate) fn holds(&self, region: u8) -> bool {
        self.regions
            .as_ref()
            .is_some_and(|regions| regions.units == region || regions.host.contains(&Some(region)))
    }

    /// Applies `changes`, the rank's device block table's changes since it was last written
    /// (`BlockTables::changes`), on `stream` for a cache on a device and with `None` for
    /// one that holds none: the units of each entry the buffer pool allocated since are reset
    /// (flags cleared, scales set to one, values left: a block is written before it is read),
    /// and the attention groups' pooled rows that changed are written. A change of a class
    /// past the cache groups is no cache's and is skipped, and so is the reset of a state group's
    /// block, whose fields a forward or a copy writes whole before one reads them.
    /// Every change is checked before anything is issued.
    ///
    /// The order is the one a batch needs: the forward that follows on `stream` reads the
    /// pooled rows and writes the reset units.
    ///
    /// # Errors
    ///
    /// A change the pooled tables refuse, a reset of units outside the pool or of the padding
    /// unit, or a stream stated for a cache that holds no device, or the reverse.
    pub fn apply(&mut self, changes: &[Change], stream: Option<&Stream>) -> Result<()> {
        if self.planes.device_id().is_some() != stream.is_some() {
            return Err(Error::Invalid(
                "a cache's changes are applied on a stream exactly when it is on a device".into(),
            ));
        }

        let groups = self.config.layout.group_count();
        let state = self.config.layout.state_group();
        let track_dirty = !self.dirty_values.is_empty();
        let mut resets = Vec::new();
        for change in changes {
            // A state block is written whole by its first forward or copy before one reads it.
            // When state fields use a different element type than attention KV planes (e.g. F32
            // state beside a BF16 KV cache), mark those units dirty so recycling them as
            // attention pages later clears their value planes once.
            if Some(usize::from(change.class)) == state {
                if track_dirty && let Some((_, first, count)) = change.run {
                    let end = (first as usize)
                        .saturating_add(count as usize)
                        .min(self.dirty_values.len());
                    for flag in &mut self.dirty_values[(first as usize).min(end)..end] {
                        *flag = true;
                    }
                }
                continue;
            }
            let Some((_, first, count)) = change.run.filter(|_| change.reset) else {
                continue;
            };
            if usize::from(change.class) >= groups {
                continue;
            }
            if first == 0 || u64::from(first) + u64::from(count) > u64::from(self.config.units) {
                return Err(Error::Invalid(format!(
                    "the block at position {} of class {} of request slot {} takes units \
                     {first}..{} of a pool of units 1..{}",
                    change.position,
                    change.class,
                    change.slot,
                    u64::from(first) + u64::from(count),
                    self.config.units
                )));
            }
            resets.push((first, count));
        }

        // The pooled tables check every change before they write a row.
        self.tables.apply(changes, stream)?;

        // Reset flags and scales for every newly allocated attention page. Value planes are
        // zeroed only for units that could hold incompatible state-group bit patterns (such as
        // F32 state recycled into a BF16 KV cache), avoiding redundant multi-megabyte memsets on
        // same-dtype hybrid caches (e.g. BF16 state + BF16 KV) and on recycled attention pages.
        if let Some(stream) = stream {
            let merged = merge_runs(resets);
            if !merged.is_empty() {
                self.planes.set_units_private(&merged, true)?;
            }
            for (first, count) in merged {
                if !track_dirty {
                    self.planes.reset_units(first, count, false, stream)?;
                    continue;
                }
                let mut cursor = first;
                let end = first + count;
                while cursor < end {
                    let dirty = self.dirty_values[cursor as usize];
                    let run_start = cursor;
                    while cursor < end && self.dirty_values[cursor as usize] == dirty {
                        cursor += 1;
                    }
                    self.planes
                        .reset_units(run_start, cursor - run_start, dirty, stream)?;
                    // A unit is clean once its value fill was issued: a failed fill leaves it
                    // dirty, and the changes, which stay stated, fill it again.
                    if dirty {
                        self.dirty_values[run_start as usize..cursor as usize].fill(false);
                    }
                }
            }
        }
        Ok(())
    }

    /// Reports whether applying `transitions` requires upgrading any currently-`ReadOnly` mapped
    /// segment of this cache's device unit region back to `ReadWrite`.
    pub(crate) fn needs_writable_protections(&self, transitions: &[(Run, bool)]) -> bool {
        let Some(regions) = self.regions.as_ref() else {
            return false;
        };
        let unit_region = regions.units;
        let ordered: Vec<(u32, u32, bool)> = transitions
            .iter()
            .filter_map(|&((region, first, count), writable)| {
                (region == unit_region && count > 0).then_some((first, count, writable))
            })
            .collect();
        self.planes.needs_writable_protections(&ordered)
    }

    /// Applies V1 read-only / read-write hardware protection transitions from
    /// [`BlockTables::protections`] for runs belonging to this cache's device unit region,
    /// preserving exact chronological order so a commit followed by a
    /// private reallocation of the same unit leaves the unit writable. When `apply_readonly` is
    /// `false`, `ReadWrite -> ReadOnly` downgrades are deferred to
    /// [`Self::flush_readonly_protections`].
    pub(crate) fn apply_protections(
        &mut self,
        transitions: &[(Run, bool)],
        apply_readonly: bool,
    ) -> Result<()> {
        let Some(regions) = self.regions.as_ref() else {
            return Ok(());
        };
        let unit_region = regions.units;
        let ordered: Vec<(u32, u32, bool)> = transitions
            .iter()
            .filter_map(|&((region, first, count), writable)| {
                (region == unit_region && count > 0).then_some((first, count, writable))
            })
            .collect();
        self.planes
            .apply_unit_protections(&ordered, apply_readonly)
    }

    /// Flushes deferred V1 `ReadWrite -> ReadOnly` segment downgrades at a settled boundary.
    pub(crate) fn flush_readonly_protections(&mut self) -> Result<()> {
        self.planes.flush_readonly_protections()
    }

    /// Maps the cache's host tier: part `part` (the rank's index in its worker group) of each
    /// cache group's host region at the rank's host's Storage Server through `client`, whose
    /// copies run on `stream`, the rank's copy stream. `regions` names, per cache group, the host
    /// region of its pages as the session's layout states it (unit `u` of the region is page `u`
    /// of the group), or `None` for a group whose pages have no host copy; the open session must
    /// state them.
    ///
    /// # Errors
    ///
    /// A cache that holds no device, one whose host tier is mapped already, or regions stated
    /// for another number of cache groups; the server's refusal.
    pub(crate) fn map_host_parts(
        &mut self,
        client: &StorageClient,
        (regions, part): (&[Option<&str>], u32),
        stream: Stream,
    ) -> Result<()> {
        let device = self.planes.device_id().ok_or(Error::State(
            "the cache holds no device: it maps no host tier",
        ))?;
        if self.host.is_some() {
            return Err(Error::State("the cache's host tier is mapped already"));
        }

        let layout = &self.config.layout;
        if regions.len() != layout.group_count() {
            return Err(Error::Invalid(format!(
                "host regions stated for {} cache groups of a cache of {}",
                regions.len(),
                layout.group_count()
            )));
        }

        self.host = Some(HostTier::map(
            client,
            layout,
            device,
            (regions, part),
            stream,
        )?);
        Ok(())
    }

    /// The page identity of each cache group for weights of `fingerprint`
    /// (`PrefixCacheInfo::identities`).
    pub(crate) fn page_identities(&self, fingerprint: &str) -> Vec<storage::Key> {
        host::page_identities(&self.config.layout, fingerprint)
    }

    /// The host tier, or the refusal of a cache that maps none.
    fn host(&self) -> Result<&HostTier> {
        self.host.as_ref().ok_or_else(|| {
            Error::Invalid(
                "a copy reads or writes host pages and the cache maps no host tier".into(),
            )
        })
    }

    /// Issues `copies`, the copies of the blocks a batch runs, each from a run to a run as the
    /// buffer pool's `Copy` states them (`BlockTables::start_copy`), on `stream` for a cache on
    /// a device and with `None` for one that holds none, whose copies are checked and issue
    /// nothing. Returns the events recorded behind them on each stream they were issued on,
    /// which the batch's end waits on.
    ///
    /// The regions of the runs ([`CacheRegions`]) tell each copy:
    ///
    /// - units to units, a clone: every field of each unit is copied, in order, on `stream`
    ///   ([`Planes::copy_units`]);
    /// - a group's host page to units, a load, and units to a group's host page, a store: on
    ///   the copy stream, through the host tier, a state block's as any page's.
    ///
    /// A copy writes only its destination, which no table entry names until the copy is
    /// reported done, and reads a source the buffer pool holds until then: nothing orders it
    /// against the forwards of the batch. Every copy is checked before anything is issued, and
    /// when an issue fails after others were issued, the streams are waited for before the
    /// failure returns.
    ///
    /// # Errors
    ///
    /// A cache whose regions are not stated; a copy between regions that are no cache memory,
    /// of runs of different units or a host run of more than one page; units outside the pool
    /// or the padding unit; a host copy on a cache that maps no host tier; a stream stated for a
    /// cache that holds no device, or the reverse; the driver's refusal.
    pub(crate) fn copy(
        &mut self,
        copies: &[(Run, Run)],
        stream: Option<&Stream>,
    ) -> Result<Vec<Event>> {
        if copies.is_empty() {
            return Ok(Vec::new());
        }
        if self.planes.device_id().is_some() != stream.is_some() {
            return Err(Error::Invalid(
                "a cache's copies are issued on a stream exactly when it is on a device".into(),
            ));
        }
        let regions = self.regions.as_ref().ok_or(Error::State(
            "the regions of the cache's memory are not stated: no copy names its runs",
        ))?;

        // The group whose host pages `region` holds.
        let group_of = |regions: &[Option<u8>], region: u8| {
            regions
                .iter()
                .position(|held| *held == Some(region))
                .map(|group| group as u32)
        };
        let page = |run: Run| -> Result<u64> {
            match run {
                (_, page, 1) => Ok(u64::from(page)),
                (region, first, count) => Err(Error::Invalid(format!(
                    "a host copy names {count} pages from page {first} of region {region}, and \
                     a block's host copy is one page"
                ))),
            }
        };

        // A device run is the pool's units, of every cache group.
        let device = |region: u8| region == regions.units;
        let (mut units, mut loads, mut stores) = (Vec::new(), Vec::new(), Vec::new());
        for &(from, to) in copies {
            let (source, destination) = (device(from.0), device(to.0));

            match (source, destination) {
                (true, true) if from.2 == to.2 => {
                    units.extend((0..from.2).map(|unit| (from.1 + unit, to.1 + unit)));
                }
                (true, true) => {
                    return Err(Error::Invalid(format!(
                        "a copy of {} units into {}",
                        from.2, to.2
                    )));
                }
                (false, true) => {
                    let block = to.1..to.1 + to.2;
                    if let Some(group) = group_of(&regions.host, from.0) {
                        loads.push((group, page(from)?, block));
                    } else {
                        return Err(Error::Invalid(format!(
                            "a copy into the cache's units reads region {}, which is none of \
                             its host pages",
                            from.0
                        )));
                    }
                }
                (true, false) => {
                    let group = group_of(&regions.host, to.0).ok_or_else(|| {
                        Error::Invalid(format!(
                            "a copy of the cache's units writes region {}, which is none of its \
                             host pages",
                            to.0
                        ))
                    })?;
                    stores.push((group, page(to)?, from.1..from.1 + from.2));
                }
                (false, false) => {
                    return Err(Error::Invalid(format!(
                        "a copy from region {} to region {} touches none of the cache's units",
                        from.0, to.0
                    )));
                }
            }
        }

        // Every unit is checked before anything is issued: a block of the pool never holds the
        // padding unit.
        self.planes.check_copies(&units)?;
        let paged: Vec<&HostPage> = loads.iter().chain(&stores).collect();
        for (_, _, block) in &paged {
            if block.start == 0 || block.end > self.config.units {
                return Err(Error::Invalid(format!(
                    "a host copy names units {}..{} of a pool of units 1..{}",
                    block.start, block.end, self.config.units
                )));
            }
        }
        if !paged.is_empty() {
            let _ = self.host()?;
        }

        let Some(stream) = stream else {
            return Ok(Vec::new());
        };
        // Any device destination run (device-to-device clone or host-to-device load) will be
        // written before `Finish` inserts it into the page table; ensure its VMM segments are
        // writable (`ReadWrite`) ahead of issuing the copy, settling `stream` first if any mapped
        // segment must flip hardware protection via `cuMemSetAccess`.
        let dest_runs: Vec<(u32, u32)> = copies
            .iter()
            .filter(|&&(_, to)| device(to.0) && to.2 > 0)
            .map(|&(_, to)| (to.1, to.2))
            .collect();
        if !dest_runs.is_empty() {
            if !self.dirty_values.is_empty() {
                for &(first, count) in &dest_runs {
                    let end = (first as usize)
                        .saturating_add(count as usize)
                        .min(self.dirty_values.len());
                    for flag in &mut self.dirty_values[(first as usize).min(end)..end] {
                        *flag = true;
                    }
                }
            }
            let dest_transitions: Vec<(u32, u32, bool)> = dest_runs
                .iter()
                .map(|&(first, count)| (first, count, true))
                .collect();
            if self.planes.needs_writable_protections(&dest_transitions) {
                stream.synchronize()?;
            }
            self.planes.set_units_private(&dest_runs, true)?;
        }
        let host = if paged.is_empty() {
            None
        } else {
            Some(self.host()?)
        };
        let mut events = Vec::with_capacity(2);
        if !units.is_empty() {
            let cloned = Event::new(platform::EventFlags::default());
            let issued = (|| -> Result<()> {
                self.planes.copy_units(&units, stream)?;
                cloned.record(stream)?;
                Ok(())
            })();
            if let Err(error) = issued {
                // The clones issued before the failure end before it is reported.
                if let Err(waited) = stream.synchronize() {
                    tracing::error!(%waited, "the batch's stream failed after a copy failed");
                }
                return Err(error);
            }
            events.push(cloned);
        }

        if let Some(host) = host {
            match host.copy(&self.config.layout, &self.planes, &loads, &stores) {
                Ok(copied) => events.extend(copied),
                Err(error) => {
                    // The host copies settled their own stream; the clones end too before the
                    // failure is reported.
                    for event in &events {
                        if let Err(waited) = event.synchronize() {
                            tracing::error!(%waited, "a clone failed after a copy failed");
                        }
                    }
                    return Err(error);
                }
            }
        }
        Ok(events)
    }

    /// Prepares the restoration of the first `limit` given-back segments (or all) of `region`
    /// so the caller can allocate, publish, and reset them outside the cache lock and worker
    /// thread, then call [`Self::commit_wake`].
    pub(crate) fn prepare_wake(
        &self,
        region: u8,
        limit: Option<u32>,
    ) -> Result<Option<SplitRestore>> {
        if self.is_units(region) && self.planes.segments().is_some() {
            return self.planes.prepare_restore(limit);
        }
        Ok(None)
    }

    /// Commits a finished [`SplitRestore`] prepared by [`Self::prepare_wake`].
    pub(crate) fn commit_wake(&mut self, region: u8, held: u32) {
        if self.is_units(region) {
            self.planes.commit_restore(held);
        }
    }

    /// Marks the segments of `region` from `first` on as withdrawn under the cache lock and
    /// returns the unmap/Storage-Server work to execute off the worker thread and cache lock.
    pub(crate) fn detach_release(
        &mut self,
        region: u8,
        first: u32,
    ) -> Result<Option<SplitRelease>> {
        if self.is_units(region) {
            return self.planes.detach_release(first);
        }
        Err(Error::Invalid(format!(
            "region {region} is none of the cache's device regions"
        )))
    }

    /// Reconciles the held-segment count against actual storage mappings after a failed
    /// detached [`SplitRelease::run`].
    pub(crate) fn reconcile_released(&mut self) -> Result<()> {
        self.planes.reconcile_released()
    }

    /// Opens the scratch page set of shadow forwards, `pages` pages, whose table rows are as
    /// wide as the set or the cache's pooled tables, whichever is narrower: taken from the
    /// scratch pool of `allocator` and prepared on `stream` for a cache on a device
    /// ([`scratch::bytes`] of them), and with `None` a set of meta tensors for a cache that
    /// holds none.
    ///
    /// # Errors
    ///
    /// A set opened twice, a set of no pages, a device stated for a cache that holds none or
    /// the reverse, or a pool that cannot hold the set.
    pub(crate) fn open_scratch(
        &mut self,
        pages: u32,
        device: Option<(&mut dyn crate::memory::allocation::PoolAllocator, &Stream)>,
    ) -> Result<()> {
        if self.scratch.is_some() {
            return Err(Error::State("the cache's scratch pages are open already"));
        }
        if self.planes.device_id().is_some() != device.is_some() {
            return Err(Error::Invalid(
                "scratch pages are taken from a device's pool exactly when the cache is on one"
                    .into(),
            ));
        }

        let layout = Arc::clone(&self.config.layout);
        let width = self.config.width;
        self.scratch = Some(match device {
            Some((allocator, stream)) => {
                ScratchPages::open(layout, pages, width, allocator, stream)?
            }
            None => ScratchPages::meta(layout, pages, width)?,
        });
        Ok(())
    }

    /// The scratch page set, or the refusal of a cache that opened none.
    fn scratch(&self) -> Result<&ScratchPages> {
        self.scratch.as_ref().ok_or(Error::State(
            "the cache's scratch pages are not open: a shadow forward has no pages to write",
        ))
    }

    /// The pages the scratch set holds, which a shadow forward's rows share; zero before it is
    /// opened.
    pub(crate) fn scratch_capacity(&self) -> u32 {
        self.scratch.as_ref().map_or(0, ScratchPages::pages)
    }

    /// Attention group `group` over the scratch pages, in the shape [`Self::lend`] lends it with
    /// the set's pages in place of the pool's units and `tables` its rows' pages.
    ///
    /// # Errors
    ///
    /// A cache whose scratch pages are not open, or a group that is no attention group.
    pub(crate) fn lend_scratch(&self, group: usize, tables: Tensor) -> Result<Blocks> {
        let layout = self.attention(group)?;
        self.scratch()?.blocks(layout, tables, self.workspace()?)
    }

    /// The scratch set's page table, `[pages, width]` U32, for every attention group: row `i`
    /// names the set's pages from page `i` on, so a row of a shadow forward whose pages begin at
    /// page `i` gathers row `i`.
    ///
    /// # Errors
    ///
    /// A cache whose scratch pages are not open.
    pub(crate) fn scratch_table(&self) -> Result<Tensor> {
        self.scratch()?.table()
    }

    /// The fields of the model's overwritten contexts over the scratch page set, as
    /// [`Self::state_views`] lends them over the pool: the views a paired forward advances its
    /// rows' states in, a block of the set being as many of its pages as a block of the state
    /// group is units.
    ///
    /// # Errors
    ///
    /// A cache without a state group or whose scratch pages are not open, or fields that are not
    /// the layout's.
    pub(crate) fn scratch_state_views(
        &self,
        fields: &[Vec<crate::memory::context::StateField>],
    ) -> Result<Vec<Vec<Tensor>>> {
        if self.config.layout.state_group().is_none() {
            return Err(Error::Invalid("the cache keeps no state group".into()));
        }
        self.scratch()?.state_views(fields)
    }

    /// Copies what a batch's rows have cached in attention group `group` into their scratch
    /// pages on `stream`, before a shadow forward: `slots` are the rows' request slots
    /// (`nn::NO_SLOT` for a padding row), `lengths` the keys each row has cached and `first`
    /// the first scratch page the set hands each row. A row of no keys, or a padding row, copies
    /// nothing.
    ///
    /// # Errors
    ///
    /// A cache that holds no device or whose scratch pages are not open; a row whose slot
    /// holds no entry of the group, whose keys need more pages than its slot's table names, or
    /// whose pages lie past the set's.
    pub(crate) fn copy_history(
        &self,
        group: usize,
        slots: &[u32],
        lengths: &[u32],
        first: &[u32],
        stream: &Stream,
    ) -> Result<()> {
        let layout = self.attention(group)?;
        let scratch = self.scratch()?;
        if slots.len() != lengths.len() || slots.len() != first.len() {
            return Err(Error::Invalid(format!(
                "a shadow forward names {} slots, {} lengths and {} first pages",
                slots.len(),
                lengths.len(),
                first.len()
            )));
        }

        let table = self.tables.host_table(group)?;
        let width = self.tables.width() as usize;
        let sub_page = layout.block_size / self.config.layout.group_span(layout);
        let mut history = Vec::with_capacity(slots.len());
        for ((slot, length), first) in slots.iter().zip(lengths).zip(first) {
            if *slot == nn::NO_SLOT || *length == 0 {
                continue;
            }
            let held = length.div_ceil(sub_page) as usize;
            if held > width {
                return Err(Error::Invalid(format!(
                    "a row of {length} keys needs {held} pages of a table of {width}"
                )));
            }
            let row = self.tables.row(*slot)? as usize;
            let units = &table[row * width..row * width + held];
            if units.iter().all(|unit| *unit == 0) {
                return Err(Error::Invalid(format!(
                    "request slot {slot} holds no entry of cache group {group}"
                )));
            }
            history.push((*first, units.to_vec()));
        }

        scratch.copy_history(&self.planes, layout, &history, stream)
    }

    /// The fields of the model's overwritten contexts as a forward is lent them: per recurrent
    /// layer, per field of `fields`, the view `[frames, frame_elements]` of the planes from the
    /// field's cells on, in which the field of the state block whose first unit is `b` starts at
    /// element `b · frame_elements` (`Planes::state_views`). `fields` are the model's
    /// (`crate::memory::context::state_layers`), which the layout's cells were laid for.
    ///
    /// # Errors
    ///
    /// A cache without a state group, or fields that are not the layout's.
    pub(crate) fn state_views(
        &self,
        fields: &[Vec<crate::memory::context::StateField>],
    ) -> Result<Vec<Vec<Tensor>>> {
        if self.config.layout.state_group().is_none() {
            return Err(Error::Invalid("the cache keeps no state group".into()));
        }
        self.planes.state_views(fields)
    }

    /// The state group's pooled writable checkpoint table, `[slots + 1, width]` U32, or `None`
    /// for a cache with no state group.
    pub(crate) fn state_table(&self) -> Result<Option<Tensor>> {
        self.tables.state_table()
    }

    /// Issues `copies`, a batch's state copies, each a state block's first unit and the first
    /// unit of the block it is copied into: every unit of the block whole on `stream`, in stream
    /// order, before the forward that reads the destination. A cache that holds no device checks
    /// them and issues nothing.
    ///
    /// # Errors
    ///
    /// A cache without a state group, a block outside the pool or at the padding unit, a block
    /// copied into itself, or the driver's refusal.
    pub(crate) fn copy_states(&self, copies: &[(u32, u32)], stream: Option<&Stream>) -> Result<()> {
        let units = self.config.layout.state_units();
        if units == 0 {
            return Err(Error::Invalid("the cache keeps no state group".into()));
        }

        let mut pairs = Vec::with_capacity(copies.len() * units as usize);
        for &(from, to) in copies {
            for unit in 0..units {
                pairs.push((from + unit, to + unit));
            }
        }
        self.planes.check_copies(&pairs)?;
        match stream {
            // One copy per column and plane of each block's run of units.
            Some(stream) => self.planes.copy_runs(copies, units, stream),
            None => Ok(()),
        }
    }
}

/// Merges adjacent or overlapping `(first, count)` unit runs into sorted disjoint spans.
fn merge_runs(mut runs: Vec<(u32, u32)>) -> Vec<(u32, u32)> {
    runs.retain(|&(_, count)| count > 0);
    runs.sort_unstable();
    let mut merged: Vec<(u32, u32)> = Vec::with_capacity(runs.len());
    for (first, count) in runs {
        let end = first.saturating_add(count);
        match merged.last_mut() {
            Some((last_first, last_count)) if last_first.saturating_add(*last_count) >= first => {
                let last_end = last_first.saturating_add(*last_count).max(end);
                *last_count = last_end - *last_first;
            }
            _ => merged.push((first, count)),
        }
    }
    merged
}

#[cfg(test)]
mod tests {
    use crate::memory::context::StateField;
    use proto::request::PrefixCacheDtype;

    use super::*;

    /// The regions the tests number the cache's memory by: its units and the host pages of each
    /// of up to three groups.
    const UNITS: u8 = 0;
    const HOST: [u8; 3] = [4, 5, 6];

    /// A model of two attention layers of 4-token pages of one 4-wide head, a recurrent state
    /// of two layers whose blocks are three units, and a drafter of one layer, over sixteen
    /// units, two request slots and rows of four pages.
    fn config() -> KvCacheConfig {
        let state = vec![
            vec![StateField {
                name: "state".to_owned(),
                dtype: DType::U8,
                dims: vec![40],
            }];
            2
        ];
        let layout = CacheLayout::hybrid(4, 2, 1, 4, PrefixCacheDtype::Float8E4m3Fn, &state)
            .and_then(|layout| layout.with_appended("mtp", 1, 1, 4, 0))
            .expect("a hybrid layout with a secondary appended group");

        KvCacheConfig {
            layout: Arc::new(layout),
            units: 16,
            slots: 2,
            width: 4,
            segments: None,
            workspace_bytes: 1 << 10,
        }
    }

    /// A model of two attention groups of two layers each: full attention and a sliding
    /// window.
    fn two_groups() -> KvCacheConfig {
        let mut layout = CacheLayout::dense(4, 2, 1, 4, PrefixCacheDtype::BFloat16);
        let mut window = layout.group(0).expect("group 0").clone();
        window.policy = crate::batch::cache::ContextPolicy::windowed(8);
        window.layer_ids = vec![2, 3];
        layout.push_group_for_test(window);

        KvCacheConfig {
            layout: Arc::new(layout.validated().expect("two groups of two layers")),
            units: 16,
            slots: 2,
            width: 4,
            segments: None,
            workspace_bytes: 1 << 10,
        }
    }

    /// The changes that give `slot` the blocks of `units` in `class` from position 0, one unit
    /// each, allocated and so reset.
    fn allocated(slot: u32, class: u8, units: &[u32]) -> Vec<Change> {
        units
            .iter()
            .enumerate()
            .map(|(position, unit)| Change {
                slot,
                class,
                position: position as u32,
                run: Some((UNITS, *unit, 1)),
                reset: true,
                writable: true,
            })
            .collect()
    }

    /// The regions of a cache of `groups` cache groups whose pages have host copies: the hybrid
    /// layout of [`config`] for three and [`two_groups`] for two.
    fn regions(groups: usize) -> CacheRegions {
        CacheRegions {
            units: UNITS,
            host: HOST[..groups].iter().copied().map(Some).collect(),
        }
    }

    /// A cache that holds no device lends meta tensors of the shapes and element types the
    /// cache on a device has.
    #[test]
    fn a_cache_with_no_device_lends_tensors_of_its_shapes() -> Result<()> {
        let cache = KvCacheMemory::meta(config())?;
        assert_eq!(
            cache.workspace()?.device().location(),
            ops::meta().location()
        );

        // The attention group: one column per layer, FP8 with a scale and a flag per unit.
        let blocks = cache.lend(0, cache.page_table(0)?)?;
        assert_eq!((blocks.block_size, blocks.layers()), (4, 2));
        for layer in 0..2 {
            let (key, value) = blocks.planes(layer)?;
            assert_eq!(key.dims(), [16, 4, 1, 4]);
            assert_eq!(value.dims(), [16, 4, 1, 4]);
            assert_eq!(key.dtype(), DType::F8E4M3);
            let (key_initialized, _) = blocks.flags(layer)?;
            assert_eq!(key_initialized.dims(), [16, 1, 1, 1]);
            assert_eq!(key_initialized.dtype(), DType::U8);
            let scale = blocks.scales(layer)?.1.expect("an FP8 cache states scales");
            assert_eq!(
                (scale.dims(), scale.dtype()),
                (&[16, 1, 1, 1][..], DType::F32)
            );
        }

        // The secondary appended group: one layer over the two columns of a unit, blocks of an
        // attention block's positions, backed by its own pooled page table.
        let spanned = cache.lend(1, cache.page_table(1)?)?;
        assert_eq!((spanned.block_size, spanned.layers()), (4, 1));
        assert_eq!(spanned.planes(0)?.0.dims(), [2 * 16, 4, 1, 4]);
        assert_eq!(spanned.flags(0)?.0.dims(), [2 * 16, 1, 1, 1]);

        // The pooled table and the workspace.
        let table = cache.page_table(0)?;
        assert_eq!((table.dims(), table.dtype()), (&[3, 4][..], DType::U32));
        let workspace = cache.workspace()?;
        assert_eq!(
            (workspace.dims(), workspace.dtype()),
            (&[1 << 10][..], DType::U8)
        );

        // The state group (group 2) has no pooled attention table and no attention planes.
        assert!(cache.page_table(2).is_err());
        assert!(cache.lend(2, cache.page_table(0)?).is_err());
        Ok(())
    }

    /// The recurrent fields are lent as views of the pool's planes, one frame a unit from each
    /// field's cells on, so a state block's field starts at its first unit's frame; a state
    /// copy moves every unit of a block, and a cache without a state group lends none.
    #[test]
    fn a_state_block_is_lent_as_frames_of_the_pool_planes() -> Result<()> {
        let cache = KvCacheMemory::meta(config())?;
        let fields = vec![
            vec![StateField {
                name: "state".to_owned(),
                dtype: DType::U8,
                dims: vec![40],
            }];
            2
        ];

        // Each field's 40 bytes fill three 16-byte cells of a column of its own, from the block's
        // first unit: frames of a plane's 16 elements, one per unit of the pool.
        assert_eq!(cache.layout().state_units(), 3);
        let views = cache.state_views(&fields)?;
        assert_eq!(views.len(), 2);
        for layer in &views {
            assert_eq!(layer.len(), 1);
            assert_eq!(
                (layer[0].dims(), layer[0].dtype()),
                (&[16, 16][..], DType::U8)
            );
        }

        // Fields the layout was not laid for are refused.
        assert!(cache.state_views(&fields[..1]).is_err());

        // A restore copies the block's three units; a block at the padding unit or past the
        // pool is refused.
        cache.copy_states(&[(3, 6)], None)?;
        assert!(cache.copy_states(&[(0, 6)], None).is_err());
        assert!(cache.copy_states(&[(3, 14)], None).is_err());

        let stateless = KvCacheMemory::meta(two_groups())?;
        assert!(stateless.state_views(&fields).is_err());
        assert!(stateless.copy_states(&[(3, 6)], None).is_err());
        Ok(())
    }

    /// A model of two attention groups has a pooled table and planes per group.
    #[test]
    fn each_attention_group_has_its_planes_and_its_table() -> Result<()> {
        let mut cache = KvCacheMemory::meta(two_groups())?;

        for group in 0..2 {
            assert_eq!(cache.lend(group, cache.page_table(group)?)?.layers(), 2);
            assert_eq!(cache.page_table(group)?.dims(), [3, 4]);
        }

        // The groups' rows are apart: slot 1 holds other units in each.
        let changes = [allocated(1, 0, &[3, 4]), allocated(1, 1, &[9])].concat();
        cache.apply(&changes, None)?;
        assert_eq!(cache.host_table(0)?[..4], [3, 4, 0, 0]);
        assert_eq!(cache.host_table(1)?[..4], [9, 0, 0, 0]);
        Ok(())
    }

    /// The pooled table's last row names only the padding unit, whatever the slots hold, and
    /// slot `s`'s entries are row `s - 1`, which its slot gathers.
    #[test]
    fn the_padding_row_names_only_the_padding_unit() -> Result<()> {
        let mut cache = KvCacheMemory::meta(config())?;

        let changes = [allocated(1, 0, &[5, 6, 7]), allocated(2, 0, &[8])].concat();
        cache.apply(&changes, None)?;
        // A slot outside the two the cache holds names no row.
        assert!(cache.apply(&allocated(3, 0, &[9]), None).is_err());

        let rows = cache.host_table(0)?;
        let row = |row: usize| &rows[row * 4..(row + 1) * 4];
        assert_eq!(row(0), [5, 6, 7, 0]);
        assert_eq!(row(1), [8, 0, 0, 0]);
        assert_eq!(row(2), [0, 0, 0, 0]);
        assert!(rows.iter().all(|unit| *unit != nn::NO_SLOT));

        // Entries that left name the padding unit again.
        let left: Vec<Change> = (0..3)
            .map(|position| Change {
                slot: 1,
                class: 0,
                position,
                run: None,
                reset: false,
                writable: false,
            })
            .collect();
        cache.apply(&left, None)?;
        assert_eq!(cache.host_table(0)?[..4], [0, 0, 0, 0]);
        Ok(())
    }

    /// A reset is checked before anything is applied: an allocated block of the padding unit
    /// or past the pool changes nothing. A change of a class past the cache groups is none of
    /// the cache's.
    #[test]
    fn a_reset_of_units_outside_the_pool_is_refused() -> Result<()> {
        let mut cache = KvCacheMemory::meta(two_groups())?;
        let reset = |unit: u32, count: u32| Change {
            slot: 1,
            class: 0,
            position: 0,
            run: Some((UNITS, unit, count)),
            reset: true,
            writable: true,
        };

        for refused in [reset(0, 1), reset(16, 1), reset(15, 2)] {
            let message = cache
                .apply(&[refused], None)
                .expect_err("the reset is refused")
                .to_string();
            assert!(message.contains("units 1..16"), "{message}");
        }
        assert!(cache.host_table(0)?.iter().all(|unit| *unit == 0));

        let product = Change {
            class: 9,
            ..reset(40, 3)
        };
        cache.apply(&[product], None)?;
        Ok(())
    }

    /// A copy is told by the regions of its runs, and refused whole, naming its regions or
    /// units and the reason, when one of them is no copy of the cache's memory.
    #[test]
    fn a_copy_is_refused_by_its_regions_and_units() -> Result<()> {
        let mut cache = KvCacheMemory::meta(config())?;
        let clone = ((UNITS, 3, 1), (UNITS, 4, 1));

        // Runs mean nothing before the regions are stated, which name a host region for each
        // cache group.
        let unstated = cache.copy(&[clone], None).err().expect("no regions");
        assert!(matches!(unstated, Error::State(_)), "{unstated}");
        assert!(cache.set_regions(regions(2)).is_err());
        cache.set_regions(regions(3))?;

        let refused = |cache: &mut KvCacheMemory, copy: (Run, Run)| {
            cache
                .copy(&[clone, copy], None)
                .err()
                .expect("the copy is refused")
                .to_string()
        };
        assert!(refused(&mut cache, ((UNITS, 3, 1), (UNITS, 0, 1))).contains("padding unit"));
        assert!(
            refused(&mut cache, ((UNITS, 3, 1), (UNITS, 3, 1)))
                .contains("the destination is the source")
        );
        assert!(refused(&mut cache, ((UNITS, 3, 1), (UNITS, 16, 1))).contains("outside the pool"));
        assert!(refused(&mut cache, ((UNITS, 3, 2), (UNITS, 6, 1))).contains("2 units into 1"));
        assert!(refused(&mut cache, ((9, 3, 1), (UNITS, 6, 1))).contains("region 9"));
        assert!(refused(&mut cache, ((UNITS, 3, 1), (9, 6, 1))).contains("region 9"));
        assert!(
            refused(&mut cache, ((HOST[0], 3, 1), (HOST[1], 6, 1))).contains("none of the cache's")
        );
        assert!(refused(&mut cache, ((HOST[0], 3, 2), (UNITS, 6, 1))).contains("one page"));

        // A clone moves blocks of the pool of any unit count, a state block of three units as
        // any; a block's host page lies inside the pool.
        cache.copy(&[clone, ((UNITS, 5, 3), (UNITS, 8, 3))], None)?;
        assert!(refused(&mut cache, ((HOST[2], 0, 1), (UNITS, 14, 3))).contains("units 14..17"));

        // A copy through the host tier needs one, a state block's included.
        let load = cache
            .copy(&[((HOST[2], 0, 1), (UNITS, 6, 3))], None)
            .err()
            .expect("no host tier");
        assert!(load.to_string().contains("no host tier"), "{load}");
        Ok(())
    }

    /// What needs a device is refused by a cache that holds none, and what a profile run reads
    /// is not.
    #[test]
    fn a_cache_with_no_device_refuses_device_work() -> Result<()> {
        let mut cache = KvCacheMemory::meta(config())?;

        assert_eq!(cache.mapped_bytes(), 0);
        assert!(cache.segments().is_none());
        assert!(cache.detach_release(UNITS, 0).is_err());

        cache.set_regions(regions(3))?;
        assert!(cache.copy(&[], None)?.is_empty());
        let refused = cache
            .copy(&[((UNITS, 1, 1), (HOST[0], 0, 1))], None)
            .err()
            .expect("no host tier is mapped");
        assert!(refused.to_string().contains("no host tier"), "{refused}");

        // The report states the layout and no storage.
        let info = cache.info();
        assert_eq!((info.num_units, info.groups.len()), (16, 3));
        assert!(info.plane_runs.is_empty() && info.segments.is_empty());
        Ok(())
    }

    /// The scratch page set of a cache with no device is a set of meta tensors in the cache's
    /// page shape.
    #[test]
    fn scratch_pages_have_the_caches_page_shape() -> Result<()> {
        let mut cache = KvCacheMemory::meta(two_groups())?;
        assert_eq!(cache.scratch_capacity(), 0);
        assert!(cache.lend_scratch(0, cache.page_table(0)?).is_err());

        cache.open_scratch(12, None)?;
        assert_eq!(cache.scratch_capacity(), 12);
        assert!(cache.open_scratch(12, None).is_err());

        let blocks = cache.lend_scratch(1, cache.scratch_table()?)?;
        assert_eq!(blocks.layers(), 2);
        assert_eq!(blocks.planes(0)?.0.dims(), [12, 4, 1, 4]);

        // A table row for every page of the set, as wide as the set or the pooled tables.
        let width = cache.width().min(12) as usize;
        assert_eq!(cache.scratch_table()?.dims(), [12, width]);
        Ok(())
    }

    /// A runner is built on one thread and moved to the worker thread with the cache it holds.
    #[test]
    fn the_cache_moves_to_the_worker_thread() {
        fn moves<T: Send>() {}

        moves::<KvCacheMemory>();
    }

    /// A layout the cache's tensors cannot state is refused when the cache is made.
    #[test]
    fn a_layout_the_tensors_cannot_state_is_refused() {
        // An attention page of two units.
        let mut config = two_groups();
        let mut layout = (*config.layout).clone();
        layout.set_units_per_page_for_test(0, 2);
        config.layout = Arc::new(layout);
        let refused = KvCacheMemory::meta(config)
            .err()
            .expect("a page of two units");
        assert!(matches!(refused, Error::Unsupported(_)), "{refused}");

        // A pool of the padding unit alone.
        let mut config = two_groups();
        config.units = 1;
        assert!(KvCacheMemory::meta(config).is_err());

        // No request slot.
        let mut config = two_groups();
        config.slots = 0;
        assert!(KvCacheMemory::meta(config).is_err());

        // No attention workspace.
        let mut config = two_groups();
        config.workspace_bytes = 0;
        assert!(KvCacheMemory::meta(config).is_err());
    }

    /// The fixed bytes are the tables, each attention group's with its writable bits, and the
    /// workspace.
    #[test]
    fn the_fixed_bytes_are_the_tables_and_the_workspace() {
        let config = two_groups();
        assert_eq!(config.fixed_bytes(), 2 * (2 * 3 * 4 * 4) + (1 << 10));
    }

    /// A cache on a device takes its planes from the owner, lends tensors on its GPU, copies a
    /// unit's bytes into the unit a clone names, mirrors a slot's row on the device and resets
    /// the units the buffer pool allocated: their flags read as empty.
    /// On a device, a restore copies a state block whole into another: every field's frames,
    /// as the views lend them, hold at the destination block what they held at the source, and
    /// no unit outside the destination block changes.
    #[test]
    #[ignore = "requires a GPU"]
    fn a_state_block_is_restored_whole_through_its_views() -> Result<()> {
        let device = DeviceId(0);
        let stream = Stream::new(device)?;
        let cache = KvCacheMemory::open(
            config(),
            (device, &[]),
            &crate::memory::exclusive::LocalStorage,
            &stream,
        )?;
        let fields = vec![
            vec![StateField {
                name: "state".to_owned(),
                dtype: DType::U8,
                dims: vec![40],
            }];
            2
        ];
        let views = cache.state_views(&fields)?;
        let plane = cache.layout().plane_bytes as usize;

        // The 40 bytes of each layer's field of the block at unit 3, from the view's frame 3 on.
        let address = |layer: usize, block: u32| -> Result<u64> {
            let operand = ops::operand(&views[layer][0])?;
            Ok(operand.ptr.address() + u64::from(block) * plane as u64)
        };
        let patterns: Vec<Vec<u8>> = (0..2_u8)
            .map(|layer| (0..40).map(|at| at * 3 + layer * 101 + 1).collect())
            .collect();
        for (layer, pattern) in patterns.iter().enumerate() {
            // SAFETY: the field's bytes of a block of the pool the cache owns, which nothing
            // else writes; the host pattern is read before the stream is synchronized.
            unsafe {
                platform::memcpy_async(address(layer, 3)?, pattern.as_ptr() as u64, 40, &stream)?
            };
        }
        // Unit 9, past the destination block (units 6..9), is marked to show it is untouched.
        let marker = vec![0xA5_u8; 40];
        // SAFETY: as above, the field's bytes from unit 9.
        unsafe { platform::memcpy_async(address(0, 9)?, marker.as_ptr() as u64, 40, &stream)? };
        stream.synchronize()?;

        cache.copy_states(&[(3, 6)], Some(&stream))?;
        stream.synchronize()?;

        let read = |layer: usize, block: u32| -> Result<Vec<u8>> {
            let mut bytes = vec![0_u8; 40];
            // SAFETY: the field's bytes of a block, read behind the copy into the host buffer.
            unsafe {
                platform::memcpy_async(
                    bytes.as_mut_ptr() as u64,
                    address(layer, block)?,
                    40,
                    &stream,
                )?
            };
            stream.synchronize()?;
            Ok(bytes)
        };
        for (layer, pattern) in patterns.iter().enumerate() {
            assert_eq!(&read(layer, 6)?, pattern, "layer {layer}");
            assert_eq!(
                &read(layer, 3)?,
                pattern,
                "the source of layer {layer} stays"
            );
        }
        assert_eq!(read(0, 9)?, marker);

        // A clone of the block's three units, as the buffer pool's copies name it, moves the
        // same bytes.
        let mut cache = cache;
        cache.set_regions(regions(3))?;
        for cloned in cache.copy(&[((UNITS, 3, 3), (UNITS, 12, 3))], Some(&stream))? {
            cloned.synchronize()?;
        }
        for (layer, pattern) in patterns.iter().enumerate() {
            assert_eq!(&read(layer, 12)?, pattern, "the clone of layer {layer}");
        }

        // The block at unit 3 was a state block of slot 1; given to slot 2's page, unit 4's
        // values hold zeros again, not the state's bytes.
        let state_block = Change {
            slot: 1,
            class: cache.layout().state_group().expect("a state group") as u8,
            position: 0,
            run: Some((UNITS, 3, 3)),
            reset: true,
            writable: true,
        };
        cache.apply(&[state_block], Some(&stream))?;
        cache.apply(&allocated(2, 0, &[4]), Some(&stream))?;
        // Unit 13 received cloned state bytes above without ever entering `cache.apply` as a
        // state block (the same case as a coalesced import+detach, a failed import, or another
        // epoch sharing the region): allocating it as an attention page still zeroes its values.
        cache.apply(&allocated(2, 1, &[13]), Some(&stream))?;
        stream.synchronize()?;
        for unit in [4_u32, 13] {
            let mut page = vec![0xFF_u8; plane];
            // SAFETY: the key plane of `unit` in column 0, read behind the reset.
            unsafe {
                platform::memcpy_async(
                    page.as_mut_ptr() as u64,
                    cache.planes.plane_address(0, 0, unit)?,
                    plane,
                    &stream,
                )?
            };
            stream.synchronize()?;
            assert!(page.iter().all(|byte| *byte == 0), "unit {unit}: {page:?}");
        }
        Ok(())
    }

    #[test]
    fn adjacent_reset_runs_merge_into_minimal_spans() {
        assert_eq!(merge_runs(vec![]), vec![]);
        assert_eq!(
            merge_runs(vec![(5, 1), (3, 1), (4, 1), (9, 2), (10, 2)]),
            vec![(3, 3), (9, 3)]
        );
    }

    #[test]
    #[ignore = "requires a GPU"]
    fn a_cache_on_a_device_lends_its_planes_and_resets_what_it_is_given() -> Result<()> {
        let device = DeviceId(0);
        let stream = Stream::new(device)?;
        let mut cache = KvCacheMemory::open(
            two_groups(),
            (device, &[]),
            &crate::memory::exclusive::LocalStorage,
            &stream,
        )?;
        assert_ne!(
            cache.workspace()?.device().location(),
            ops::meta().location()
        );
        assert!(cache.mapped_bytes() > 0);
        assert_eq!(
            cache.lend(0, cache.page_table(0)?)?.planes(1)?.0.dims(),
            [16, 4, 1, 4]
        );

        cache.set_regions(regions(2))?;
        cache.apply(&allocated(1, 0, &[3, 4]), Some(&stream))?;

        // A clone moves a unit's bytes into the unit its copy names. A column's planes lie unit
        // after unit, so the key plane of unit 1 in column 0 is the layout's plane bytes (four
        // tokens of one 4-wide BF16 head, 32 bytes) and the next unit's plane follows it.
        let plane = cache.layout().plane_bytes as usize;
        let pattern: Vec<u8> = (0..plane as u8).collect();
        let (source, destination) = (
            cache.planes.plane_address(0, 0, 1)?,
            cache.planes.plane_address(0, 0, 5)?,
        );
        // SAFETY: the key plane of unit 1 in column 0, which the cache owns and nothing else
        // writes; the host pattern is read before the stream is synchronized.
        unsafe { platform::memcpy_async(source, pattern.as_ptr() as u64, plane, &stream)? };
        stream.synchronize()?;
        for cloned in cache.copy(&[((UNITS, 1, 1), (UNITS, 5, 1))], Some(&stream))? {
            cloned.synchronize()?;
        }
        let mut moved = vec![0_u8; plane];
        // SAFETY: as above, the key plane of unit 5, read behind the copy; the host buffer
        // holds it.
        unsafe { platform::memcpy_async(moved.as_mut_ptr() as u64, destination, plane, &stream)? };
        stream.synchronize()?;
        assert_eq!(moved, pattern);

        // The device row is the host mirror's.
        let table = cache.page_table(0)?;
        let mut device_row = [0_u32; 4];
        // SAFETY: the row is the first four entries of the pooled table, which the cache owns
        // and nothing writes after the synchronized change; the host array holds four.
        unsafe {
            platform::memcpy_async(
                device_row.as_mut_ptr() as u64,
                ops::operand(&table)?.ptr.address(),
                16,
                &stream,
            )?;
        }
        stream.synchronize()?;
        assert_eq!(device_row, cache.host_table(0)?[..4]);

        // A unit a forward initialized is reset when the buffer pool gives it again.
        let flags = cache.lend(0, cache.page_table(0)?)?.flags(0)?.0;
        let unit = |unit: u64| -> Result<u8> {
            let mut flag = [0_u8; 1];
            // SAFETY: the flag of `unit` in column 0 is one byte of the cache's flag storage,
            // read behind every write on the stream; the host array holds one.
            unsafe {
                platform::memcpy_async(
                    flag.as_mut_ptr() as u64,
                    ops::operand(&flags)?.ptr.address() + unit,
                    1,
                    &stream,
                )?;
            }
            stream.synchronize()?;
            Ok(flag[0])
        };
        cache.planes.mark_initialized(&[6], &stream)?;
        assert_eq!(unit(6)?, 1);
        cache.apply(&allocated(2, 0, &[6]), Some(&stream))?;
        assert_eq!(unit(6)?, 0);
        Ok(())
    }

    /// A paired forward's row reads its whole history in the scratch page set: a row of 72
    /// cached pages of a cache of 48 layers and no sliding window, as many pages as the set of a
    /// bucket of 4,096 tokens and 8 rows holds, is copied page for page into the set ahead of
    /// the shadow forward (13,824 copies: every layer's keys and values and their flags), every
    /// plane byte for byte and every flag raised.
    #[test]
    #[ignore = "requires a GPU"]
    fn a_paired_forward_s_row_reads_its_whole_history_in_the_scratch_pages() -> Result<()> {
        /// A budget that reserves every mapping: the test's scratch pool has the device to itself.
        struct Unbounded;
        impl platform::Budget for Unbounded {
            fn reserve(&self, _: DeviceId, _: platform::PoolKind, _: u64) -> platform::Result<()> {
                Ok(())
            }
        }

        const PAGES: u32 = 72;
        const LAYERS: u32 = 48;
        let device = DeviceId(0);
        let stream = Stream::new(device)?;

        // 64-token pages of one 128-wide BF16 head a layer: planes of 16 KiB.
        let layout = Arc::new(
            CacheLayout::dense(64, LAYERS, 1, 128, PrefixCacheDtype::BFloat16).validated()?,
        );
        let plane = layout.plane_bytes as usize;
        let config = KvCacheConfig {
            layout,
            units: 1 + PAGES + 7,
            slots: 2,
            width: PAGES + 8,
            segments: None,
            workspace_bytes: 1 << 20,
        };
        let mut cache = KvCacheMemory::open(
            config,
            (device, &[]),
            &crate::memory::exclusive::LocalStorage,
            &stream,
        )?;
        cache.set_regions(CacheRegions {
            units: UNITS,
            host: vec![None],
        })?;

        // Slot 1 holds units 1..=72, which hold a pattern of their own in every column of both
        // fields, written column by column (a column's units lie back to back), and are
        // initialized.
        let units: Vec<u32> = (1..=PAGES).collect();
        cache.apply(&allocated(1, 0, &units), Some(&stream))?;
        let pattern = |field: usize, layer: u32| -> Vec<u8> {
            (0..PAGES as usize * plane)
                .map(|byte| (byte * 31 + field * 7 + layer as usize * 13 + byte / 4093) as u8)
                .collect()
        };
        for field in 0..2 {
            for layer in 0..LAYERS {
                let bytes = pattern(field, layer);
                let address = cache.planes.plane_address(field, layer, 1)?;
                // SAFETY: units 1..=72 of the column, one storage the cache owns, which nothing
                // else writes; the host pattern is read before the stream is synchronized.
                unsafe {
                    platform::memcpy_async(address, bytes.as_ptr() as u64, bytes.len(), &stream)?
                };
                stream.synchronize()?;
            }
        }
        cache.planes.mark_initialized(&units, &stream)?;

        // The set of 72 pages, from a scratch pool of the device's own.
        let mut allocator =
            platform::Allocator::new(&platform::Device::new(device)?, &[], Arc::new(Unbounded))?;
        allocator.reserve(platform::PoolKind::Scratch, 1 << 30)?;
        cache.open_scratch(PAGES, Some((&mut allocator, &stream)))?;
        cache.copy_history(0, &[1], &[PAGES * 64], &[0], &stream)?;
        stream.synchronize()?;

        let read = |tensor: &Tensor, bytes: usize| -> Result<Vec<u8>> {
            let mut copied = vec![0_u8; bytes];
            // SAFETY: the first `bytes` of a tensor over the set, which the copies above wrote
            // and nothing writes now; the host vector holds them.
            unsafe {
                platform::memcpy_async(
                    copied.as_mut_ptr() as u64,
                    ops::operand(tensor)?.ptr.address(),
                    bytes,
                    &stream,
                )?;
            }
            stream.synchronize()?;
            Ok(copied)
        };
        let blocks = cache.lend_scratch(0, cache.scratch_table()?)?;
        for layer in 0..blocks.layers() {
            let ((key, value), (key_initialized, value_initialized)) =
                (blocks.planes(layer)?, blocks.flags(layer)?);
            let layer = layer as u32;
            for (field, values, flags) in
                [(0, &key, &key_initialized), (1, &value, &value_initialized)]
            {
                assert!(
                    read(values, PAGES as usize * plane)? == pattern(field, layer),
                    "field {field} of layer {layer} differs in the scratch pages"
                );
                assert_eq!(read(flags, PAGES as usize)?, vec![1; PAGES as usize]);
            }
        }
        Ok(())
    }

    /// A cache whose planes split gives its segments back in a sleep and creates them again in
    /// a wake, at the same addresses.
    #[test]
    #[ignore = "requires a GPU"]
    fn a_sleep_gives_the_segments_back_and_a_wake_restores_them() -> Result<()> {
        let device = DeviceId(0);
        let stream = Stream::new(device)?;
        let local = crate::memory::exclusive::LocalStorage;

        let layout =
            Arc::new(CacheLayout::dense(64, 2, 2, 256, PrefixCacheDtype::BFloat16).validated()?);
        let granularity = platform::DeviceAllocation::granularity(device)? as u64;
        let units = segments::segmented_units(4096, layout.plane_bytes, granularity);
        let config = KvCacheConfig {
            segments: segments::own(1, units, layout.plane_bytes, granularity),
            layout,
            units,
            slots: 2,
            width: 4,
            workspace_bytes: 1 << 20,
        };
        let mut cache = KvCacheMemory::open(config, (device, &[]), &local, &stream)?;
        cache.set_regions(CacheRegions {
            units: UNITS,
            host: vec![None],
        })?;
        let held_of = |cache: &KvCacheMemory| {
            cache
                .segment_table(UNITS)
                .map_or(0, |(table, _)| table.held)
        };
        let held = held_of(&cache);
        let mapped = cache.mapped_bytes();
        assert!(held > 0);

        // A sleep gives back every segment.
        if let Some(release) = cache.detach_release(UNITS, 0)? {
            release.run(&local)?;
        }
        assert_eq!(held_of(&cache), 0);
        assert!(cache.mapped_bytes() < mapped);

        if let Some(restore) = cache.prepare_wake(UNITS, Some(1))? {
            let count = restore.count();
            restore.run(&local, &stream)?;
            cache.commit_wake(UNITS, count);
        }
        assert_eq!(held_of(&cache), 1);
        if let Some(restore) = cache.prepare_wake(UNITS, None)? {
            let count = restore.count();
            restore.run(&local, &stream)?;
            cache.commit_wake(UNITS, count);
        }
        assert_eq!((held_of(&cache), cache.mapped_bytes()), (held, mapped));
        Ok(())
    }
}
