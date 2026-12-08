//! The rank's device arena: the memory every page of a request's contexts lies in, a forward
//! reads and writes its keys, values and recurrent states in, and the tables that address it.
//!
//! The buffer pool in the Storage Server places every page of a request's contexts in the
//! arena of its group's memory, a byte range at a multiple of the page's alignment its allocator
//! chose (`hlse::allocator`); its completions reach the rank's host [`PageTable`], whose pending
//! entries this module synchronizes directly into the device [`PageTable<DeviceTableStorage>`].
//! [`KvStorage`] owns:
//!
//! - the **arena** ([`arena`]): the region's memory at the host's Storage Server, and the rank's
//!   step pages after it ([`step`]): the spare pages of the request slots' state rings, which no
//!   request holds;
//! - the **page tables** ([`tables`]): per appended context `[layers, slots + 1, width]` of page
//!   indices with the blocks' writable bits, and the state table `[slots + 1, columns, fields]`
//!   of the overwritten contexts' pages;
//! - the **per-page state** of each appended context: a written flag per page index, and an F32
//!   scale per page index of each field stored in E4M3, the field's scale plane, which the rank
//!   takes from its storage owner as it takes the arena (retained at the Storage Server with the
//!   region's memory, so a handoff's copies reach it and every epoch that maps the region reads
//!   its pages' scales);
//! - the **attention workspace**, which the paged-attention kernel uses during a forward;
//! - the **host tier** ([`host`]): the rank's parts of the host regions pages are copied through.
//!
//! How every page is laid out is derived from the model's declarations ([`layout`]). A model reads
//! and writes none of this directly: the runner that holds the arena lends it for a forward, as
//! the blocks of each appended context ([`Blocks`]) and as the arena's view the overwritten
//! contexts' kernels address by the page columns `prepare_inputs` states.
//!
//! ## Two forms
//!
//! [`KvStorage::open`] takes the arena's storage on a device. [`KvStorage::meta`] makes
//! one that holds none: every tensor it lends is a meta tensor of the same shape and element
//! type, the tables are kept on the host alone, and what needs a device is a refusal. A profile
//! run and the host tests compute over the second form.
//!
//! ## A batch's page work
//!
//! The runner that holds the arena issues a batch's page work on the worker thread, before the
//! batch's forward, in this order:
//!
//! 1. [`KvStorage::move_pages`]: the moves the buffer pool asked for, each page copied to its
//!    new place on the batch's stream, behind every batch that read it;
//! 2. [`KvStorage::sync_tables`]: the host [`PageTable`]'s pending entries since the last
//!    batch, on the batch's stream: the per-page state of the pages placed since is reset, and the
//!    table rows that changed are written;
//! 3. [`KvStorage::copy`]: the copies the batch takes, between the arena and the host tier,
//!    whose event the batch's end waits for;
//! 4. the batch's state restores ([`KvStorage::copy_states`]): a checkpoint's pages copied
//!    into the live pages of the request that continues from it, then the forward.
//!
//! ## Two epochs of one region
//!
//! The arena's region memory is keyed by the region's segments, so an arena another epoch opens
//! from the region's segment table addresses the same bytes. The per-page state, the tables and
//! the step pages are the rank's own: a page another epoch reads is one the buffer pool shares,
//! whose content it published.

mod arena;
mod blocks;
pub(crate) mod host;
pub(crate) mod host_pages;
pub(crate) mod info;
pub mod layout;
pub(crate) mod local_copy;
pub(crate) mod per_page;
pub mod publisher;
pub mod segments;
pub(crate) mod step;
pub mod tables;

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::sync::Arc;

use platform::{
    CopyBatch, DeviceId, Event, Lease, Pending, ReadWrite, Recording, SmCopyBatch, Stream,
};
use proto::config::WriteProtection;
use storage::runtime::Page;
use tensor::{DType, Tensor};

use self::arena::{Arena, ArenaProtection};
pub(crate) use self::arena::{
    ArenaSubregion, ArenaSubregion as Subregion, Extent, SplitRelease, SplitRestore,
    initial_dual_seed, warm_rw_segments,
};
pub use self::arena::{MigrationDirection, View};
pub use self::blocks::Blocks;
pub(crate) use self::host::{HostCache, MappedTemporaryHost};
use self::host_pages::HostParts;
pub use self::layout::{CacheLayout, Stored};
pub use self::per_page::PerPageLayout;
use self::per_page::{PerPage, Taken, push_matching_moves};
use self::publisher::Publisher;
pub use self::publisher::{PublishOp, PublishResult};
pub(crate) use self::segments::PlaneSegment;
pub use self::step::StepCounts;
use self::step::StepPages;
pub use self::tables::{BlockCopy, PageMove, PageTable, PendingEntry};
use self::tables::{DeviceTables, TableEntry};
use crate::batch::ScheduleOutput;
use crate::error::{Error, Result};
use crate::storage::allocation::Storage;
use crate::storage::client::StorageClient;
use crate::storage::exclusive::{CachePlaneRun, ExclusiveStorage};

/// The bytes the trtllm-gen paged-attention kernel takes as its workspace: what
/// [`KvCacheConfig::workspace_bytes`] is for a model that attends through it.
pub(crate) const ATTENTION_WORKSPACE_BYTES: u64 = 512 << 20;

/// A rank's arena as it is opened: the model's layout and the capacity the rank resolved for it.
#[derive(Clone, Debug, PartialEq)]
pub struct KvCacheConfig {
    /// How the model's contexts are laid out in the arena.
    pub layout: Arc<CacheLayout>,
    /// Units of the arena's region.
    pub units: u32,
    /// Bytes of one rank's part of a unit: the region's memory is `units · unit_bytes`.
    pub unit_bytes: u64,
    /// Request slots: slots `1..=slots` own a row of every table.
    pub slots: u32,
    /// Blocks per row of a table: the blocks a request of the model's length holds.
    pub width: u32,
    /// The segments the region's memory is made of on a device ([`segments`]), which hold `units`
    /// units; `None` for an arena that does not split.
    pub segments: Option<Vec<PlaneSegment>>,
    /// The bytes of the attention workspace a forward is lent.
    pub workspace_bytes: u64,
    /// The step pages the rank keeps after the region's memory.
    pub step: StepCounts,
    /// Scheduler pipeline depth retained for deployment configuration compatibility.
    pub queue_depth: usize,
    /// Hardware write-protection mode (`"always"` or `"off"`).
    pub write_protection: WriteProtection,
}

impl KvCacheConfig {
    /// The step pages of this config (at their meta/nominal VA offset).
    fn step_pages(&self) -> StepPages {
        let region = u64::from(self.units) * self.unit_bytes;
        let step_start = match self.write_protection {
            WriteProtection::Always => region + layout::MAX_ALIGN + region,
            WriteProtection::Off => region,
        };
        StepPages::new(&self.layout, self.step, step_start)
    }

    /// The exact device bytes the arena holds beside the region's memory and its per-page state:
    /// the step pages, the table backing (single-slot protected `DualReadOnly` when `"always"`,
    /// linear tables when `"off"`), the publisher SM copy ring (when `"always"`), and the
    /// attention workspace.
    pub(crate) fn fixed_bytes(&self) -> u64 {
        let step = self.step_pages().bytes();
        let tables_bytes = match self.write_protection {
            WriteProtection::Off => {
                DeviceTables::logical_bytes(&self.layout, self.slots, self.width)
            }
            WriteProtection::Always => DeviceTables::protected_bytes(
                &self.layout,
                self.slots,
                self.width,
                layout::MAX_ALIGN,
            ),
        };
        let extra = match self.write_protection {
            WriteProtection::Off => 0,
            WriteProtection::Always => {
                publisher::PUBLISHER_RING_BYTES as u64
                    + self.layout.per_page_bytes(layout::MAX_ALIGN)
            }
        };

        step + tables_bytes + extra + self.workspace_bytes
    }

    /// Checks what the arena's tensors rely on: a class, the attention workspace of an arena of
    /// appended classes (which attention reads beside its pages), and a region of units.
    fn check(&self) -> Result<()> {
        if self.layout.classes.is_empty() {
            return Err(Error::Invalid("an arena needs a context class".into()));
        }
        if self.layout.appended().next().is_some() && self.workspace_bytes == 0 {
            return Err(Error::Invalid(
                "an arena of keys and values needs the attention workspace a forward is lent"
                    .into(),
            ));
        }
        if self.units == 0 || self.unit_bytes == 0 {
            return Err(Error::Invalid("an arena needs units of bytes".into()));
        }
        Ok(())
    }
}

/// The numbers the buffer pool gave the regions the arena's memory is (the response to `Open`):
/// what tells a page a completion states, `(arena, offset, bytes)`, as the device arena(s) or a
/// host part of the host tier.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CacheRegions {
    /// The primary writable device arena region (`arena_rw` in `"always"` mode; the single device
    /// arena in `"off"` mode).
    pub arena: u8,
    /// The hardware read-only device arena region (`arena_ro`, `ImmutableArena`) in `"always"`
    /// mode; `None` in single-arena `"off"` mode.
    pub arena_ro: Option<u8>,
    /// Per class, the host region its pages are copied through; `None` for a class whose pages
    /// have no host copy.
    pub host: Vec<Option<u8>>,
}

/// Where a rank's part of the arena's units is stated at a Storage Server (`Place`): the arena's
/// region by name, the device memory its worker group addresses, and its part (its index in the
/// group). The runs stated there are the arena's at the time ([`KvStorage::plane_runs`]), so
/// a change of the segments the arena holds is stated again.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Placement {
    pub region: String,
    pub memory: String,
    pub part: u32,
    /// The endpoint of the rank's host's Storage Server when the scheduler node of another host
    /// states the rank's units at its own host's server (`PlaceRemote`), as for a peer's rank;
    /// `None` when the rank places them at its own host's server.
    pub remote: Option<String>,
}

/// Step pages a shape of a runner holds of its own ([`KvStorage::shape_pages`]): its token
/// pages in a spare segment of the arena, every offset a byte of the arena. Clones share the storage, which is freed when the last of them drops: every forward
/// of the shape, and so every graph captured over the pages, holds one.
#[derive(Clone, Debug)]
pub(crate) struct ShapePages {
    pages: StepPages,
    /// The arena's view through the pages.
    view: View,
    layout: Arc<CacheLayout>,
    spare: Arc<arena::Spare>,
}

impl ShapePages {
    /// The arena's view through the pages: what the shape's forwards address every page by.
    pub(crate) fn view(&self) -> View {
        self.view.clone()
    }

    /// The bytes of storage the pages take.
    pub(crate) fn bytes(&self) -> u64 {
        self.spare.bytes()
    }

    /// The first `pages` spare pages of each layer field, `[fields, pages]` byte offsets of the
    /// arena (`StepPages::spares`); `None` when the shape holds fewer.
    pub(crate) fn spares(&self, pages: u32) -> Option<Vec<i64>> {
        self.pages.spares(&self.layout, pages)
    }

    /// The first byte and the end of the storage mapped for the pages in their spare segment,
    /// bytes of the arena: every spare page lies whole inside.
    pub(crate) fn steps(&self) -> (u64, u64) {
        let first = self.spare.offset();
        (first, first + self.spare.bytes())
    }
}

/// Reusable per-step scratch buffers for [`KvStorage::sync_entries`] so steady-state
/// table/reset synchronization performs zero per-step heap allocations.
#[derive(Default)]
struct ApplyScratch {
    entries: Vec<TableEntry>,
    resets: Vec<(u8, usize)>,
    raised: Vec<(u8, usize)>,
    cleared_rw: Vec<(u64, u64)>,
    cleared_ro: Vec<(u64, u64)>,
    cleared_pages: Vec<Page>,
    byte_runs: Vec<(u64, u64)>,
    index_runs: Vec<(u8, usize, usize)>,
}

impl ApplyScratch {
    /// Clears all scratch vectors while retaining their heap capacities.
    fn clear(&mut self) {
        self.entries.clear();
        self.resets.clear();
        self.raised.clear();
        self.cleared_rw.clear();
        self.cleared_ro.clear();
        self.cleared_pages.clear();
        self.byte_runs.clear();
        self.index_runs.clear();
    }
}

/// The arena of one rank: its storage, tables, per-page state, publisher, workspace and host tier.
pub struct KvStorage {
    config: KvCacheConfig,
    arena: Arena,
    step: StepPages,
    tables: DeviceTables,
    per_page: Vec<PerPage>,
    /// Stream-ordered `MutableArena -> ImmutableArena` publisher.
    publisher: Publisher,
    /// In-flight GPU fills and state-restore copies whose `Extent` and storage leases must remain
    /// live until the compute stream finishes them (reclaimed non-blockingly on subsequent steps
    /// and drained outside the mutex by `SplitRelease::run`).
    in_flight_work: VecDeque<Event<Pending>>,
    /// The attention workspace on the device; `None` for an arena that holds no device or no
    /// appended class.
    workspace: Option<Arc<Storage>>,
    /// The regions of the arena's memory, once the buffer pool numbered them
    /// ([`Self::set_regions`]).
    regions: Option<CacheRegions>,
    /// The host tier, once the rank's parts of the host regions are mapped
    /// ([`Self::map_host_parts`]).
    host: Option<HostCache>,
    /// Where the rank's part of each arena subregion's units is stated at a Storage Server, once
    /// its open stated it ([`Self::set_placement`], [`Self::add_placement`]).
    placements: Vec<(ArenaSubregion, Placement)>,
    /// Newly attached pages per `(slot, class)` not yet read by a forward, populated only while
    /// memory tracing or the live device ledger is active (`platform::trace::wants("issue")`).
    pending_reads: HashMap<(u32, u8), Vec<Page>>,
    /// Currently writable blocks per `(slot, class)`, maintained while memory tracing / live
    /// device ledger is active.
    writable_blocks: HashMap<(u32, u8), BTreeMap<u32, Vec<Page>>>,
    /// Reusable scratch buffers for [`Self::apply`].
    apply_scratch: ApplyScratch,
}

impl KvStorage {
    /// Request slots configured for this arena.
    pub fn slots(&self) -> u32 {
        self.config.slots
    }

    /// Units of the arena's region.
    pub fn units(&self) -> u32 {
        self.config.units
    }

    /// Blocks per row of a table.
    pub fn width(&self) -> u32 {
        self.config.width
    }

    /// The segments configured for this arena, if any.
    #[cfg(test)]
    pub(crate) fn plane_segments(&self) -> Option<&[PlaneSegment]> {
        self.config.segments.as_deref()
    }

    /// An arena that holds no device: its tensors are meta tensors of the shapes and element
    /// types the arena of `config` has, its tables are on the host alone, and its device work is
    /// refused or does nothing.
    ///
    /// # Errors
    ///
    /// A config whose layout the arena's tensors cannot state.
    pub(crate) fn meta(config: KvCacheConfig) -> Result<Self> {
        config.check()?;
        let step = config.step_pages();
        let protection = ArenaProtection {
            mode: config.write_protection,
            initial_rw_segments: None,
            defer_shared_prefix: None,
        };
        let arena = Arena::meta(config.units, config.unit_bytes, step.bytes(), protection)?;
        let tables = DeviceTables::meta(&config.layout, config.slots, config.width)?;
        let per_page = per_page_states(&config.layout, arena.appended_bytes(), None)?;

        Ok(Self {
            config,
            arena,
            step,
            tables,
            per_page,
            publisher: Publisher::none(),
            in_flight_work: VecDeque::new(),
            workspace: None,
            regions: None,
            placements: Vec::new(),
            host: None,
            pending_reads: HashMap::new(),
            writable_blocks: HashMap::new(),
            apply_scratch: ApplyScratch::default(),
        })
    }

    /// Opens the arena of `config` on `device`: takes its storage from `owner` (the rank's
    /// Storage Server client, or storage local to the process), addressed by `device` and each
    /// of `peers`, its step pages keyed by `epoch`, the rank's own; allocates its tables, its
    /// per-page state, publisher, and workspace on `stream`, which is synchronized before
    /// returning.
    pub fn open(
        config: KvCacheConfig,
        (device, peers, epoch): (DeviceId, &[DeviceId], u64),
        owner: &dyn ExclusiveStorage,
        stream: &Stream,
    ) -> Result<Self> {
        Self::open_with_rw(config, None, None, (device, peers, epoch), owner, stream)
    }

    /// Opens the rank's arena with optional explicit initial `MutableArena` local segment count
    /// and optional deferred shared predecessor segment prefix cap (supplied by `open_rank`).
    pub(crate) fn open_with_rw(
        config: KvCacheConfig,
        initial_rw_segments: Option<u32>,
        defer_shared_prefix: Option<u32>,
        (device, peers, epoch): (DeviceId, &[DeviceId], u64),
        owner: &dyn ExclusiveStorage,
        stream: &Stream,
    ) -> Result<Self> {
        config.check()?;
        let nominal_step = config.step_pages();
        let protection = ArenaProtection {
            mode: config.write_protection,
            initial_rw_segments,
            defer_shared_prefix,
        };

        // Allocate arena-independent private structures (`tables`, `publisher`, `workspace`)
        // BEFORE `Arena::open` maps the predecessor's shared `ImmutableArena` segments so any
        // reclaim they trigger comes from the predecessor's still-unshared `ImmutableArena` empty
        // tail instead of waiting on running requests in `MutableArena`.
        let tables = if config.write_protection == WriteProtection::Off {
            DeviceTables::open_linear(
                &config.layout,
                (config.slots, config.width),
                (device, stream),
                tables::STAGING_BYTES,
            )?
        } else {
            DeviceTables::open_protected(
                &config.layout,
                (config.slots, config.width),
                (device, stream),
                tables::STAGING_BYTES,
            )?
        };
        let publisher = if config.write_protection == WriteProtection::Off {
            Publisher::none()
        } else {
            Publisher::new(device)?
        };
        // An arena of no appended class is lent to no attention, so it holds no workspace.
        let workspace = match config.workspace_bytes {
            0 => None,
            bytes => Some(Storage::linear(device, bytes as usize)?),
        };

        // Only a model that keeps a recurrent state steps through spare pages, which a
        // generation's shape may need more of than the arena lays out (`Arena::spare`).
        let spares = !config.layout.fields.is_empty();
        let arena = Arena::open(
            (
                config.units,
                config.unit_bytes,
                nominal_step.bytes(),
                spares,
            ),
            config.segments.as_deref(),
            protection,
            (device, peers, epoch),
            owner,
            stream,
        )?;
        let step = StepPages::new(&config.layout, config.step, arena.step_va_start());
        // The per-page state is keyed as the region's memory is: by the epoch of its first
        // segment, so every epoch that maps the region maps the same flags and scales of the
        // pages it shares, spanning the region's page indices alone (`arena.step_va_start()`).
        let region_epoch = config
            .segments
            .as_deref()
            .and_then(<[PlaneSegment]>::first)
            .map(|first| first.segment.epoch);
        let taken = Taken {
            device,
            peers,
            epoch: region_epoch,
            owner,
            stream,
        };
        let mut init_fills = Event::recording(stream);
        let per_page = per_page_states(
            &config.layout,
            arena.appended_bytes(),
            Some((&taken, &mut init_fills)),
        )?;
        init_fills.wait()?;

        stream.synchronize()?;

        Ok(Self {
            config,
            arena,
            step,
            tables,
            per_page,
            publisher,
            in_flight_work: VecDeque::new(),
            workspace,
            regions: None,
            placements: Vec::new(),
            host: None,
            pending_reads: HashMap::new(),
            writable_blocks: HashMap::new(),
            apply_scratch: ApplyScratch::default(),
        })
    }

    /// Configured hardware write-protection mode (`"always"` or `"off"`).
    pub fn write_protection(&self) -> WriteProtection {
        self.config.write_protection
    }

    /// Whether device page tables are backed by hardware-RO `DualMapping` `TableRing`.
    pub fn is_table_dual_protected(&self) -> bool {
        self.tables.is_dual_protected()
    }

    /// Held segment counts `(ro_held, rw_held)` in `"always"` mode, or `None` in single-arena mode.
    pub fn dual_held_segments(&self) -> Option<(u32, u32)> {
        self.arena.dual_held_segments()
    }

    /// Dual-arena pool unit capacities `(ro_units, rw_units, free_units, seg_units)` in `"always"`
    /// mode, or `None` in single-arena mode.
    pub(crate) fn dual_pool_units(&self) -> Option<(u32, u32, u32, u32)> {
        self.arena.dual_pool_units()
    }

    /// Authoritative [`hlse_core::dual_pool::DualPool`] layout snapshot for `region`, or `None`
    /// outside `"always"` dual-arena mode.
    pub(crate) fn dual_reclaim_info(&self, region: u8) -> Option<info::DualReclaimInfo> {
        let regions = self.regions.as_ref()?;
        let arena_ro = regions.arena_ro?;
        let (subregion, peer_region) = if region == regions.arena {
            (ArenaSubregion::Mutable, arena_ro)
        } else if region == arena_ro {
            (ArenaSubregion::Immutable, regions.arena)
        } else {
            return None;
        };
        self.arena.dual_reclaim_info(subregion, peer_region)
    }

    /// Phase 1 (non-blocking) of a two-phase dual-arena park driven by [`hlse_core::DualPool`].
    pub(crate) fn begin_park_segments(&mut self, region: u8, count: u32) -> Result<()> {
        let subregion = self
            .arena_subregion(region)
            .ok_or_else(|| Error::Invalid(format!("region {region} is not the arena's")))?;
        self.arena.begin_park_segments(subregion, count)
    }

    /// Maps up to `count` parked physical segments from the dual-arena free pool into `subregion`.
    pub(crate) fn map_free(&mut self, subregion: ArenaSubregion, count: u32) -> Result<u32> {
        self.arena.map_free(subregion, count)
    }

    /// Pre-maps any parked free-pool buffers into initial `Mutable`/`Immutable` working space.
    pub(crate) fn premap_initial_buffers(&mut self) -> Result<()> {
        self.arena.premap_initial_buffers()
    }

    /// Atomically transfers ownership of all peer-owned handles mapped inside `region`'s
    /// dual-arena subregion to `region`'s subregion via [`hlse_core::DualPool`].
    pub(crate) fn rehome_dual(&mut self, region: u8) -> Result<u32> {
        let subregion = self
            .arena_subregion(region)
            .ok_or_else(|| Error::Invalid(format!("region {region} is not the arena's")))?;
        self.arena.rehome_dual(subregion)
    }

    /// Updates the scheduler-observed live `MutableArena` (`kv_rw`) segment demand floor so
    /// demand-driven `epoch::grow` allocates directly into `kv_rw` before filling `kv_ro`.
    pub(crate) fn set_dual_rw_demand(&mut self, demand_segments: u32) {
        self.arena.set_dual_rw_demand(demand_segments);
    }

    /// Phase 1 (non-blocking) of a dual-arena frontier migration driven by [`hlse_core::DualPool`].
    pub(crate) fn begin_migrate_segments(
        &mut self,
        direction: MigrationDirection,
        count: u32,
    ) -> Result<()> {
        self.arena.begin_migrate_segments(direction, count)
    }

    /// Non-blocking reclamation of completed GPU fill/state-restore events retained in
    /// `self.in_flight_work`.
    fn reclaim_work(&mut self) -> Result<()> {
        while let Some(front) = self.in_flight_work.front_mut() {
            if !front.is_complete()? {
                break;
            }
            self.in_flight_work.pop_front();
        }
        Ok(())
    }

    /// Records `event` as an [`Event<Pending>`] and retains it until the GPU stream passes it so
    /// every `Extent` / `DualMapping` lease held by `event` outlives the asynchronous GPU work.
    fn retain_work(&mut self, event: Event<Recording>) -> Result<()> {
        self.reclaim_work()?;
        self.in_flight_work.push_back(event.record()?);
        Ok(())
    }

    /// Non-blocking drain poll for an active dual-arena frontier migration (checks both launch
    /// leases and `Publisher` in-flight batches).
    pub(crate) fn poll_dual_retire_drained(&mut self) -> Result<bool> {
        self.reclaim_work()?;
        let publish_drained = self.publisher.is_drained()?;
        self.arena.poll_retire_drained(publish_drained)
    }

    /// Phase 2 of a dual-arena frontier migration: completes the batched VMM range remap.
    pub(crate) fn complete_dual_retire(&mut self) -> Result<(u32, u32)> {
        self.arena.complete_dual_retire()
    }

    /// Cancels an active two-phase dual-arena retire before VMM remapping and restores extents.
    pub(crate) fn cancel_dual_retire(&mut self) {
        self.arena.cancel_dual_retire();
    }

    /// Unified kernel VA byte offset where `MutableArena` begins (`region_bytes + guard_bytes` in
    /// `"always"` mode, `0` otherwise).
    pub fn mutable_base_offset(&self) -> u64 {
        self.arena.mut_va_start()
    }

    /// GuardPage length in bytes (`2 MiB` on GB200 in `"always"` mode, `0` otherwise).
    pub fn guard_bytes(&self) -> u64 {
        self.arena.guard_bytes()
    }

    /// Publishes committed blocks from `MutableArena` (`arena_rw`) into hardware read-only
    /// `ImmutableArena` (`arena_ro`) via `immut_rw` using the shared stream-ordered batched SM
    /// copy kernel (`pdl = false`), enforcing `E_ready`/`E_published`, `Behind` drain before
    /// overwriting `immut_rw`, and rejecting any uncommitted trial block.
    pub fn publish_blocks(
        &mut self,
        ops: &[PublishOp],
        stream: Option<&Stream>,
    ) -> Result<PublishResult> {
        self.publisher.publish(
            ops,
            &self.arena,
            &self.config.layout,
            &self.per_page,
            stream,
        )
    }

    /// Returns whether publication sequence `seq` has completed on the device (safe to free `src`
    /// pages in `MutableArena`).
    pub fn poll_published(&mut self, seq: u64) -> Result<bool> {
        self.publisher.poll_published(seq)
    }

    /// Waits until publication sequence `seq` has completed on the device.
    pub fn wait_published(&mut self, seq: u64) -> Result<()> {
        self.publisher.wait_published(seq)
    }

    /// Enters hardware write-protection for kernel trial `generation`:
    /// - `"always"`: blocks trial blocks from publishing into `ImmutableArena` before commit;
    /// - `"off"`: no-op.
    pub fn begin_trial(&mut self, generation: u64, _stream: Option<&Stream>) -> Result<()> {
        match self.config.write_protection {
            WriteProtection::Off => Ok(()),
            WriteProtection::Always => {
                self.publisher.begin_trial(generation);
                Ok(())
            }
        }
    }

    /// Commits hardware write-protection for kernel trial `generation`:
    /// - `"always"`: lifts the trial publication barrier so new blocks may publish;
    /// - `"off"`: no-op.
    pub fn commit_trial(&mut self, generation: u64, _stream: Option<&Stream>) -> Result<()> {
        match self.config.write_protection {
            WriteProtection::Off => Ok(()),
            WriteProtection::Always => {
                self.publisher.commit_trial(generation);
                Ok(())
            }
        }
    }

    /// Rolls back hardware write-protection for kernel trial `generation`:
    /// - `"always"`: lifts the trial barrier after discarding trial `MutableState`;
    /// - `"off"`: no-op.
    pub fn rollback_trial(&mut self, generation: u64, _stream: Option<&Stream>) -> Result<()> {
        match self.config.write_protection {
            WriteProtection::Off => Ok(()),
            WriteProtection::Always => {
                self.publisher.rollback_trial(generation);
                Ok(())
            }
        }
    }

    /// The arena's layout.
    pub(crate) fn layout(&self) -> &Arc<CacheLayout> {
        &self.config.layout
    }

    /// The arena's view: what a kernel addresses its pages through.
    pub(crate) fn view(&self) -> View {
        self.arena.view()
    }

    /// The attention workspace, `[workspace_bytes]` U8.
    ///
    /// # Errors
    ///
    /// [`Error::Invalid`] for an arena of no appended class, which holds no workspace.
    pub(crate) fn workspace(&self) -> Result<Tensor> {
        let shape = [self.config.workspace_bytes as usize];
        if self.config.workspace_bytes == 0 {
            return Err(Error::Invalid(
                "the arena holds no appended class, so it holds no attention workspace".into(),
            ));
        }

        match &self.workspace {
            // SAFETY: the arena owns the workspace for as long as it lives, and only the forwards
            // of the runner that holds the arena, one at a time, address it.
            Some(storage) => unsafe { storage.external(0, shape.as_slice(), DType::U8) },
            // Non-null aligned meta address so planning walks satisfy native `hlse_plan` checks.
            None => Ok(ops::meta_at(
                ops::allocator::ALIGNMENT,
                shape.as_slice(),
                DType::U8,
            )?),
        }
    }

    /// The per-page state of appended class `class`.
    fn per_page(&self, class: u8) -> Result<&PerPage> {
        self.per_page
            .iter()
            .find(|per_page| per_page.class == class)
            .ok_or_else(|| Error::Invalid(format!("class {class} is no appended class")))
    }

    /// The written flags and scales of appended class `class` as a forward is lent them.
    fn per_page_tensors(&self, class: u8) -> Result<(Tensor, Vec<Option<Tensor>>)> {
        self.per_page(class)?.tensors()
    }

    #[cfg(test)]
    pub(crate) fn tables(&self) -> &DeviceTables {
        &self.tables
    }

    /// The 2 MiB VMM-aligned per-page metadata layout for appended class `class`.
    pub fn per_page_layout(&self, class: u8) -> Result<PerPageLayout> {
        Ok(self.per_page(class)?.layout())
    }

    /// Exact mapped physical GPU bytes across all appended classes' per-page metadata.
    pub fn per_page_mapped_bytes(&self) -> usize {
        self.per_page.iter().map(PerPage::mapped_bytes).sum()
    }

    /// Marks `[first, first + count)` written (`1u8`) in appended class `class`'s per-page state
    /// through the base-private `Lease<ReadWrite>` (for immutable pages) or RW `Lease` (for
    /// mutable pages).
    pub fn mark_pages_written(
        &self,
        class: u8,
        first: usize,
        count: usize,
        stream: &Stream,
    ) -> Result<Event<Recording>> {
        self.per_page(class)?.mark_written(first, count, stream)
    }

    /// Appended class `class` as a forward is lent it ([`Blocks`]): its page tables
    /// `[layers, slots + 1, width]`, a step gathering its rows of them, their writable bits, the
    /// per-page state, the arena's view and the attention workspace.
    ///
    /// # Errors
    ///
    /// A class that is no appended class of the arena.
    pub fn blocks(&self, class: u8) -> Result<Blocks> {
        let appended = self.appended(class)?;
        let tables = (
            self.tables.pages_tensor(class)?,
            self.tables.writable_tensor(class)?,
        );
        Ok(Blocks::new(
            (appended, self.config.layout.positions),
            vec![self.arena.region_view()],
            tables,
            self.per_page_tensors(class)?,
            self.workspace()?,
        ))
    }

    /// The layout of appended class `class`.
    fn appended(&self, class: u8) -> Result<Arc<layout::Appended>> {
        self.config
            .layout
            .appended()
            .find(|(held, _)| *held == class)
            .map(|(_, appended)| Arc::new(appended.clone()))
            .ok_or_else(|| Error::Invalid(format!("class {class} is no appended class")))
    }

    /// The step pages the arena laid out at its open: what a runner's shapes step through unless
    /// they hold step pages of their own ([`Self::shape_pages`]).
    pub(crate) fn step_counts(&self) -> StepCounts {
        self.config.step
    }

    /// Step pages of `counts` for a shape of a runner that steps through more of them than the
    /// arena laid out at its open (a generation that starts speculating, or speculates over more
    /// drafts, of a model that keeps a recurrent state): the spare pages in a spare segment of
    /// the arena's addresses (`Arena::spare`), past every page the arena holds and in the same
    /// range, which a shape's forwards address through [`ShapePages::view`]. The pages are freed
    /// when the value drops. Unless `map`, nothing is mapped: the pages of a shape measured over
    /// meta tensors, laid out where they would lie.
    ///
    /// # Errors
    ///
    /// The arena's refusal of a spare segment: none reserved or every one held, or storage the
    /// device does not hold.
    pub(crate) fn shape_pages(&self, counts: StepCounts, map: bool) -> Result<ShapePages> {
        let bytes = StepPages::new(&self.config.layout, counts, 0).bytes();
        let spare = self.arena.spare(bytes, map, counts.pages)?;
        let pages = StepPages::new(&self.config.layout, counts, spare.offset());
        let view = self.arena.view_through(spare.offset() + spare.bytes());
        let spare = Arc::new(spare);
        // The shape's view is leased from its spare segment, which holds the arena's storage
        // too: a graph captured over the view keeps the segment mapped while it can replay.
        let view = match spare.mapped() {
            true => {
                let range = self.arena.reserved(view.bytes())?;
                // SAFETY: the spare keeps the arena's storage and its own segment mapped until
                // it drops, which the lease defers; the view spans no byte past the segment.
                view.leased(unsafe { Lease::new(Arc::clone(&spare), range) })
            }
            false => view,
        };

        Ok(ShapePages {
            pages,
            view,
            layout: Arc::clone(&self.config.layout),
            spare,
        })
    }

    /// The state table `[slots + 1, columns, fields]` U32 and the fields' alignments `[fields]`
    /// U32 (`hlse::progress::PrepareArgs::state_tables`); `None` for a model of no
    /// overwritten context.
    pub(crate) fn state_table(&self) -> Result<Option<(Tensor, Tensor)>> {
        self.tables.state_tensors()
    }

    /// Slot `slot`'s live state of the overwritten context `context` (its index among the
    /// model's contexts), a context of one layer of one field: the page the buffer pool placed
    /// at the slot's column 0, as a tensor of the field's element type and extents over the
    /// arena. What a media call is lent of the context (`crate::runner::media`).
    ///
    /// # Errors
    ///
    /// A context the arena holds no overwritten class of, one of several fields, or a slot that
    /// holds no live page of it.
    pub(crate) fn live_page(&self, slot: u32, context: usize) -> Result<Tensor> {
        let layout = &self.config.layout;
        let (_, overwritten) = layout
            .class_of(context)
            .and_then(|class| layout.overwritten().find(|(held, _)| *held == class))
            .ok_or_else(|| {
                Error::Invalid(format!(
                    "context {context} is no overwritten class of the arena"
                ))
            })?;
        let page = match overwritten.layers.as_slice() {
            [layer] => match layer.as_slice() {
                [page] => page,
                _ => {
                    return Err(Error::Unsupported(format!(
                        "the overwritten context `{}` keeps {} fields, and a call is lent one",
                        overwritten.name,
                        layer.len()
                    )));
                }
            },
            layers => {
                return Err(Error::Unsupported(format!(
                    "the overwritten context `{}` keeps {} layers, and a call is lent one",
                    overwritten.name,
                    layers.len()
                )));
            }
        };
        let index = self.tables.live(slot, overwritten.first)?.ok_or_else(|| {
            Error::Invalid(format!(
                "request slot {slot} holds no live page of `{}`",
                overwritten.name
            ))
        })?;

        let offset = u64::from(index) * page.align;
        let dims = &page.field.dims;
        let mut strides = vec![1usize; dims.len()];
        for axis in (0..dims.len().saturating_sub(1)).rev() {
            strides[axis] = strides[axis + 1] * dims[axis + 1];
        }
        self.arena
            .view()
            .range(offset, page.bytes)
            .strided(0, dims, &strides, page.field.dtype)
    }

    /// The first `pages` spare pages of each layer field, `[fields, pages]` byte offsets; `None`
    /// when the rank keeps fewer.
    pub(crate) fn spares(&self, pages: u32) -> Option<Vec<i64>> {
        self.step.spares(&self.config.layout, pages)
    }

    /// The first byte and the end of the arena's own step pages, after the region's memory: the
    /// step pages part, which the arena maps for as long as it lives.
    pub(crate) fn steps(&self) -> (u64, u64) {
        let (first, bytes) = self.step.range;
        (first, first + bytes)
    }

    /// Where the Storage Server retains every currently held unit of `subregion`, for copies
    /// between processes (`Immutable` -> `kv_ro`, `Mutable` -> `kv_rw`, `Main` -> single arena).
    pub(crate) fn plane_runs_of(&self, subregion: ArenaSubregion) -> &[CachePlaneRun] {
        self.arena.runs_of(subregion)
    }

    /// The segments the region's memory is made of, in unit order; `None` for an arena that does
    /// not split.
    pub fn segments(&self) -> Option<&[crate::storage::pool::info::CacheSegment]> {
        self.arena.segments()
    }

    /// The bytes the arena maps on the device; a sleeping rank's segments are not in it.
    pub(crate) fn mapped_bytes(&self) -> u64 {
        self.arena.mapped_bytes()
    }

    /// The bytes of the region the arena holds now, which a table entry may name, as a handle
    /// that follows every change of its segments (`arena`, "The held extent").
    pub(crate) fn extent(&self) -> Extent {
        self.arena.extent()
    }

    /// Resolves `region` to the corresponding [`ArenaSubregion`] (`Main`, `Immutable`, `Mutable`),
    /// or `None` if `region` is not a device region of this arena.
    pub(crate) fn arena_subregion(&self, region: u8) -> Option<ArenaSubregion> {
        let regions = self.regions.as_ref()?;
        if self.arena.is_dual() {
            if regions.arena_ro == Some(region) {
                Some(ArenaSubregion::Immutable)
            } else if regions.arena == region {
                Some(ArenaSubregion::Mutable)
            } else {
                None
            }
        } else if regions.arena == region {
            Some(ArenaSubregion::Main)
        } else {
            None
        }
    }

    /// Configured `(arena_rw, arena_ro)` region IDs for page-offset translation.
    fn region_ids(&self) -> (Option<u32>, Option<u32>) {
        match &self.regions {
            Some(regions) => (
                Some(u32::from(regions.arena)),
                regions.arena_ro.map(u32::from),
            ),
            None => (None, None),
        }
    }

    /// The segment table of the device region `region` as this rank holds it, with the bytes one
    /// unit takes, which a segment gives back per unit. `None` for a region that is not the
    /// arena's or whose memory is not split.
    pub(crate) fn segment_table(
        &self,
        region: u8,
    ) -> Option<(crate::storage::pool::info::CacheTable, u64)> {
        let subregion = self.arena_subregion(region)?;
        let (segments, held) = self.arena.subregion_segments(subregion)?;
        let table = crate::storage::pool::info::CacheTable {
            segments: segments.to_vec(),
            held,
        };
        Some((table, self.arena.unit_bytes()))
    }

    /// The device regions of the arena whose memory is split into segments, by number. Empty
    /// before [`Self::set_regions`].
    pub(crate) fn split_regions(&self) -> Vec<u8> {
        match &self.regions {
            Some(regions) if self.arena.segments().is_some() => {
                let mut out = vec![regions.arena];
                if let Some(ro) = regions.arena_ro {
                    out.push(ro);
                }
                out
            }
            _ => Vec::new(),
        }
    }

    /// States the regions of the arena's memory, as the buffer pool numbered them in its
    /// response to `Open`: what [`Self::copy`] and [`Self::move_pages`] tell a page by.
    ///
    /// # Errors
    ///
    /// Host regions stated for another number of classes than the layout's.
    pub fn set_regions(&mut self, regions: CacheRegions) -> Result<()> {
        let classes = self.config.layout.classes.len();
        if regions.host.len() != classes {
            return Err(Error::Invalid(format!(
                "host regions stated for {} classes of an arena of {classes}",
                regions.host.len()
            )));
        }
        if let Some(host) = &mut self.host {
            host.numbered(&regions.host);
        }
        self.regions = Some(regions);
        Ok(())
    }

    /// Records where the rank's part of `subregion`'s units is stated, replacing any previous
    /// placement of the same `subregion`.
    pub(crate) fn add_placement(&mut self, subregion: ArenaSubregion, placement: Placement) {
        if let Some(existing) = self
            .placements
            .iter_mut()
            .find(|(held, _)| *held == subregion)
        {
            existing.1 = placement;
        } else {
            self.placements.push((subregion, placement));
        }
    }

    /// Where the rank's part of the primary arena's units is stated, once its open stated it.
    pub(crate) fn placement(&self) -> Option<&Placement> {
        self.placements.first().map(|(_, placement)| placement)
    }

    /// Every recorded `(subregion, Placement)` pair for this arena (`[Main]` in single-arena mode;
    /// `[Immutable, Mutable]` in dual-arena `"always"` mode).
    pub(crate) fn placements(&self) -> &[(ArenaSubregion, Placement)] {
        &self.placements
    }

    /// How the rank's part of `subregion` lays out the blocks of its classes, as every place of it
    /// states it (`storage::protocol::Request::Place`): each class's block in the copy manifest's
    /// vocabulary ([`CacheLayout::paged`]), with where each E4M3 part's scales lie (offset by
    /// `mut_va_start` for [`ArenaSubregion::Mutable`] so scales align with unified per-page
    /// indices), by which a handoff copies a request's blocks between replicas of any two layouts.
    /// `None` for an arena of no class it describes, whose blocks no handoff moves.
    pub(crate) fn unit_layout_of(
        &self,
        subregion: ArenaSubregion,
    ) -> Option<::storage::protocol::UnitLayout> {
        let base_offset = match subregion {
            ArenaSubregion::Mutable if self.arena.is_dual() => self.arena.mut_va_start(),
            _ => 0,
        };
        let mut paged = self.config.layout.paged();
        for class in &mut paged {
            let Some((_, appended)) = self
                .config
                .layout
                .appended()
                .find(|(held, _)| *held == class.class)
            else {
                continue;
            };
            let Some(per_page) = self.per_page.iter().find(|held| held.class == class.class) else {
                continue;
            };
            // A block's parts are each layer's fields in order (`CacheLayout::paged`): part
            // `layer · fields + field` has field `field`'s scale of the layer's page, at the page's
            // own index of the class's alignment.
            let fields = appended.parts.len();
            let mut scales = Vec::new();
            for layer in 0..appended.layers as usize {
                for (field, key) in per_page.scale_keys.iter().enumerate() {
                    let Some((key, gpu)) = *key else {
                        continue;
                    };
                    scales.push(::storage::protocol::ScalePlane {
                        part: (layer * fields + field) as u32,
                        key,
                        location: ::storage::Location::Device { gpu },
                        offset: base_offset + appended.layer_offset(layer as u32),
                        align: per_page.align,
                    });
                }
            }
            class.scales = scales;
        }
        (!paged.is_empty()).then_some(::storage::protocol::UnitLayout { paged })
    }

    /// Whether `region` is memory of the arena, as [`Self::set_regions`] stated it: the arena
    /// (`arena_rw` / `arena_ro`) or a class's host region.
    pub(crate) fn holds(&self, region: u8) -> bool {
        self.regions.as_ref().is_some_and(|regions| {
            regions.arena == region
                || regions.arena_ro == Some(region)
                || regions.host.contains(&Some(region))
        })
    }

    /// Synchronizes all pending entries from the worker's host [`PageTable`] into this rank's
    /// device page tables and per-page state on `stream` (`None` for a meta arena), with zero
    /// intermediate `Change` queue allocations.
    pub fn sync_tables(&mut self, host: &PageTable, stream: Option<&Stream>) -> Result<()> {
        self.sync_entries(host.pending(), stream)
    }

    /// Synchronizes borrowed [`PendingEntry`] updates into this rank's device page tables and
    /// per-page state on `stream` (`None` for a meta arena): validates every page against its
    /// sub-arena's held extent, enforces that writable entries never address hardware-RO
    /// `ImmutableArena`, translates `(arena, offset)` to arena VA offsets (`ImmutableArena` at
    /// `[0, region)`, `MutableArena` at `[mut_va_start, mut_va_start + region)`), resets per-page
    /// state, clears placed pages when requested, and writes changed table entries with zero
    /// steady-state per-step heap allocations.
    pub fn sync_entries<'a>(
        &mut self,
        entries: impl IntoIterator<Item = PendingEntry<'a>>,
        stream: Option<&Stream>,
    ) -> Result<()> {
        let (arena_rw, arena_ro) = self.region_ids();
        let mut scratch = std::mem::take(&mut self.apply_scratch);
        scratch.clear();
        let result =
            self.sync_entries_with_scratch(entries, &mut scratch, arena_rw, arena_ro, stream);
        scratch.clear();
        self.apply_scratch = scratch;
        result
    }

    fn sync_entries_with_scratch<'a>(
        &mut self,
        entries: impl IntoIterator<Item = PendingEntry<'a>>,
        scratch: &mut ApplyScratch,
        arena_rw: Option<u32>,
        arena_ro: Option<u32>,
        stream: Option<&Stream>,
    ) -> Result<()> {
        let classes = self.config.layout.classes.len();
        let clears = self.config.layout.clears_placed_pages();
        let trace_issues = platform::trace::wants("issue");
        let trace_places = platform::trace::wants("place");

        // Validate every page against its sub-arena's held extent and translate `page.offset`
        // into arena VA offsets before touching per-page state or device `PageTable` so any
        // refusal leaves state untouched.
        for entry in entries {
            if usize::from(entry.class) >= classes {
                continue;
            }
            let page = match entry.pages {
                [] => None,
                [single] => {
                    if self.arena.is_dual() && entry.writable && arena_ro == Some(single.arena) {
                        return Err(Error::Invalid(format!(
                            "writable block table entry (slot={}, class={}, position={}) cannot \
                             address read-only ImmutableArena page (arena={}, offset={})",
                            entry.slot, entry.class, entry.position, single.arena, single.offset
                        )));
                    }
                    let translated = self.arena.translate_page(single, arena_rw, arena_ro)?;
                    Some(Page {
                        arena: single.arena,
                        offset: translated,
                        bytes: single.bytes,
                    })
                }
                many => {
                    return Err(Error::Invalid(format!(
                        "the change of position {} of class {} of request slot {} is refused: \
                         {} pages for a block of one",
                        entry.position,
                        entry.class,
                        entry.slot,
                        many.len()
                    )));
                }
            };

            if let Some(page) = page
                && (entry.imported || entry.reset)
                && let layout::Class::Appended(appended) =
                    &self.config.layout.classes[usize::from(entry.class)]
                && let Some(per_page) = self.per_page.iter().find(|p| p.class == entry.class)
            {
                let align = per_page.align;
                if entry.imported {
                    for layer in 0..appended.layers {
                        let offset = appended.layer_offset(layer);
                        scratch
                            .raised
                            .push((entry.class, ((page.offset + offset) / align) as usize));
                    }
                }
                if entry.reset {
                    for layer in 0..appended.layers {
                        let offset = appended.layer_offset(layer);
                        scratch
                            .resets
                            .push((entry.class, ((page.offset + offset) / align) as usize));
                    }
                    // The whole block is cleared: every page of it lies inside it.
                    if clears {
                        if self.arena.is_dual() && arena_ro == Some(page.arena) {
                            scratch
                                .cleared_ro
                                .push((page.offset, page.offset + page.bytes));
                        } else {
                            scratch
                                .cleared_rw
                                .push((page.offset, page.offset + page.bytes));
                        }
                        if trace_places || trace_issues {
                            scratch.cleared_pages.push(page);
                        }
                    }
                }
            }

            scratch.entries.push(TableEntry {
                slot: entry.slot,
                class: entry.class,
                position: entry.position,
                page,
                writable: entry.writable,
            });
        }

        if let Some(stream) = stream {
            // State placements before their clearing fills so `DeviceModel` (`NoUninitRead`)
            // enforces that placed pages in mixed/hybrid arenas are cleared before any forward
            // reads them.
            if trace_places && !scratch.cleared_pages.is_empty() {
                let places: Vec<platform::trace::Range> = scratch
                    .cleared_pages
                    .iter()
                    .map(|page| self.traced_arena(page))
                    .collect();
                platform::trace::try_place_batch(&places)?;
            }

            let mut filled = Event::recording(stream);

            // One fill per range of side-by-side placed blocks, using `Lease<ReadWrite>` if any
            // cleared range falls in hardware-RO `ImmutableArena`.
            if !scratch.cleared_rw.is_empty() {
                byte_runs_into(&mut scratch.cleared_rw, &mut scratch.byte_runs);
                for &(start, end) in &scratch.byte_runs {
                    let range = self.arena.range(start, end - start)?;
                    filled.join(platform::fill_u8(&range, 0, stream)?)?;
                }
            }
            if !scratch.cleared_ro.is_empty() {
                byte_runs_into(&mut scratch.cleared_ro, &mut scratch.byte_runs);
                for &(start, end) in &scratch.byte_runs {
                    let write = self.arena.write_lease_at(start, end - start)?;
                    filled.join(platform::fill_u8(&write, 0, stream)?)?;
                }
            }
            if trace_issues && !scratch.cleared_pages.is_empty() {
                let fills: Vec<platform::trace::IssueOp> = scratch
                    .cleared_pages
                    .iter()
                    .map(|page| platform::trace::IssueOp {
                        range: self.traced_arena(page),
                        write: true,
                        fill: true,
                        moved: false,
                        lease: 0,
                    })
                    .collect();
                platform::trace::try_issue_batch(stream.raw(), &fills)?;
            }

            // One fill per run of consecutive page indices of a class.
            if !scratch.resets.is_empty() {
                index_runs_into(&mut scratch.resets, &mut scratch.index_runs);
                for &(class, first, count) in &scratch.index_runs {
                    let per_page = self.per_page(class)?;
                    filled.join(per_page.reset_run(first, count, stream)?)?;
                }
            }
            if !scratch.raised.is_empty() {
                index_runs_into(&mut scratch.raised, &mut scratch.index_runs);
                for &(class, first, count) in &scratch.index_runs {
                    let per_page = self.per_page(class)?;
                    filled.join(per_page.mark_written(first, count, stream)?)?;
                }
            }
            if !scratch.cleared_rw.is_empty()
                || !scratch.cleared_ro.is_empty()
                || !scratch.resets.is_empty()
                || !scratch.raised.is_empty()
            {
                self.retain_work(filled)?;
            }
        }
        if trace_issues {
            for &entry in &scratch.entries {
                let key = (entry.slot, entry.class);
                if self.per_page(entry.class).is_ok() {
                    match entry.page {
                        Some(page) => {
                            self.pending_reads.entry(key).or_default().push(page);
                            if entry.writable {
                                self.writable_blocks
                                    .entry(key)
                                    .or_default()
                                    .insert(entry.position, vec![page]);
                            } else if let Some(blocks) = self.writable_blocks.get_mut(&key) {
                                blocks.remove(&entry.position);
                                if blocks.is_empty() {
                                    self.writable_blocks.remove(&key);
                                }
                            }
                        }
                        None => {
                            self.pending_reads.remove(&key);
                            if let Some(blocks) = self.writable_blocks.get_mut(&key) {
                                blocks.remove(&entry.position);
                                if blocks.is_empty() {
                                    self.writable_blocks.remove(&key);
                                }
                            }
                        }
                    }
                }
            }
        }
        // The memory trace states each entry written, naming the unit its block's pages lie in.
        if let Some(stream) = stream
            && platform::trace::wants("entry")
            && !scratch.entries.is_empty()
        {
            let unit_bytes = self.arena.unit_bytes();
            let entries: Vec<platform::trace::EntryWrite> = scratch
                .entries
                .iter()
                .map(|entry| {
                    let unit = entry
                        .page
                        .map(|page| self.arena.address((page.offset / unit_bytes) * unit_bytes));
                    platform::trace::EntryWrite {
                        entry: (entry.class, entry.slot, entry.position),
                        unit,
                    }
                })
                .collect();
            platform::trace::try_entry_batch(stream.raw(), self.arena.address(0), &entries)?;
        }
        self.tables.apply_entries(&scratch.entries, stream)
    }

    /// Poisons the entire held arena on `stream` with the canonical quiet-NaN word `poison_word`
    /// (`0x7FC0_0000`, never zero-filling the whole arena), zeroes only the explicitly allocated
    /// active byte ranges `active_zero_runs`, and resets every page's per-page state (written
    /// flags cleared, scales one).
    ///
    /// Every unallocated block, bystander guard block, alignment gap, and trailing byte remains
    /// filled with `poison_word` so any out-of-bounds read produces NaN and any out-of-bounds
    /// write is caught by [`Self::read_arena_ranges`].
    ///
    /// # Errors
    ///
    /// An arena that holds no device, an out-of-range active slice, or the driver's refusal.
    pub(crate) fn poison_arena(
        &self,
        stream: &Stream,
        poison_word: u32,
        active_zero_runs: &[(u64, u64)],
    ) -> Result<()> {
        let mut filled = Event::recording(stream);
        if self.arena.is_dual() {
            // In `write_protection = "always"` mode, `[ImmutableArena | GuardPage | MutableArena]`
            // cannot be filled as one contiguous range: `ImmutableArena` is hardware-RO at kernel
            // VA and must be filled through `write_lease_at` (`immut_rw`), while `MutableArena`
            // starts past `GuardPage` at `mut_va_start()`.
            let ro_held = self.arena.immutable_held_bytes();
            let ro_aligned = ro_held & !3_u64;
            if ro_aligned > 0 {
                filled.join(platform::fill_u32(
                    &self.arena.write_lease_at(0, ro_aligned)?,
                    poison_word,
                    stream,
                )?)?;
            }
            let mut_start = self.arena.mut_va_start();
            let rw_held = self.arena.mutable_held_bytes();
            let mut_end = mut_start + rw_held;
            let rw_aligned = rw_held & !3_u64;
            if rw_aligned > 0 {
                filled.join(platform::fill_u32(
                    &self.arena.range(mut_start, rw_aligned)?,
                    poison_word,
                    stream,
                )?)?;
            }
            // Only active batch slots' own allocated blocks are zero-initialized (matching serving
            // `KvStorage::apply` semantics for masked attention tails and initial recurrent
            // states); every bystander guard block and unallocated byte stays poisoned.
            for &(offset, len) in active_zero_runs {
                if len == 0 {
                    continue;
                }
                let end = offset
                    .checked_add(len)
                    .ok_or_else(|| Error::Invalid("active zero range overflows u64".into()))?;
                if end <= ro_held {
                    filled.join(platform::fill_u8(
                        &self.arena.write_lease_at(offset, len)?,
                        0,
                        stream,
                    )?)?;
                } else if offset >= mut_start && end <= mut_end {
                    filled.join(platform::fill_u8(
                        &self.arena.range(offset, len)?,
                        0,
                        stream,
                    )?)?;
                } else {
                    return Err(Error::Invalid(format!(
                        "active zero range [{offset}..{end}) lies outside dual-arena held regions \
                         (immutable [0..{ro_held}), mutable [{mut_start}..{mut_end}))"
                    )));
                }
            }
        } else {
            let bytes = self.arena.held_bytes();
            let aligned_bytes = bytes & !3_u64;
            if aligned_bytes > 0 {
                filled.join(platform::fill_u32(
                    &self.arena.range(0, aligned_bytes)?,
                    poison_word,
                    stream,
                )?)?;
            }
            // Only active batch slots' own allocated blocks are zero-initialized (matching serving
            // `KvStorage::apply` semantics for masked attention tails and initial recurrent
            // states); every bystander guard block and unallocated byte stays poisoned.
            for &(offset, len) in active_zero_runs {
                if len == 0 {
                    continue;
                }
                if offset.saturating_add(len) > bytes {
                    return Err(Error::Invalid(format!(
                        "active zero range [{offset}..{}) exceeds held arena ({bytes} bytes)",
                        offset.saturating_add(len)
                    )));
                }
                filled.join(platform::fill_u8(
                    &self.arena.range(offset, len)?,
                    0,
                    stream,
                )?)?;
            }
        }
        for per_page in &self.per_page {
            filled.join(per_page.reset_all(stream)?)?;
        }
        drop(filled);
        Ok(())
    }

    /// Exact bytes currently held in the device arena region.
    pub(crate) fn arena_held_bytes(&self) -> u64 {
        self.arena.held_bytes()
    }

    /// Reads the exact byte contents of every `(offset, len)` range from the device arena onto
    /// the host behind `stream` (one synchronization for the full batch of ranges).
    ///
    /// # Errors
    ///
    /// A range past the held arena, or the driver's refusal of a copy or synchronize.
    pub(crate) fn read_arena_ranges(
        &self,
        ranges: &[(u64, u64)],
        stream: &Stream,
    ) -> Result<Vec<Vec<u8>>> {
        let held = self.arena.held_bytes();
        let mut buffers = Vec::with_capacity(ranges.len());
        for &(offset, len) in ranges {
            if len == 0 {
                buffers.push(Vec::new());
                continue;
            }
            if offset.saturating_add(len) > held {
                return Err(Error::Invalid(format!(
                    "arena read range [{offset}..{}) exceeds held arena ({held} bytes)",
                    offset.saturating_add(len)
                )));
            }
            let mut host = vec![0_u8; len as usize];
            let lease = self.arena.range(offset, len)?;
            platform::copy_to_host(&mut host, &lease, stream)?;
            buffers.push(host);
        }
        stream.synchronize()?;
        Ok(buffers)
    }

    /// Copies each page of `moves` to its new place, `(from, to)` across the arena's sub-region(s),
    /// with the per-page state of every page in an appended class's block, on `stream` (using the
    /// shared batched SM copy kernel in protected mode, never `cuMemcpyBatchAsync_v2`).
    ///
    /// Enforces the uncommitted-trial isolation barrier: while [`Self::begin_trial`] is active,
    /// any cross-subregion move publishing into `ImmutableArena` is refused before any GPU work is
    /// issued.
    pub(crate) fn move_pages(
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

    /// Snapshots the given-back segments of `region` to create again, those before segment `to`
    /// (every one up to its physical budget for `None`).
    pub(crate) fn prepare_wake(&self, region: u8, to: Option<u32>) -> Result<Option<SplitRestore>> {
        let subregion = self
            .arena_subregion(region)
            .ok_or_else(|| Error::Invalid(format!("region {region} is not the arena's")))?;
        self.arena.prepare_restore_subregion(subregion, to)
    }

    /// Records the segments restored by [`SplitRestore`] into [`DualPool`] (or single-arena
    /// `released_from`).
    pub(crate) fn commit_wake(
        &mut self,
        region: u8,
        held: u32,
        parked: Option<bool>,
        part_indices: Option<&[usize]>,
    ) {
        if let Some(subregion) = self.arena_subregion(region) {
            self.arena
                .commit_restore_subregion(subregion, held, parked, part_indices);
        }
    }

    /// Marks the segments of `region` from `first` on as given back (requiring `region` to already
    /// be bounded in the scheduler down to `bounded_mapped` mapped segments), returning the work
    /// that gives them back. Any in-flight GPU publishes and fill/state-restore work are detached
    /// non-blockingly and awaited by [`SplitRelease::run`] outside `KvStorage`'s mutex.
    pub(crate) fn detach_release(
        &mut self,
        region: u8,
        first: u32,
        bounded_mapped: u32,
    ) -> Result<Option<SplitRelease>> {
        let subregion = self
            .arena_subregion(region)
            .ok_or_else(|| Error::Invalid(format!("region {region} is not the arena's")))?;
        let Some(mut release) =
            self.arena
                .detach_release_subregion(subregion, first, bounded_mapped)?
        else {
            return Ok(None);
        };
        let mut pending: Vec<Event<Pending>> = self.in_flight_work.drain(..).collect();
        if subregion == ArenaSubregion::Immutable {
            pending.extend(self.publisher.take_in_flight());
        }
        release.with_pending_work(pending);
        Ok(Some(release))
    }

    /// Reconciles the segments given back with what the storage maps after a failed release.
    pub(crate) fn reconcile_released(&mut self) -> Result<()> {
        self.arena.reconcile_released()
    }

    /// The page identity of each class for a model whose weights are `fingerprint`
    /// ([`CacheLayout::identities`]).
    pub(crate) fn page_identities(&self, fingerprint: &str) -> Vec<storage::Key> {
        self.config.layout.identities(fingerprint)
    }

    /// Qualifies an arena page by this arena's base address so distinct TP ranks in one process do
    /// not collide on region number 0.
    fn traced_arena(&self, page: &Page) -> platform::trace::Range {
        platform::trace::Range::Page {
            base: self.arena.address(0),
            arena: page.arena,
            offset: page.offset,
        }
    }

    /// Qualifies an arena or host-tier page by its owning mapping's base address.
    fn traced_page(&self, page: &Page) -> platform::trace::Range {
        let is_arena = self.regions.as_ref().is_none_or(|regions| {
            u32::from(regions.arena) == page.arena
                || regions.arena_ro.map(u32::from) == Some(page.arena)
        });
        let base = if is_arena {
            self.arena.address(0)
        } else {
            self.host.as_ref().map_or(0, |host| host.base(page))
        };
        platform::trace::Range::Page {
            base,
            arena: page.arena,
            offset: page.offset,
        }
    }

    /// States a forward's partial writes and attention reads of active and newly attached cache
    /// pages on `stream`, binding `NoUninitRead` and cross-stream `Order` for table-indexed pages.
    ///
    /// No-op when neither memory tracing nor the live device ledger wants `issue` records.
    pub(crate) fn trace_forward_pages(
        &mut self,
        batch: &ScheduleOutput,
        tables: &PageTable,
        stream: Option<&Stream>,
    ) -> Result<()> {
        let Some(stream) = stream else {
            return Ok(());
        };
        if !platform::trace::wants("issue") {
            return Ok(());
        }
        let page_size = batch.columns.page_size;
        if page_size == 0 {
            return Ok(());
        }
        let classes = self.config.layout.classes.len();
        let rows = &batch.columns.rows;
        if rows.calls.is_empty() {
            return Ok(());
        }
        let tokens = rows.tokens();
        let mut seen_blocks: HashSet<(u32, u8, u32)> = HashSet::new();
        let mut seen_pages: HashSet<u64> = HashSet::new();
        let mut issue_ops: Vec<platform::trace::IssueOp> = Vec::new();

        for call in &rows.calls {
            let Ok(class) = u8::try_from(call.cache_group) else {
                continue;
            };
            if usize::from(class) >= classes || self.per_page(class).is_err() {
                continue;
            }
            let first = rows
                .query_offsets
                .get(call.rows.start as usize)
                .and_then(|o| usize::try_from(*o).ok())
                .filter(|&o| o <= tokens)
                .unwrap_or(0);
            let last = rows
                .query_offsets
                .get(call.rows.end as usize)
                .and_then(|o| usize::try_from(*o).ok())
                .filter(|&o| o <= tokens)
                .unwrap_or(first);

            let mut touched_any = false;
            for token in first..last {
                let Some(pos) = rows
                    .cache_positions
                    .get(token)
                    .and_then(|&p| u32::try_from(p).ok())
                else {
                    continue;
                };
                let block = pos / page_size;
                touched_any = true;
                if !seen_blocks.insert((call.slot, class, block)) {
                    continue;
                }
                let writable = tables.writable(call.slot, class, block);
                for page in tables.pages(call.slot, class, block) {
                    let range = self.traced_arena(page);
                    seen_pages.insert(page.offset);
                    if writable {
                        issue_ops.push(platform::trace::IssueOp {
                            range,
                            write: true,
                            fill: false,
                            moved: false,
                            lease: 0,
                        });
                    }
                    issue_ops.push(platform::trace::IssueOp {
                        range,
                        write: false,
                        fill: false,
                        moved: false,
                        lease: 0,
                    });
                }
            }

            // Progress/decode steps compute cache positions on device (`cache_positions` may be
            // `-1`): cover only the slot's currently writable tail blocks in O(1) per request so
            // partial writes and reads of freshly placed decode pages are checked without scanning
            // every committed block of a long context.
            if !touched_any && let Some(blocks) = self.writable_blocks.get(&(call.slot, class)) {
                for (&block, pages) in blocks {
                    if !seen_blocks.insert((call.slot, class, block)) {
                        continue;
                    }
                    for page in pages {
                        let range = self.traced_arena(page);
                        seen_pages.insert(page.offset);
                        issue_ops.push(platform::trace::IssueOp {
                            range,
                            write: true,
                            fill: false,
                            moved: false,
                            lease: 0,
                        });
                        issue_ops.push(platform::trace::IssueOp {
                            range,
                            write: false,
                            fill: false,
                            moved: false,
                            lease: 0,
                        });
                    }
                }
            }

            if let Some(pending) = self.pending_reads.remove(&(call.slot, class)) {
                issue_ops.reserve(pending.len());
                for page in pending {
                    if seen_pages.insert(page.offset) {
                        issue_ops.push(platform::trace::IssueOp {
                            range: self.traced_arena(&page),
                            write: false,
                            fill: false,
                            moved: false,
                            lease: 0,
                        });
                    }
                }
            }
        }
        platform::trace::try_issue_batch(stream.raw(), &issue_ops)?;
        Ok(())
    }
}

/// An arena of no device over `contexts`, a model's declarations, in blocks of `positions`
/// positions with `stored` the element type of its fields kept at every position, of `slots`
/// request slots and rows of `width` blocks, at the fewest units of [`layout::MAX_ALIGN`] it
/// serves with: what a profile run and a host test lend a forward, whose tensors are meta
/// tensors of the served shapes.
///
/// # Errors
///
/// Declarations the layout cannot state.
pub fn meta_arena(
    contexts: &[crate::storage::context::ContextLayout],
    (positions, stored): (u32, DType),
    (slots, width): (u32, u32),
    step: StepCounts,
) -> Result<KvStorage> {
    let layout = CacheLayout::new(contexts, positions, stored)?;
    let unit = layout::MAX_ALIGN;
    let units = u32::try_from(layout.fewest_bytes().div_ceil(unit).max(1))
        .map_err(|_| Error::Invalid("an arena of more units than u32".into()))?;

    KvStorage::meta(KvCacheConfig {
        layout: Arc::new(layout),
        units,
        unit_bytes: unit,
        slots,
        width,
        segments: None,
        workspace_bytes: 1 << 10,
        step,
        queue_depth: 2,
        write_protection: WriteProtection::Off,
    })
}

/// Coalesces `[start, end)` byte ranges in `pages` into sorted, non-overlapping runs inside
/// `runs` (reusing `runs`'s allocation).
fn byte_runs_into(pages: &mut [(u64, u64)], runs: &mut Vec<(u64, u64)>) {
    pages.sort_unstable();
    runs.clear();
    for &(start, end) in pages.iter() {
        match runs.last_mut() {
            Some((_, last)) if start <= *last => *last = (*last).max(end),
            _ => runs.push((start, end)),
        }
    }
}

/// Coalesces `(class, index)` pairs in `resets` into deduplicated consecutive runs
/// `(class, first, count)` inside `runs` (reusing `runs`'s allocation).
fn index_runs_into(resets: &mut Vec<(u8, usize)>, runs: &mut Vec<(u8, usize, usize)>) {
    resets.sort_unstable();
    resets.dedup();
    runs.clear();
    for &(class, index) in resets.iter() {
        match runs.last_mut() {
            Some((held, first, count)) if *held == class && *first + *count == index => {
                *count += 1;
            }
            _ => runs.push((class, index, 1)),
        }
    }
}

/// The per-page state of `layout`'s appended classes over the region's `bytes`: Storage
/// Server-backed arenas retain each class's written flags (`arena.written/{class}`) and each E4M3
/// part's scale plane (`arena.scale/{class}/{part}`) under the region's identity so every epoch
/// mapping the region shares them and handoff copies reach the scales; process-local arenas use
/// [`PerPage::new`], and meta arenas allocate no device memory.
fn per_page_states(
    layout: &CacheLayout,
    bytes: u64,
    taken: Option<(&Taken<'_>, &mut Event<Recording>)>,
) -> Result<Vec<PerPage>> {
    match taken {
        Some((taken, init)) => layout
            .appended()
            .map(|(class, appended)| {
                let indices = (bytes / appended.align) as usize;
                PerPage::open_shared(class, appended, layout.positions, indices, taken, init)
            })
            .collect(),
        None => layout
            .appended()
            .map(|(class, appended)| {
                let indices = (bytes / appended.align) as usize;
                PerPage::new(class, appended, layout.positions, (0, indices), None)
            })
            .collect(),
    }
}

/// Shared GPU hardware-fault probe helpers for `storage::pool` tests (`per_page`, `tables`,
/// `mod`), avoiding duplicated inline PTX and subprocess harness boilerplate.
#[cfg(test)]
pub(super) mod fault_probe {
    use std::ffi::c_void;

    use platform::{Device, DeviceId, LaunchConfig, Library, Stream};

    const PROBE_PTX: &[u8] = b"\
.version 7.0
.target sm_80
.address_size 64

.visible .entry write_u8(.param .u64 p_dst, .param .u32 p_val)
{
    .reg .b64 %rd0;
    .reg .b32 %r0;
    ld.param.u64 %rd0, [p_dst];
    ld.param.u32 %r0, [p_val];
    st.global.u8 [%rd0], %r0;
    ret;
}

.visible .entry write_u32(.param .u64 p_dst, .param .u32 p_val)
{
    .reg .b64 %rd0;
    .reg .b32 %r0;
    ld.param.u64 %rd0, [p_dst];
    ld.param.u32 %r0, [p_val];
    st.global.u32 [%rd0], %r0;
    ret;
}

.visible .entry read_u32(.param .u64 p_src, .param .u64 p_dst)
{
    .reg .b64 %rd0, %rd1;
    .reg .b32 %r0;
    ld.param.u64 %rd0, [p_src];
    ld.param.u64 %rd1, [p_dst];
    ld.global.u32 %r0, [%rd0];
    st.global.u32 [%rd1], %r0;
    ret;
}
";

    fn launch_two(
        device: DeviceId,
        stream: &Stream,
        entry: &str,
        mut params: [*mut c_void; 2],
    ) -> platform::Result<()> {
        let handle = Device::new(device)?;
        let lib = Library::load(&handle, PROBE_PTX)?;
        let kernel = lib.kernel(entry)?;
        // SAFETY: callers supply exact two-parameter tuples matching `PROBE_PTX`.
        unsafe {
            kernel.launch_ex(
                stream,
                &LaunchConfig::new([1, 1, 1], [1, 1, 1]),
                &mut params,
            )
        }?;
        stream.synchronize()
    }

    pub(crate) fn write_u8(
        device: DeviceId,
        stream: &Stream,
        mut addr: u64,
        mut val: u32,
    ) -> platform::Result<()> {
        let params = [
            std::ptr::from_mut(&mut addr).cast(),
            std::ptr::from_mut(&mut val).cast(),
        ];
        launch_two(device, stream, "write_u8", params)
    }

    pub(crate) fn write_u32(
        device: DeviceId,
        stream: &Stream,
        mut addr: u64,
        mut val: u32,
    ) -> platform::Result<()> {
        let params = [
            std::ptr::from_mut(&mut addr).cast(),
            std::ptr::from_mut(&mut val).cast(),
        ];
        launch_two(device, stream, "write_u32", params)
    }

    pub(crate) fn read_u32(
        device: DeviceId,
        stream: &Stream,
        mut src: u64,
        mut dst: u64,
    ) -> platform::Result<()> {
        let params = [
            std::ptr::from_mut(&mut src).cast(),
            std::ptr::from_mut(&mut dst).cast(),
        ];
        launch_two(device, stream, "read_u32", params)
    }

    pub(crate) fn assert_illegal_address(err: platform::Error, label: &str) {
        match err {
            platform::Error::Driver { code: 700, .. } => {}
            other => panic!("{label}: expected CUDA_ERROR_ILLEGAL_ADDRESS (700), got {other:?}"),
        }
    }

    pub(crate) fn run_child(test_name: &str, mode_env: &str, mode: &str) {
        let exe = std::env::current_exe().expect("current test binary");
        let output = std::process::Command::new(exe)
            .arg("--exact")
            .arg(test_name)
            .arg("--ignored")
            .arg("--nocapture")
            .env(mode_env, mode)
            .output()
            .expect("spawn child test process");
        assert!(
            output.status.success(),
            "child {test_name} ({mode}) failed:\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr),
        );
    }
}

#[cfg(test)]
mod tests {
    use tensor::DType;

    use storage::runtime::Page;

    use super::{KvStorage, PendingEntry, StepCounts, meta_arena};
    use crate::storage::context::{ContextLayout, StateField};

    /// The arena of a model that keeps a recurrent state of two layers of one field each, laid
    /// out for strided steps of `tokens` tokens.
    fn arena(tokens: u32) -> KvStorage {
        let field = StateField {
            name: "conv".to_owned(),
            dtype: DType::BF16,
            dims: vec![2, 128],
        };
        let state = ContextLayout::overwritten("state", 0, vec![vec![field]; 2]);
        meta_arena(
            &[state],
            (64, DType::BF16),
            (4, 2),
            StepCounts { pages: tokens },
        )
        .unwrap()
    }

    /// The arena of Ergo's two appended attention contexts, a full one and a sliding-window
    /// one, stored in E4M3, beside a recurrent state of one layer, laid out for strided steps of
    /// `tokens` tokens: the state's step pages follow the region, sized by `tokens`.
    fn windowed_arena(tokens: u32) -> KvStorage {
        let planes = || {
            ["keys", "values"]
                .map(|name| StateField {
                    name: name.to_owned(),
                    dtype: DType::BF16,
                    dims: vec![1, 128],
                })
                .to_vec()
        };
        let full = ContextLayout::appended_planes("full", (0, 512), 2, planes());
        let window = ContextLayout::appended_planes("window", (128, 512), 2, planes());
        let field = StateField {
            name: "conv".to_owned(),
            dtype: DType::BF16,
            dims: vec![2, 128],
        };
        let state = ContextLayout::overwritten("state", 0, vec![vec![field]]);
        meta_arena(
            &[full, window, state],
            (64, DType::F8E4M3),
            (4, 2),
            StepCounts { pages: tokens },
        )
        .unwrap()
    }

    /// Every appended class's written flags and E4M3 scales span the region's page indices
    /// alone, whatever step pages follow the region: two epochs of one region laid out for
    /// steps of different widths state one shape of per-page state, so the state one epoch
    /// keeps of the pages they share is the state the other maps, the sliding-window class's
    /// as the full one's.
    #[test]
    fn per_page_state_spans_the_region_whatever_step_pages_follow_it() {
        let (narrow, wide) = (windowed_arena(4), windowed_arena(1 << 16));
        assert_eq!(narrow.arena.region_bytes(), wide.arena.region_bytes());
        assert!(
            narrow.arena.bytes() < wide.arena.bytes(),
            "the wider steps lay out more step pages after the region"
        );

        let classes: Vec<(u8, u64)> = narrow
            .config
            .layout
            .appended()
            .map(|(class, appended)| (class, appended.align))
            .collect();
        assert_eq!(classes.len(), 2, "the full and the sliding-window class");
        for (class, align) in classes {
            let indices = (narrow.arena.region_bytes() / align) as usize;
            for cache in [&narrow, &wide] {
                let blocks = cache.blocks(class).unwrap();
                let (_, written, scale) = blocks.field(0, "keys").unwrap();
                assert_eq!(
                    written.shape().dims(),
                    [indices],
                    "class {class}'s written flags"
                );
                let scale = scale.expect("an E4M3 field's pages hold scales");
                assert_eq!(
                    scale.shape().dims(),
                    [indices],
                    "class {class}'s key scales"
                );
            }
        }
    }

    /// Step pages a shape holds of its own lie past every byte of the arena, inside the view its
    /// forwards address them through, one page per field and token, none overlapping another;
    /// the arena's own step pages keep the counts it was laid out for.
    #[test]
    fn a_shape_s_own_step_pages_lie_past_the_arena_in_the_view_it_addresses() {
        let cache = arena(4);
        let tokens = 16;
        let pages = cache
            .shape_pages(StepCounts { pages: tokens }, false)
            .unwrap();

        let fields: Vec<u64> = cache
            .layout()
            .fields
            .iter()
            .map(|page| page.bytes)
            .collect();
        assert_eq!(fields.len(), 2);
        let arena_end = cache.view().bytes();
        let view = pages.view();
        assert!(view.bytes() > arena_end);
        assert!(pages.bytes() > 0);

        // Every spare page as `(first byte, bytes)` of the arena, field by field.
        let spares = pages.spares(tokens).unwrap();
        assert_eq!(spares.len(), fields.len() * tokens as usize);
        let mut held: Vec<(u64, u64)> = Vec::new();
        for (field, bytes) in fields.iter().enumerate() {
            let at = field * tokens as usize;
            for offset in &spares[at..at + tokens as usize] {
                held.push((*offset as u64, *bytes));
            }
        }
        held.sort_unstable();
        for (first, bytes) in &held {
            assert!(
                *first >= arena_end,
                "a page at {first} within the arena's bytes"
            );
            assert!(
                first + bytes <= view.bytes(),
                "a page at {first} past the view"
            );
        }
        for pair in held.windows(2) {
            assert!(pair[0].0 + pair[0].1 <= pair[1].0, "{pair:?} overlap");
        }

        // The shape's pages hold its counts and no more; the arena's hold what it laid out.
        assert!(pages.spares(tokens + 1).is_none());
        assert!(cache.spares(4).is_some());
        assert!(cache.spares(tokens).is_none());
        assert_eq!(cache.step_counts().pages, 4);
    }

    /// The tables never name a page past the arena's held extent: a change whose block reaches
    /// past it is refused with every change beside it, and nothing is written; a block inside it
    /// is written.
    #[test]
    fn a_change_of_a_page_past_the_held_extent_is_refused_and_writes_nothing() {
        let mut cache = arena(4);
        let extent = cache.extent().bytes();
        // An arena that does not split holds its whole region.
        assert_eq!(extent, cache.arena.region_bytes());
        let (class, block) = cache
            .layout()
            .overwritten()
            .map(|(class, overwritten)| (class, overwritten.bytes))
            .next()
            .unwrap();
        let page0 = [Page {
            arena: 0,
            offset: 0,
            bytes: block,
        }];
        let page_past = [Page {
            arena: 0,
            offset: extent,
            bytes: block,
        }];
        fn entry(slot: u32, class: u8, pages: &[Page]) -> PendingEntry<'_> {
            PendingEntry {
                imported: false,
                slot,
                class,
                position: 0,
                pages,
                reset: false,
                writable: true,
            }
        }

        // The arena's first block, then the block at the extent: the step pages' bytes, which no
        // table names.
        let refused =
            cache.sync_entries([entry(1, class, &page0), entry(2, class, &page_past)], None);
        assert!(refused.is_err());
        assert_eq!(cache.tables.live(1, 0).unwrap(), None);
        assert_eq!(cache.tables.live(2, 0).unwrap(), None);

        cache.sync_entries([entry(1, class, &page0)], None).unwrap();
        assert_eq!(cache.tables.live(1, 0).unwrap(), Some(0));
    }

    /// End-to-end GPU test of `KvStorage::open` backed by single-slot protected `DeviceTables`
    /// (`DualMapping`) and `PerPage`: verifies exact mapped bytes, `sync_entries` flag resets,
    /// `move_pages` metadata copy, and `poison_arena`.
    #[test]
    #[ignore = "requires a CUDA device"]
    fn kv_storage_open_runs_protected_tables_and_per_page_end_to_end_on_gpu() {
        let device = platform::DeviceId(0);
        let stream = platform::Stream::with_least_priority(device).unwrap();
        let g = platform::DualMapping::granularity(device).unwrap();

        let field = |name: &str| StateField {
            name: name.to_owned(),
            dtype: DType::BF16,
            dims: vec![2, 256],
        };
        let keys =
            ContextLayout::appended_planes("kv", (0, 0), 2, vec![field("keys"), field("values")]);
        let layout =
            std::sync::Arc::new(super::CacheLayout::new(&[keys], 64, DType::BF16).unwrap());
        let config = super::KvCacheConfig {
            layout: std::sync::Arc::clone(&layout),
            units: 4,
            unit_bytes: g as u64,
            slots: 2,
            width: 4,
            segments: None,
            workspace_bytes: 1 << 20,
            step: StepCounts::default(),
            queue_depth: 2,
            write_protection: proto::config::WriteProtection::Always,
        };
        let mut cache = KvStorage::open(
            config,
            (device, &[], 1),
            &crate::storage::exclusive::LocalStorage,
            &stream,
        )
        .unwrap();
        cache
            .set_regions(super::CacheRegions {
                arena: 0,
                arena_ro: Some(1),
                host: vec![None],
            })
            .unwrap();

        assert!(cache.is_table_dual_protected());
        assert_eq!(cache.tables().mapped_bytes(), g);
        assert_eq!(cache.per_page_mapped_bytes(), g);
        assert!(matches!(
            cache.per_page_layout(0).unwrap(),
            super::PerPageLayout {
                immut_pages: 0,
                mutable_index_base: 0,
                ..
            }
        ));

        let blocks = cache.blocks(0).unwrap();
        let (_, written, _) = blocks.field(0, "values").unwrap();
        let w_op = ops::operand(&written).unwrap();
        let w_lease = w_op.lease().unwrap();

        let appended = layout.appended().next().unwrap().1;
        let base_idx = (cache.arena.mut_va_start() / appended.align) as usize;
        // Mark mutable pages base_idx..base_idx+8 written, then apply a placement at page 1 (2
        // layers -> pages base_idx+1 and base_idx+2).
        drop(cache.mark_pages_written(0, base_idx, 8, &stream).unwrap());
        let block = |first: u64| Page {
            arena: 0,
            offset: first * appended.align,
            bytes: appended.block_bytes(),
        };
        let placed_pages = [block(1)];
        let placed = PendingEntry {
            slot: 1,
            class: 0,
            position: 0,
            pages: &placed_pages,
            reset: true,
            imported: false,
            writable: true,
        };
        cache.sync_entries([placed], Some(&stream)).unwrap();
        stream.synchronize().unwrap();

        let mut flags = [0_u8; 8];
        platform::copy_to_host(
            &mut flags,
            &w_lease.slice(base_idx as u64, 8).unwrap(),
            &stream,
        )
        .unwrap();
        assert_eq!(flags, [1, 0, 0, 1, 1, 1, 1, 1]);

        // Move block from page 4 (flags [1, 1]) to page 1 (flags [0, 0]): metadata follows move.
        cache
            .move_pages(&[(block(4), block(1))], Some(&stream))
            .unwrap()
            .unwrap()
            .wait()
            .unwrap();
        platform::copy_to_host(
            &mut flags,
            &w_lease.slice(base_idx as u64, 8).unwrap(),
            &stream,
        )
        .unwrap();
        assert_eq!(flags, [1, 1, 1, 1, 1, 1, 1, 1]);

        cache.poison_arena(&stream, 0x7FC0_0000, &[]).unwrap();
        stream.synchronize().unwrap();
        assert_eq!(
            read_arena_bytes(&cache, cache.arena.mut_va_start(), 4, &stream),
            0x7FC0_0000_u32.to_le_bytes()
        );
        platform::copy_to_host(
            &mut flags,
            &w_lease.slice(base_idx as u64, 8).unwrap(),
            &stream,
        )
        .unwrap();
        assert_eq!(flags, [0_u8; 8]);
    }

    /// Dual-arena (`write_protection = "always"`) partitions one contiguous `VA_ARENA_BASE` into
    /// `[ImmutableArena | GuardPage | MutableArena]`, translating `arena_ro` to `[0, region)` and
    /// `arena_rw` to `[region + guard, 2*region + guard)` across both appended KV and overwritten
    /// gated-delta classes while enforcing the uncommitted-trial publication barrier.
    #[test]
    fn dual_arena_meta_layout_translates_ro_and_rw_and_enforces_trial_publish_barrier() {
        use proto::config::WriteProtection;

        let kv_field = |name: &str| StateField {
            name: name.to_owned(),
            dtype: DType::BF16,
            dims: vec![2, 256],
        };
        let kv = ContextLayout::appended_planes(
            "kv",
            (0, 0),
            1,
            vec![kv_field("keys"), kv_field("values")],
        );
        let delta = ContextLayout::overwritten(
            "gdn",
            0,
            vec![vec![StateField {
                name: "recurrent".to_owned(),
                dtype: DType::F32,
                dims: vec![2, 128],
            }]],
        );
        let layout =
            std::sync::Arc::new(super::CacheLayout::new(&[kv, delta], 64, DType::BF16).unwrap());
        let unit = super::layout::MAX_ALIGN;
        let units = 4;
        let config = super::KvCacheConfig {
            layout: std::sync::Arc::clone(&layout),
            units,
            unit_bytes: unit,
            slots: 2,
            width: 4,
            segments: None,
            workspace_bytes: 1 << 20,
            step: StepCounts { pages: 4 },
            queue_depth: 2,
            write_protection: WriteProtection::Always,
        };
        let mut cache = KvStorage::meta(config).unwrap();
        cache
            .set_regions(super::CacheRegions {
                arena: 0,
                arena_ro: Some(1),
                host: vec![None, None],
            })
            .unwrap();

        let region_bytes = u64::from(units) * unit;
        let guard = cache.guard_bytes();
        assert_eq!(guard, super::layout::MAX_ALIGN);
        assert_eq!(cache.mutable_base_offset(), region_bytes + guard);
        assert!(cache.holds(0) && cache.holds(1));

        let app = layout.appended().next().unwrap().1;
        let kv_bytes = app.block_bytes();
        let kv_align = app.align;
        let ro_page = Page {
            arena: 1,
            offset: kv_align,
            bytes: kv_bytes,
        };
        let rw_page = Page {
            arena: 0,
            offset: 2 * kv_align,
            bytes: kv_bytes,
        };
        let ro_pages = [ro_page];
        let rw_pages = [rw_page];
        cache
            .sync_entries(
                [
                    PendingEntry {
                        slot: 1,
                        class: 0,
                        position: 0,
                        pages: &ro_pages,
                        reset: false,
                        imported: false,
                        writable: false,
                    },
                    PendingEntry {
                        slot: 1,
                        class: 0,
                        position: 1,
                        pages: &rw_pages,
                        reset: true,
                        imported: false,
                        writable: true,
                    },
                ],
                None,
            )
            .unwrap();

        let host_pages = cache.tables().host_pages(0);
        // Slot 1 -> row 0, width 4: pos 0 maps into ImmutableArena (`1`), pos 1 into MutableArena.
        assert_eq!(host_pages[0], 1);
        assert_eq!(
            host_pages[1],
            ((cache.mutable_base_offset() + 2 * kv_align) / kv_align) as u32
        );

        // Trial blocks MUST NOT publish to ImmutableArena before generation::commit — enforced on
        // BOTH the live `move_pages` path and `publish_blocks`.
        cache.begin_trial(7, None).unwrap();
        assert!(
            cache.move_pages(&[(rw_page, ro_page)], None).is_err(),
            "move_pages must refuse rw -> ro publication while trial generation is active"
        );
        // Same-subregion moves remain allowed during an active trial.
        assert!(cache.move_pages(&[(rw_page, rw_page)], None).is_ok());
        assert!(cache.move_pages(&[(ro_page, ro_page)], None).is_ok());
        let trial_op = super::PublishOp::for_generation(rw_page, ro_page, 7);
        assert!(
            cache.publish_blocks(&[trial_op], None).is_err(),
            "trial generation 7 must be refused from publishing before commit"
        );
        // Non-trial blocks remain publishable.
        let committed_op = super::PublishOp::for_generation(rw_page, ro_page, 6);
        let res = cache.publish_blocks(&[committed_op], None).unwrap();
        assert_eq!(res.published, 1);
        assert_eq!(res.bytes, kv_bytes);

        // Once committed, generation 7 publishes cleanly on both paths.
        cache.commit_trial(7, None).unwrap();
        assert!(cache.move_pages(&[(rw_page, ro_page)], None).is_ok());
        let res = cache.publish_blocks(&[trial_op], None).unwrap();
        assert_eq!(res.published, 1);

        // `rollback_trial` also lifts the trial barrier cleanly.
        cache.begin_trial(8, None).unwrap();
        assert!(cache.move_pages(&[(rw_page, ro_page)], None).is_err());
        cache.rollback_trial(8, None).unwrap();
        assert!(cache.move_pages(&[(rw_page, ro_page)], None).is_ok());
    }

    /// In a hybrid arena with one E4M3 appended class (class 0) and one non-E4M3 overwritten state
    /// class (class 1), `KvStorage::copy` refuses host copies ONLY for the E4M3 class's host
    /// region and allows host copies for the unscaled class's host region.
    #[test]
    fn hybrid_e4m3_arena_only_refuses_host_copy_for_scaled_class_region() {
        let mut cache = windowed_arena(4);
        // `windowed_arena` has class 0 (E4M3 full), class 1 (E4M3 window), class 2 (BF16 state).
        cache
            .set_regions(super::CacheRegions {
                arena: 0,
                arena_ro: None,
                host: vec![Some(10), Some(11), Some(12)],
            })
            .unwrap();

        let dev_page = Page {
            arena: 0,
            offset: 0,
            bytes: 4096,
        };
        let e4m3_host = Page {
            arena: 10,
            offset: 0,
            bytes: 4096,
        };
        let unscaled_host = Page {
            arena: 12,
            offset: 0,
            bytes: 4096,
        };

        let e4m3_err = cache
            .copy(&[(dev_page, e4m3_host)], None)
            .expect_err("E4M3 host region must be refused as unsupported");
        assert!(
            matches!(e4m3_err, crate::error::Error::Unsupported(_)),
            "expected Unsupported for E4M3 class host copy, got {e4m3_err:?}"
        );

        let unscaled_err = cache
            .copy(&[(dev_page, unscaled_host)], None)
            .expect_err("unmapped host tier should reach State check, not E4M3 Unsupported");
        assert!(
            matches!(unscaled_err, crate::error::Error::State(_)),
            "expected State (no host tier mapped) rather than E4M3 Unsupported, got \
             {unscaled_err:?}"
        );
    }

    /// End-to-end dual-arena `PageTable -> KvStorage::sync_host` regression test covering the
    /// Stage 3 `precopy + prefix_seed` flow (`WriteProtection::Always`): multi-slot imports moved
    /// from `MutableArena` into `ImmutableArena` and direct `ImmutableArena` imports synchronize
    /// read-only without error, while `sync_entries` continues to refuse any forged writable entry
    /// targeting `ImmutableArena`.
    #[test]
    fn dual_arena_sync_host_accepts_imported_blocks_moved_to_immutable_and_direct_ro_imports() {
        use proto::config::WriteProtection;
        use storage::runtime::{
            Completion, GroupId, Lender, Location, OwnerId, Request, RequestId, TransportCode,
        };

        const ARENA_RW: u8 = 0;
        const ARENA_RO: u8 = 2;

        let kv_field = |name: &str| StateField {
            name: name.to_owned(),
            dtype: DType::BF16,
            dims: vec![2, 256],
        };
        let kv = ContextLayout::appended_planes(
            "kv",
            (0, 0),
            1,
            vec![kv_field("keys"), kv_field("values")],
        );
        let layout = std::sync::Arc::new(super::CacheLayout::new(&[kv], 64, DType::BF16).unwrap());
        let unit = super::layout::MAX_ALIGN;
        let units = 4;
        let config = super::KvCacheConfig {
            layout: std::sync::Arc::clone(&layout),
            units,
            unit_bytes: unit,
            slots: 3,
            width: 4,
            segments: None,
            workspace_bytes: 1 << 20,
            step: StepCounts { pages: 4 },
            queue_depth: 2,
            write_protection: WriteProtection::Always,
        };
        let mut cache = KvStorage::meta(config).unwrap();
        cache
            .set_regions(super::CacheRegions {
                arena: ARENA_RW,
                arena_ro: Some(ARENA_RO),
                host: vec![None],
            })
            .unwrap();

        let app = layout.appended().next().unwrap().1;
        let kv_bytes = app.block_bytes();
        let kv_align = app.align;
        let rw_page = Page {
            arena: u32::from(ARENA_RW),
            offset: kv_align,
            bytes: kv_bytes,
        };
        let ro_page = Page {
            arena: u32::from(ARENA_RO),
            offset: 0,
            bytes: kv_bytes,
        };

        let mut host =
            super::PageTable::new(GroupId(0), &[(ARENA_RW, unit), (ARENA_RO, unit)], &[1])
                .with_immutable_regions(&[ARENA_RO]);

        for slot in 1..=3 {
            host.map(
                slot,
                RequestId(u64::from(slot)),
                Some(&Request::Attach {
                    owner: OwnerId(u64::from(slot)),
                    group: GroupId(0),
                }),
                &Completion::Attached { slot },
            )
            .unwrap();
        }

        let import = |owner: u64| Request::Import {
            owner: OwnerId(owner),
            tables: vec![(0, 0, 1)],
            lender: Lender {
                endpoint: None,
                session: 42,
                owner: OwnerId(owner),
            },
            push: false,
            transport: TransportCode(0),
            trace: 0,
        };

        // Slots 1 and 2 import the same deduplicated block in `ARENA_RW`, then a dual-arena
        // publication move relocates it to `ARENA_RO` (offset 0).
        for slot in 1..=2 {
            host.map(
                slot,
                RequestId(10 + u64::from(slot)),
                Some(&import(u64::from(slot))),
                &Completion::Imported {
                    pages: vec![rw_page],
                },
            )
            .unwrap();
        }
        host.map(
            u32::MAX,
            RequestId(0),
            None,
            &Completion::Move {
                id: 1,
                page: rw_page,
                to: Location::Page(ro_page),
                after: vec![],
            },
        )
        .unwrap();
        let moves = host.start_moves(u64::MAX);
        host.moved(&moves[0], true);

        // Slot 3 imports directly against `ARENA_RO`.
        host.map(
            3,
            RequestId(13),
            Some(&import(3)),
            &Completion::Imported {
                pages: vec![ro_page],
            },
        )
        .unwrap();

        // Synchronizing the host authority into dual-arena `KvStorage` succeeds cleanly.
        cache.sync_tables(&host, None).unwrap();
        host.mark_written();

        // The hardware read-only guard in `sync_entries` remains strictly enforced.
        let forged = [ro_page];
        let refused = cache.sync_entries(
            [PendingEntry {
                slot: 1,
                class: 0,
                position: 0,
                pages: &forged,
                reset: false,
                imported: false,
                writable: true,
            }],
            None,
        );
        assert!(
            refused.is_err(),
            "hardware read-only guard must still refuse writable entries targeting ImmutableArena"
        );
    }

    /// Hybrid full-attention + gated-delta layout used by the Layer 3 GPU tests.
    fn hybrid_gpu_layout() -> std::sync::Arc<super::CacheLayout> {
        let kv_field = |name: &str| StateField {
            name: name.to_owned(),
            dtype: DType::BF16,
            dims: vec![2, 256],
        };
        let kv = ContextLayout::appended_planes(
            "kv",
            (0, 0),
            2,
            vec![kv_field("keys"), kv_field("values")],
        );
        let delta = ContextLayout::overwritten(
            "gdn",
            0,
            vec![vec![StateField {
                name: "recurrent".to_owned(),
                dtype: DType::F32,
                dims: vec![4, 128],
            }]],
        );
        std::sync::Arc::new(super::CacheLayout::new(&[kv, delta], 64, DType::BF16).unwrap())
    }

    fn read_arena_bytes(
        cache: &KvStorage,
        unified_offset: u64,
        len: usize,
        stream: &platform::Stream,
    ) -> Vec<u8> {
        let mut out = vec![0_u8; len];
        let lease = cache.arena.range(unified_offset, len as u64).unwrap();
        platform::copy_to_host(&mut out, &lease, stream).unwrap();
        out
    }

    fn write_arena_bytes(
        cache: &KvStorage,
        unified_offset: u64,
        bytes: &[u8],
        stream: &platform::Stream,
    ) {
        let lease = cache
            .arena
            .range(unified_offset, bytes.len() as u64)
            .unwrap();
        platform::copy_from_host(&lease, bytes, stream)
            .unwrap()
            .wait()
            .unwrap();
    }

    /// End-to-end GB200 GPU test of `write_protection = "always"`:
    /// - Contiguous `[ImmutableArena | GuardPage | MutableArena]` conserving exact physical HBM;
    /// - `Publisher` locked to `SmCopier` (pdl=false, `E_ready`/`E_published`, WAW overlap drain,
    ///   uncommitted-trial publish barrier, `PerPage` metadata move);
    /// - Soft-fault checkpoint restore via `copy_states` (`ImmutableArena` -> `MutableArena`);
    /// - Dynamic 2 MiB physical segment migration (`RoToRw` and `RwToRo`) with zero HBM churn;
    /// - Sub-region `detach_release` + `prepare_wake`/`commit_wake`.
    ///
    /// Live `StorageServer` zero-copy hard-fault re-import across worker respawn is verified in
    /// `tests/it/memory.rs::dual_arena_hard_fault_respawn_reimports_immutable_arena_zero_copy_on_gpu`.
    #[test]
    #[ignore = "requires a CUDA device"]
    fn dual_arena_always_mode_publishes_via_sm_copier_and_migrates_2mib_on_gpu() {
        use proto::config::WriteProtection;

        let device = platform::DeviceId(0);
        let stream = platform::Stream::with_least_priority(device).unwrap();
        let granularity = platform::DualMapping::granularity(device).unwrap() as u64;
        let layout = hybrid_gpu_layout();
        let units = 8_u32;

        let config = super::KvCacheConfig {
            layout: std::sync::Arc::clone(&layout),
            units,
            unit_bytes: granularity,
            slots: 2,
            width: 8,
            segments: None,
            workspace_bytes: 1 << 20,
            step: StepCounts { pages: 4 },
            queue_depth: 2,
            write_protection: WriteProtection::Always,
        };
        let storage = crate::storage::exclusive::LocalStorage;
        let mut cache = KvStorage::open(config, (device, &[], 1), &storage, &stream).unwrap();
        cache
            .set_regions(super::CacheRegions {
                arena: 0,
                arena_ro: Some(1),
                host: vec![None, None],
            })
            .unwrap();

        assert!(cache.is_table_dual_protected());
        assert_eq!(cache.dual_held_segments(), Some((6, 2)));
        assert_eq!(cache.guard_bytes(), granularity);
        let mut_base = cache.mutable_base_offset();
        assert_eq!(mut_base, u64::from(units) * granularity + granularity);

        let app = layout.appended().next().unwrap().1;
        let ovw = layout.overwritten().next().unwrap().1;
        let kv_bytes = app.block_bytes();
        let kv_align = app.align;
        let gdn_bytes = ovw.bytes;

        let kv_src = Page {
            arena: 0,
            offset: kv_align,
            bytes: kv_bytes,
        };
        let kv_dst = Page {
            arena: 1,
            offset: kv_align,
            bytes: kv_bytes,
        };
        let gdn_src = Page {
            arena: 0,
            offset: granularity,
            bytes: gdn_bytes,
        };
        let gdn_dst = Page {
            arena: 1,
            offset: granularity,
            bytes: gdn_bytes,
        };

        let kv_pat1 = vec![0x5Au8; kv_bytes as usize];
        let gdn_pat = vec![0xA5u8; gdn_bytes as usize];
        write_arena_bytes(&cache, mut_base + kv_src.offset, &kv_pat1, &stream);
        write_arena_bytes(&cache, mut_base + gdn_src.offset, &gdn_pat, &stream);

        // Mark written flags on `kv_src`'s pages in MutableArena via PerPage write path.
        let src_first_page = (mut_base + kv_src.offset) / kv_align;
        let dst_first_page = kv_dst.offset / kv_align;
        cache
            .mark_pages_written(0, src_first_page as usize, 2, &stream)
            .unwrap()
            .wait()
            .unwrap();

        // Trial generation 42 must NOT publish before commit.
        cache.begin_trial(42, Some(&stream)).unwrap();
        let trial_kv = super::PublishOp::for_generation(kv_src, kv_dst, 42);
        assert!(cache.publish_blocks(&[trial_kv], Some(&stream)).is_err());

        // Commit generation 42, then publish both KV block and gated-delta checkpoint via SmCopier.
        cache.commit_trial(42, Some(&stream)).unwrap();
        let ops = [trial_kv, super::PublishOp::new(gdn_src, gdn_dst)];
        let res = cache.publish_blocks(&ops, Some(&stream)).unwrap();
        assert_eq!(res.published, 2);
        assert_eq!(res.bytes, kv_bytes + gdn_bytes);
        cache.wait_published(res.seq).unwrap();

        // Bit-exact readback via ImmutableArena kernel-RO VA + PerPage written flag propagated.
        assert_eq!(
            read_arena_bytes(&cache, kv_dst.offset, kv_bytes as usize, &stream),
            kv_pat1
        );
        assert_eq!(
            read_arena_bytes(&cache, gdn_dst.offset, gdn_bytes as usize, &stream),
            gdn_pat
        );
        let mut dst_flags = [0_u8; 2];
        let blocks = cache.blocks(0).unwrap();
        let (_, written, _) = blocks.field(0, "values").unwrap();
        let w_op = ops::operand(&written).unwrap();
        let w_ro = w_op.lease().unwrap();
        platform::copy_to_host(
            &mut dst_flags,
            &w_ro.slice(dst_first_page, 2).unwrap(),
            &stream,
        )
        .unwrap();
        assert_eq!(dst_flags, [1, 1]);

        // Second overwrite publish to the same ImmutableArena destination exercises Behind WAW drain.
        let kv_pat2 = vec![0x3Cu8; kv_bytes as usize];
        write_arena_bytes(&cache, mut_base + kv_src.offset, &kv_pat2, &stream);
        let res2 = cache
            .publish_blocks(&[super::PublishOp::new(kv_src, kv_dst)], Some(&stream))
            .unwrap();
        cache.wait_published(res2.seq).unwrap();
        assert_eq!(
            read_arena_bytes(&cache, kv_dst.offset, kv_bytes as usize, &stream),
            kv_pat2
        );

        // Soft-fault checkpoint restore: copy ImmutableArena gated-delta checkpoint -> MutableArena live.
        let gdn_align = layout.fields[0].align;
        let gdn_live = Page {
            arena: 0,
            offset: granularity + gdn_bytes.next_multiple_of(gdn_align),
            bytes: gdn_bytes,
        };
        cache
            .copy_states(&[(vec![gdn_dst], vec![gdn_live])], Some(&stream))
            .unwrap();
        stream.synchronize().unwrap();
        assert_eq!(
            read_arena_bytes(
                &cache,
                mut_base + gdn_live.offset,
                gdn_bytes as usize,
                &stream
            ),
            gdn_pat
        );

        // Dynamic 2 MiB physical segment migration RoToRw (6,2 -> 5,3) then RwToRo (5,3 -> 6,2)
        // via the production two-phase retire path.
        cache
            .begin_migrate_segments(super::MigrationDirection::RoToRw, 1)
            .unwrap();
        while !cache.poll_dual_retire_drained().unwrap() {
            std::thread::yield_now();
        }
        let (ro, rw) = cache.complete_dual_retire().unwrap();
        assert_eq!((ro, rw), (5, 3));
        let mig_rw_off = mut_base + 2 * granularity;
        let mig_pat = vec![0x77u8; 4096];
        write_arena_bytes(&cache, mig_rw_off, &mig_pat, &stream);
        assert_eq!(read_arena_bytes(&cache, mig_rw_off, 4096, &stream), mig_pat);

        cache
            .begin_migrate_segments(super::MigrationDirection::RwToRo, 1)
            .unwrap();
        while !cache.poll_dual_retire_drained().unwrap() {
            std::thread::yield_now();
        }
        let (ro, rw) = cache.complete_dual_retire().unwrap();
        assert_eq!((ro, rw), (6, 2));
        let mig_ro_dst = Page {
            arena: 1,
            offset: 5 * granularity,
            bytes: gdn_bytes,
        };
        let res3 = cache
            .publish_blocks(&[super::PublishOp::new(gdn_src, mig_ro_dst)], Some(&stream))
            .unwrap();
        cache.wait_published(res3.seq).unwrap();
        assert_eq!(
            read_arena_bytes(&cache, mig_ro_dst.offset, gdn_bytes as usize, &stream),
            gdn_pat
        );

        // Sub-region detach_release + prepare_wake/commit_wake on MutableArena (arena 0).
        let rel = cache.detach_release(0, 1, 1).unwrap().unwrap();
        assert_eq!(cache.dual_held_segments(), Some((6, 1)));
        rel.run(&storage).unwrap();
        let wake = cache.prepare_wake(0, Some(2)).unwrap().unwrap();
        let parked = wake.parked();
        let part_indices = wake.part_indices().to_vec();
        wake.run(&storage, &stream).unwrap();
        cache.commit_wake(0, wake.count(), parked, Some(&part_indices));
        assert_eq!(cache.dual_held_segments(), Some((6, 2)));
        assert!(
            read_arena_bytes(&cache, mut_base + granularity, 4096, &stream)
                .iter()
                .all(|&b| b == 0)
        );

        // `poison_arena` handles both hardware-RO `ImmutableArena` (via `write_lease_at`) and
        // `MutableArena` (past `GuardPage`) without crossing `GuardPage`, zeroing only the active
        // runs in each sub-arena while leaving bystander words poisoned.
        cache
            .poison_arena(&stream, 0x7FC0_0000, &[(0, 64), (mut_base, 64)])
            .unwrap();
        let sampled = cache
            .read_arena_ranges(
                &[(0, 64), (64, 4), (mut_base, 64), (mut_base + 64, 4)],
                &stream,
            )
            .unwrap();
        assert!(sampled[0].iter().all(|&b| b == 0));
        assert_eq!(sampled[1], 0x7FC0_0000_u32.to_le_bytes());
        assert!(sampled[2].iter().all(|&b| b == 0));
        assert_eq!(sampled[3], 0x7FC0_0000_u32.to_le_bytes());
    }

    /// Hardware write-protection fault proofs (subprocess-isolated so CUDA context poisoning never
    /// affects sibling tests):
    /// 1. Stray GPU store to `ImmutableArena` kernel VA -> `CUDA_ERROR_ILLEGAL_ADDRESS` (700);
    /// 2. Stray GPU store to `GuardPage` VA -> `CUDA_ERROR_ILLEGAL_ADDRESS` (700).
    #[test]
    #[ignore = "requires a CUDA device"]
    fn dual_arena_immutable_and_guard_page_fault_on_stray_kernel_write_on_gpu() {
        use proto::config::WriteProtection;

        const ENV: &str = "HLSE_DUAL_ARENA_FAULT_MODE";
        const TEST_NAME: &str = "storage::pool::tests::dual_arena_immutable_and_guard_page_fault_on_stray_kernel_write_on_gpu";

        if let Ok(mode) = std::env::var(ENV) {
            let device = platform::DeviceId(0);
            let stream = platform::Stream::with_least_priority(device).unwrap();
            let granularity = platform::DualMapping::granularity(device).unwrap() as u64;
            let layout = hybrid_gpu_layout();
            let cache = KvStorage::open(
                super::KvCacheConfig {
                    layout,
                    units: 4,
                    unit_bytes: granularity,
                    slots: 2,
                    width: 4,
                    segments: None,
                    workspace_bytes: 1 << 20,
                    step: StepCounts { pages: 4 },
                    queue_depth: 2,
                    write_protection: WriteProtection::Always,
                },
                (device, &[], 1),
                &crate::storage::exclusive::LocalStorage,
                &stream,
            )
            .unwrap();
            let target_addr = match mode.as_str() {
                "immutable" => cache.arena.address(0),
                "guard_page" => cache.arena.address(4 * granularity),
                other => panic!("unknown fault mode {other}"),
            };
            let err = super::fault_probe::write_u32(device, &stream, target_addr, 0xDEAD_BEEF)
                .expect_err("stray kernel write must fault");
            super::fault_probe::assert_illegal_address(err, &mode);
            return;
        }

        for mode in ["immutable", "guard_page"] {
            super::fault_probe::run_child(TEST_NAME, ENV, mode);
        }
    }

    /// `write_protection = "off"` disables both KV dual-arena mapping and hardware-RO `TableRing`
    /// while keeping normal `apply`, `move_pages`, `copy_states`, and `reset_arena` working.
    #[test]
    #[ignore = "requires a CUDA device"]
    fn off_mode_disables_kv_and_table_dual_mapping_on_gpu() {
        use proto::config::WriteProtection;

        let device = platform::DeviceId(0);
        let stream = platform::Stream::with_least_priority(device).unwrap();
        let granularity = platform::DeviceAllocation::granularity(device).unwrap() as u64;
        let layout = hybrid_gpu_layout();

        let mut cache = KvStorage::open(
            super::KvCacheConfig {
                layout: std::sync::Arc::clone(&layout),
                units: 4,
                unit_bytes: granularity,
                slots: 2,
                width: 4,
                segments: None,
                workspace_bytes: 1 << 20,
                step: StepCounts { pages: 4 },
                queue_depth: 2,
                write_protection: WriteProtection::Off,
            },
            (device, &[], 1),
            &crate::storage::exclusive::LocalStorage,
            &stream,
        )
        .unwrap();
        cache
            .set_regions(super::CacheRegions {
                arena: 0,
                arena_ro: None,
                host: vec![None, None],
            })
            .unwrap();

        assert!(!cache.is_table_dual_protected());
        assert_eq!(cache.dual_held_segments(), None);
        assert_eq!(cache.guard_bytes(), 0);
        assert_eq!(cache.mutable_base_offset(), 0);

        // Trial hooks are clean no-ops in `"off"` mode.
        cache.begin_trial(1, Some(&stream)).unwrap();
        cache.rollback_trial(1, Some(&stream)).unwrap();

        let app = layout.appended().next().unwrap().1;
        let ovw = layout.overwritten().next().unwrap().1;
        let src_kv = Page {
            arena: 0,
            offset: 0,
            bytes: app.block_bytes(),
        };
        let dst_kv = Page {
            arena: 0,
            offset: 2 * app.align,
            bytes: app.block_bytes(),
        };
        let gdn_align = layout.fields[0].align;
        let src_state = Page {
            arena: 0,
            offset: granularity,
            bytes: ovw.bytes,
        };
        let dst_state = Page {
            arena: 0,
            offset: granularity + ovw.bytes.next_multiple_of(gdn_align),
            bytes: ovw.bytes,
        };
        let pat_kv = vec![0x99u8; src_kv.bytes as usize];
        let pat_st = vec![0x42u8; src_state.bytes as usize];
        write_arena_bytes(&cache, src_kv.offset, &pat_kv, &stream);
        write_arena_bytes(&cache, src_state.offset, &pat_st, &stream);

        cache
            .move_pages(&[(src_kv, dst_kv)], Some(&stream))
            .unwrap()
            .unwrap()
            .wait()
            .unwrap();
        cache
            .copy_states(&[(vec![src_state], vec![dst_state])], Some(&stream))
            .unwrap();
        stream.synchronize().unwrap();

        assert_eq!(
            read_arena_bytes(&cache, dst_kv.offset, dst_kv.bytes as usize, &stream),
            pat_kv
        );
        assert_eq!(
            read_arena_bytes(&cache, dst_state.offset, dst_state.bytes as usize, &stream),
            pat_st
        );
    }
}
