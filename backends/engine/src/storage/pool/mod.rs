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
mod reclaim;
pub mod segments;
pub(crate) mod step;
mod sync;
pub mod tables;
#[cfg(test)]
mod tests;
mod trace;
mod transfer;
#[cfg(test)]
use tests::fault_probe;

use std::collections::VecDeque;
use std::sync::Arc;

use hlse_core::dual_pool::Subregion;
use platform::{DeviceId, Event, Lease, Pending, Recording, Stream};
use proto::config::WriteProtection;
use tensor::{DType, Tensor};

pub use self::arena::View;
use self::arena::{Arena, ArenaProtection, StepLayout};
pub(crate) use self::arena::{
    Extent, StepGrowHandle, dual_rw_working_segments, max_dual_rw_segments,
};
pub use self::blocks::Blocks;
pub(crate) use self::host::HostCache;
pub use self::layout::{CacheLayout, Stored};
pub use self::per_page::PerPageLayout;
use self::per_page::{PerPage, Taken};
use self::publisher::Publisher;
pub(crate) use self::segments::PlaneSegment;
pub use self::step::StepCounts;
use self::step::StepPages;
use self::sync::ApplyScratch;
use self::tables::DeviceTables;
pub use self::tables::{BlockCopy, PageMove, PageTable, PendingEntry};
use self::trace::TraceState;
use crate::error::{Error, Result};
use crate::storage::allocation::Storage;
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
    /// The step pages of this config (at their meta/nominal VA offset), partitioned into
    /// [`step::STEP_CHUNK_SLOTS`]-slot VMM chunks so `fixed_bytes()` matches the full reserved
    /// chunked VMM footprint.
    fn step_pages(&self) -> StepPages {
        let region = u64::from(self.units) * self.unit_bytes;
        let step_start = match self.write_protection {
            WriteProtection::Always => region + layout::MAX_ALIGN + region,
            WriteProtection::Off => region,
        };
        StepPages::chunked(&self.layout, self.step, self.slots, step_start)
    }

    /// The exact device bytes the arena holds beside the region's memory and its per-page state:
    /// the step pages, the table backing (single-slot protected `DualReadOnly` when `"always"`,
    /// linear tables when `"off"`), the extra mutable per-page state (when `"always"`), and the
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
            WriteProtection::Always => self.layout.per_page_bytes(layout::MAX_ALIGN),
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
    /// its open stated it ([`Self::add_placement`]). `None` denotes the single-arena main region;
    /// `Some(Subregion)` denotes a dual-arena subregion.
    placements: Vec<(Option<Subregion>, Placement)>,
    /// Diagnostic page-access trace state (populated only when `platform::trace::wants("issue")`).
    trace: TraceState,
    /// Reusable scratch buffers for page-table synchronization.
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
        Self::meta_with_step_chunks(config, None)
    }

    /// Meta arena with an optional initial mapped step-page chunk cap (for pure-CPU demand-paging
    /// unit tests).
    pub(crate) fn meta_with_step_chunks(
        config: KvCacheConfig,
        initial_step_chunks: Option<usize>,
    ) -> Result<Self> {
        config.check()?;
        let step = config.step_pages();
        let step_layout = StepLayout {
            total_bytes: step.bytes(),
            chunk_lengths: step.chunk_lengths(),
            initial_chunks: initial_step_chunks,
        };
        let protection = ArenaProtection {
            mode: config.write_protection,
            initial_rw_segments: None,
            rw_warm_segments: None,
            defer_shared_prefix: None,
        };
        let arena = Arena::meta_with_step_layout(
            config.units,
            config.unit_bytes,
            &step_layout,
            protection,
        )?;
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
            trace: TraceState::default(),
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
        Self::open_with_rw(
            config,
            None,
            None,
            None,
            (device, peers, epoch),
            owner,
            stream,
        )
    }

    /// Opens the rank's arena with optional explicit initial `MutableArena` local segment count,
    /// optional deferred shared predecessor segment prefix cap, and optional initial mapped
    /// step-page chunk cap (supplied by `open_rank` so coexisting epochs reserve full step-page VA
    /// while backing only the minimal leading chunk prefix before cutover).
    pub(crate) fn open_with_rw(
        config: KvCacheConfig,
        initial_rw_segments: Option<u32>,
        defer_shared_prefix: Option<u32>,
        initial_step_chunks: Option<usize>,
        (device, peers, epoch): (DeviceId, &[DeviceId], u64),
        owner: &dyn ExclusiveStorage,
        stream: &Stream,
    ) -> Result<Self> {
        config.check()?;
        let nominal_step = config.step_pages();
        let step_layout = StepLayout {
            total_bytes: nominal_step.bytes(),
            chunk_lengths: nominal_step.chunk_lengths(),
            initial_chunks: initial_step_chunks,
        };
        let rw_warm_segments = config.segments.as_deref().and_then(|segs| {
            let total_segments = u32::try_from(segs.len()).ok()?;
            let seg_units = segs.first().map_or(0, |s| s.segment.units);
            let seg_bytes = u64::from(seg_units).saturating_mul(config.unit_bytes);
            Some(dual_rw_working_segments(
                &config.layout,
                config.slots,
                config.queue_depth,
                seg_bytes,
                total_segments,
            ))
        });
        let protection = ArenaProtection {
            mode: config.write_protection,
            initial_rw_segments,
            rw_warm_segments,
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
            (config.units, config.unit_bytes, &step_layout, spares),
            config.segments.as_deref(),
            protection,
            (device, peers, epoch),
            owner,
            stream,
        )?;
        let step = StepPages::chunked(
            &config.layout,
            config.step,
            config.slots,
            arena.step_va_start(),
        );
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
            trace: TraceState::default(),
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
                // SAFETY: the spare keeps the arena's VA reservation and its own spare segment
                // mapped until it drops, which this reservation lease defers without claiming a
                // direct-mapping `DeviceModel` lease on segment 0.
                view.leased(unsafe { Lease::reservation(Arc::clone(&spare), range) })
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

    /// The first byte and the end of the arena's own reserved step-page VA range, after the
    /// region's memory: every spare page lies within this fixed virtual span.
    pub(crate) fn steps(&self) -> (u64, u64) {
        let (first, bytes) = self.step.range;
        (first, first + bytes)
    }

    /// Lock-free handle for mapping trailing unmapped step-page VMM chunks off worker threads.
    pub(crate) fn step_grow_handle(&self) -> Option<StepGrowHandle> {
        self.arena.step_grow_handle()
    }

    /// Number of leading 1-based request slots whose `column = 1` step pages are currently mapped
    /// and zeroed (`u32::MAX` when this arena has no chunked step pages).
    pub(crate) fn mapped_step_slots(&self) -> u32 {
        match self.arena.step_grow_handle() {
            Some(handle) => self.step.mapped_slots(handle.mapped_chunks()),
            None => u32::MAX,
        }
    }

    /// Verifies that 1-based request slot `slot` already lies within the pre-mapped `column = 1`
    /// step-page prefix, refusing unmapped slots immediately with zero VMM/driver/RPC work on the
    /// inference worker hot path.
    pub(crate) fn require_step_slots_mapped(&self, slot: u32) -> Result<()> {
        let needed = self.step.chunks_for_slot(slot);
        if needed == 0 {
            return Ok(());
        }
        let Some(handle) = self.arena.step_grow_handle() else {
            return Ok(());
        };
        let mapped_chunks = handle.mapped_chunks();
        if mapped_chunks < needed {
            let mapped_slots = self.step.mapped_slots(mapped_chunks);
            return Err(Error::Invalid(format!(
                "overwritten request slot {slot} requires {needed} pre-mapped step-page chunks, \
                 but only {mapped_chunks} chunks ({mapped_slots} slots) are mapped; step pages \
                 must be pre-mapped off the inference hot path before batch scheduling"
            )));
        }
        Ok(())
    }

    /// Where the Storage Server retains every currently held unit of `subregion`, for copies
    /// between processes (`Some(Immutable)` -> `kv_ro`, `Some(Mutable)` -> `kv_rw`, `None` ->
    /// single arena).
    pub(crate) fn plane_runs_of(
        &self,
        subregion: Option<Subregion>,
    ) -> std::borrow::Cow<'_, [CachePlaneRun]> {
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

    /// Returns `(device, part_index, needs_host_stream)` so the caller can map temporary
    /// switch-time host parts and allocate a dedicated low-priority copy stream strictly outside
    /// `Mutex<KvStorage>`.
    pub(crate) fn temporary_host_attach_info(&self) -> Option<(DeviceId, u32, bool)> {
        let device = self.arena.device_id()?;
        let part = self.placements().first().map(|(_, p)| p.part)?;
        Some((device, part, self.host.is_none()))
    }

    /// The primary arena placement (`Placement`) recorded for this rank, if placed.
    pub(crate) fn primary_placement(&self) -> Option<Placement> {
        self.placements().first().map(|(_, p)| p.clone())
    }

    /// Whether temporary switch-time host region `region_number` is already installed in this
    /// rank's host tier.
    pub(crate) fn has_temporary_host_region(&self, region_number: u8) -> bool {
        self.host
            .as_ref()
            .is_some_and(|host| host.has_temporary_region(region_number))
    }

    /// Installs pre-mapped temporary switch-time host parts into this rank's [`HostCache`] and
    /// registers their region numbers in [`CacheRegions::host`], creating an empty host cache on
    /// `stream` when `host_tier = false`.
    pub(crate) fn attach_temporary_host(
        &mut self,
        stream: Option<Stream>,
        entries: Vec<host::MappedTemporaryHost>,
    ) -> Result<()> {
        if entries.is_empty() {
            return Ok(());
        }
        let Some(device) = self.arena.device_id() else {
            return Ok(());
        };
        let class_count = self.config.layout.classes.len();
        let host = match &mut self.host {
            Some(host) => host,
            None => {
                let stream = match stream {
                    Some(stream) => stream,
                    None => Stream::with_least_priority(device)?,
                };
                self.host
                    .insert(host::HostCache::empty(class_count, stream))
            }
        };
        let installed = host.install_temporary(entries);
        if let Some(regions) = self.regions.as_mut() {
            for (class, region) in installed {
                if let Some(slot) = regions.host.get_mut(usize::from(class)) {
                    *slot = Some(region);
                }
            }
        }
        Ok(())
    }

    /// Detaches only the temporary switch-time host regions named in `names` from this rank's
    /// [`HostCache`] and clears their region numbers from [`CacheRegions::host`], returning
    /// [`DetachedHostParts`] so the caller updates `PageTable` and releases pinned host memory
    /// (`cuMemHostUnregister`) strictly outside `Mutex<KvStorage>`.
    pub(crate) fn detach_temporary_host(&mut self, names: &[String]) -> DetachedHostParts {
        if names.is_empty() {
            return DetachedHostParts::default();
        }
        let Some(part) = self.placements().first().map(|(_, p)| p.part) else {
            return DetachedHostParts::default();
        };
        let Some(host) = self.host.as_mut() else {
            return DetachedHostParts::default();
        };
        let detached = host.detach_temporary(names);
        if let Some(regions) = self.regions.as_mut() {
            for &(class, _) in &detached.class_names {
                if let Some(slot) = regions.host.get_mut(usize::from(class)) {
                    *slot = None;
                }
            }
        }
        if host.is_empty() {
            self.host = None;
        }
        let evicted = detached
            .class_names
            .into_iter()
            .map(|(_, name)| (name, part))
            .collect();
        DetachedHostParts {
            regions: detached.regions,
            evicted,
            dropped_parts: detached.dropped_parts,
        }
    }

    /// The page identity of each class for a model whose weights are `fingerprint`
    /// ([`CacheLayout::identities`]).
    pub(crate) fn page_identities(&self, fingerprint: &str) -> Vec<storage::Key> {
        self.config.layout.identities(fingerprint)
    }
}

/// Detached temporary switch-time host mappings handed back by [`KvStorage::detach_temporary_host`]
/// so `PageTable` removal and `Arc<HostPart>` drops (`cuMemHostUnregister`) occur outside
/// `Mutex<KvStorage>`.
#[derive(Default)]
pub(crate) struct DetachedHostParts {
    pub(crate) regions: Vec<u8>,
    pub(crate) evicted: Vec<(String, u32)>,
    pub(crate) dropped_parts: Vec<Arc<host_pages::HostPart>>,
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
