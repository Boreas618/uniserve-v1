//! The rank's device arena: the memory every page of a request's contexts lies in, a forward
//! reads and writes its keys, values and recurrent states in, and the tables that address it.
//!
//! The buffer pool in the Storage Server places every page of a request's contexts in the
//! arena of its group's memory, a byte range at a multiple of the page's alignment its allocator
//! chose (`hlse::allocator`); its completions reach the rank's host tables
//! ([`BlockTables`](crate::memory::tables::BlockTables)), whose changes this module writes into
//! the device tables. [`KvCacheMemory`] owns:
//!
//! - the **arena** ([`arena`]): the region's memory at the host's Storage Server, and the rank's
//!   step pages after it ([`step`]): the spare pages of the request slots' state rings, which no
//!   request holds;
//! - the **page tables** ([`tables`]): per appended context `[layers, slots + 1, width]` of page
//!   indices with the blocks' writable bits, and the state table `[slots + 1, columns, fields]`
//!   of the overwritten contexts' pages;
//! - the **per-page state** of each appended context: a written flag per page index, and an F32
//!   scale per page index of each field stored in E4M3;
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
//! [`KvCacheMemory::open`] takes the arena's storage on a device. [`KvCacheMemory::meta`] makes
//! one that holds none: every tensor it lends is a meta tensor of the same shape and element
//! type, the tables are kept on the host alone, and what needs a device is a refusal. A profile
//! run and the host tests compute over the second form.
//!
//! ## A batch's page work
//!
//! The runner that holds the arena issues a batch's page work on the worker thread, before the
//! batch's forward, in this order:
//!
//! 1. [`KvCacheMemory::move_pages`]: the moves the buffer pool asked for, each page copied to its
//!    new place on the batch's stream, behind every batch that read it;
//! 2. [`KvCacheMemory::apply`]: the host tables' changes since the last batch, on the batch's
//!    stream: the per-page state of the pages placed since is reset, and the table rows that
//!    changed are written;
//! 3. [`KvCacheMemory::copy`]: the copies the batch takes, between the arena and the host tier,
//!    whose event the batch's end waits for;
//! 4. the batch's state restores ([`KvCacheMemory::copy_states`]): a checkpoint's pages copied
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
pub(crate) mod per_page;
pub mod segments;
pub(crate) mod step;
pub(crate) mod tables;

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;

use platform::{
    Behind, CopyBatch, DeviceId, DevicePtr, DeviceRange, Issued, Lease, Pending, Stream,
};
use storage::runtime::Page;
use tensor::{DType, Tensor};

use self::arena::Arena;
pub use self::arena::View;
pub(crate) use self::arena::{Extent, SplitRelease, SplitRestore};
pub use self::blocks::Blocks;
use self::host::HostTier;
use self::host_pages::HostParts;
pub use self::layout::{CacheLayout, Stored};
pub use self::per_page::{KernelPageIndexCaps, PerPageStrategy, SCALE_REPLACE_FLAG, StepScales};
use self::per_page::{PerPage, ScaleReducer};
pub(crate) use self::segments::PlaneSegment;
pub use self::step::StepCounts;
use self::step::StepPages;
pub use self::tables::{
    AppendedStepData, AppendedStepView, DEFAULT_QUEUE_DEPTH, PageTables, StepDescData,
    StepDescShape, StepDescView,
};
use crate::batch::Batch;
use crate::error::{Error, Result};
use crate::memory::allocation::Storage;
use crate::memory::client::StorageClient;
use crate::memory::exclusive::{CachePlaneRun, ExclusiveStorage};
use crate::memory::tables::{BlockTables, Change};

/// The bytes the trtllm-gen paged-attention kernel takes as its workspace: what
/// [`KvCacheConfig::workspace_bytes`] is for a model that attends through it.
pub(crate) const ATTENTION_WORKSPACE_BYTES: u64 = 512 << 20;

/// A rank's arena as it is opened: the model's layout and the capacity the rank resolved for it.
#[derive(Clone, Debug, PartialEq, Eq)]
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
    /// Scheduler pipeline depth sizing the hardware-RO [`tables::TableRing`] (`depth = max(1) + 1`,
    /// defaulting to [`DEFAULT_QUEUE_DEPTH`] when zero).
    pub queue_depth: usize,
}

impl KvCacheConfig {
    /// Effective pipeline depth for [`tables::TableRing`] sizing.
    fn effective_queue_depth(&self) -> usize {
        if self.queue_depth == 0 {
            DEFAULT_QUEUE_DEPTH
        } else {
            self.queue_depth
        }
    }

    /// The step pages of this config.
    fn step_pages(&self) -> StepPages {
        let region = u64::from(self.units) * self.unit_bytes;
        StepPages::new(&self.layout, self.step, region)
    }

    /// The exact device bytes the arena holds beside the region's memory and its per-page state:
    /// the step pages with theirs, the [`tables::TableRing`] mapped bytes, and the attention
    /// workspace. The region's per-page state grows with its units, which the division counts per
    /// unit ([`CacheLayout::per_page_bytes`]).
    pub(crate) fn fixed_bytes(&self) -> u64 {
        let step = self.step_pages().bytes();

        step + self.layout.per_page_bytes(step)
            + PageTables::ring_bytes(
                &self.layout,
                self.slots,
                self.width,
                StepDescShape::default(),
                self.effective_queue_depth(),
                layout::MAX_ALIGN,
            )
            + self.workspace_bytes
    }

    /// Checks what the arena's tensors rely on: a class, the attention workspace of an arena of
    /// appended classes (which attention reads beside its pages), and a region of units. An arena
    /// of overwritten classes alone (a model whose contexts are no attention layer's keys and
    /// values, such as a diffusion model's latents) needs no workspace.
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
/// what tells a page a completion states, `(arena, offset, bytes)`, as the device arena or a
/// host part of the host tier.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct CacheRegions {
    /// The device arena's region.
    pub arena: u8,
    /// Per class, the host region its pages are copied through; `None` for a class whose pages
    /// have no host copy.
    pub host: Vec<Option<u8>>,
}

/// Where a rank's part of the arena's units is stated at a Storage Server (`Place`): the arena's
/// region by name, the device memory its worker group addresses, and its part (its index in the
/// group). The runs stated there are the arena's at the time ([`KvCacheMemory::plane_runs`]), so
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

/// Step pages a shape of a runner holds of its own ([`KvCacheMemory::shape_pages`]): its token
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

/// The arena of one rank: its storage, tables, per-page state, workspace and host tier.
pub struct KvCacheMemory {
    config: KvCacheConfig,
    arena: Arena,
    step: StepPages,
    tables: PageTables,
    per_page: Vec<PerPage>,
    /// Loaded `reduce_scales_f32` micro-kernel when any appended class uses
    /// [`PerPageStrategy::Compact`] with E4M3 scales.
    scale_reducer: Option<ScaleReducer>,
    /// The attention workspace on the device; `None` for an arena that holds no device or no
    /// appended class.
    workspace: Option<Arc<Storage>>,
    /// The regions of the arena's memory, once the buffer pool numbered them
    /// ([`Self::set_regions`]).
    regions: Option<CacheRegions>,
    /// The host tier, once the rank's parts of the host regions are mapped
    /// ([`Self::map_host_parts`]).
    host: Option<HostTier>,
    /// Where the rank's part of the arena's units is stated at a Storage Server, once its open
    /// stated it ([`Self::set_placement`]).
    placement: Option<Placement>,
    /// Newly attached pages per `(slot, class)` not yet read by a forward, populated only while
    /// memory tracing or the live device ledger is active (`platform::trace::wants("issue")`).
    pending_reads: HashMap<(u32, u8), Vec<Page>>,
    /// Currently writable blocks per `(slot, class)`, maintained only while memory tracing or the
    /// live device ledger is active (`platform::trace::wants("issue")`) so progress/decode steps
    /// with device-computed cache positions inspect only the active tail blocks rather than
    /// scanning every committed block of a long context.
    writable_blocks: HashMap<(u32, u8), BTreeMap<u32, Vec<Page>>>,
}

impl KvCacheMemory {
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
        let arena = Arena::meta(config.units, config.unit_bytes, step.bytes())?;
        let tables = PageTables::meta(&config.layout, config.slots, config.width)?;
        let per_page = per_page_states(&config.layout, arena.bytes(), None)?;

        Ok(Self {
            config,
            arena,
            step,
            tables,
            per_page,
            scale_reducer: None,
            workspace: None,
            regions: None,
            placement: None,
            host: None,
            pending_reads: HashMap::new(),
            writable_blocks: HashMap::new(),
        })
    }

    /// Opens the arena of `config` on `device`: takes its storage from `owner` (the rank's
    /// Storage Server client, or storage local to the process), addressed by `device` and each
    /// of `peers`, its step pages keyed by `epoch`, the rank's own; allocates its tables, its
    /// per-page state and its workspace on `stream`, which is synchronized
    /// before returning.
    ///
    /// # Errors
    ///
    /// A config whose layout the arena's tensors cannot state, segments that do not hold the
    /// config's units, or a storage `owner` or the device refuses.
    pub fn open(
        config: KvCacheConfig,
        (device, peers, epoch): (DeviceId, &[DeviceId], u64),
        owner: &dyn ExclusiveStorage,
        stream: &Stream,
    ) -> Result<Self> {
        config.check()?;
        let step = config.step_pages();

        // Only a model that keeps a recurrent state steps through spare pages, which a
        // generation's shape may need more of than the arena lays out (`Arena::spare`).
        let spares = !config.layout.fields.is_empty();
        let arena = Arena::open(
            (config.units, config.unit_bytes, step.bytes(), spares),
            config.segments.as_deref(),
            (device, peers, epoch),
            owner,
            stream,
        )?;
        let tables = PageTables::open_ring(
            &config.layout,
            (config.slots, config.width),
            StepDescShape::default(),
            config.effective_queue_depth(),
            (device, stream),
            tables::STAGING_BYTES,
        )?;
        let per_page = per_page_states(&config.layout, arena.bytes(), Some((device, stream)))?;
        let scale_reducer = if per_page
            .iter()
            .any(|state| state.is_compact() && state.has_scaled_parts())
        {
            Some(ScaleReducer::new(device)?)
        } else {
            None
        };
        // An arena of no appended class is lent to no attention, so it holds no workspace.
        let workspace = match config.workspace_bytes {
            0 => None,
            bytes => Some(Storage::linear(device, bytes as usize)?),
        };

        stream.synchronize()?;

        Ok(Self {
            config,
            arena,
            step,
            tables,
            per_page,
            scale_reducer,
            workspace,
            regions: None,
            placement: None,
            host: None,
            pending_reads: HashMap::new(),
            writable_blocks: HashMap::new(),
        })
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

    /// The written flags, scales, and compact read-only flag of appended class `class` as a
    /// forward is lent them.
    fn per_page_tensors(&self, class: u8) -> Result<(Tensor, Vec<Option<Tensor>>, bool)> {
        let per_page = self.per_page(class)?;
        let (written, scales) = per_page.tensors()?;
        Ok((written, scales, per_page.is_compact()))
    }

    /// The rank's hardware write-protected [`PageTables`] (`TableRing` + merged `StepDesc`).
    pub fn tables(&self) -> &PageTables {
        &self.tables
    }

    /// Mutable access to the rank's [`PageTables`] for ring slot rotation, `StepDesc` staging,
    /// and `Behind` read-lease tracking.
    pub fn tables_mut(&mut self) -> &mut PageTables {
        &mut self.tables
    }

    /// The internally auto-selected per-page metadata strategy for appended class `class`.
    pub fn per_page_strategy(&self, class: u8) -> Result<PerPageStrategy> {
        Ok(self.per_page(class)?.strategy())
    }

    /// Exact mapped physical GPU bytes across all appended classes' per-page metadata.
    pub fn per_page_mapped_bytes(&self) -> usize {
        self.per_page.iter().map(PerPage::mapped_bytes).sum()
    }

    /// Marks `[first, first + count)` written (`1u8`) in appended class `class`'s per-page state
    /// through the base-private `WriteLease` (used at publish in `HighVirtualAligned` immutable
    /// segments and in `Compact` mode).
    pub fn mark_pages_written(
        &self,
        class: u8,
        first: usize,
        count: usize,
        stream: &Stream,
    ) -> Result<Issued> {
        self.per_page(class)?.mark_written(first, count, stream)
    }

    /// Reduces compact per-step E4M3 scales into global `pool_scales` (`table_rw`) via
    /// `reduce_scales_f32` (`pdl = false`).
    pub fn reduce_step_scales(
        &mut self,
        class: u8,
        part: usize,
        step_indices: &Lease,
        step_scales: &Lease,
        count: u32,
        stream: &Stream,
    ) -> Result<Issued> {
        let device = self.arena.device_id().ok_or(Error::State(
            "meta arena holds no device for compact scale reduction",
        ))?;
        let reducer = match &self.scale_reducer {
            Some(reducer) => reducer,
            None => self.scale_reducer.insert(ScaleReducer::new(device)?),
        };
        let per_page = self
            .per_page
            .iter()
            .find(|state| state.class == class)
            .ok_or_else(|| Error::Invalid(format!("class {class} is no appended class")))?;
        per_page.reduce_compact_scales(part, reducer, step_indices, step_scales, count, stream)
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
        let tables = (self.tables.pages(class)?, self.tables.writable(class)?);
        Ok(Blocks::new(
            (appended, self.config.layout.positions),
            vec![self.arena.view()],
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
                #[expect(
                    clippy::disallowed_methods,
                    reason = "an owner states the range of its own memory to mint its lease"
                )]
                let range = DeviceRange::new(
                    DevicePtr::from_address(self.arena.address(0)),
                    usize::try_from(view.bytes())
                        .map_err(|_| Error::Invalid("step pages past the address space".into()))?,
                );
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
        self.tables.state()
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

    /// Where the Storage Server retains every unit of the region's memory, for copies between
    /// processes.
    pub(crate) fn plane_runs(&self) -> &[CachePlaneRun] {
        self.arena.runs()
    }

    /// The segments the region's memory is made of, in unit order; `None` for an arena that does
    /// not split.
    pub fn segments(&self) -> Option<&[crate::memory::pool::info::CacheSegment]> {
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

    /// Whether `region` is the arena's, as [`Self::set_regions`] stated it.
    fn is_arena(&self, region: u8) -> bool {
        self.regions
            .as_ref()
            .is_some_and(|regions| regions.arena == region)
    }

    /// The segment table of the device region `region` as this rank holds it, with the bytes one
    /// unit takes, which a segment gives back per unit. `None` for a region that is not the
    /// arena's or whose memory is not split.
    pub(crate) fn segment_table(
        &self,
        region: u8,
    ) -> Option<(crate::memory::pool::info::CacheTable, u64)> {
        if !self.is_arena(region) {
            return None;
        }
        let table = crate::memory::pool::info::CacheTable {
            segments: self.arena.segments()?.to_vec(),
            held: self.arena.held_segments(),
        };
        Some((table, self.arena.unit_bytes()))
    }

    /// The device regions of the arena whose memory is split into segments, by number. Empty
    /// before [`Self::set_regions`].
    pub(crate) fn split_regions(&self) -> Vec<u8> {
        match &self.regions {
            Some(regions) if self.arena.segments().is_some() => vec![regions.arena],
            _ => Vec::new(),
        }
    }

    /// States the regions of the arena's memory, as the buffer pool numbered them in its
    /// response to `Open`: what [`Self::copy`] and [`Self::move_pages`] tell a page by.
    ///
    /// # Errors
    ///
    /// Host regions stated for another number of classes than the layout's.
    pub(crate) fn set_regions(&mut self, regions: CacheRegions) -> Result<()> {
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

    /// Records where the rank's part of the arena's units is stated, `placement`, which a change
    /// of the segments the arena holds states again.
    pub(crate) fn set_placement(&mut self, placement: Placement) {
        self.placement = Some(placement);
    }

    /// Where the rank's part of the arena's units is stated, once its open stated it.
    pub(crate) fn placement(&self) -> Option<&Placement> {
        self.placement.as_ref()
    }

    /// How the rank's part of the arena lays out the pages of its classes, as every place of it
    /// states it (`storage::protocol::Request::Place`): the ranges of the model's axes each page
    /// of a class the model splits over the tensor-parallel group holds, by which a handoff
    /// reshards its pages between replicas of other layouts. `None` for an arena of no such
    /// class, whose pages move only between replicas of one layout.
    pub(crate) fn unit_layout(&self) -> Option<::storage::protocol::UnitLayout> {
        let arena = self.config.layout.arena();
        (!arena.is_empty()).then(|| ::storage::protocol::UnitLayout {
            columns: 1,
            classes: Vec::new(),
            arena,
        })
    }

    /// Whether `region` is memory of the arena, as [`Self::set_regions`] stated it: the arena
    /// or a class's host region.
    pub(crate) fn holds(&self, region: u8) -> bool {
        self.regions
            .as_ref()
            .is_some_and(|regions| regions.arena == region || regions.host.contains(&Some(region)))
    }

    /// Applies `changes`, the host tables' changes since they were last written
    /// (`BlockTables::changes`), on `stream` for an arena on a device and with `None` for one
    /// that holds none: the per-page state of each page placed since is reset (written flags
    /// cleared, scales set to one), the bytes of those pages are cleared when the layout asks
    /// for it ([`CacheLayout::clears_placed_pages`]: the attention kernels read a block's
    /// positions past a row's last), and the table rows that changed are written. A change of a
    /// class the arena does not hold (a media product, a stored trajectory) is no table's and is
    /// skipped.
    ///
    /// # Errors
    ///
    /// What the tables refuse; a page past the arena's held extent (a page of a segment it gave
    /// back, or past its region); a stream stated for an arena that holds no device, or the
    /// reverse; the driver's refusal.
    pub fn apply(&mut self, changes: &[Change], stream: Option<&Stream>) -> Result<()> {
        let classes = self.config.layout.classes.len();
        let held: Vec<Change> = changes
            .iter()
            .filter(|change| usize::from(change.class) < classes)
            .cloned()
            .collect();

        // Every page an entry is to name lies in the region's memory the arena holds now, checked
        // before anything is written: the device refuses an entry past it at every step
        // (`arena`, "The held extent"), and the host never writes one.
        let extent = self.arena.held_bytes();
        for change in &held {
            for page in change.pages.iter().flatten() {
                if page
                    .offset
                    .checked_add(page.bytes)
                    .is_none_or(|end| end > extent)
                {
                    return Err(Error::Invalid(format!(
                        "a page of {} bytes at byte {} of class {} of request slot {} lies past \
                         the arena's held extent of {extent} bytes",
                        page.bytes, page.offset, change.class, change.slot
                    )));
                }
            }
        }

        // The resets: a placed block of the region's memory, each page a kernel reads in it at
        // its place there.
        let mut resets = Vec::new();
        let mut cleared: Vec<(u64, u64)> = Vec::new();
        let mut cleared_pages: Vec<Page> = Vec::new();
        let clears = self.config.layout.clears_placed_pages();
        let trace_issues = platform::trace::wants("issue");
        let trace_places = platform::trace::wants("place");
        for change in held.iter().filter(|change| change.reset) {
            let Ok(per_page) = self.per_page(change.class) else {
                continue;
            };
            let offsets = self.config.layout.classes[usize::from(change.class)].offsets();
            for page in change.pages.iter().flatten() {
                for offset in &offsets {
                    let index = (page.offset + offset) / per_page.align;
                    resets.push((change.class, index as usize));
                }
                // The whole block is cleared: every page of it lies inside it.
                if clears {
                    cleared.push((page.offset, page.offset + page.bytes));
                    if trace_places || trace_issues {
                        cleared_pages.push(*page);
                    }
                }
            }
        }

        if let Some(stream) = stream {
            // State placements before their clearing fills so `DeviceModel` (`NoUninitRead`)
            // enforces that placed pages in mixed/hybrid arenas are cleared before any forward
            // reads them.
            if trace_places && !cleared_pages.is_empty() {
                let places: Vec<platform::trace::Range> = cleared_pages
                    .iter()
                    .map(|page| self.traced_arena(page))
                    .collect();
                platform::trace::try_place_batch(&places)?;
            }

            let mut filled = Issued::new(stream);

            // One fill per range of side-by-side placed blocks, as for the flags below.
            for (start, end) in byte_runs(cleared) {
                let range = self.arena.range(start, end - start)?;
                filled.join(platform::fill_u8(&range, 0, stream)?)?;
            }
            if trace_issues && !cleared_pages.is_empty() {
                let fills: Vec<platform::trace::IssueOp> = cleared_pages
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

            // One fill per run of consecutive page indices of a class: a block's pages lie side by
            // side, so a prefill's thousands of placed pages are a few hundred runs, where a fill
            // per page issued thousands of driver calls a step.
            // Each entry of a run is a page index's entry of a storage this value owns, inside it
            // since every page lies in the arena's view; written before the batch on the same
            // stream reads it. The fills return their leases behind one point.
            for (class, first, count) in index_runs(resets) {
                let per_page = self.per_page(class)?;
                filled.join(per_page.reset_run(first, count, stream)?)?;
            }
        }
        if trace_issues {
            for change in &held {
                if self.per_page(change.class).is_err() {
                    continue;
                }
                let key = (change.slot, change.class);
                match &change.pages {
                    Some(pages) => {
                        self.pending_reads
                            .entry(key)
                            .or_default()
                            .extend(pages.iter().copied());
                        if change.writable {
                            self.writable_blocks
                                .entry(key)
                                .or_default()
                                .insert(change.position, pages.clone());
                        } else if let Some(blocks) = self.writable_blocks.get_mut(&key) {
                            blocks.remove(&change.position);
                            if blocks.is_empty() {
                                self.writable_blocks.remove(&key);
                            }
                        }
                    }
                    None => {
                        self.pending_reads.remove(&key);
                        if let Some(blocks) = self.writable_blocks.get_mut(&key) {
                            blocks.remove(&change.position);
                            if blocks.is_empty() {
                                self.writable_blocks.remove(&key);
                            }
                        }
                    }
                }
            }
        }
        // The memory trace states each entry written, naming the unit its block's pages lie in.
        if let Some(stream) = stream
            && platform::trace::wants("entry")
            && !held.is_empty()
        {
            let unit_bytes = self.arena.unit_bytes();
            let entries: Vec<platform::trace::EntryWrite> = held
                .iter()
                .map(|change| {
                    let unit = change
                        .pages
                        .as_ref()
                        .and_then(|pages| pages.first())
                        .map(|page| self.arena.address((page.offset / unit_bytes) * unit_bytes));
                    platform::trace::EntryWrite {
                        entry: (change.class, change.slot, change.position),
                        unit,
                    }
                })
                .collect();
            platform::trace::try_entry_batch(stream.raw(), self.arena.address(0), &entries)?;
        }
        self.tables.apply(&held, stream)
    }

    /// Resets the arena on `stream`: every byte of the region's units it holds to zero, and every
    /// page's per-page state as a page placed anew holds it (written flags cleared, scales one).
    /// The resident shadow sandbox begins each probe suite from an arena reset so
    /// (`process::shadow`), so the serving generation's suite and a candidate's read the same
    /// memory, a recurrent state's live page starting from zero among it.
    ///
    /// # Errors
    ///
    /// An arena that holds no device, or the driver's refusal of the fills.
    pub(crate) fn reset_arena(&self, stream: &Stream) -> Result<()> {
        // The region's units the arena holds: a segment it gave back is mapped no more.
        let bytes = self.arena.held_bytes();
        // The fills span the region's held units and each per-page storage's `indices` entries;
        // the batches that read them after run on the same stream.
        let mut filled = platform::fill_u8(&self.arena.range(0, bytes)?, 0, stream)?;
        for per_page in &self.per_page {
            filled.join(per_page.reset_all(stream)?)?;
        }
        drop(filled);
        Ok(())
    }

    /// Copies each page of `moves` to its new place, `(from, to)` in the arena's region, with the
    /// per-page state of every page in an appended class's block, on `stream`, the batch's:
    /// behind every batch that read the page before, ahead of the table write that repoints it
    /// and of every batch that reads it after. Returns pending work over the copies' leases and
    /// the point recorded on `stream` after them: the moves' own completion, which the device
    /// reaches once every copy read its source and wrote its destination. Nothing else marks that
    /// point: a batch that carries the moves may run no device work behind them, so a source may
    /// be given out again only once this pending work was observed. An arena of no device checks
    /// them, issues nothing and returns `None`.
    ///
    /// # Errors
    ///
    /// A page past the arena's region, two places of other bytes, or the driver's refusal.
    pub(crate) fn move_pages(
        &self,
        moves: &[(Page, Page)],
        stream: Option<&Stream>,
    ) -> Result<Option<Pending<()>>> {
        let region = self.arena.region_bytes();
        for (from, to) in moves {
            if from.bytes != to.bytes
                || from.offset + from.bytes > region
                || to.offset + to.bytes > region
            {
                return Err(Error::Invalid(format!(
                    "a move of {} bytes from byte {} to {} bytes at byte {} of an arena of {region}",
                    from.bytes, from.offset, to.bytes, to.offset
                )));
            }
        }
        let Some(stream) = stream else {
            return Ok(None);
        };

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
        let mut batch = CopyBatch::new();
        for (from, to) in moves {
            batch.push(
                self.arena.range(to.offset, to.bytes)?,
                self.arena.range(from.offset, from.bytes)?,
            )?;
            // A block of an appended class carries the per-page state of each of its layers'
            // pages: the class is the one whose blocks are of its bytes and alignment.
            for per_page in &self.per_page {
                let Some((_, appended)) = self
                    .config
                    .layout
                    .appended()
                    .find(|(class, _)| *class == per_page.class)
                else {
                    continue;
                };
                if appended.block_bytes() != from.bytes
                    || !from.offset.is_multiple_of(appended.align)
                    || !to.offset.is_multiple_of(appended.align)
                {
                    continue;
                }
                for layer in 0..appended.layers {
                    let offset = appended.layer_offset(layer);
                    let source = (from.offset + offset) / appended.align;
                    let target = (to.offset + offset) / appended.align;
                    per_page.push_move(&mut batch, target, source)?;
                }
            }
        }
        // The stream orders the copies after the batches that read the sources and before those
        // that read the destinations; the pending work holds the copies' leases and the point
        // recorded after them, which a source's return waits for.
        Ok(Some(batch.submit(stream)?.behind()?.into_pending(())))
    }

    /// Issues `restores`, a batch's state restores, each the pages of a checkpoint and the live
    /// pages of the request that continues from it, field by field: each page copied whole on
    /// `stream`, before the forward that reads the live pages. An arena of no device checks them
    /// and issues nothing.
    ///
    /// # Errors
    ///
    /// A restore of pages of other counts or bytes, a page past the arena's region, a page copied
    /// into itself, or the driver's refusal.
    pub(crate) fn copy_states(
        &self,
        restores: &[(Vec<Page>, Vec<Page>)],
        stream: Option<&Stream>,
    ) -> Result<()> {
        let region = self.arena.region_bytes();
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
                if source.bytes != target.bytes
                    || source.offset == target.offset
                    || source.offset + source.bytes > region
                    || target.offset + target.bytes > region
                {
                    return Err(Error::Invalid(format!(
                        "a restore of the page at byte {} into the page at byte {}",
                        source.offset, target.offset
                    )));
                }
                pairs.push((*source, *target));
            }
        }
        let Some(stream) = stream else {
            return Ok(());
        };

        for (source, target) in &pairs {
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
        let mut batch = CopyBatch::new();
        for (source, target) in pairs {
            batch.push(
                self.arena.range(target.offset, target.bytes)?,
                self.arena.range(source.offset, source.bytes)?,
            )?;
        }
        // The sources are checkpoints the buffer pool holds shared, which nothing writes, and the
        // destinations live pages of the batch's own requests, which the forward that follows on
        // `stream` reads after the copy; the copies hold their leases until the device passed
        // them.
        drop(batch.submit(stream)?);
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
        let mut host = HostTier::map((mapped, client), device, (regions, part), stream)?;
        if let Some(stated) = &self.regions {
            host.numbered(&stated.host);
        }
        self.host = Some(host);
        Ok(())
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
    ) -> Result<Vec<Behind>> {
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
        let arena = u32::from(regions.arena);
        let scaled = self
            .config
            .layout
            .appended()
            .any(|(_, appended)| appended.parts.iter().any(|part| part.scaled()));

        // Every copy as `(destination, source, inside the arena)`.
        let mut issued = Vec::with_capacity(copies.len());
        for (from, to) in copies {
            if from.bytes != to.bytes {
                return Err(Error::Invalid(format!(
                    "a copy of {} bytes into {}",
                    from.bytes, to.bytes
                )));
            }
            let place = |page: &Page| -> Result<Lease> {
                if page.arena == arena {
                    return self.arena.range(page.offset, page.bytes);
                }
                if scaled {
                    return Err(Error::Unsupported(format!(
                        "a host copy of region {} of an arena that stores a field in E4M3, whose \
                         scales a page's bytes do not carry",
                        page.arena
                    )));
                }
                let host = self.host.as_ref().ok_or(Error::State(
                    "the arena maps no host tier to copy host pages through",
                ))?;
                host.address(page)
            };
            let inside = from.arena == arena && to.arena == arena;
            issued.push((place(to)?, place(from)?, inside));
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
                    batch.push(to.clone(), from.clone())?;
                }
            }
            if batch.is_empty() {
                continue;
            }
            for (from, to) in copies {
                if (from.arena == arena && to.arena == arena) == inside {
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
            let result = (|| -> Result<Behind> {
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
                Ok(submitted.behind()?)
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
    /// (every one for `None`; `Arena::prepare_restore`).
    ///
    /// # Errors
    ///
    /// A region that is not the arena's, or an arena that does not split.
    pub(crate) fn prepare_wake(&self, region: u8, to: Option<u32>) -> Result<Option<SplitRestore>> {
        if !self.is_arena(region) {
            return Err(Error::Invalid(format!(
                "region {region} is not the arena's"
            )));
        }
        self.arena.prepare_restore(to)
    }

    /// Records the segments `[0, held)` of `region` as held once a [`SplitRestore`] ran.
    pub(crate) fn commit_wake(&mut self, region: u8, held: u32) {
        if self.is_arena(region) {
            self.arena.commit_restore(held);
        }
    }

    /// Marks the segments of `region` from `first` on as given back, returning the work that
    /// gives them back.
    ///
    /// # Errors
    ///
    /// A region that is not the arena's, or an arena that does not split.
    pub(crate) fn detach_release(
        &mut self,
        region: u8,
        first: u32,
    ) -> Result<Option<SplitRelease>> {
        if !self.is_arena(region) {
            return Err(Error::Invalid(format!(
                "region {region} is not the arena's"
            )));
        }
        self.arena.detach_release(first)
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
        let is_arena = self
            .regions
            .as_ref()
            .is_none_or(|regions| u32::from(regions.arena) == page.arena);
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
        batch: &Batch,
        tables: &BlockTables,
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
    contexts: &[crate::memory::context::ContextLayout],
    (positions, stored): (u32, DType),
    (slots, width): (u32, u32),
    step: StepCounts,
) -> Result<KvCacheMemory> {
    let layout = CacheLayout::new(contexts, positions, stored)?;
    let unit = layout::MAX_ALIGN;
    let units = u32::try_from(layout.fewest_bytes().div_ceil(unit).max(1))
        .map_err(|_| Error::Invalid("an arena of more units than u32".into()))?;

    KvCacheMemory::meta(KvCacheConfig {
        layout: Arc::new(layout),
        units,
        unit_bytes: unit,
        slots,
        width,
        segments: None,
        workspace_bytes: 1 << 10,
        step,
        queue_depth: DEFAULT_QUEUE_DEPTH,
    })
}

/// The byte ranges `[start, end)` of `pages`, side-by-side and overlapping ranges joined, in
/// order: each range one fill.
fn byte_runs(mut pages: Vec<(u64, u64)>) -> Vec<(u64, u64)> {
    pages.sort_unstable();

    let mut runs: Vec<(u64, u64)> = Vec::new();
    for (start, end) in pages {
        match runs.last_mut() {
            Some((_, last)) if start <= *last => *last = (*last).max(end),
            _ => runs.push((start, end)),
        }
    }
    runs
}

/// The runs of consecutive page indices among `resets`, `(class, index)` pairs in any order with
/// repeats: each `(class, first, count)` names the indices `first..first + count` of the class,
/// every index of `resets` lies in exactly one run, and the runs are ordered by class and index.
fn index_runs(mut resets: Vec<(u8, usize)>) -> Vec<(u8, usize, usize)> {
    resets.sort_unstable();
    resets.dedup();

    let mut runs: Vec<(u8, usize, usize)> = Vec::new();
    for (class, index) in resets {
        match runs.last_mut() {
            Some((held, first, count)) if *held == class && *first + *count == index => {
                *count += 1;
            }
            _ => runs.push((class, index, 1)),
        }
    }
    runs
}

/// The per-page state of `layout`'s appended classes over a single mutable view of `bytes`, on
/// `device`, reset on its stream (flags zero, scales one), or meta tensors for an arena of no
/// device.
fn per_page_states(
    layout: &CacheLayout,
    bytes: u64,
    device: Option<(DeviceId, &Stream)>,
) -> Result<Vec<PerPage>> {
    let caps = KernelPageIndexCaps::builtin_default();
    layout
        .appended()
        .map(|(class, appended)| {
            let mut_pages = (bytes / appended.align) as usize;
            PerPage::new(
                class,
                appended,
                layout.positions,
                (0, mut_pages),
                caps,
                device,
            )
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use tensor::DType;

    use storage::runtime::Page;

    use super::{KvCacheMemory, StepCounts, meta_arena};
    use crate::memory::context::{ContextLayout, StateField};
    use crate::memory::tables::Change;

    /// The arena of a model that keeps a recurrent state of two layers of one field each, laid
    /// out for strided steps of `tokens` tokens.
    fn arena(tokens: u32) -> KvCacheMemory {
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
        let change = |slot, offset| Change {
            slot,
            class,
            position: 0,
            pages: Some(vec![Page {
                arena: 0,
                offset,
                bytes: block,
            }]),
            reset: false,
            writable: true,
        };

        // The arena's first block, then the block at the extent: the step pages' bytes, which no
        // table names.
        let refused = cache.apply(&[change(1, 0), change(2, extent)], None);
        assert!(refused.is_err());
        assert_eq!(cache.tables.live(1, 0).unwrap(), None);
        assert_eq!(cache.tables.live(2, 0).unwrap(), None);

        cache.apply(&[change(1, 0)], None).unwrap();
        assert_eq!(cache.tables.live(1, 0).unwrap(), Some(0));
    }

    /// End-to-end GPU test of `KvCacheMemory::open` backed by `TableRing` (`DualMapping`) and
    /// auto-selected `PerPage`: verifies exact mapped bytes, `apply` flag resets, `move_pages`
    /// metadata copy, `reset_arena`, and multi-slot `TableRing` rotation.
    #[test]
    #[ignore = "requires a CUDA device"]
    fn kv_cache_memory_open_runs_table_ring_and_per_page_end_to_end_on_gpu() {
        let device = platform::DeviceId(0);
        let stream = platform::Stream::new(device).unwrap();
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
        };
        let mut cache = KvCacheMemory::open(
            config,
            (device, &[], 1),
            &crate::memory::exclusive::LocalStorage,
            &stream,
        )
        .unwrap();

        assert_eq!(cache.tables().ring_depth(), 3);
        assert_eq!(cache.tables().mapped_bytes(), 3 * g);
        assert_eq!(cache.per_page_mapped_bytes(), g);
        assert!(matches!(
            cache.per_page_strategy(0).unwrap(),
            super::PerPageStrategy::HighVirtualAligned {
                immut_pages: 0,
                mutable_index_base: 0,
                ..
            }
        ));

        let blocks = cache.blocks(0).unwrap();
        assert!(!blocks.written_read_only);
        let (_, written, _) = blocks.field(0, "values").unwrap();
        let w_op = ops::operand(&written).unwrap();
        let w_lease = w_op.lease().unwrap();

        // Mark pages 0..8 written, then apply a placement at page 1 (2 layers -> pages 1 and 2).
        drop(cache.mark_pages_written(0, 0, 8, &stream).unwrap());
        let appended = layout.appended().next().unwrap().1;
        let block = |first: u64| Page {
            arena: 0,
            offset: first * appended.align,
            bytes: appended.block_bytes(),
        };
        let placed = Change {
            slot: 1,
            class: 0,
            position: 0,
            pages: Some(vec![block(1)]),
            reset: true,
            writable: true,
        };
        cache.apply(&[placed], Some(&stream)).unwrap();
        stream.synchronize().unwrap();

        let mut flags = [0_u8; 8];
        platform::copy_to_host(&mut flags, &w_lease.slice(0, 8).unwrap(), &stream).unwrap();
        assert_eq!(flags, [1, 0, 0, 1, 1, 1, 1, 1]);

        // Move block from page 4 (flags [1, 1]) to page 1 (flags [0, 0]): metadata follows move.
        cache
            .move_pages(&[(block(4), block(1))], Some(&stream))
            .unwrap()
            .unwrap()
            .wait()
            .unwrap();
        platform::copy_to_host(&mut flags, &w_lease.slice(0, 8).unwrap(), &stream).unwrap();
        assert_eq!(flags, [1, 1, 1, 1, 1, 1, 1, 1]);

        // Rotate TableRing with a Behind read lease and reset_arena.
        cache.tables_mut().record_read(0, &stream).unwrap();
        let next = cache.tables_mut().advance_slot(&[], &stream).unwrap();
        assert_eq!(next, 1);
        cache.reset_arena(&stream).unwrap();
        stream.synchronize().unwrap();
        platform::copy_to_host(&mut flags, &w_lease.slice(0, 8).unwrap(), &stream).unwrap();
        assert_eq!(flags, [0_u8; 8]);
    }
}
