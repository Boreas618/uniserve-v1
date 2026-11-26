//! The rank's device arena: the memory every page of a request's contexts lies in, a forward
//! reads and writes its keys, values and recurrent states in, and the tables that address it.
//!
//! The buffer pool in the Storage Server places every page of a request's contexts in the
//! arena of its group's memory, a byte range at a multiple of the page's alignment its allocator
//! chose (`evoserve::allocator`); its completions reach the rank's host tables
//! ([`BlockTables`](crate::memory::tables::BlockTables)), whose changes this module writes into
//! the device tables. [`KvCacheMemory`] owns:
//!
//! - the **arena** ([`arena`]): the region's memory at the host's Storage Server, and the rank's
//!   step pages after it ([`step`]): the token pages of a strided step and the scratch pages of
//!   a paired forward, which no request holds;
//! - the **page tables** ([`tables`]): per appended context `[layers, slots + 1, width]` of page
//!   indices with the blocks' writable bits, and the state table `[slots + 1, fields, columns]`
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
pub(crate) mod info;
pub mod layout;
pub mod segments;
pub(crate) mod step;
mod tables;

use std::sync::Arc;

use platform::{
    CopyBatch, DeviceId, Event, EventFlags, SourceOrder, Stream, memset_d8, memset_d32,
};
use storage::runtime::Page;
use tensor::{DType, Tensor};

use self::arena::Arena;
pub use self::arena::View;
pub(crate) use self::arena::{SplitRelease, SplitRestore};
pub use self::blocks::Blocks;
use self::host::HostTier;
pub use self::layout::CacheLayout;
pub(crate) use self::segments::PlaneSegment;
pub use self::step::StepCounts;
use self::step::StepPages;
use self::tables::PageTables;
use crate::error::{Error, Result};
use crate::memory::allocation::Storage;
use crate::memory::client::StorageClient;
use crate::memory::exclusive::{CachePlaneRun, ExclusiveStorage};
use crate::memory::host_pages::HostParts;
use crate::memory::lend;
use crate::memory::tables::Change;

/// The pages a row's first call reads of the positions before it: the first position, then per
/// context class the pages of each layer's blocks (`KvCacheMemory::copy_history`).
pub(crate) type RowHistory = (u32, Vec<(u8, Vec<Vec<Page>>)>);

/// The bytes the trtllm-gen paged-attention kernel takes as its workspace: what
/// [`KvCacheConfig::workspace_bytes`] is for a model that attends through it.
pub(crate) const ATTENTION_WORKSPACE_BYTES: u64 = 512 << 20;

/// The neutral FP8 scale, `1.0f32`, as the bits a 32-bit fill writes: what every scale of a page
/// placed anew holds.
const UNIT_SCALE: u32 = 1.0_f32.to_bits();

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
}

impl KvCacheConfig {
    /// The step pages of this config.
    fn step_pages(&self) -> StepPages {
        let region = u64::from(self.units) * self.unit_bytes;
        StepPages::new(&self.layout, self.step, region)
    }

    /// The device bytes the arena holds beside the region's memory and its per-page state: the
    /// step pages with theirs, the tables and the attention workspace. The region's per-page state
    /// grows with its units, which the division counts per unit
    /// ([`CacheLayout::per_page_bytes`]).
    pub(crate) fn fixed_bytes(&self) -> u64 {
        let step = self.step_pages().bytes();

        step + self.layout.per_page_bytes(step)
            + PageTables::bytes(&self.layout, self.slots, self.width)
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
/// pages and scratch state pages in a spare segment of the arena, every offset a byte of the
/// arena. Clones share the storage, which is freed when the last of them drops: every forward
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
        self.view
    }

    /// The bytes of storage the pages take.
    pub(crate) fn bytes(&self) -> u64 {
        self.spare.bytes()
    }

    /// The token pages of a strided step of `tokens` tokens, `[fields, tokens]` byte offsets of
    /// the arena (`StepPages::token_pages`); `None` when the shape holds fewer.
    pub(crate) fn token_pages(&self, tokens: u32) -> Option<Vec<i64>> {
        self.pages.token_pages(&self.layout, tokens)
    }

    /// The scratch state pages of a paired forward of `rows` rows, as
    /// [`KvCacheMemory::scratch_state`] states the arena's; `None` when the shape holds fewer.
    pub(crate) fn scratch_state(&self, rows: u32) -> Option<(View, Vec<i64>, Vec<i64>)> {
        let relative = self.pages.state_pages(&self.layout, rows, false)?;
        let absolute = self.pages.state_pages(&self.layout, rows, true)?;
        let (offset, bytes) = self.pages.state_range();
        Some((self.view.range(offset, bytes), relative, absolute))
    }
}

/// One appended class's per-page state on the device.
struct PerPage {
    class: u8,
    /// `[indices]` U8 written flags.
    written: Option<Arc<Storage>>,
    /// `[indices]` F32 of each part stored in E4M3, in the parts' order.
    scales: Vec<Option<Arc<Storage>>>,
    /// Page indices at the class's alignment the view holds.
    indices: usize,
    /// The alignment a page index counts in.
    align: u64,
}

/// The arena of one rank: its storage, tables, per-page state, workspace and host tier.
pub struct KvCacheMemory {
    config: KvCacheConfig,
    arena: Arena,
    step: StepPages,
    tables: PageTables,
    per_page: Vec<PerPage>,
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
    /// Each appended class's scratch page table on the device, `[layers, scratch, width]`; empty
    /// for an arena of no scratch pages.
    scratch: Vec<(u8, Option<Arc<Storage>>)>,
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
        let per_page = per_page(&config.layout, arena.bytes(), None)?;
        let scratch = config
            .layout
            .appended()
            .filter(|_| config.step.scratch > 0)
            .map(|(class, _)| (class, None))
            .collect();

        Ok(Self {
            config,
            arena,
            step,
            tables,
            per_page,
            workspace: None,
            regions: None,
            placement: None,
            host: None,
            scratch,
        })
    }

    /// Opens the arena of `config` on `device`: takes its storage from `owner` (the rank's
    /// Storage Server client, or storage local to the process), addressed by `device` and each
    /// of `peers`, its step pages keyed by `epoch`, the rank's own; allocates its tables, its
    /// per-page state, its scratch tables and its workspace on `stream`, which is synchronized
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

        // Only a model that keeps a recurrent state steps through token pages, which a
        // generation's shape may need more of than the arena lays out (`Arena::spare`).
        let spares = !config.layout.fields.is_empty();
        let arena = Arena::open(
            (config.units, config.unit_bytes, step.bytes(), spares),
            config.segments.as_deref(),
            (device, peers, epoch),
            owner,
            stream,
        )?;
        let tables = PageTables::open(&config.layout, config.slots, config.width, device, stream)?;
        let per_page = per_page(&config.layout, arena.bytes(), Some((device, stream)))?;
        // An arena of no appended class is lent to no attention, so it holds no workspace.
        let workspace = match config.workspace_bytes {
            0 => None,
            bytes => Some(Storage::linear(device, bytes as usize)?),
        };

        let mut scratch = Vec::new();
        if config.step.scratch > 0 {
            for (class, _) in config.layout.appended() {
                let layer = step
                    .scratch_table(&config.layout, class, config.width)
                    .ok_or_else(|| {
                        Error::Invariant(format!("the scratch table of class {class}"))
                    })?;
                // Every layer's table alike: each addresses its own view's pages.
                let layers = config
                    .layout
                    .appended()
                    .find(|(held, _)| *held == class)
                    .map_or(0, |(_, appended)| appended.layers as usize);
                // The table, then its writable bits `[scratch, width]`, all set: every scratch
                // page is the paired forward's to write.
                let mut table = layer.repeat(layers);
                table.extend(std::iter::repeat_n(
                    1,
                    config.step.scratch as usize * config.width as usize,
                ));
                let storage = Storage::linear(device, table.len() * 4)?;
                let mut batch = CopyBatch::new(SourceOrder::DuringCall);
                batch.push(storage.address(), table.as_ptr() as u64, table.len() * 4);
                // SAFETY: the destination is the storage just allocated, and the host table is
                // read during the call.
                unsafe { batch.submit(stream) }?;
                scratch.push((class, Some(storage)));
            }
        }
        stream.synchronize()?;

        Ok(Self {
            config,
            arena,
            step,
            tables,
            per_page,
            workspace,
            regions: None,
            placement: None,
            host: None,
            scratch,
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
            // SAFETY: a meta tensor has no data and its address is never read.
            None => unsafe { lend(0, shape.as_slice(), DType::U8, None) },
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
        let per_page = self.per_page(class)?;
        let device = self.arena.device_id();
        let tensor = |storage: &Option<Arc<Storage>>, dtype| -> Result<Tensor> {
            let shape = [per_page.indices];
            match storage {
                // SAFETY: the arena owns the storage for as long as it lives; only `apply` and the
                // kernels the runner launches write it, in stream order.
                Some(storage) => unsafe { storage.external(0, shape.as_slice(), dtype) },
                // SAFETY: a meta tensor has no data and its address is never read.
                None => unsafe { lend(0, shape.as_slice(), dtype, device) },
            }
        };

        let written = tensor(&per_page.written, DType::U8)?;
        let (_, appended) = self
            .config
            .layout
            .appended()
            .find(|(held, _)| *held == class)
            .ok_or_else(|| Error::Invalid(format!("class {class} is no appended class")))?;
        let scales = appended
            .parts
            .iter()
            .zip(&per_page.scales)
            .map(|(part, storage)| match part.scaled() {
                true => tensor(storage, DType::F32).map(Some),
                false => Ok(None),
            })
            .collect::<Result<_>>()?;
        Ok((written, scales))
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

    /// The scratch pages of appended class `class` as a paired forward is lent them: each layer's
    /// view over its own scratch pages ([`step`]), the scratch table `[layers, scratch, width]`,
    /// every layer's alike and every entry of which the paired forward may write, and the
    /// per-page state. `None` for an arena of no scratch pages.
    ///
    /// # Errors
    ///
    /// A class that is no appended class of the arena.
    pub(crate) fn scratch_blocks(&self, class: u8) -> Result<Option<Blocks>> {
        let pages = self.config.step.scratch as usize;
        let Some((_, storage)) = self.scratch.iter().find(|(held, _)| *held == class) else {
            return Ok(None);
        };
        let appended = self.appended(class)?;
        let width = self.config.width as usize;
        let shape = [appended.layers as usize, pages, width];
        let bits = [pages, width];
        let (tables, writable) = match storage {
            // SAFETY: the arena owns the scratch table and its writable bits after it, written
            // once when it opened.
            Some(storage) => unsafe {
                (
                    storage.external(0, shape.as_slice(), DType::U32)?,
                    storage.external(
                        shape.iter().product::<usize>() * 4,
                        bits.as_slice(),
                        DType::U32,
                    )?,
                )
            },
            // SAFETY: a meta tensor has no data and its address is never read.
            None => unsafe {
                (
                    lend(0, shape.as_slice(), DType::U32, None)?,
                    lend(0, bits.as_slice(), DType::U32, None)?,
                )
            },
        };
        let views = (0..appended.layers)
            .map(|layer| {
                let (offset, bytes) = self
                    .step
                    .scratch_range(&self.config.layout, class, layer)
                    .ok_or_else(|| {
                        Error::Invariant(format!("the scratch pages of class {class}"))
                    })?;
                Ok(self.arena.view().range(offset, bytes))
            })
            .collect::<Result<_>>()?;

        Ok(Some(Blocks::new(
            (appended, self.config.layout.positions),
            views,
            (tables, writable),
            self.per_page_tensors(class)?,
            self.workspace()?,
        )))
    }

    /// The scratch state pages of a paired forward of `rows` rows: the view over them alone, and
    /// their `[fields, rows]` byte offsets from its first byte and from the arena's. `None` for
    /// an arena that keeps fewer.
    pub(crate) fn scratch_state(&self, rows: u32) -> Option<(View, Vec<i64>, Vec<i64>)> {
        let layout = &self.config.layout;
        let relative = self.step.state_pages(layout, rows, false)?;
        let absolute = self.step.state_pages(layout, rows, true)?;
        let (offset, bytes) = self.step.state_range();
        Some((self.arena.view().range(offset, bytes), relative, absolute))
    }

    /// The step pages the arena laid out at its open: what a runner's shapes step through unless
    /// they hold step pages of their own ([`Self::shape_pages`]).
    pub(crate) fn step_counts(&self) -> StepCounts {
        self.config.step
    }

    /// Step pages of `counts` for a shape of a runner that steps through more of them than the
    /// arena laid out at its open (a generation that starts speculating, or speculates over more
    /// drafts, of a model that keeps a recurrent state): the token pages and the scratch state
    /// pages in a spare segment of the arena's addresses (`Arena::spare`), past every page the
    /// arena holds and in the same range, which a shape's forwards address through
    /// [`ShapePages::view`]. The scratch pages of appended contexts stay the arena's. The pages
    /// are freed when the value drops. Unless `map`, nothing is mapped: the pages of a shape
    /// measured over meta tensors, laid out where they would lie.
    ///
    /// # Errors
    ///
    /// The arena's refusal of a spare segment: none reserved or every one held, or storage the
    /// device does not hold.
    pub(crate) fn shape_pages(&self, counts: StepCounts, map: bool) -> Result<ShapePages> {
        let counts = Self::shape_counts(counts);
        let bytes = StepPages::new(&self.config.layout, counts, 0).bytes();
        let spare = self.arena.spare(bytes, map)?;
        let pages = StepPages::new(&self.config.layout, counts, spare.offset());
        let view = self.arena.view_through(spare.offset() + spare.bytes());

        Ok(ShapePages {
            pages,
            view,
            layout: Arc::clone(&self.config.layout),
            spare: Arc::new(spare),
        })
    }

    /// The step pages of `counts` a shape holds of its own: its token pages and scratch state
    /// pages, without scratch pages of appended contexts, which stay the arena's.
    fn shape_counts(counts: StepCounts) -> StepCounts {
        StepCounts {
            scratch: 0,
            ..counts
        }
    }

    /// The scratch pages a paired forward's rows take of each appended class.
    pub(crate) fn scratch_capacity(&self) -> u32 {
        self.config.step.scratch
    }

    /// The state table `[slots + 1, fields, columns]` U32 and the fields' alignments `[fields]`
    /// U32 (`evoserve::progress::PrepareArgs::state_tables`); `None` for a model of no
    /// overwritten context.
    pub(crate) fn state_table(&self) -> Result<Option<(Tensor, Tensor)>> {
        self.tables.state()
    }

    /// The live page of each layer field of the state table's rows `rows`, `[fields, rows]`
    /// byte offsets of the arena, -1 for none (`Tables::live_pages`).
    ///
    /// # Errors
    ///
    /// A row past the table's.
    pub(crate) fn live_pages(&self, rows: &[u32]) -> Result<Vec<i64>> {
        self.tables.live_pages(rows)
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

    /// The token pages of a strided step of `tokens` tokens, `[fields, tokens]` byte offsets;
    /// `None` when the rank keeps fewer.
    pub(crate) fn token_pages(&self, tokens: u32) -> Option<Vec<i64>> {
        self.step.token_pages(&self.config.layout, tokens)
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

    /// The bytes one unit of the region takes on this rank, which a segment gives back per unit.
    pub(crate) fn unit_bytes(&self) -> u64 {
        self.arena.unit_bytes()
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
    /// cleared, scales set to one; a page is written before it is read), and the table rows that
    /// changed are written. A change of a class the arena does not hold (a media product, a
    /// stored trajectory) is no table's and is skipped.
    ///
    /// # Errors
    ///
    /// What the tables refuse; a page past the arena's region; a stream stated for an arena that
    /// holds no device, or the reverse; the driver's refusal.
    pub fn apply(&mut self, changes: &[Change], stream: Option<&Stream>) -> Result<()> {
        let classes = self.config.layout.classes.len();
        let held: Vec<Change> = changes
            .iter()
            .filter(|change| usize::from(change.class) < classes)
            .cloned()
            .collect();

        // The resets, checked before anything is written: a placed page of the region's memory.
        let mut resets = Vec::new();
        for change in held.iter().filter(|change| change.reset) {
            let Ok(per_page) = self.per_page(change.class) else {
                continue;
            };
            for page in change.pages.iter().flatten() {
                if page.offset + page.bytes > self.arena.region_bytes() {
                    return Err(Error::Invalid(format!(
                        "a page of {} bytes at byte {} lies past the arena's region of {}",
                        page.bytes,
                        page.offset,
                        self.arena.region_bytes()
                    )));
                }
                resets.push((change.class, (page.offset / per_page.align) as usize));
            }
        }

        if let Some(stream) = stream {
            // One fill per run of consecutive page indices of a class: the pool places a block's
            // pages side by side, so a prefill's thousands of placed pages are a few hundred
            // runs, where a fill per page issued thousands of driver calls a step.
            for (class, first, count) in index_runs(resets) {
                let per_page = self.per_page(class)?;
                // SAFETY: each entry of the run is a page index's entry of a storage this value
                // owns, inside it since every page lies in the arena's view; written before the
                // batch on the same stream reads it.
                unsafe {
                    if let Some(written) = &per_page.written {
                        memset_d8(written.address() + first as u64, 0, count, stream)?;
                    }
                    for scales in per_page.scales.iter().flatten() {
                        memset_d32(
                            scales.address() + 4 * first as u64,
                            UNIT_SCALE,
                            count,
                            stream,
                        )?;
                    }
                }
            }
        }
        self.tables.apply(&held, stream)
    }

    /// Copies each page of `moves` to its new place, `(from, to)` in the arena's region, with the
    /// per-page state of an appended class's page, on `stream`, the batch's: behind every batch
    /// that read the page before, ahead of the table write that repoints it and of every batch
    /// that reads it after. An arena of no device checks them and issues nothing.
    ///
    /// # Errors
    ///
    /// A page past the arena's region, two places of other bytes, or the driver's refusal.
    pub(crate) fn move_pages(&self, moves: &[(Page, Page)], stream: Option<&Stream>) -> Result<()> {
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
            return Ok(());
        };

        let mut batch = CopyBatch::new(SourceOrder::Stream);
        for (from, to) in moves {
            batch.push(
                self.arena.range(to.offset, to.bytes)?,
                self.arena.range(from.offset, from.bytes)?,
                from.bytes as usize,
            );
            // A page of an appended class carries its per-page state: the class is the one whose
            // pages are of its bytes and alignment.
            for per_page in &self.per_page {
                let Some((_, appended)) = self
                    .config
                    .layout
                    .appended()
                    .find(|(class, _)| *class == per_page.class)
                else {
                    continue;
                };
                if appended.bytes != from.bytes
                    || !from.offset.is_multiple_of(appended.align)
                    || !to.offset.is_multiple_of(appended.align)
                {
                    continue;
                }
                let (source, target) = (from.offset / appended.align, to.offset / appended.align);
                if let Some(written) = &per_page.written {
                    batch.push(written.address() + target, written.address() + source, 1);
                }
                for scales in per_page.scales.iter().flatten() {
                    batch.push(
                        scales.address() + 4 * target,
                        scales.address() + 4 * source,
                        4,
                    );
                }
            }
        }
        // SAFETY: every range lies in storage this value owns, checked above; the stream orders
        // the copies after the batches that read the sources and before those that read the
        // destinations.
        unsafe { batch.submit(stream) }?;
        Ok(())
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

        let mut batch = CopyBatch::new(SourceOrder::Stream);
        for (source, target) in pairs {
            batch.push(
                self.arena.range(target.offset, target.bytes)?,
                self.arena.range(source.offset, source.bytes)?,
                source.bytes as usize,
            );
        }
        // SAFETY: every range lies in the arena, checked above. The sources are checkpoints the
        // buffer pool holds shared, which nothing writes, and the destinations live pages of the
        // batch's own requests, which the forward that follows on `stream` reads after the copy.
        unsafe { batch.submit(stream) }?;
        Ok(())
    }

    /// Copies what a paired forward's rows have cached into the scratch pages each row takes, on
    /// `stream`: `history` holds, per row, the first scratch page it takes and the pages of each
    /// appended class its slot holds, layer by layer and block by block (`[class][layer][block]`).
    ///
    /// # Errors
    ///
    /// An arena whose scratch pages do not hold the rows' blocks, or the driver's refusal.
    pub(crate) fn copy_history(&self, history: &[RowHistory], stream: &Stream) -> Result<()> {
        let mut batch = CopyBatch::new(SourceOrder::Stream);
        for (first, classes) in history {
            for (class, layers) in classes {
                for (layer, blocks) in layers.iter().enumerate() {
                    for (block, page) in blocks.iter().enumerate() {
                        let scratch = first + block as u32;
                        let target = self
                            .step
                            .scratch_page(&self.config.layout, *class, layer as u32, scratch)
                            .ok_or_else(|| {
                                Error::Invalid(format!(
                                    "scratch page {scratch} of layer {layer} of class {class} \
                                     lies past the arena's scratch pages"
                                ))
                            })?;
                        batch.push(
                            self.arena.range(target, page.bytes)?,
                            self.arena.range(page.offset, page.bytes)?,
                            page.bytes as usize,
                        );
                    }
                }
            }
        }
        // SAFETY: the sources are pages the rows' slots hold and the destinations scratch pages
        // only paired forwards write, both in the arena, checked by `range`.
        unsafe { batch.submit(stream) }?;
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
    /// copies inside the arena), and returns the events the batch's end waits for. A copy writes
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
    ) -> Result<Vec<Event>> {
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

        // Every copy as `(destination address, source address, bytes, inside the arena)`.
        let mut issued = Vec::with_capacity(copies.len());
        for (from, to) in copies {
            if from.bytes != to.bytes {
                return Err(Error::Invalid(format!(
                    "a copy of {} bytes into {}",
                    from.bytes, to.bytes
                )));
            }
            let place = |page: &Page| -> Result<u64> {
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
            issued.push((place(to)?, place(from)?, from.bytes as usize, inside));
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
            let mut batch = CopyBatch::new(SourceOrder::Stream);
            let mut any = false;
            for (to, from, bytes, held) in &issued {
                if *held == inside {
                    batch.push(*to, *from, *bytes);
                    any = true;
                }
            }
            if !any {
                continue;
            }
            let copied = Event::new(EventFlags::default());
            let result = (|| -> Result<()> {
                // The host tier's copy stream is timed by events around each issue
                // (`profiling::copies`): CUPTI records no batch of copies.
                let timed = (!inside).then(crate::profiling::copies::take_pair);
                if let Some((started, _)) = &timed {
                    started.record(on)?;
                }
                // SAFETY: every range is a page of the arena or of the host tier, checked above;
                // the destinations are written by these copies alone until they are reported.
                unsafe { batch.submit(on) }?;
                if let Some((started, ended)) = timed {
                    ended.record(on)?;
                    crate::profiling::copies::record(started, ended);
                }
                copied.record(on)?;
                Ok(())
            })();
            if let Err(error) = result {
                // The copies issued before the failure end before it is reported.
                for event in &events {
                    let _ = Event::synchronize(event);
                }
                return Err(error);
            }
            events.push(copied);
        }
        Ok(events)
    }

    /// Snapshots the given-back segments of `region` to create again (up to `limit`, or all).
    ///
    /// # Errors
    ///
    /// A region that is not the arena's, or an arena that does not split.
    pub(crate) fn prepare_wake(
        &self,
        region: u8,
        limit: Option<u32>,
    ) -> Result<Option<SplitRestore>> {
        if !self.is_arena(region) {
            return Err(Error::Invalid(format!(
                "region {region} is not the arena's"
            )));
        }
        self.arena.prepare_restore(limit)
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
    })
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

/// The per-page state of `layout`'s appended classes over a view of `bytes`, on `device`, reset
/// on its stream (flags zero, scales one), or none for an arena of no device.
fn per_page(
    layout: &CacheLayout,
    bytes: u64,
    device: Option<(DeviceId, &Stream)>,
) -> Result<Vec<PerPage>> {
    layout
        .appended()
        .map(|(class, appended)| {
            let indices = (bytes / appended.align) as usize;
            let take = |unit: usize, fill: u32| -> Result<Option<Arc<Storage>>> {
                let Some((device, stream)) = device else {
                    return Ok(None);
                };
                let storage = Storage::linear(device, (indices * unit).max(unit))?;
                // SAFETY: the fill spans the storage just allocated; the caller drains the
                // stream before a reader addresses it.
                unsafe {
                    match unit {
                        1 => memset_d8(storage.address(), fill as u8, indices, stream)?,
                        _ => memset_d32(storage.address(), fill, indices, stream)?,
                    }
                }
                Ok(Some(storage))
            };

            let written = take(1, 0)?;
            let scales = appended
                .parts
                .iter()
                .map(|part| match part.scaled() {
                    true => take(4, UNIT_SCALE),
                    false => Ok(None),
                })
                .collect::<Result<_>>()?;
            Ok(PerPage {
                class,
                written,
                scales,
                indices,
                align: appended.align,
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use tensor::DType;

    use super::{KvCacheMemory, StepCounts, meta_arena};
    use crate::memory::context::{ContextLayout, StateField};

    /// The arena of a model that keeps a recurrent state of two layers of one field each, laid
    /// out for strided steps of `tokens` tokens and paired forwards of `rows` rows.
    fn arena((tokens, rows): (u32, u32)) -> KvCacheMemory {
        let field = StateField {
            name: "conv".to_owned(),
            dtype: DType::BF16,
            dims: vec![2, 128],
        };
        let state = ContextLayout::overwritten("state", 0, vec![vec![field]; 2]);
        let step = StepCounts {
            tokens,
            scratch: 0,
            rows,
        };
        meta_arena(&[state], (64, DType::BF16), (4, 2), step).unwrap()
    }

    /// Step pages a shape holds of its own lie past every byte of the arena, inside the view its
    /// forwards address them through, one page per field and token or row, none overlapping
    /// another; the arena's own step pages keep the counts it was laid out for.
    #[test]
    fn a_shape_s_own_step_pages_lie_past_the_arena_in_the_view_it_addresses() {
        let cache = arena((4, 2));
        let (tokens, rows) = (16, 8);
        let pages = cache
            .shape_pages(
                StepCounts {
                    tokens,
                    scratch: 0,
                    rows,
                },
                false,
            )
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

        // Every page as `(first byte, bytes)` of the arena: the token pages field by field, then
        // the scratch state pages.
        let token_pages = pages.token_pages(tokens).unwrap();
        assert_eq!(token_pages.len(), fields.len() * tokens as usize);
        let (scratch_view, relative, absolute) = pages.scratch_state(rows).unwrap();
        assert_eq!(absolute.len(), fields.len() * rows as usize);
        let mut held: Vec<(u64, u64)> = Vec::new();
        for (field, bytes) in fields.iter().enumerate() {
            let at = field * tokens as usize;
            for offset in &token_pages[at..at + tokens as usize] {
                held.push((*offset as u64, *bytes));
            }
            let at = field * rows as usize;
            for (from_view, from_arena) in relative[at..at + rows as usize]
                .iter()
                .zip(&absolute[at..at + rows as usize])
            {
                // A scratch state page's offset in its view is its offset in the arena less the
                // view's first byte.
                assert_eq!(
                    scratch_view.offset() + *from_view as u64,
                    *from_arena as u64
                );
                held.push((*from_arena as u64, *bytes));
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
        assert!(pages.token_pages(tokens + 1).is_none());
        assert!(pages.scratch_state(rows + 1).is_none());
        assert!(cache.token_pages(4).is_some());
        assert!(cache.token_pages(tokens).is_none());
        assert_eq!(cache.step_counts().tokens, 4);
    }
}
