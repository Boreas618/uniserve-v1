//! Dense GPU page tables ([`DeviceTables`]) with single-slot hardware write-protected
//! [`DualMapping`] (`WriteProtection::Always`), unprotected linear storage
//! (`WriteProtection::Off`), and zero-allocation meta tensors for CPU planning/tests.
//!
//! Hot-path invariants:
//! - In protected mode, the single `DualReadOnly` table slot is flanked by unmapped guard segments
//!   (`[Guard(g), DualReadOnly(slot_bytes), Guard(g)]`) and written exclusively through the
//!   base-private `Lease<ReadWrite>` (`table_rw`) handle, never entering `ops::Tensor` or
//!   `Handles<ObjectEntry>`.
//! - `scatter_u32.ptx` always launches with `LaunchConfig::pdl = false` to forbid cross-alias
//!   `table_rw -> table_ro` PDL overlap on Blackwell.
//! - Steady-state per-step updates reuse pre-allocated scratch buffers with zero `cuMemMap`, zero
//!   `stream.synchronize()`, and zero per-step heap allocations.

use std::collections::VecDeque;
use std::ffi::c_void;
use std::sync::atomic::{Ordering, fence};
use std::sync::{Arc, Mutex};

use platform::{
    Access, Background, CopyBatch, Device, DeviceId, DualMapping, Event, Function, LaunchConfig,
    Lease, Library, Pending, PinnedBuffer, ReadWrite, SegmentKind, Stream,
};
use service::lock;
use storage::runtime::Page;
use tensor::{DType, Tensor};

use super::TableEntry;
use crate::error::{Error, Result};
use crate::storage::allocation::Storage;
use crate::storage::pool::layout::CacheLayout;

/// A table entry that names no page (`hlse` kernels read `u32::MAX` as none).
pub(crate) const NO_PAGE: u32 = u32::MAX;

/// The page-locked staging bytes a rank's tables stage their writes in: a block crossing of 128
/// request slots touches ~9,344 words (~75 KiB of `(offset, value)` pairs), far within it; a write
/// larger than the ring is staged in parts, each waiting for room.
pub(crate) const STAGING_BYTES: usize = 4 << 20;

/// Minimum contiguous word run switched from zero-copy `scatter_u32` to copy-engine H2D copy.
/// Small contiguous runs stay on `scatter_u32` to avoid a Compute <-> Copy Engine handoff on the
/// compute stream.
const CONTIGUOUS_COPY_THRESHOLD_WORDS: usize = 256;

/// Minimal PTX kernel scattering `(word_offset: u32, value: u32)` pairs from the device-mapped
/// pinned staging ring into the device page tables in one stream-ordered launch.
pub(super) const SCATTER_U32_PTX: &[u8] = include_bytes!("../scatter_u32.ptx");

/// One 32-bit word update at a word offset from the start of the dense device page tables.
#[repr(C, align(8))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct WordWrite {
    pub(super) offset: u32,
    pub(super) value: u32,
}

/// Stable-sorts `writes` by `offset` and deduplicates in place, retaining the latest write for any
/// duplicate word offset so parallel GPU scatter stores never race on the same word.
pub(super) fn coalesce_writes(writes: &mut Vec<WordWrite>) {
    if writes.len() <= 1 {
        return;
    }
    writes.sort_by_key(|write| write.offset);
    let mut unique = 0;
    for i in 0..writes.len() {
        if unique > 0 && writes[unique - 1].offset == writes[i].offset {
            writes[unique - 1] = writes[i];
        } else {
            writes[unique] = writes[i];
            unique += 1;
        }
    }
    writes.truncate(unique);
}

/// Device-mapped page-locked host ring (`CU_MEMHOSTALLOC_DEVICEMAP`) that applies table writes in
/// stream order without copy-engine H2D handoffs on the compute stream for sparse or small updates.
///
/// A region returns only once the stream is observed past the point recorded after its copy or
/// scatter launch, and the held `Event<Pending>` keeps the host ring and destination lease alive
/// until that point. A write that finds no free region waits for the oldest held point.
struct Staging {
    memory: Arc<PinnedBuffer>,
    scatter: Function,
    /// Where the next region begins (rounded up to 8-byte alignment before allocation).
    head: usize,
    /// Regions held, oldest first: their bytes `[start, end)` and their copy/scatter work behind
    /// the point recorded after it.
    held: VecDeque<(usize, usize, Event<Pending>)>,
    /// Reusable scratch buffer of contiguous word payloads for H2D copy.
    scratch_words: Vec<u32>,
}

impl Staging {
    /// A device-mapped pinned host ring of `bytes` bytes on `device`, with the `scatter_u32`
    /// kernel loaded in `device`'s primary context.
    fn new(background: &Background, device: DeviceId, bytes: usize) -> Result<Self> {
        if bytes < std::mem::size_of::<WordWrite>() {
            return Err(Error::Invalid(format!(
                "a table staging ring needs at least {} bytes, got {bytes}",
                std::mem::size_of::<WordWrite>()
            )));
        }
        let handle = Device::new(device)?;
        let library = Library::load(background, &handle, SCATTER_U32_PTX)?;
        let scatter = library.kernel("scatter_u32")?;
        Ok(Self {
            memory: Arc::new(PinnedBuffer::read_only(background, device, bytes)?),
            scatter,
            head: 0,
            held: VecDeque::new(),
            scratch_words: Vec::new(),
        })
    }

    fn capacity(&self) -> usize {
        self.memory.len()
    }

    fn region(&mut self, bytes: usize) -> Result<usize> {
        loop {
            while let Some((_, _, copies)) = self.held.front_mut() {
                if !copies.is_complete()? {
                    break;
                }
                self.held.pop_front();
            }
            let aligned = self.head.next_multiple_of(8);
            let start = if aligned + bytes <= self.capacity() {
                aligned
            } else {
                0
            };
            let end = start + bytes;
            if end <= self.capacity()
                && self
                    .held
                    .iter()
                    .all(|&(leased, until, _)| until <= start || leased >= end)
            {
                self.head = end;
                return Ok(start);
            }
            match self.held.pop_front() {
                Some((_, _, copies)) => {
                    copies.wait()?;
                }
                None => {
                    return Err(Error::Invalid(format!(
                        "a table write of {bytes} bytes in a staging ring of {}",
                        self.capacity()
                    )));
                }
            }
        }
    }

    fn copy_bytes<A: Access>(
        &mut self,
        table_dst: &Lease<A>,
        offset: u64,
        bytes: &[u8],
        stream: &Stream,
    ) -> Result<()> {
        if bytes.is_empty() {
            return Ok(());
        }
        let limit = self.capacity();
        let mut done = 0_usize;
        while done < bytes.len() {
            let chunk = &bytes[done..bytes.len().min(done + limit)];
            let start = self.region(chunk.len())?;
            let ring = self.memory.lease();
            // SAFETY: `[start, start + chunk.len())` lies inside the unleased region returned by
            // `region`.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    chunk.as_ptr(),
                    self.memory.as_ptr().add(start),
                    chunk.len(),
                );
            }
            let mut batch = CopyBatch::new();
            batch.push(
                table_dst.slice(offset + done as u64, chunk.len() as u64)?,
                ring.slice(start as u64, chunk.len() as u64)?,
            )?;
            let copies = batch.submit(stream)?.record()?;
            self.held.push_back((start, start + chunk.len(), copies));
            done += chunk.len();
        }
        Ok(())
    }

    /// Scatters `writes` into `table_dst` (at device address `dst_addr`) on `stream` via one
    /// `scatter_u32` launch (`LaunchConfig::pdl = false`) reading `(offset, value)` pairs
    /// zero-copy from device-mapped pinned host memory (`CU_MEMHOSTALLOC_DEVICEMAP`).
    ///
    /// # Safety
    ///
    /// `dst_addr` must be the exact base device address backed by `table_dst`.
    unsafe fn scatter<A: Access>(
        &mut self,
        table_dst: &Lease<A>,
        mut dst_addr: u64,
        writes: &[WordWrite],
        stream: &Stream,
    ) -> Result<()> {
        let bytes = std::mem::size_of_val(writes);
        let start = self.region(bytes)?;
        let ring = self.memory.lease();
        // SAFETY: `[start, start + bytes)` lies inside the unleased region returned by `region`.
        unsafe {
            std::ptr::copy_nonoverlapping(
                writes.as_ptr().cast::<u8>(),
                self.memory.as_ptr().add(start),
                bytes,
            );
        }
        fence(Ordering::Release);
        let mut issued = Event::recording(stream);
        issued.hold(ring.slice(start as u64, bytes as u64)?);
        issued.hold(table_dst.clone());

        let count = u32::try_from(writes.len())
            .map_err(|_| Error::Invalid("table scatter count exceeds u32".into()))?;
        let threads = 256_u32;
        let grid = count.div_ceil(threads);
        let mut pairs = self.memory.device_address() + start as u64;
        let mut n = count;
        let mut params: [*mut c_void; 3] = [
            std::ptr::from_mut(&mut dst_addr).cast(),
            std::ptr::from_mut(&mut pairs).cast(),
            std::ptr::from_mut(&mut n).cast(),
        ];
        // Unconditionally `pdl: false` to forbid cross-alias `table_rw -> table_ro` PDL overlap.
        let mut config = LaunchConfig::new([grid, 1, 1], [threads, 1, 1]);
        config.pdl = false;
        // SAFETY: `params` matches `scatter_u32(u64 dst, u64 pairs, u32 count)`, `dst_addr` is
        // backed by `table_dst` (held by `issued`), and `pairs` holds `count` unique
        // `(offset, value)` entries in the device-mapped pinned host ring held by `issued`.
        unsafe { self.scatter.launch_ex(stream, &config, &mut params) }?;

        let done = issued.record()?;
        self.held.push_back((start, start + bytes, done));
        Ok(())
    }

    /// Applies coalesced sorted `updates` to `table_dst` (at `dst_addr`), using a contiguous H2D
    /// copy for large contiguous runs and zero-copy `scatter_u32` otherwise.
    ///
    /// # Safety
    ///
    /// `dst_addr` must be the exact base device address backed by `table_dst`.
    unsafe fn apply_word_writes<A: Access>(
        &mut self,
        table_dst: &Lease<A>,
        dst_addr: u64,
        updates: &[WordWrite],
        stream: &Stream,
    ) -> Result<()> {
        if updates.is_empty() {
            return Ok(());
        }
        let first = updates[0].offset;
        let last = updates[updates.len() - 1].offset;
        let contiguous = updates.len() > CONTIGUOUS_COPY_THRESHOLD_WORDS
            && (last - first) as usize + 1 == updates.len();
        if contiguous {
            let mut words = std::mem::take(&mut self.scratch_words);
            words.clear();
            words.extend(updates.iter().map(|write| write.value));
            let result = self.copy_bytes(
                table_dst,
                u64::from(first) * 4,
                bytemuck::cast_slice(&words),
                stream,
            );
            words.clear();
            self.scratch_words = words;
            result
        } else {
            let limit = self.capacity() / std::mem::size_of::<WordWrite>();
            for chunk in updates.chunks(limit) {
                // SAFETY: caller guarantees `dst_addr` matches `table_dst`.
                unsafe { self.scatter(table_dst, dst_addr, chunk, stream)? };
            }
            Ok(())
        }
    }
}

/// Destination device lease and base address for an out-of-lock table update submission.
enum TableWriteTarget {
    Protected {
        lease: Lease<ReadWrite>,
        dst_addr: u64,
    },
    Linear {
        lease: Lease,
        dst_addr: u64,
    },
}

/// Coalesced GPU page-table updates prepared under `Mutex<KvStorage>` and submitted on `stream`
/// strictly outside `Mutex<KvStorage>` so CUDA driver launches/staging ring waits never block
/// control-plane readers or VMM operations.
pub(crate) struct PreparedTableWrites {
    staging: Arc<Mutex<Staging>>,
    target: TableWriteTarget,
    updates: Vec<WordWrite>,
}

impl PreparedTableWrites {
    /// Submits the prepared table updates on `stream` under the dedicated leaf staging mutex.
    pub(crate) fn submit(self, stream: &Stream) -> Result<()> {
        let mut staging = lock(&self.staging);
        match self.target {
            TableWriteTarget::Protected { lease, dst_addr } => {
                // SAFETY: `dst_addr` is the exact device address backed by `lease`.
                unsafe { staging.apply_word_writes(&lease, dst_addr, &self.updates, stream) }
            }
            TableWriteTarget::Linear { lease, dst_addr } => {
                // SAFETY: `dst_addr` is the exact device address backed by `lease`.
                unsafe { staging.apply_word_writes(&lease, dst_addr, &self.updates, stream) }
            }
        }
    }
}

/// One appended class's dense tables on the host.
pub(super) struct Appended {
    pub(super) class: u8,
    pub(super) layers: usize,
    pub(super) align: u64,
    pub(super) block: u64,
    pub(super) offsets: Vec<u64>,
    /// `[layers, slots + 1, width]` row-major.
    pub(super) pages: Vec<u32>,
    /// `[slots + 1, width]` row-major.
    pub(super) writable: Vec<u32>,
}

/// The pages of one overwritten class's block, in the order of its layer fields.
pub(super) struct Block {
    pub(super) bytes: u64,
    pub(super) aligns: Vec<u64>,
    pub(super) offsets: Vec<u64>,
}

/// Device backing for [`DeviceTables`].
enum TableBacking {
    /// Single-slot hardware write-protected `[Guard(g), DualReadOnly(slot_bytes), Guard(g)]`
    /// mapping (`write_protection = "always"`).
    Protected {
        device: DeviceId,
        mapping: Arc<DualMapping>,
        staging: Arc<Mutex<Staging>>,
    },
    /// Unprotected linear device storage (`write_protection = "off"`).
    Linear {
        storage: Arc<Storage>,
        staging: Arc<Mutex<Staging>>,
    },
    /// Meta-only backing producing aligned `ops::meta_at` tensors with zero device allocations.
    Meta,
}

/// Dense GPU page tables and host mirror owned by [`KvStorage`](super::super::KvStorage).
///
/// Precomputes `word_offsets` and reuses scratch vectors across steps so steady-state table
/// synchronization performs zero per-step heap allocations.
pub(crate) struct DeviceTables {
    pub(super) slots: usize,
    pub(super) width: usize,
    pub(super) columns: usize,
    pub(super) appended: Vec<Appended>,
    pub(super) overwritten: Vec<(u8, usize, Block)>,
    pub(super) state: Vec<u32>,
    pub(super) aligns: Vec<u32>,
    /// Precomputed 32-bit word base offsets: `0..count` appended page tables,
    /// `count..2*count` appended writable bits, `2*count` state table.
    word_offsets: Vec<usize>,
    /// Reusable scratch buffer of validated `(table_id, word_index, value)` writes.
    scratch_writes: Vec<(usize, usize, u32)>,
    /// Reusable scratch buffer of coalesced `(word_offset, value)` updates.
    scratch_updates: Vec<WordWrite>,
    backing: TableBacking,
}

impl DeviceTables {
    /// Logical byte footprint of dense page tables for `layout`, `slots`, and `width`.
    pub(crate) fn logical_bytes(layout: &CacheLayout, slots: u32, width: u32) -> u64 {
        let rows = u64::from(slots) + 1;
        let width = u64::from(width);
        let appended: u64 = layout
            .appended()
            .map(|(_, appended)| (u64::from(appended.layers) + 1) * rows * width)
            .sum();
        let fields = layout.fields.len() as u64;

        4 * (appended + rows * fields * (width + 1) + fields)
    }

    /// Exact physical GPU bytes mapped by a single-slot protected `DualReadOnly` page table at
    /// VMM `granularity` (zero estimation).
    pub(crate) fn protected_bytes(
        layout: &CacheLayout,
        slots: u32,
        width: u32,
        granularity: u64,
    ) -> u64 {
        Self::logical_bytes(layout, slots, width)
            .max(4)
            .next_multiple_of(granularity.max(1))
    }

    fn new_mirror(
        layout: &CacheLayout,
        slots: u32,
        width: u32,
        backing: TableBacking,
    ) -> Result<Self> {
        if slots == 0 || width == 0 {
            return Err(Error::Invalid(
                "device tables need request slots and blocks per row".into(),
            ));
        }
        let (slots, width) = (slots as usize, width as usize);
        let rows = slots + 1;

        let appended: Vec<Appended> = layout
            .appended()
            .map(|(class, appended)| Appended {
                class,
                layers: appended.layers as usize,
                align: appended.align,
                block: appended.block_bytes(),
                offsets: (0..appended.layers)
                    .map(|layer| appended.layer_offset(layer))
                    .collect(),
                pages: vec![NO_PAGE; appended.layers as usize * rows * width],
                writable: vec![0; rows * width],
            })
            .collect();
        let overwritten = layout
            .overwritten()
            .map(|(class, overwritten)| {
                let block = Block {
                    bytes: overwritten.bytes,
                    aligns: overwritten.pages().map(|page| page.align).collect(),
                    offsets: overwritten.offsets.clone(),
                };
                (class, overwritten.first, block)
            })
            .collect();
        let fields = layout.fields.len();
        let aligns = layout
            .fields
            .iter()
            .map(|page| u32::try_from(page.align).unwrap_or(u32::MAX))
            .collect();

        let count = appended.len();
        let mut word_offsets = vec![0_usize; 2 * count + 1];
        for index in 0..count {
            let pages_at = pages_offset(&appended, slots, width, index);
            let writable_at = pages_at + appended[index].layers * rows * width * 4;
            word_offsets[index] = pages_at / 4;
            word_offsets[count + index] = writable_at / 4;
        }
        word_offsets[2 * count] = pages_offset(&appended, slots, width, count) / 4;

        Ok(Self {
            slots,
            width,
            columns: width + 1,
            appended,
            overwritten,
            state: vec![NO_PAGE; rows * fields * (width + 1)],
            aligns,
            word_offsets,
            scratch_writes: Vec::new(),
            scratch_updates: Vec::new(),
            backing,
        })
    }

    /// Creates meta-only page tables producing aligned `ops::meta_at` tensors.
    pub(crate) fn meta(layout: &CacheLayout, slots: u32, width: u32) -> Result<Self> {
        Self::new_mirror(layout, slots, width, TableBacking::Meta)
    }

    /// Opens a single-slot hardware write-protected `[Guard(g), DualReadOnly, Guard(g)]` device
    /// page table initialized on `stream` (synchronized once at startup before serving begins).
    pub(crate) fn open_protected(
        background: &Background,
        layout: &CacheLayout,
        (slots, width): (u32, u32),
        (device, stream): (DeviceId, &Stream),
        staging_bytes: usize,
    ) -> Result<Self> {
        let tables_bytes = Self::logical_bytes(layout, slots, width) as usize;
        let g = DualMapping::granularity(background, device)?;
        let slot_bytes = tables_bytes.max(4).next_multiple_of(g);

        let segments = [
            (g, SegmentKind::Guard),
            (slot_bytes, SegmentKind::DualReadOnly),
            (g, SegmentKind::Guard),
        ];
        let mut mapping = DualMapping::reserve(background, device, &segments, &[])?;
        mapping.create_segment_local(background, 1)?;
        let mapping = Arc::new(mapping);

        // Allocate the page-locked staging ring before serving begins so a host registration never
        // races with live collectives (`runner::step::commit`).
        let staging = Arc::new(Mutex::new(Staging::new(background, device, staging_bytes)?));
        let tables = Self::new_mirror(
            layout,
            slots,
            width,
            TableBacking::Protected {
                device,
                mapping: Arc::clone(&mapping),
                staging,
            },
        )?;

        let rw = mapping.segment_write_lease(1)?;
        init_table_slot(background, &rw, &tables, tables_bytes, stream)?;
        Ok(tables)
    }

    /// Opens an unprotected linear device page table (`write_protection = "off"`) initialized on
    /// `stream`.
    pub(crate) fn open_linear(
        background: &Background,
        layout: &CacheLayout,
        (slots, width): (u32, u32),
        (device, stream): (DeviceId, &Stream),
        staging_bytes: usize,
    ) -> Result<Self> {
        let tables_bytes = Self::logical_bytes(layout, slots, width) as usize;
        let storage = Storage::linear(background, device, tables_bytes.max(4))?;
        let staging = Arc::new(Mutex::new(Staging::new(background, device, staging_bytes)?));
        let tables = Self::new_mirror(
            layout,
            slots,
            width,
            TableBacking::Linear {
                storage: Arc::clone(&storage),
                staging,
            },
        )?;

        let dst = storage.lease();
        init_table_slot(background, &dst, &tables, tables_bytes, stream)?;
        Ok(tables)
    }

    /// Whether device tables are backed by hardware-RO [`DualMapping`].
    pub(crate) fn is_dual_protected(&self) -> bool {
        matches!(self.backing, TableBacking::Protected { .. })
    }

    /// Exact physical GPU bytes mapped by the underlying table backing (`0` for meta tables).
    #[cfg(test)]
    pub(crate) fn mapped_bytes(&self) -> usize {
        match &self.backing {
            TableBacking::Protected { mapping, .. } => mapping.mapped_bytes(),
            TableBacking::Linear { storage, .. } => storage.bytes(),
            TableBacking::Meta => 0,
        }
    }

    fn has_device(&self) -> bool {
        !matches!(self.backing, TableBacking::Meta)
    }

    fn pages_offset(&self, index: usize) -> usize {
        pages_offset(&self.appended, self.slots, self.width, index)
    }

    fn writable_offset(&self, index: usize) -> usize {
        let rows = self.slots + 1;
        self.pages_offset(index) + self.appended[index].layers * rows * self.width * 4
    }

    pub(super) fn state_offset(&self) -> usize {
        self.pages_offset(self.appended.len())
    }

    fn aligns_offset(&self) -> usize {
        self.state_offset() + self.state.len() * 4
    }

    fn appended_index(&self, class: u8) -> Result<usize> {
        self.appended
            .iter()
            .position(|appended| appended.class == class)
            .ok_or_else(|| Error::Invalid(format!("class {class} is no appended class")))
    }

    fn row(&self, slot: u32) -> Result<usize> {
        let slot = slot as usize;
        if slot == 0 || slot > self.slots {
            return Err(Error::Invalid(format!(
                "request slot {slot} is outside the tables' slots 1..={}",
                self.slots
            )));
        }
        Ok(slot - 1)
    }

    fn tensor(&self, offset: usize, shape: &[usize]) -> Result<Tensor> {
        match &self.backing {
            TableBacking::Protected {
                device, mapping, ..
            } => {
                let count: usize = shape.iter().product();
                let byte_len = count
                    .checked_mul(4)
                    .ok_or_else(|| Error::Invalid("table tensor byte length overflows".into()))?;
                let slice = mapping
                    .segment_ro_lease(1)?
                    .slice(offset as u64, byte_len as u64)?;
                // SAFETY: `slice` is a hardware-RO slice over `mapping` segment 1, kept mapped by
                // the `Arc<DualMapping>` lease inside the tensor.
                Ok(unsafe {
                    ops::external(&slice, shape, DType::U32, &ops::cuda(device.0 as usize))
                }?)
            }
            TableBacking::Linear { storage, .. } => {
                // SAFETY: `storage` owns this memory for as long as the tensor's lease lives.
                Ok(unsafe { storage.external(offset, shape, DType::U32)? })
            }
            TableBacking::Meta => Ok(ops::meta_at(
                ops::allocator::ALIGNMENT + offset as u64,
                shape,
                DType::U32,
            )?),
        }
    }

    /// Appended class `class`'s page table tensor, `[layers, slots + 1, width]` U32.
    pub(crate) fn pages_tensor(&self, class: u8) -> Result<Tensor> {
        let index = self.appended_index(class)?;
        let shape = [self.appended[index].layers, self.slots + 1, self.width];
        self.tensor(self.pages_offset(index), &shape)
    }

    /// Appended class `class`'s writable-bits tensor, `[slots + 1, width]` U32.
    pub(crate) fn writable_tensor(&self, class: u8) -> Result<Tensor> {
        let index = self.appended_index(class)?;
        self.tensor(self.writable_offset(index), &[self.slots + 1, self.width])
    }

    /// State table `[slots + 1, columns, fields]` U32 and alignments `[fields]` U32; `None` for
    /// models with no overwritten context.
    pub(crate) fn state_tensors(&self) -> Result<Option<(Tensor, Tensor)>> {
        if self.aligns.is_empty() {
            return Ok(None);
        }
        let fields = self.aligns.len();
        let table = self.tensor(self.state_offset(), &[self.slots + 1, self.columns, fields])?;
        let aligns = self.tensor(self.aligns_offset(), &[fields])?;
        Ok(Some((table, aligns)))
    }

    /// Page index of `slot`'s live state of layer field `field` (column 0), in alignment units.
    pub(crate) fn live(&self, slot: u32, field: usize) -> Result<Option<u32>> {
        let row = self.row(slot)?;
        let fields = self.aligns.len();
        if field >= fields {
            return Err(Error::Invalid(format!(
                "layer field {field} of a state table of {fields}"
            )));
        }
        let entry = self.state[row * self.columns * fields + field];
        Ok((entry != NO_PAGE).then_some(entry))
    }

    /// Atomically validates `entries`, applies them to the dense host mirror, and prepares
    /// coalesced device updates for out-of-lock submission via [`PreparedTableWrites::submit`].
    pub(crate) fn prepare_apply_entries(
        &mut self,
        entries: &[TableEntry],
        has_stream: bool,
    ) -> Result<Option<PreparedTableWrites>> {
        let device_present = self.has_device();
        if device_present != has_stream {
            return Err(Error::Invalid(
                "device tables are written on a stream exactly when they are on a device".into(),
            ));
        }

        let count = self.appended.len();
        self.scratch_writes.clear();
        self.scratch_updates.clear();

        for entry in entries {
            let refusal = |reason: String| {
                Error::Invalid(format!(
                    "the change of position {} of class {} of request slot {} is refused: \
                     {reason}",
                    entry.position, entry.class, entry.slot
                ))
            };
            let row = self
                .row(entry.slot)
                .map_err(|error| refusal(error.to_string()))?;
            let position = entry.position as usize;

            if let Ok(index) = self.appended_index(entry.class) {
                let appended = &self.appended[index];
                if position >= self.width {
                    return Err(refusal(format!("a row holds {} blocks", self.width)));
                }
                let rows = self.slots + 1;
                push_indices(
                    entry.page,
                    (appended.block, &appended.offsets),
                    |_| appended.align,
                    |layer, page_idx| {
                        let word = (layer * rows + row) * self.width + position;
                        self.scratch_writes.push((index, word, page_idx));
                    },
                )
                .map_err(refusal)?;
                let writable = u32::from(entry.page.is_some() && entry.writable);
                self.scratch_writes
                    .push((count + index, row * self.width + position, writable));
                continue;
            }

            let Some((_, first, block)) = self
                .overwritten
                .iter()
                .find(|(class, ..)| *class == entry.class)
            else {
                return Err(refusal("the arena holds no such class".to_owned()));
            };
            if position >= self.columns {
                return Err(refusal(format!(
                    "a state row holds {} columns",
                    self.columns
                )));
            }
            // Column 0 holds the slot's live recurrent state; columns `>= 1` in the device state
            // table are read exclusively by `prepare_inputs` to pick a writable checkpoint target
            // for recurrent kernels, while host-side checkpoint restores (`BeforeReplay`) read
            // `PageTable::own`. Clearing non-writable checkpoint columns (pinned prefix
            // checkpoints or committed checkpoints relocated to hardware-RO `ImmutableArena`) to
            // `NO_PAGE` prevents kernels from ever writing to a read-only checkpoint page.
            let state_page = if position > 0 && !entry.writable {
                None
            } else {
                entry.page
            };
            let fields = self.aligns.len();
            let first = *first;
            push_indices(
                state_page,
                (block.bytes, &block.offsets),
                |field| block.aligns[field],
                |field, page_idx| {
                    let word = (row * self.columns + position) * fields + first + field;
                    self.scratch_writes.push((2 * count, word, page_idx));
                },
            )
            .map_err(refusal)?;
        }

        // Validate every 32-bit word offset before mutating the host mirror so a refusal never
        // leaves partial state.
        if device_present {
            for &(table, word, value) in &self.scratch_writes {
                let offset = u32::try_from(self.word_offsets[table] + word).map_err(|_| {
                    Error::Invalid("device table word offset exceeds 32-bit scatter range".into())
                })?;
                self.scratch_updates.push(WordWrite { offset, value });
            }
        }

        for &(table, word, value) in &self.scratch_writes {
            let host = match table {
                index if index < count => &mut self.appended[index].pages,
                index if index < 2 * count => &mut self.appended[index - count].writable,
                _ => &mut self.state,
            };
            host[word] = value;
        }

        if !has_stream || self.scratch_updates.is_empty() {
            return Ok(None);
        }
        coalesce_writes(&mut self.scratch_updates);

        let prepared = match &self.backing {
            TableBacking::Protected {
                mapping, staging, ..
            } => {
                let lease = mapping.segment_write_lease(1)?;
                #[expect(
                    clippy::disallowed_methods,
                    reason = "base scatter_u32 micro-kernel writes table_rw via Lease<ReadWrite>"
                )]
                // SAFETY: address stays exclusively inside `scatter_u32` launch params and never
                // enters `ops::Tensor` or `Handles<ObjectEntry>`.
                let dst_addr = unsafe { lease.launch_address() };
                Some(PreparedTableWrites {
                    staging: Arc::clone(staging),
                    target: TableWriteTarget::Protected { lease, dst_addr },
                    updates: self.scratch_updates.clone(),
                })
            }
            TableBacking::Linear { storage, staging } => {
                let lease = storage.lease();
                let dst_addr = lease.address();
                Some(PreparedTableWrites {
                    staging: Arc::clone(staging),
                    target: TableWriteTarget::Linear { lease, dst_addr },
                    updates: self.scratch_updates.clone(),
                })
            }
            TableBacking::Meta => None,
        };
        Ok(prepared)
    }

    /// Atomically validates `entries`, applies them to the dense host mirror, and synchronizes
    /// coalesced updates to the device table on `stream` (`None` for meta tables).
    #[cfg(test)]
    pub(crate) fn apply_entries(
        &mut self,
        entries: &[TableEntry],
        stream: Option<&Stream>,
    ) -> Result<()> {
        let prepared = self.prepare_apply_entries(entries, stream.is_some())?;
        if let (Some(prepared), Some(stream)) = (prepared, stream) {
            prepared.submit(stream)?;
        }
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn host_pages(&self, class: u8) -> &[u32] {
        &self.appended[self.appended_index(class).unwrap()].pages
    }

    #[cfg(test)]
    pub(crate) fn host_state(&self) -> &[u32] {
        &self.state
    }

    #[cfg(test)]
    pub(super) fn ro_lease(&self) -> Result<Lease> {
        match &self.backing {
            TableBacking::Protected { mapping, .. } => Ok(mapping.segment_ro_lease(1)?),
            TableBacking::Linear { storage, .. } => Ok(storage.lease()),
            TableBacking::Meta => Err(Error::State("meta tables hold no device lease")),
        }
    }

    #[cfg(test)]
    pub(super) fn guard_before_address(&self) -> u64 {
        let TableBacking::Protected { mapping, .. } = &self.backing else {
            panic!("guard addresses exist only on protected tables");
        };
        mapping.kernel_address() + mapping.segment_offset(0).unwrap() as u64
    }

    #[cfg(test)]
    pub(super) fn guard_after_address(&self) -> u64 {
        let TableBacking::Protected { mapping, .. } = &self.backing else {
            panic!("guard addresses exist only on protected tables");
        };
        mapping.kernel_address() + mapping.segment_offset(2).unwrap() as u64
    }
}

/// Initializes a freshly allocated device page table slot on `stream` (`NO_PAGE` pages, zeroed
/// writable bits, and field alignments) and waits for completion before serving begins.
fn init_table_slot<A: Access>(
    background: &Background,
    dst: &Lease<A>,
    tables: &DeviceTables,
    tables_bytes: usize,
    stream: &Stream,
) -> Result<()> {
    let mut issued = Event::recording(stream);
    let whole = dst.slice(0, tables_bytes as u64)?;
    issued.join(platform::fill_u32(&whole, NO_PAGE, stream)?)?;
    for index in 0..tables.appended.len() {
        let offset = tables.writable_offset(index);
        let bits = bytemuck::cast_slice::<u32, u8>(&tables.appended[index].writable);
        let to = whole.slice(offset as u64, bits.len() as u64)?;
        issued.join(platform::copy_from_host(background, &to, bits, stream)?)?;
    }
    if !tables.aligns.is_empty() {
        let aligns = bytemuck::cast_slice::<u32, u8>(&tables.aligns);
        let to = whole.slice(tables.aligns_offset() as u64, aligns.len() as u64)?;
        issued.join(platform::copy_from_host(background, &to, aligns, stream)?)?;
    }
    issued.wait()?;
    Ok(())
}

/// The byte offset of appended class `index`'s page table; `appended.len()` gives the state
/// table's offset.
fn pages_offset(appended: &[Appended], slots: usize, width: usize, index: usize) -> usize {
    let rows = slots + 1;
    appended[..index]
        .iter()
        .map(|appended| (appended.layers + 1) * rows * width * 4)
        .sum()
}

/// Validates `page` against `(bytes, offsets, align)` and invokes `emit(i, entry)` for each page
/// index (`NO_PAGE` when `page` is `None`), without allocating a temporary `Vec`.
fn push_indices(
    page: Option<Page>,
    (bytes, offsets): (u64, &[u64]),
    align: impl Fn(usize) -> u64,
    mut emit: impl FnMut(usize, u32),
) -> std::result::Result<(), String> {
    let Some(block) = page else {
        for index in 0..offsets.len() {
            emit(index, NO_PAGE);
        }
        return Ok(());
    };
    if block.bytes != bytes {
        return Err(format!(
            "a block of {} bytes for a class of {bytes}",
            block.bytes
        ));
    }

    for (index, &offset) in offsets.iter().enumerate() {
        let align = align(index);
        let at = block
            .offset
            .checked_add(offset)
            .ok_or_else(|| format!("page offset {} + {offset} overflows u64", block.offset))?;
        let entry = at / align.max(1);
        match u32::try_from(entry) {
            Ok(entry) if align > 0 && at.is_multiple_of(align) && entry != NO_PAGE => {
                emit(index, entry)
            }
            _ => {
                return Err(format!(
                    "its page at byte {at} does not lie at a multiple of its alignment {align} a \
                     table entry counts"
                ));
            }
        }
    }
    Ok(())
}
