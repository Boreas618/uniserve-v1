//! The rank's device tables: the copy of its host tables ([`crate::memory::tables`]) and merged
//! per-step descriptors ([`StepDescView`]) the kernels address the arena through.
//!
//! Every table entry is a page's index in the device arena at its alignment, its byte offset
//! divided by it, [`NO_PAGE`] where a position holds no page. A change states the block the buffer
//! pool placed, one range; each page a kernel reads lies at its offset in it
//! ([`super::layout::Class::offsets`]), so an entry is the block's offset plus the page's, divided
//! by the page's alignment:
//!
//! | Table | Shape | Entry |
//! | --- | --- | --- |
//! | An appended class's page table | `[layers, slots + 1, width]` U32 | Layer `l`'s page of block `p` of request slot `s` at `[l, s − 1, p]` |
//! | Its writable bits | `[slots + 1, width]` U32 | `1` where a batch may write block `p` of slot `s`, shared by its layers' pages |
//! | The state table | `[slots + 1, columns, fields]` U32 | Slot `s`'s page of layer field `f` at column `k`: `k = 0` its live state, `k ≥ 1` its checkpoint after position `k · page`; a column's fields lie side by side |
//! | The state alignments | `[fields]` U32 | The alignment layer field `f`'s entries count in |
//!
//! Row `slot − 1` is request slot `slot`'s (slots count from one); the last row, `slots`, names no
//! page: a bucket's padding rows gather it.
//!
//! ## Hardware write-protected [`TableRing`]
//!
//! On a device, the tables and merged per-step [`StepDescData`] reside in a [`TableRing`] of depth
//! `N = queue_depth + 1` slots backed by a single [`DualMapping`] whose segments are laid out as
//! `[Guard | DualReadOnly(slot_0) | Guard | DualReadOnly(slot_1) | Guard | ... | Guard]`. Every
//! kernel receives only the hardware `ReadOnly` alias (`table_ro`), while base writes flow
//! strictly through the base-private [`WriteLease`] (`table_rw`) which cannot enter
//! `ops::Tensor` or `Handles<ObjectEntry>` at compile time.
//!
//! Slot reuse is gated by [`Behind`] read leases: [`TableRing::acquire_next`] drains the target
//! slot's outstanding read leases before overwriting it, then replays coalesced host deltas
//! accumulated since that slot's last synchronized generation via [`Staging`] (`CopyBatch::push_write`
//! for contiguous runs, or `scatter_u32.ptx` with `LaunchConfig::pdl = false` for sparse updates).

use std::collections::VecDeque;
use std::ffi::c_void;
use std::sync::Arc;
use std::sync::atomic::{Ordering, fence};

use hlse_core::dual_pool::{TableRingInput, TableRingModel, TableRingOutput, TableSync};
use hlse_core::machine::Machine;
use platform::{
    Behind, CopyBatch, Device, DeviceId, DualMapping, Function, Issued, LaunchConfig, Lease,
    Library, PinnedBuffer, SegmentKind, Stream, WriteLease,
};
use storage::runtime::Page;
use tensor::{DType, Tensor};

use super::layout::CacheLayout;
use crate::error::{Error, Result};
use crate::memory::allocation::Storage;
use crate::memory::tables::Change;

/// A table entry that names no page (`hlse` kernels read `u32::MAX` as none).
pub(crate) const NO_PAGE: u32 = u32::MAX;

/// The page-locked and device-staging bytes a rank's tables stage their writes in: a block
/// crossing of 128 request slots touches ~9,344 words (~75 KiB of `(offset, value)` pairs), far
/// within it; a write larger than the ring is staged in parts, each waiting for room.
pub(crate) const STAGING_BYTES: usize = 4 << 20;

/// Default scheduler pipeline depth used to size [`TableRing`] (`depth = queue_depth + 1`) when
/// no explicit queue depth is supplied.
pub const DEFAULT_QUEUE_DEPTH: usize = 2;

/// Alignment of each tensor sub-region inside the merged per-step descriptor (`StepDesc`),
/// matching `ops::allocator::ALIGNMENT`.
const STEP_DESC_ALIGN: usize = 256;

/// One 32-bit word update at a word offset from the start of a [`TableRing`] slot's page tables.
#[repr(C, align(8))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct WordWrite {
    offset: u32,
    value: u32,
}

/// Minimal PTX kernel scattering `(word_offset: u32, value: u32)` pairs from the device staging
/// ring into a [`TableRing`] slot's base-private `table_rw` in one stream-ordered launch.
const SCATTER_U32_PTX: &[u8] = include_bytes!("scatter_u32.ptx");

/// Maximum per-step row and token extents reserved for the merged [`StepDescLayout`] inside each
/// [`TableRing`] slot.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StepDescShape {
    /// Maximum rows per step (`0` when merged step descriptors are not allocated in `TableRing`).
    pub max_rows: u32,
    /// Maximum tokens per step (`0` when merged step descriptors are not allocated in `TableRing`).
    pub max_tokens: u32,
}

impl StepDescShape {
    /// Whether no per-step descriptor space is reserved in each ring slot.
    pub const fn is_empty(self) -> bool {
        self.max_rows == 0 && self.max_tokens == 0
    }
}

/// Byte offsets of one appended class's per-step descriptor arrays relative to the start of a
/// slot's `StepDesc` region.
#[derive(Clone, Debug, PartialEq, Eq)]
struct AppendedStepOffsets {
    class: u8,
    layers: usize,
    /// `[layers, max_rows, width]` U32 gathered page tables.
    tables: usize,
    /// `[layers, max_tokens]` U32 per-token cache slot mapping.
    slots: usize,
    /// `[max_rows, width]` U32 per-block writable bits.
    writable: usize,
}

/// Exact 256-byte-aligned byte layout of all 10 merged per-step descriptor fields inside each
/// [`TableRing`] slot:
///
/// - Per appended class: `tables`, `slots`, `writable`.
/// - Shared step row metadata: `offsets`, `lengths`, `queries`, `checkpoints`.
/// - Recurrent state metadata (when `fields > 0`): `pages`, `checkpoint_pages`, `token_pages`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct StepDescLayout {
    max_rows: usize,
    max_tokens: usize,
    width: usize,
    fields: usize,
    appended: Vec<AppendedStepOffsets>,
    /// `[max_rows + 1]` U32 (`query_offsets`).
    offsets: usize,
    /// `[max_rows]` U32 (`seq_lens`).
    lengths: usize,
    /// `[max_rows]` U32 (`queries`).
    queries: usize,
    /// `[max_rows]` U32 (`checkpoints`).
    checkpoints: usize,
    /// `[fields, max_rows]` I64 (`state_pages`).
    pages: usize,
    /// `[fields, max_rows]` I64 (`checkpoint_pages`).
    checkpoint_pages: usize,
    /// `[fields, max_tokens]` I64 (`token_pages`).
    token_pages: usize,
    /// Total 256-byte-aligned byte footprint of the merged `StepDesc` inside one ring slot.
    total_bytes: usize,
}

impl StepDescLayout {
    /// Computes the exact 256-byte-aligned byte layout for `shape` over `layout` and block `width`.
    pub(crate) fn new(layout: &CacheLayout, width: u32, shape: StepDescShape) -> Result<Self> {
        let width = width as usize;
        let fields = layout.fields.len();
        if shape.is_empty() {
            return Ok(Self {
                max_rows: 0,
                max_tokens: 0,
                width,
                fields,
                appended: Vec::new(),
                offsets: 0,
                lengths: 0,
                queries: 0,
                checkpoints: 0,
                pages: 0,
                checkpoint_pages: 0,
                token_pages: 0,
                total_bytes: 0,
            });
        }
        let max_rows = shape.max_rows as usize;
        let max_tokens = shape.max_tokens as usize;
        if max_rows == 0 || max_tokens == 0 {
            return Err(Error::Invalid(format!(
                "StepDescShape requires both max_rows and max_tokens > 0 (got {shape:?})"
            )));
        }

        let mut cursor = 0_usize;
        let mut alloc = |bytes: usize| -> Result<usize> {
            let at = cursor;
            let aligned = bytes.next_multiple_of(STEP_DESC_ALIGN);
            cursor = cursor
                .checked_add(aligned)
                .ok_or_else(|| Error::Invalid("StepDesc layout byte offset overflows".into()))?;
            Ok(at)
        };

        let mut appended = Vec::new();
        for (class, app) in layout.appended() {
            let layers = app.layers as usize;
            let tables_bytes = layers
                .checked_mul(max_rows)
                .and_then(|v| v.checked_mul(width))
                .and_then(|v| v.checked_mul(4))
                .ok_or_else(|| Error::Invalid("StepDesc tables size overflows".into()))?;
            let slots_bytes = layers
                .checked_mul(max_tokens)
                .and_then(|v| v.checked_mul(4))
                .ok_or_else(|| Error::Invalid("StepDesc slots size overflows".into()))?;
            let writable_bytes = max_rows
                .checked_mul(width)
                .and_then(|v| v.checked_mul(4))
                .ok_or_else(|| Error::Invalid("StepDesc writable size overflows".into()))?;

            let tables = alloc(tables_bytes)?;
            let slots = alloc(slots_bytes)?;
            let writable = alloc(writable_bytes)?;
            appended.push(AppendedStepOffsets {
                class,
                layers,
                tables,
                slots,
                writable,
            });
        }

        let offsets = alloc((max_rows + 1) * 4)?;
        let lengths = alloc(max_rows * 4)?;
        let queries = alloc(max_rows * 4)?;
        let checkpoints = alloc(max_rows * 4)?;

        let (pages, checkpoint_pages, token_pages) = if fields > 0 {
            let pages_bytes = fields
                .checked_mul(max_rows)
                .and_then(|v| v.checked_mul(8))
                .ok_or_else(|| Error::Invalid("StepDesc pages size overflows".into()))?;
            let token_pages_bytes = fields
                .checked_mul(max_tokens)
                .and_then(|v| v.checked_mul(8))
                .ok_or_else(|| Error::Invalid("StepDesc token_pages size overflows".into()))?;
            (
                alloc(pages_bytes)?,
                alloc(pages_bytes)?,
                alloc(token_pages_bytes)?,
            )
        } else {
            (cursor, cursor, cursor)
        };

        Ok(Self {
            max_rows,
            max_tokens,
            width,
            fields,
            appended,
            offsets,
            lengths,
            queries,
            checkpoints,
            pages,
            checkpoint_pages,
            token_pages,
            total_bytes: cursor,
        })
    }

    /// Total bytes reserved for `StepDesc` inside each ring slot (`0` when disabled).
    pub(crate) fn total_bytes(&self) -> usize {
        self.total_bytes
    }

    /// Validates `data` against this layout and packs all 10 fields into one contiguous host
    /// buffer of `self.total_bytes` bytes for single-DMA staging into `table_rw`.
    fn pack(&self, data: &StepDescData<'_>) -> Result<Vec<u8>> {
        if self.total_bytes == 0 {
            return Err(Error::State(
                "TableRing was opened with empty StepDescShape; cannot stage StepDesc",
            ));
        }
        if data.rows > self.max_rows || data.tokens > self.max_tokens {
            return Err(Error::Invalid(format!(
                "StepDesc ({} rows, {} tokens) exceeds capacity ({} rows, {} tokens)",
                data.rows, data.tokens, self.max_rows, self.max_tokens
            )));
        }
        if data.appended.len() != self.appended.len() {
            return Err(Error::Invalid(format!(
                "StepDesc supplied {} appended classes, expected {}",
                data.appended.len(),
                self.appended.len()
            )));
        }
        if data.offsets.len() != data.rows + 1 {
            return Err(Error::Invalid(format!(
                "StepDesc offsets len {} != rows + 1 ({})",
                data.offsets.len(),
                data.rows + 1
            )));
        }
        if data.lengths.len() != data.rows
            || data.queries.len() != data.rows
            || data.checkpoints.len() != data.rows
        {
            return Err(Error::Invalid(format!(
                "StepDesc row metadata lengths (lengths={}, queries={}, checkpoints={}) must equal rows={}",
                data.lengths.len(),
                data.queries.len(),
                data.checkpoints.len(),
                data.rows
            )));
        }
        let expected_pages = self.fields * data.rows;
        let expected_token_pages = self.fields * data.tokens;
        if data.pages.len() != expected_pages
            || data.checkpoint_pages.len() != expected_pages
            || data.token_pages.len() != expected_token_pages
        {
            return Err(Error::Invalid(format!(
                "StepDesc state arrays (pages={}, checkpoint_pages={}, token_pages={}) do not match fields={} (expected {}, {}, {})",
                data.pages.len(),
                data.checkpoint_pages.len(),
                data.token_pages.len(),
                self.fields,
                expected_pages,
                expected_pages,
                expected_token_pages
            )));
        }

        let mut buf = vec![0_u8; self.total_bytes];
        let mut put = |at: usize, bytes: &[u8]| {
            buf[at..at + bytes.len()].copy_from_slice(bytes);
        };

        for (spec, item) in self.appended.iter().zip(data.appended) {
            if item.class != spec.class {
                return Err(Error::Invalid(format!(
                    "StepDesc appended class mismatch: got {}, expected {}",
                    item.class, spec.class
                )));
            }
            let expected_tables = spec.layers * data.rows * self.width;
            let expected_slots = spec.layers * data.tokens;
            let expected_writable = data.rows * self.width;
            if item.tables.len() != expected_tables
                || item.slots.len() != expected_slots
                || item.writable.len() != expected_writable
            {
                return Err(Error::Invalid(format!(
                    "StepDesc appended class {} slice lengths (tables={}, slots={}, writable={}) do not match expected ({}, {}, {})",
                    item.class,
                    item.tables.len(),
                    item.slots.len(),
                    item.writable.len(),
                    expected_tables,
                    expected_slots,
                    expected_writable
                )));
            }
            put(spec.tables, bytemuck::cast_slice(item.tables));
            put(spec.slots, bytemuck::cast_slice(item.slots));
            put(spec.writable, bytemuck::cast_slice(item.writable));
        }

        put(self.offsets, bytemuck::cast_slice(data.offsets));
        put(self.lengths, bytemuck::cast_slice(data.lengths));
        put(self.queries, bytemuck::cast_slice(data.queries));
        put(self.checkpoints, bytemuck::cast_slice(data.checkpoints));
        if self.fields > 0 {
            put(self.pages, bytemuck::cast_slice(data.pages));
            put(
                self.checkpoint_pages,
                bytemuck::cast_slice(data.checkpoint_pages),
            );
            put(self.token_pages, bytemuck::cast_slice(data.token_pages));
        }

        Ok(buf)
    }
}

/// Host payload for one appended class's per-step descriptor arrays.
pub struct AppendedStepData<'a> {
    pub class: u8,
    /// `[layers, rows, width]` U32 gathered page tables.
    pub tables: &'a [u32],
    /// `[layers, tokens]` U32 per-token cache slot mapping.
    pub slots: &'a [u32],
    /// `[rows, width]` U32 per-block writable bits.
    pub writable: &'a [u32],
}

/// Merged host payload for all 10 per-step descriptor arrays staged into a [`TableRing`] slot.
pub struct StepDescData<'a> {
    pub rows: usize,
    pub tokens: usize,
    pub appended: &'a [AppendedStepData<'a>],
    /// `[rows + 1]` U32 span offsets (`query_offsets`).
    pub offsets: &'a [u32],
    /// `[rows]` U32 sequence lengths (`seq_lens`).
    pub lengths: &'a [u32],
    /// `[rows]` U32 per-row query counts (`queries`).
    pub queries: &'a [u32],
    /// `[fields, rows]` I64 live recurrent state byte offsets (`state_pages`).
    pub pages: &'a [i64],
    /// `[rows]` U32 checkpoint positions (`checkpoints`).
    pub checkpoints: &'a [u32],
    /// `[fields, rows]` I64 checkpoint target byte offsets (`checkpoint_pages`).
    pub checkpoint_pages: &'a [i64],
    /// `[fields, tokens]` I64 per-token recurrent ring page byte offsets (`token_pages`).
    pub token_pages: &'a [i64],
}

/// Hardware read-only (`table_ro`) tensor views for one appended class inside a staged `StepDesc`.
#[derive(Clone)]
pub struct AppendedStepView {
    pub class: u8,
    pub tables: Tensor,
    pub slots: Tensor,
    pub writable: Tensor,
}

/// Hardware read-only (`table_ro`) tensor views for all 10 merged fields of one staged `StepDesc`
/// residing in [`TableRing`] slot `slot`.
#[derive(Clone)]
pub struct StepDescView {
    pub slot: usize,
    pub appended: Vec<AppendedStepView>,
    pub offsets: Tensor,
    pub lengths: Tensor,
    pub queries: Tensor,
    pub pages: Option<Tensor>,
    pub checkpoints: Tensor,
    pub checkpoint_pages: Option<Tensor>,
    pub token_pages: Option<Tensor>,
}

/// Device-mapped page-locked host ring (`CU_MEMHOSTALLOC_DEVICEMAP`) that applies table and
/// `StepDesc` writes strictly through base-private [`WriteLease`] handles in stream order without
/// copy-engine H2D handoffs on the compute stream for sparse or small updates.
///
/// A region returns only once the stream is observed past the point recorded after its copy or
/// scatter launch, and the held [`Behind`] keeps the host ring and base-private [`WriteLease`]
/// alive until that point. A write that finds no free region waits for the oldest held point.
struct Staging {
    memory: Arc<PinnedBuffer>,
    scatter: Function,
    /// Where the next region begins (rounded up to 8-byte alignment before allocation).
    head: usize,
    /// The regions held, oldest first: their bytes `[start, end)` and their copy/scatter work
    /// behind the point recorded after it.
    held: VecDeque<(usize, usize, Behind)>,
}

impl Staging {
    /// A device-mapped pinned host ring of `bytes` bytes on `device`, with the `scatter_u32`
    /// kernel loaded in `device`'s primary context.
    fn new(device: DeviceId, bytes: usize) -> Result<Self> {
        if bytes < std::mem::size_of::<WordWrite>() {
            return Err(Error::Invalid(format!(
                "a table staging ring needs at least {} bytes, got {bytes}",
                std::mem::size_of::<WordWrite>()
            )));
        }
        let handle = Device::new(device)?;
        let library = Library::load(&handle, SCATTER_U32_PTX)?;
        let scatter = library.kernel("scatter_u32")?;
        Ok(Self {
            memory: Arc::new(PinnedBuffer::new(device, bytes)?),
            scatter,
            head: 0,
            held: VecDeque::new(),
        })
    }

    /// The ring's bytes.
    fn capacity(&self) -> usize {
        self.memory.len()
    }

    /// The start of an 8-byte-aligned region of `bytes` (at most the ring's) that no write holds:
    /// returns every region whose point the device passed, then waits for the oldest one until the
    /// aligned region at the head, or at the ring's start once the head leaves too few bytes, is
    /// free.
    fn region(&mut self, bytes: usize) -> Result<usize> {
        loop {
            while let Some((_, _, copies)) = self.held.front_mut() {
                if !copies.poll()? {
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
                Some((_, _, copies)) => copies.wait()?,
                None => {
                    return Err(Error::Invalid(format!(
                        "a table write of {bytes} bytes in a staging ring of {}",
                        self.capacity()
                    )));
                }
            }
        }
    }

    /// Copies arbitrary host `bytes` to `table_rw` at `offset` via the pinned ring in chunks of at
    /// most `self.capacity()`, holding the ring and `table_rw` [`WriteLease`] until `stream`
    /// passes each copy.
    fn copy_bytes(
        &mut self,
        table_rw: &WriteLease,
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
            batch.push_write(
                table_rw.slice(offset + done as u64, chunk.len() as u64)?,
                ring.slice(start as u64, chunk.len() as u64)?,
            )?;
            let copies = batch.submit(stream)?.behind()?;
            self.held.push_back((start, start + chunk.len(), copies));
            done += chunk.len();
        }
        Ok(())
    }

    /// Copies `bytes` into a plain linear `Lease` at `offset` (`write_protection = "off"`).
    fn copy_bytes_linear(
        &mut self,
        table_dst: &Lease,
        offset: u64,
        bytes: &[u8],
        stream: &Stream,
    ) -> Result<()> {
        let mut done = 0;
        let max_chunk = self.capacity();
        while done < bytes.len() {
            let chunk = &bytes[done..(done + max_chunk).min(bytes.len())];
            let start = self.region(chunk.len())?;
            let ring = self.memory.lease();
            // SAFETY: `[start, start + chunk.len())` lies inside the unleased region from `region`.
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
            let copies = batch.submit(stream)?.behind()?;
            self.held.push_back((start, start + chunk.len(), copies));
            done += chunk.len();
        }
        Ok(())
    }

    /// Scatters `writes` into a plain linear `Lease` (`write_protection = "off"`), reading
    /// `(offset, value)` pairs zero-copy from device-mapped pinned host memory with no copy-engine
    /// H2D handoff on `stream`.
    fn scatter_linear(
        &mut self,
        table_dst: &Lease,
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
        let mut issued = Issued::new(stream);
        issued.hold(ring.slice(start as u64, bytes as u64)?);
        issued.hold(table_dst.clone());

        let count = u32::try_from(writes.len())
            .map_err(|_| Error::Invalid("table scatter count exceeds u32".into()))?;
        let threads = 256_u32;
        let grid = count.div_ceil(threads);
        let mut dst = table_dst.address();
        let mut pairs = self.memory.device_address() + start as u64;
        let mut n = count;
        let mut params: [*mut c_void; 3] = [
            std::ptr::from_mut(&mut dst).cast(),
            std::ptr::from_mut(&mut pairs).cast(),
            std::ptr::from_mut(&mut n).cast(),
        ];
        let mut config = LaunchConfig::new([grid, 1, 1], [threads, 1, 1]);
        config.pdl = false;
        // SAFETY: `params` matches `scatter_u32(u64 dst, u64 pairs, u32 count)`, `dst` is the
        // linear table storage (leased above), and `pairs` lies in the device-mapped pinned ring.
        unsafe { self.scatter.launch_ex(stream, &config, &mut params) }?;

        let done = issued.behind()?;
        self.held.push_back((start, start + bytes, done));
        Ok(())
    }

    /// Copies one contiguous run of 32-bit words directly to `table_rw` at `offset` via the pinned
    /// ring.
    fn copy_contiguous(
        &mut self,
        table_rw: &WriteLease,
        offset: u64,
        words: &[u32],
        stream: &Stream,
    ) -> Result<()> {
        self.copy_bytes(table_rw, offset, bytemuck::cast_slice(words), stream)
    }

    /// Scatters `writes` into base-private `table_rw` on `stream` with one `scatter_u32` launch
    /// (`LaunchConfig::pdl = false`) reading `(offset, value)` pairs zero-copy from device-mapped
    /// pinned host memory. `writes.len() * 8` must fit the ring and every `offset` in `writes`
    /// must be unique.
    fn scatter(
        &mut self,
        table_rw: &WriteLease,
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
        let mut issued = Issued::new(stream);
        // Hold the pinned host staging slice and `table_rw`'s write lease until `stream` passes
        // the `scatter_u32` launch below.
        issued.hold(ring.slice(start as u64, bytes as u64)?);
        issued.hold_write(table_rw.clone());

        let count = u32::try_from(writes.len())
            .map_err(|_| Error::Invalid("table scatter count exceeds u32".into()))?;
        let threads = 256_u32;
        let grid = count.div_ceil(threads);
        #[expect(
            clippy::disallowed_methods,
            reason = "base scatter_u32 micro-kernel writes table_rw via WriteLease"
        )]
        // SAFETY: address stays exclusively inside `scatter_u32` launch params and never enters
        // `ops::Tensor` or `Handles<ObjectEntry>`.
        let mut dst = unsafe { table_rw.launch_address() };
        let mut pairs = self.memory.device_address() + start as u64;
        let mut n = count;
        let mut params: [*mut c_void; 3] = [
            std::ptr::from_mut(&mut dst).cast(),
            std::ptr::from_mut(&mut pairs).cast(),
            std::ptr::from_mut(&mut n).cast(),
        ];
        // Unconditionally `pdl: false` to forbid cross-alias `rw -> ro` PDL overlap.
        let mut config = LaunchConfig::new([grid, 1, 1], [threads, 1, 1]);
        config.pdl = false;
        // SAFETY: `params` matches `scatter_u32(u64 dst, u64 pairs, u32 count)`, `dst` is the
        // slot's base-private `table_rw` (leased above), and `pairs` holds `count` valid unique
        // `(offset, value)` entries in the device-mapped pinned host ring held by `issued`.
        unsafe { self.scatter.launch_ex(stream, &config, &mut params) }?;

        let done = issued.behind()?;
        self.held.push_back((start, start + bytes, done));
        Ok(())
    }
}

/// Per-slot physical [`Behind`] read-lease handles inside [`TableRing`]; slot generation, cursor,
/// and lease-count decisions are owned exclusively by [`TableRingModel`].
struct RingSlot {
    /// Outstanding read leases recorded behind GPU work reading this slot's `table_ro`.
    /// This slot is not overwritten until every lease here has completed.
    read_leases: Vec<Behind>,
}

/// Hardware write-protected `N = queue_depth + 1` slot ring for `PageTables` and merged per-step
/// [`StepDescView`]s, driven directly by the Verus-verified [`TableRingModel`].
///
/// Layout inside `mapping` (`2 * depth + 1` segments):
/// `[Guard(g), DualReadOnly(slot_bytes), Guard(g), DualReadOnly(slot_bytes), Guard(g), ...]`.
///
/// Every slot's `table_ro` is hardware `Protection::ReadOnly` and flanked before and after by
/// unmapped `GuardPage` segments. Base writes flow strictly through the private `rw_lease(slot)`
/// returning a [`WriteLease`], and slot reuse drains every attached [`Behind`] read lease first.
pub(crate) struct TableRing {
    device: DeviceId,
    mapping: Arc<DualMapping>,
    step_desc_offset: usize,
    step_desc: StepDescLayout,
    slots: Vec<RingSlot>,
    model: TableRingModel,
}

impl TableRing {
    /// Exact mapped physical bytes of a `TableRing` with `tables_bytes`, `step_desc`,
    /// `queue_depth`, and VMM `granularity` (zero estimation).
    pub(crate) fn exact_mapped_bytes(
        tables_bytes: u64,
        step_desc_bytes: u64,
        queue_depth: usize,
        granularity: u64,
    ) -> u64 {
        let depth = (queue_depth.max(1) + 1) as u64;
        let payload = tables_bytes
            .next_multiple_of(STEP_DESC_ALIGN as u64)
            .saturating_add(step_desc_bytes)
            .max(4);
        let slot = payload.next_multiple_of(granularity.max(1));
        depth.saturating_mul(slot)
    }

    /// Reserves and maps `depth = queue_depth.max(1) + 1` guarded `DualReadOnly` slots on
    /// `device` using local VMM allocations (`CU_MEM_HANDLE_TYPE_NONE`, zero POSIX fds).
    fn open(
        device: DeviceId,
        tables_bytes: usize,
        step_desc: StepDescLayout,
        queue_depth: usize,
    ) -> Result<Self> {
        let g = DualMapping::granularity(device)?;
        let depth = queue_depth.max(1) + 1;
        let step_desc_offset = tables_bytes.next_multiple_of(STEP_DESC_ALIGN);
        let slot_payload = step_desc_offset
            .checked_add(step_desc.total_bytes())
            .ok_or_else(|| Error::Invalid("TableRing slot payload overflows".into()))?
            .max(4);
        let slot_bytes = slot_payload.next_multiple_of(g);

        let mut layout = Vec::with_capacity(2 * depth + 1);
        layout.push((g, SegmentKind::Guard));
        for _ in 0..depth {
            layout.push((slot_bytes, SegmentKind::DualReadOnly));
            layout.push((g, SegmentKind::Guard));
        }

        let mut mapping = DualMapping::reserve(device, &layout, &[])?;
        for slot in 0..depth {
            mapping.create_segment_local(Self::segment_index(slot))?;
        }

        let slots = (0..depth)
            .map(|_| RingSlot {
                read_leases: Vec::new(),
            })
            .collect();
        let mut model = TableRingModel::new(depth, MAX_HISTORY_ENTRIES);
        // Acquire initial slot 0 at generation 0 so `active_slot()` starts at 0 and `cursor`
        // points to `1 % depth` for the first `acquire_next()`.
        model.take(TableRingInput::AcquireNext);
        let _ = model.next();

        Ok(Self {
            device,
            mapping: Arc::new(mapping),
            step_desc_offset,
            step_desc,
            slots,
            model,
        })
    }

    const fn segment_index(slot: usize) -> usize {
        2 * slot + 1
    }

    fn check_slot(&self, slot: usize) -> Result<()> {
        if slot >= self.model.depth() {
            return Err(Error::Invalid(format!(
                "TableRing slot {slot} out of range (depth {})",
                self.model.depth()
            )));
        }
        Ok(())
    }

    pub(crate) fn depth(&self) -> usize {
        self.model.depth()
    }

    pub(crate) fn active_slot(&self) -> usize {
        let depth = self.model.depth();
        (self.model.cursor() + depth - 1) % depth
    }

    /// Exact physical GPU bytes mapped by this `TableRing` (zero estimation).
    pub(crate) fn mapped_bytes(&self) -> usize {
        self.mapping.mapped_bytes()
    }

    /// Hardware `ReadOnly` kernel-facing [`Lease`] for `slot` (`table_ro`).
    pub(crate) fn ro_lease(&self, slot: usize) -> Result<Lease> {
        self.check_slot(slot)?;
        Ok(self.mapping.segment_ro_lease(Self::segment_index(slot))?)
    }

    /// Base-private writable [`WriteLease`] for `slot` (`table_rw`). Never exposed outside this
    /// module.
    fn rw_lease(&self, slot: usize) -> Result<WriteLease> {
        self.check_slot(slot)?;
        Ok(self
            .mapping
            .segment_write_lease(Self::segment_index(slot))?)
    }

    /// Constructs a hardware `ReadOnly` [`Tensor`] over `slot`'s `table_ro` at byte `offset`.
    fn ro_tensor(
        &self,
        slot: usize,
        offset: usize,
        shape: &[usize],
        dtype: DType,
    ) -> Result<Tensor> {
        let elem_bytes = ops::abi::bytes(dtype)
            .filter(|&b| b > 0)
            .ok_or_else(|| Error::Invalid(format!("unsupported table dtype {dtype:?}")))?;
        let count: usize = shape.iter().product();
        let byte_len = count
            .checked_mul(elem_bytes as usize)
            .ok_or_else(|| Error::Invalid("table tensor byte length overflows".into()))?;
        let slice = self.ro_lease(slot)?.slice(offset as u64, byte_len as u64)?;
        // SAFETY: `slice` is a hardware-RO slice over `self.mapping` segment `2 * slot + 1`,
        // kept mapped by the `Arc<DualMapping>` lease inside the tensor.
        Ok(unsafe { ops::external(&slice, shape, dtype, &ops::cuda(self.device.0 as usize)) }?)
    }

    /// Records a [`Behind`] read lease on `stream` holding `slot`'s `table_ro` so `slot` cannot
    /// be overwritten until `stream` passes every launch reading it.
    pub(crate) fn record_read(&mut self, slot: usize, stream: &Stream) -> Result<()> {
        let ro = self.ro_lease(slot)?;
        let mut issued = Issued::new(stream);
        issued.hold(ro);
        let behind = issued.behind()?;
        self.attach_read_lease(slot, behind)
    }

    /// Attaches an externally recorded [`Behind`] read lease to `slot`, pruning already-completed
    /// leases and stepping [`TableRingModel`].
    pub(crate) fn attach_read_lease(&mut self, slot: usize, behind: Behind) -> Result<()> {
        self.check_slot(slot)?;
        let _ = self.poll_slot(slot)?;
        self.model.take(TableRingInput::GrantReadLease { slot });
        if let Some(TableRingOutput::Refused { rule }) = self.model.next() {
            return Err(Error::Invariant(format!(
                "TableRingModel refused GrantReadLease({slot}): {rule:?}"
            )));
        }
        self.slots[slot].read_leases.push(behind);
        Ok(())
    }

    /// Polls completed [`Behind`] leases on `slot`, returning them to [`TableRingModel`], and
    /// returns whether any reader is still in flight.
    fn poll_slot(&mut self, slot: usize) -> Result<bool> {
        self.check_slot(slot)?;
        let leases = &mut self.slots[slot].read_leases;
        let mut completed = 0usize;
        let mut remaining = Vec::with_capacity(leases.len());
        for mut behind in leases.drain(..) {
            if behind.poll()? {
                completed += 1;
            } else {
                remaining.push(behind);
            }
        }
        *leases = remaining;
        for _ in 0..completed {
            self.model.take(TableRingInput::ReturnReadLease { slot });
            let _ = self.model.next();
        }
        Ok(self.model.slot_leases(slot) > 0)
    }

    /// Returns whether `slot` still has an in-flight read lease.
    pub(crate) fn slot_busy(&mut self, slot: usize) -> Result<bool> {
        self.poll_slot(slot)
    }

    /// Waits for every [`Behind`] read lease attached to `slot` to drain before `slot`'s
    /// `table_rw` may be overwritten.
    pub(crate) fn drain_slot(&mut self, slot: usize) -> Result<()> {
        self.check_slot(slot)?;
        let leases = std::mem::take(&mut self.slots[slot].read_leases);
        for behind in leases {
            behind.wait()?;
            self.model.take(TableRingInput::ReturnReadLease { slot });
            let _ = self.model.next();
        }
        Ok(())
    }

    /// Advances host generation inside [`TableRingModel`] by one coalesced delta batch and
    /// returns the new generation.
    fn record_host_delta(&mut self) -> Result<u64> {
        self.model.take(TableRingInput::HostDelta);
        if let Some(TableRingOutput::Refused { rule }) = self.model.next() {
            return Err(Error::Invariant(format!(
                "TableRingModel refused HostDelta: {rule:?}"
            )));
        }
        Ok(self.model.host_gen())
    }

    /// Records a bounded delta-history overflow inside [`TableRingModel`] so lagging slots
    /// fall back to [`TableSync::FullRebuild`].
    fn record_host_overflow(&mut self) {
        self.model.take(TableRingInput::HostOverflow);
        let _ = self.model.next();
    }

    /// Drains the next cursor slot's [`Behind`] read leases, then asks [`TableRingModel`] to
    /// acquire it and state the exact [`TableSync`] plan.
    fn acquire_next(&mut self) -> Result<(usize, TableSync)> {
        let next = self.model.cursor();
        self.drain_slot(next)?;
        self.model.take(TableRingInput::AcquireNext);
        match self.model.next() {
            Some(TableRingOutput::Acquired { slot, sync }) => Ok((slot, sync)),
            Some(TableRingOutput::Refused { rule }) => Err(Error::Invariant(format!(
                "TableRingModel refused AcquireNext({next}) after drain: {rule:?}"
            ))),
            None => Err(Error::Invariant(
                "TableRingModel produced no output for AcquireNext".into(),
            )),
        }
    }

    /// Drains the currently active slot's [`Behind`] read leases, then asks [`TableRingModel`]
    /// to synchronize it in place without advancing the cursor.
    fn sync_active(&mut self) -> Result<(usize, TableSync)> {
        let slot = self.active_slot();
        self.drain_slot(slot)?;
        self.model.take(TableRingInput::SyncSlot { slot });
        match self.model.next() {
            Some(TableRingOutput::Acquired { slot, sync }) => Ok((slot, sync)),
            Some(TableRingOutput::Refused { rule }) => Err(Error::Invariant(format!(
                "TableRingModel refused SyncSlot({slot}) after drain: {rule:?}"
            ))),
            None => Err(Error::Invariant(
                "TableRingModel produced no output for SyncSlot".into(),
            )),
        }
    }

    fn min_synced_gen(&self) -> u64 {
        self.model.min_slot_gen()
    }

    /// Builds hardware-RO [`StepDescView`] tensors over `slot`'s `table_ro` for `(rows, tokens)`.
    fn step_desc_view(&self, slot: usize, rows: usize, tokens: usize) -> Result<StepDescView> {
        let base = self.step_desc_offset;
        let desc = &self.step_desc;
        let mut appended = Vec::with_capacity(desc.appended.len());
        for spec in &desc.appended {
            let tables = self.ro_tensor(
                slot,
                base + spec.tables,
                &[spec.layers, rows, desc.width],
                DType::U32,
            )?;
            let slots =
                self.ro_tensor(slot, base + spec.slots, &[spec.layers, tokens], DType::U32)?;
            let writable =
                self.ro_tensor(slot, base + spec.writable, &[rows, desc.width], DType::U32)?;
            appended.push(AppendedStepView {
                class: spec.class,
                tables,
                slots,
                writable,
            });
        }
        let offsets = self.ro_tensor(slot, base + desc.offsets, &[rows + 1], DType::U32)?;
        let lengths = self.ro_tensor(slot, base + desc.lengths, &[rows], DType::U32)?;
        let queries = self.ro_tensor(slot, base + desc.queries, &[rows], DType::U32)?;
        let checkpoints = self.ro_tensor(slot, base + desc.checkpoints, &[rows], DType::U32)?;
        let (pages, checkpoint_pages, token_pages) = if desc.fields > 0 {
            (
                Some(self.ro_tensor(slot, base + desc.pages, &[desc.fields, rows], DType::I64)?),
                Some(self.ro_tensor(
                    slot,
                    base + desc.checkpoint_pages,
                    &[desc.fields, rows],
                    DType::I64,
                )?),
                Some(self.ro_tensor(
                    slot,
                    base + desc.token_pages,
                    &[desc.fields, tokens],
                    DType::I64,
                )?),
            )
        } else {
            (None, None, None)
        };

        Ok(StepDescView {
            slot,
            appended,
            offsets,
            lengths,
            queries,
            pages,
            checkpoints,
            checkpoint_pages,
            token_pages,
        })
    }

    #[cfg(test)]
    fn guard_before_address(&self, slot: usize) -> u64 {
        let guard_seg = 2 * slot;
        self.mapping.kernel_address() + self.mapping.segment_offset(guard_seg).unwrap() as u64
    }

    #[cfg(test)]
    fn guard_after_address(&self, slot: usize) -> u64 {
        let guard_seg = 2 * slot + 2;
        self.mapping.kernel_address() + self.mapping.segment_offset(guard_seg).unwrap() as u64
    }
}

/// One appended class's tables on the host.
struct Appended {
    /// The class's number.
    class: u8,
    layers: usize,
    /// The alignment its pages lie at, which an entry counts in.
    align: u64,
    /// The bytes of a block, and where each layer's page lies in it.
    block: u64,
    offsets: Vec<u64>,
    /// `[layers, slots + 1, width]` row-major.
    pages: Vec<u32>,
    /// `[slots + 1, width]` row-major.
    writable: Vec<u32>,
}

/// The pages of one overwritten class's block, in the order of its layer fields.
struct Block {
    bytes: u64,
    aligns: Vec<u64>,
    offsets: Vec<u64>,
}

/// Upper bound on retained `TableRing` delta batches in host memory.
///
/// Matches [`TableRingModel`]'s `history_cap`. Capping both batch count and retained word count
/// (`history_words * 2 <= total_words`) guarantees bounded host RAM and fast lookup on every step;
/// any lagged slot that later becomes active via `advance_slot` catches up via
/// [`TableSync::FullRebuild`].
const MAX_HISTORY_ENTRIES: usize = 64;

/// Maximum capacity retained by a recycled `WordWrite` delta buffer across steps so steady-state
/// `TableRing` updates avoid per-step heap allocations without pinning huge transient admission
/// buffers indefinitely.
const MAX_RECYCLED_HISTORY_CAP: usize = 4096;

/// The device tables and [`TableRing`]: see the module documentation.
pub struct PageTables {
    slots: usize,
    width: usize,
    /// The state table's columns: the live page and a checkpoint after every block a row holds.
    columns: usize,
    appended: Vec<Appended>,
    /// The overwritten classes: each class's number, its first field, and its block: its bytes,
    /// each page's alignment and where each page lies in it.
    overwritten: Vec<(u8, usize, Block)>,
    /// `[slots + 1, columns, fields]` row-major; empty for a model of no overwritten context.
    state: Vec<u32>,
    /// `[fields]`: every layer field's alignment.
    aligns: Vec<u32>,
    /// Precomputed base word offset inside a device table slot for each logical table:
    /// `0..appended` (appended page tables), `appended..2*appended` (writable bits), and
    /// `2*appended` (state table). Constant for the lifetime of `PageTables`.
    table_word_offsets: Vec<usize>,
    /// Hardware write-protected `TableRing` (`None` for meta tables or `write_protection = "off"`).
    ring: Option<TableRing>,
    /// Unprotected linear device storage when `write_protection = "off"` (disables table
    /// dual-mapping while preserving all host mirror invariants).
    linear: Option<Arc<Storage>>,
    /// Where writes to device tables are staged (`None` for meta tables).
    staging: Option<Staging>,
    /// Bounded delta log `(generation, deduped WordWrites)` kept only for recent generations still
    /// needed by lagging `TableRing` slots (window governed by [`TableRingModel`]).
    history: VecDeque<(u64, Vec<WordWrite>)>,
    /// Total `WordWrite` count currently retained across `history`.
    history_words: usize,
    /// Reusable validated-write staging buffer for [`Self::apply_host`].
    scratch_writes: Vec<(usize, usize, u32)>,
    /// Reusable coalesced update buffer for linear writes and multi-generation slot catch-up.
    scratch_updates: Vec<WordWrite>,
    /// Reusable contiguous word payload buffer for contiguous copies and snapshot fallbacks.
    scratch_words: Vec<u32>,
    /// Recycled `Vec<WordWrite>` popped from `history` during [`Self::prune_history`].
    recycled_history: Option<Vec<WordWrite>>,
}

impl PageTables {
    /// The logical bytes of the page tables of `layout` for `slots` request slots and rows of
    /// `width` blocks.
    pub(crate) fn bytes(layout: &CacheLayout, slots: u32, width: u32) -> u64 {
        let rows = u64::from(slots) + 1;
        let width = u64::from(width);
        let appended: u64 = layout
            .appended()
            .map(|(_, appended)| (u64::from(appended.layers) + 1) * rows * width)
            .sum();
        let fields = layout.fields.len() as u64;

        4 * (appended + rows * fields * (width + 1) + fields)
    }

    /// Exact physical bytes mapped by the `TableRing` (`depth = queue_depth.max(1) + 1`) at VMM
    /// `granularity` (zero estimation).
    pub(crate) fn ring_bytes(
        layout: &CacheLayout,
        slots: u32,
        width: u32,
        step_desc: StepDescShape,
        queue_depth: usize,
        granularity: u64,
    ) -> u64 {
        let tables_bytes = Self::bytes(layout, slots, width);
        let desc_bytes = StepDescLayout::new(layout, width, step_desc)
            .map_or(0, |desc| desc.total_bytes() as u64);
        TableRing::exact_mapped_bytes(tables_bytes, desc_bytes, queue_depth, granularity)
    }

    /// The tables of `layout` for `slots` request slots and rows of `width` blocks, on the host
    /// alone: no entry names a page.
    pub(crate) fn meta(layout: &CacheLayout, slots: u32, width: u32) -> Result<Self> {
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
        let mut table_word_offsets = vec![0_usize; 2 * count + 1];
        for index in 0..count {
            let pages_at = pages_offset(&appended, slots, width, index);
            let writable_at = pages_at + appended[index].layers * rows * width * 4;
            table_word_offsets[index] = pages_at / 4;
            table_word_offsets[count + index] = writable_at / 4;
        }
        table_word_offsets[2 * count] = pages_offset(&appended, slots, width, count) / 4;

        Ok(Self {
            slots,
            width,
            columns: width + 1,
            appended,
            overwritten,
            state: vec![NO_PAGE; rows * fields * (width + 1)],
            aligns,
            table_word_offsets,
            ring: None,
            linear: None,
            staging: None,
            history: VecDeque::new(),
            history_words: 0,
            scratch_writes: Vec::new(),
            scratch_updates: Vec::new(),
            scratch_words: Vec::new(),
            recycled_history: None,
        })
    }

    /// Opens device tables backed by a hardware write-protected [`TableRing`] with default
    /// `queue_depth` ([`DEFAULT_QUEUE_DEPTH`], depth 3) and no per-step `StepDesc` reservation.
    #[cfg(test)]
    pub(crate) fn open(
        layout: &CacheLayout,
        (slots, width): (u32, u32),
        (device, stream): (DeviceId, &Stream),
        staging: usize,
    ) -> Result<Self> {
        Self::open_ring(
            layout,
            (slots, width),
            StepDescShape::default(),
            DEFAULT_QUEUE_DEPTH,
            (device, stream),
            staging,
        )
    }

    /// Opens device tables backed by a hardware write-protected [`TableRing`] of depth
    /// `queue_depth.max(1) + 1`, optionally carrying merged per-step [`StepDescShape`] buffers,
    /// initialized on `stream` (synchronized before returning) and staged in `staging` bytes.
    pub(crate) fn open_ring(
        layout: &CacheLayout,
        (slots, width): (u32, u32),
        step_desc: StepDescShape,
        queue_depth: usize,
        (device, stream): (DeviceId, &Stream),
        staging: usize,
    ) -> Result<Self> {
        let mut tables = Self::meta(layout, slots, width)?;
        let tables_bytes = Self::bytes(layout, slots, width) as usize;
        let desc_layout = StepDescLayout::new(layout, width, step_desc)?;
        let ring = TableRing::open(device, tables_bytes, desc_layout, queue_depth)?;

        // Initialize every slot in `TableRing` via its base-private `WriteLease` (`table_rw`) so
        // every slot starts coherent at generation 0 before serving begins.
        let mut issued = Issued::new(stream);
        for slot in 0..ring.depth() {
            let rw = ring.rw_lease(slot)?;
            let whole = rw.slice(0, tables_bytes as u64)?;
            issued.join(platform::write_fill_u32(&whole, NO_PAGE, stream)?)?;
            for index in 0..tables.appended.len() {
                let offset = tables.writable_offset(index);
                let bits = bytemuck::cast_slice::<u32, u8>(&tables.appended[index].writable);
                let to = whole.slice(offset as u64, bits.len() as u64)?;
                issued.join(platform::write_copy_from_host(&to, bits, stream)?)?;
            }
            if !tables.aligns.is_empty() {
                let aligns = bytemuck::cast_slice::<u32, u8>(&tables.aligns);
                let to = whole.slice(tables.aligns_offset() as u64, aligns.len() as u64)?;
                issued.join(platform::write_copy_from_host(&to, aligns, stream)?)?;
            }
            let desc_bytes = ring.step_desc.total_bytes();
            if desc_bytes > 0 {
                let desc_rw = rw.slice(ring.step_desc_offset as u64, desc_bytes as u64)?;
                issued.join(platform::write_fill_u8(&desc_rw, 0, stream)?)?;
            }
        }
        issued.wait()?;

        tables.ring = Some(ring);
        // Allocated before the tables serve: a page-locked allocation while collectives run on
        // the device can deadlock with them (`runner::step::readback`).
        tables.staging = Some(Staging::new(device, staging)?);
        Ok(tables)
    }

    /// Opens device tables backed by plain linear read-write storage (disabling `DualMapping` /
    /// `TableRing` for `write_protection = "off"` while keeping the exact same host mirror and
    /// stream-ordered `Staging` writes).
    pub(crate) fn open_linear(
        layout: &CacheLayout,
        (slots, width): (u32, u32),
        (device, stream): (DeviceId, &Stream),
        staging: usize,
    ) -> Result<Self> {
        let mut tables = Self::meta(layout, slots, width)?;
        let tables_bytes = Self::bytes(layout, slots, width) as usize;
        let storage = Storage::linear(device, tables_bytes.max(4))?;

        let mut issued = Issued::new(stream);
        let whole = storage.lease().slice(0, tables_bytes as u64)?;
        issued.join(platform::fill_u32(&whole, NO_PAGE, stream)?)?;
        for index in 0..tables.appended.len() {
            let offset = tables.writable_offset(index);
            let bits = bytemuck::cast_slice::<u32, u8>(&tables.appended[index].writable);
            let to = whole.slice(offset as u64, bits.len() as u64)?;
            issued.join(platform::copy_from_host(&to, bits, stream)?)?;
        }
        if !tables.aligns.is_empty() {
            let aligns = bytemuck::cast_slice::<u32, u8>(&tables.aligns);
            let to = whole.slice(tables.aligns_offset() as u64, aligns.len() as u64)?;
            issued.join(platform::copy_from_host(&to, aligns, stream)?)?;
        }
        issued.wait()?;

        tables.linear = Some(storage);
        tables.staging = Some(Staging::new(device, staging)?);
        Ok(tables)
    }

    /// Whether device tables are backed by hardware-RO `DualMapping` `TableRing`.
    pub fn is_dual_protected(&self) -> bool {
        self.ring.is_some()
    }

    /// Number of slots in the underlying `TableRing` (`0` for meta or unprotected linear tables).
    pub fn ring_depth(&self) -> usize {
        self.ring.as_ref().map_or(0, TableRing::depth)
    }

    /// Currently active `TableRing` slot (`0` for meta or unprotected linear tables).
    pub fn active_slot(&self) -> usize {
        self.ring.as_ref().map_or(0, TableRing::active_slot)
    }

    /// Exact physical GPU bytes mapped by the underlying table backing (`0` for meta tables).
    pub fn mapped_bytes(&self) -> usize {
        if let Some(ring) = &self.ring {
            ring.mapped_bytes()
        } else if let Some(linear) = &self.linear {
            linear.bytes()
        } else {
            0
        }
    }

    /// The byte offset of appended class `index`'s page table in a slot.
    fn pages_offset(&self, index: usize) -> usize {
        pages_offset(&self.appended, self.slots, self.width, index)
    }

    /// The byte offset of appended class `index`'s writable bits in a slot.
    fn writable_offset(&self, index: usize) -> usize {
        let rows = self.slots + 1;
        self.pages_offset(index) + self.appended[index].layers * rows * self.width * 4
    }

    /// The byte offset of the state table in a slot.
    fn state_offset(&self) -> usize {
        self.pages_offset(self.appended.len())
    }

    /// The byte offset of the alignments in a slot.
    fn aligns_offset(&self) -> usize {
        self.state_offset() + self.state.len() * 4
    }

    /// Total 32-bit words of the host `PageTables` mirror.
    fn total_words(&self) -> usize {
        (self.aligns_offset() + self.aligns.len() * 4) / 4
    }

    /// Flattens the full host mirror into `out` (reusing its allocation) for snapshot fallback.
    fn fill_host_snapshot_words(&self, out: &mut Vec<u32>) {
        out.clear();
        let needed = self.total_words();
        if out.capacity() < needed {
            out.reserve(needed - out.len());
        }
        for appended in &self.appended {
            out.extend_from_slice(&appended.pages);
            out.extend_from_slice(&appended.writable);
        }
        out.extend_from_slice(&self.state);
        out.extend_from_slice(&self.aligns);
    }

    /// Full host mirror flattened into one contiguous `[total_words]` slice for test assertions.
    #[cfg(test)]
    fn host_snapshot_words(&self) -> Vec<u32> {
        let mut out = Vec::with_capacity(self.total_words());
        self.fill_host_snapshot_words(&mut out);
        out
    }

    /// The tensor of `shape` U32 at `offset` of `slot`'s `table_ro` (or linear storage when
    /// `write_protection = "off"`), or a meta tensor.
    fn slot_tensor(&self, slot: usize, offset: usize, shape: &[usize]) -> Result<Tensor> {
        if let Some(ring) = &self.ring {
            ring.ro_tensor(slot, offset, shape, DType::U32)
        } else if let Some(linear) = &self.linear {
            // SAFETY: `linear` owns this storage for as long as the tensor's lease lives.
            unsafe { linear.external(offset, shape, DType::U32) }
        } else {
            // Non-null aligned meta address so planning walks satisfy native `hlse_plan` checks.
            Ok(ops::meta_at(
                ops::allocator::ALIGNMENT + offset as u64,
                shape,
                DType::U32,
            )?)
        }
    }

    /// The index of appended class `class` among the appended classes.
    fn appended_index(&self, class: u8) -> Result<usize> {
        self.appended
            .iter()
            .position(|appended| appended.class == class)
            .ok_or_else(|| Error::Invalid(format!("class {class} is no appended class")))
    }

    /// Appended class `class`'s hardware-RO page table in the active slot,
    /// `[layers, slots + 1, width]` U32.
    pub(crate) fn pages(&self, class: u8) -> Result<Tensor> {
        self.slot_pages(self.active_slot(), class)
    }

    /// Appended class `class`'s hardware-RO page table in explicit `TableRing` `slot`.
    pub(crate) fn slot_pages(&self, slot: usize, class: u8) -> Result<Tensor> {
        let index = self.appended_index(class)?;
        let shape = [self.appended[index].layers, self.slots + 1, self.width];
        self.slot_tensor(slot, self.pages_offset(index), &shape)
    }

    /// Appended class `class`'s hardware-RO writable bits in the active slot, `[slots + 1, width]`
    /// U32.
    pub(crate) fn writable(&self, class: u8) -> Result<Tensor> {
        self.slot_writable(self.active_slot(), class)
    }

    /// Appended class `class`'s hardware-RO writable bits in explicit `TableRing` `slot`.
    pub(crate) fn slot_writable(&self, slot: usize, class: u8) -> Result<Tensor> {
        let index = self.appended_index(class)?;
        self.slot_tensor(
            slot,
            self.writable_offset(index),
            &[self.slots + 1, self.width],
        )
    }

    /// The hardware-RO state table, `[slots + 1, columns, fields]` U32, and the alignments,
    /// `[fields]` U32, in the active slot; `None` for a model of no overwritten context.
    pub(crate) fn state(&self) -> Result<Option<(Tensor, Tensor)>> {
        self.slot_state(self.active_slot())
    }

    /// The hardware-RO state table and alignments in explicit `TableRing` `slot`.
    pub(crate) fn slot_state(&self, slot: usize) -> Result<Option<(Tensor, Tensor)>> {
        if self.aligns.is_empty() {
            return Ok(None);
        }
        let fields = self.aligns.len();
        let table = self.slot_tensor(
            slot,
            self.state_offset(),
            &[self.slots + 1, self.columns, fields],
        )?;
        let aligns = self.slot_tensor(slot, self.aligns_offset(), &[fields])?;
        Ok(Some((table, aligns)))
    }

    /// Appended class `class`'s page table on the host, `[layers, slots + 1, width]` row-major.
    #[cfg(test)]
    pub(crate) fn host_pages(&self, class: u8) -> &[u32] {
        &self.appended[self.appended_index(class).unwrap()].pages
    }

    /// The state table on the host, `[slots + 1, columns, fields]` row-major.
    #[cfg(test)]
    pub(crate) fn host_state(&self) -> &[u32] {
        &self.state
    }

    /// The page index slot `slot`'s live state of layer field `field` lies at (column 0 of the
    /// state table), in units of the field's alignment; `None` while the slot holds no live page
    /// of it.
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

    /// The row request slot `slot` owns.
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

    /// Records a [`Behind`] read lease on `stream` for `slot`'s `table_ro` so `slot` is not
    /// reused until `stream` passes every kernel reading it.
    pub fn record_read(&mut self, slot: usize, stream: &Stream) -> Result<()> {
        let ring = self
            .ring
            .as_mut()
            .ok_or(Error::State("meta PageTables hold no TableRing"))?;
        ring.record_read(slot, stream)
    }

    /// Attaches an externally created [`Behind`] read lease to `slot`.
    pub fn attach_read_lease(&mut self, slot: usize, behind: Behind) -> Result<()> {
        let ring = self
            .ring
            .as_mut()
            .ok_or(Error::State("meta PageTables hold no TableRing"))?;
        ring.attach_read_lease(slot, behind)
    }

    /// Returns whether `slot` still has an in-flight read lease.
    pub fn slot_busy(&mut self, slot: usize) -> Result<bool> {
        let ring = self
            .ring
            .as_mut()
            .ok_or(Error::State("meta PageTables hold no TableRing"))?;
        ring.slot_busy(slot)
    }

    /// Drains every [`Behind`] read lease on `slot`.
    pub fn drain_slot(&mut self, slot: usize) -> Result<()> {
        let ring = self
            .ring
            .as_mut()
            .ok_or(Error::State("meta PageTables hold no TableRing"))?;
        ring.drain_slot(slot)
    }

    /// Advances to the next [`TableRing`] slot (draining its [`Behind`] read leases), optionally
    /// applies `changes` to the host tables, and executes the exact [`TableSync`] plan emitted by
    /// [`TableRingModel`] on `stream`.
    pub fn advance_slot(&mut self, changes: &[Change], stream: &Stream) -> Result<usize> {
        if self.ring.is_none() {
            return Err(Error::State("meta PageTables hold no TableRing"));
        }
        let mut updates = self.recycled_history.take().unwrap_or_default();
        self.apply_host(changes, true, &mut updates)?;
        if !updates.is_empty() {
            coalesce_writes(&mut updates);
            let generation = self
                .ring
                .as_mut()
                .ok_or(Error::State("meta PageTables hold no TableRing"))?
                .record_host_delta()?;
            self.record_history(generation, updates);
        } else {
            self.recycle_history_buf(updates);
        }
        let (slot, sync) = self
            .ring
            .as_mut()
            .ok_or(Error::State("meta PageTables hold no TableRing"))?
            .acquire_next()?;
        self.execute_slot_sync(slot, sync, stream)?;
        Ok(slot)
    }

    /// Stages all 10 merged [`StepDescData`] fields into the active [`TableRing`] slot's
    /// base-private `table_rw` in one stream-ordered copy (draining any read leases on the active
    /// slot first) and returns hardware-RO [`StepDescView`] tensor views over `table_ro`.
    pub fn stage_step(&mut self, data: &StepDescData<'_>, stream: &Stream) -> Result<StepDescView> {
        let (ring, staging) = match (self.ring.as_mut(), self.staging.as_mut()) {
            (Some(ring), Some(staging)) => (ring, staging),
            _ => {
                return Err(Error::State(
                    "meta PageTables hold no TableRing for staging StepDesc",
                ));
            }
        };
        let slot = ring.active_slot();
        ring.drain_slot(slot)?;
        let packed = ring.step_desc.pack(data)?;
        let rw = ring.rw_lease(slot)?;
        staging.copy_bytes(&rw, ring.step_desc_offset as u64, &packed, stream)?;
        ring.step_desc_view(slot, data.rows, data.tokens)
    }

    /// Writes `changes` into the tables: each change of an appended class sets the entry of its
    /// block in every layer's table to its page's index (or [`NO_PAGE`]) and the block's writable
    /// bit, each change of an overwritten class sets the column of its position of every field of
    /// the class. Every change is checked first, and nothing changes when one is refused.
    pub(crate) fn apply(&mut self, changes: &[Change], stream: Option<&Stream>) -> Result<()> {
        let device_present = self.ring.is_some() || self.linear.is_some();
        if device_present != stream.is_some() {
            return Err(Error::Invalid(
                "device tables are written on a stream exactly when they are on a device".into(),
            ));
        }
        if !device_present {
            let mut empty = Vec::new();
            self.apply_host(changes, false, &mut empty)?;
            return Ok(());
        }
        if self.ring.is_some() {
            let mut updates = self.recycled_history.take().unwrap_or_default();
            self.apply_host(changes, true, &mut updates)?;
            if updates.is_empty() {
                self.recycle_history_buf(updates);
                return Ok(());
            }
            coalesce_writes(&mut updates);
            let generation = self
                .ring
                .as_mut()
                .ok_or(Error::State("meta PageTables hold no TableRing"))?
                .record_host_delta()?;
            self.record_history(generation, updates);
            if let Some(stream) = stream {
                let (slot, sync) = self
                    .ring
                    .as_mut()
                    .ok_or(Error::State("meta PageTables hold no TableRing"))?
                    .sync_active()?;
                self.execute_slot_sync(slot, sync, stream)?;
            }
            return Ok(());
        }

        let mut updates = std::mem::take(&mut self.scratch_updates);
        let apply_result = self.apply_host(changes, true, &mut updates);
        if let Err(error) = apply_result {
            self.scratch_updates = updates;
            return Err(error);
        }
        if updates.is_empty() {
            self.scratch_updates = updates;
            return Ok(());
        }
        coalesce_writes(&mut updates);
        let write_result = if let (Some(stream), Some(linear), Some(staging)) =
            (stream, &self.linear, &mut self.staging)
        {
            let dst = linear.lease();
            let first = updates[0].offset;
            let last = updates[updates.len() - 1].offset;
            // Small contiguous runs (<= 256 words) stay on zero-copy `scatter_linear` to avoid a
            // Compute <-> Copy Engine handoff on the compute stream.
            let contiguous = updates.len() > 256 && (last - first) as usize + 1 == updates.len();
            if contiguous {
                self.scratch_words.clear();
                self.scratch_words
                    .extend(updates.iter().map(|write| write.value));
                staging.copy_bytes_linear(
                    &dst,
                    u64::from(first) * 4,
                    bytemuck::cast_slice(&self.scratch_words),
                    stream,
                )
            } else {
                let limit = staging.capacity() / std::mem::size_of::<WordWrite>();
                let mut res = Ok(());
                for chunk in updates.chunks(limit) {
                    res = staging.scatter_linear(&dst, chunk, stream);
                    if res.is_err() {
                        break;
                    }
                }
                res
            }
        } else {
            Ok(())
        };
        self.scratch_updates = updates;
        write_result
    }

    /// Validates and applies `changes` to the host tables, filling `updates` with raw
    /// `(word_offset, value)` writes when `collect_updates` is true without per-step allocations.
    fn apply_host(
        &mut self,
        changes: &[Change],
        collect_updates: bool,
        updates: &mut Vec<WordWrite>,
    ) -> Result<()> {
        updates.clear();
        self.scratch_writes.clear();
        // Every write as `(table, word, value)`: table `i < appended` its page table, `appended +
        // i` its writable bits, `2 · appended` the state table.
        let count = self.appended.len();
        let rows = self.slots + 1;
        let width = self.width;
        let columns = self.columns;
        let fields = self.aligns.len();
        for change in changes {
            let refusal = |reason: String| {
                Error::Invalid(format!(
                    "the change of position {} of class {} of request slot {} is refused: \
                     {reason}",
                    change.position, change.class, change.slot
                ))
            };
            let row = self
                .row(change.slot)
                .map_err(|error| refusal(error.to_string()))?;
            let position = change.position as usize;

            if let Ok(index) = self.appended_index(change.class) {
                let appended = &self.appended[index];
                if position >= width {
                    return Err(refusal(format!("a row holds {width} blocks")));
                }
                push_validated_entries(
                    change.pages.as_deref(),
                    (appended.block, &appended.offsets),
                    |_| appended.align,
                    &mut self.scratch_writes,
                    |layer, entry| (index, (layer * rows + row) * width + position, entry),
                )
                .map_err(refusal)?;
                let writable = u32::from(change.pages.is_some() && change.writable);
                self.scratch_writes
                    .push((count + index, row * width + position, writable));
                continue;
            }

            let Some((_, first, block)) = self
                .overwritten
                .iter()
                .find(|(class, ..)| *class == change.class)
            else {
                return Err(refusal("the arena holds no such class".to_owned()));
            };
            if position >= columns {
                return Err(refusal(format!("a state row holds {columns} columns")));
            }
            // Column 0 holds the slot's live recurrent state; columns `>= 1` in the device state
            // table are read exclusively by `prepare_inputs` to pick a writable checkpoint target
            // for recurrent kernels, while host-side checkpoint restores (`BeforeReplay`) read
            // `BlockTables::own`. Clearing non-writable checkpoint columns (pinned prefix
            // checkpoints or committed checkpoints relocated to hardware-RO `ImmutableArena`) to
            // `NO_PAGE` prevents kernels from ever writing to a read-only checkpoint page.
            let state_pages = if position > 0 && !change.writable {
                None
            } else {
                change.pages.as_deref()
            };
            push_validated_entries(
                state_pages,
                (block.bytes, &block.offsets),
                |field| block.aligns[field],
                &mut self.scratch_writes,
                |field, entry| {
                    (
                        2 * count,
                        (row * columns + position) * fields + first + field,
                        entry,
                    )
                },
            )
            .map_err(refusal)?;
        }

        if collect_updates && updates.capacity() < self.scratch_writes.len() {
            updates.reserve(self.scratch_writes.len() - updates.len());
        }
        for &(table, word, value) in &self.scratch_writes {
            let host = match table {
                index if index < count => &mut self.appended[index].pages,
                index if index < 2 * count => &mut self.appended[index - count].writable,
                _ => &mut self.state,
            };
            host[word] = value;
            if collect_updates {
                let offset =
                    u32::try_from(self.table_word_offsets[table] + word).map_err(|_| {
                        Error::Invalid(
                            "device table word offset exceeds 32-bit scatter range".into(),
                        )
                    })?;
                updates.push(WordWrite { offset, value });
            }
        }
        Ok(())
    }

    /// Retains one bounded-capacity `Vec<WordWrite>` for reuse by the next `apply` call.
    fn recycle_history_buf(&mut self, mut buf: Vec<WordWrite>) {
        if buf.capacity() == 0 || buf.capacity() > MAX_RECYCLED_HISTORY_CAP {
            return;
        }
        buf.clear();
        if self
            .recycled_history
            .as_ref()
            .is_none_or(|held| buf.capacity() > held.capacity())
        {
            self.recycled_history = Some(buf);
        }
    }

    /// Appends one coalesced generation delta batch to `self.history`.
    fn record_history(&mut self, generation: u64, updates: Vec<WordWrite>) {
        self.history_words = self.history_words.saturating_add(updates.len());
        self.history.push_back((generation, updates));
    }

    /// Prunes delta history entries that every `TableRing` slot has already synchronized
    /// (`entry_gen <= min_gen`) OR that exceed [`MAX_HISTORY_ENTRIES`] or half the full table size
    /// (`history_words * 2 > total_words`). When word-budget pruning drops entries still needed by
    /// a lagging slot, notifies [`TableRingModel`] via [`TableRingInput::HostOverflow`] so the
    /// lagging slot rebuilds cleanly from a full host snapshot.
    fn prune_history(&mut self, min_gen: u64, total_words: usize) {
        let mut word_overflow = false;
        while let Some(&(entry_gen, _)) = self.history.front() {
            let retired = entry_gen <= min_gen;
            let over_entries = self.history.len() > MAX_HISTORY_ENTRIES;
            let over_words = self.history_words.saturating_mul(2) > total_words;
            if !retired && !over_entries && !over_words {
                break;
            }
            if over_words && !retired && !over_entries {
                word_overflow = true;
            }
            if let Some((_, batch)) = self.history.pop_front() {
                self.history_words = self.history_words.saturating_sub(batch.len());
                self.recycle_history_buf(batch);
            }
        }
        if word_overflow {
            while let Some((_, batch)) = self.history.pop_front() {
                self.history_words = self.history_words.saturating_sub(batch.len());
                self.recycle_history_buf(batch);
            }
            if let Some(ring) = self.ring.as_mut() {
                ring.record_host_overflow();
            }
        }
    }

    /// Executes the exact [`TableSync`] command emitted by [`TableRingModel`] for `slot` through
    /// its base-private `table_rw` [`WriteLease`], then prunes retired or excess history entries.
    fn execute_slot_sync(&mut self, slot: usize, sync: TableSync, stream: &Stream) -> Result<()> {
        let total_words = self.total_words();
        let (use_snapshot, single_entry_index) = match sync {
            TableSync::UpToDate => (false, None),
            TableSync::FullRebuild { .. } => (true, None),
            TableSync::ReplayDelta { from_gen, .. } => {
                let start = self
                    .history
                    .partition_point(|&(entry_gen, _)| entry_gen <= from_gen);
                let pending = self.history.len().saturating_sub(start);
                if pending == 0 {
                    // Window matched `from_gen` with zero delta words.
                    (false, None)
                } else if pending == 1 {
                    // Steady-state single-generation update: borrow the already-sorted and
                    // deduplicated history entry in place with zero copy or allocation.
                    let snap = self.history[start].1.len() * 2 > total_words;
                    (snap, (!snap).then_some(start))
                } else {
                    self.scratch_updates.clear();
                    for (_, batch) in self.history.range(start..) {
                        self.scratch_updates.extend_from_slice(batch);
                    }
                    coalesce_writes(&mut self.scratch_updates);
                    (self.scratch_updates.len() * 2 > total_words, None)
                }
            }
        };

        if use_snapshot {
            let mut snapshot = std::mem::take(&mut self.scratch_words);
            self.fill_host_snapshot_words(&mut snapshot);
            self.scratch_words = snapshot;
        }

        if sync != TableSync::UpToDate {
            let (ring, staging) = match (self.ring.as_mut(), self.staging.as_mut()) {
                (Some(ring), Some(staging)) => (ring, staging),
                _ => {
                    return Err(Error::State("meta PageTables hold no TableRing"));
                }
            };
            let table_rw = ring.rw_lease(slot)?;

            if use_snapshot {
                staging.copy_contiguous(&table_rw, 0, &self.scratch_words, stream)?;
            } else {
                let updates: &[WordWrite] = match single_entry_index {
                    Some(idx) => &self.history[idx].1,
                    None => &self.scratch_updates,
                };
                if !updates.is_empty() {
                    let first = updates[0].offset;
                    let last = updates[updates.len() - 1].offset;
                    // Small contiguous runs (<= 256 words) stay on zero-copy `scatter` so they
                    // avoid a Compute <-> Copy Engine H2D handoff on the compute stream.
                    let contiguous =
                        updates.len() > 256 && (last - first) as usize + 1 == updates.len();
                    if contiguous {
                        self.scratch_words.clear();
                        self.scratch_words
                            .extend(updates.iter().map(|write| write.value));
                        staging.copy_contiguous(
                            &table_rw,
                            u64::from(first) * 4,
                            &self.scratch_words,
                            stream,
                        )?;
                    } else {
                        let limit = staging.capacity() / std::mem::size_of::<WordWrite>();
                        for chunk in updates.chunks(limit) {
                            staging.scatter(&table_rw, chunk, stream)?;
                        }
                    }
                }
            }
        }

        let min_gen = self.ring.as_ref().map_or(0, TableRing::min_synced_gen);
        self.prune_history(min_gen, total_words);
        Ok(())
    }
}

/// Stable-sorts `writes` by `offset` and deduplicates in place, retaining the latest write for any
/// duplicate word offset so parallel GPU scatter stores never race on the same word.
fn coalesce_writes(writes: &mut Vec<WordWrite>) {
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

/// The byte offset of appended class `index`'s page table in the device storage of tables of
/// `appended` classes over `slots` slots and rows of `width` blocks; `appended.len()` gives the
/// state table's.
fn pages_offset(appended: &[Appended], slots: usize, width: usize, index: usize) -> usize {
    let rows = slots + 1;
    appended[..index]
        .iter()
        .map(|appended| (appended.layers + 1) * rows * width * 4)
        .sum()
}

/// Validates the pages of one block (`pages` as the buffer pool placed it: one range of `bytes`,
/// page `i` at `offsets[i]` in it and at alignment `align(i)`; [`NO_PAGE`] each for no block) and
/// appends each entry directly into `out` via `make_write(index, entry)` without allocating.
fn push_validated_entries(
    pages: Option<&[Page]>,
    (bytes, offsets): (u64, &[u64]),
    align: impl Fn(usize) -> u64,
    out: &mut Vec<(usize, usize, u32)>,
    mut make_write: impl FnMut(usize, u32) -> (usize, usize, u32),
) -> std::result::Result<(), String> {
    let Some(pages) = pages else {
        for index in 0..offsets.len() {
            out.push(make_write(index, NO_PAGE));
        }
        return Ok(());
    };
    let [block] = pages else {
        return Err(format!("{} pages for a block of one", pages.len()));
    };
    if block.bytes != bytes {
        return Err(format!(
            "a block of {} bytes for a class of {bytes}",
            block.bytes
        ));
    }

    for (index, &offset) in offsets.iter().enumerate() {
        let align = align(index);
        let at = block.offset + offset;
        let entry = at / align.max(1);
        match u32::try_from(entry) {
            Ok(entry) if at.is_multiple_of(align) && entry != NO_PAGE => {
                out.push(make_write(index, entry));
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::context::{ContextLayout, StateField};
    use crate::memory::pool::layout::Class;

    /// A model of two attention layers of one 64-wide head and one recurrent layer of a
    /// convolution window, in blocks of 16 positions: class 0 its keys and values, a block of two
    /// pages of 4 KiB aligned at 4 KiB, class 1 its state, a block of one page of 512 bytes.
    fn layout() -> CacheLayout {
        let field = |name: &str, dims: &[usize]| StateField {
            name: name.to_owned(),
            dtype: DType::BF16,
            dims: dims.to_vec(),
        };
        let keys = vec![field("keys", &[1, 64]), field("values", &[1, 64])];
        let contexts = [
            ContextLayout::appended_planes("kv", (0, 0), 2, keys),
            ContextLayout::overwritten("conv", 0, vec![vec![field("window", &[2, 128])]]),
        ];
        CacheLayout::new(&contexts, 16, DType::BF16).unwrap()
    }

    fn page(offset: u64, bytes: u64) -> Page {
        Page {
            arena: 0,
            offset,
            bytes,
        }
    }

    /// A placed block names its layers' page indices in their tables and is writable there; a
    /// state block names its live column; a change to no entry clears both.
    #[test]
    fn a_change_states_each_layer_s_page_index_and_the_block_s_writable_bit() {
        let layout = layout();
        let mut tables = PageTables::meta(&layout, 2, 3).unwrap();
        let change = |class, position, pages: Option<Vec<Page>>| Change {
            imported: false,
            slot: 2,
            class,
            position,
            writable: pages.is_some(),
            pages,
            reset: false,
        };

        tables
            .apply(
                &[
                    change(0, 1, Some(vec![page(8 << 10, 8192)])),
                    change(1, 0, Some(vec![page(1536, 512)])),
                ],
                None,
            )
            .unwrap();
        let pages = tables.host_pages(0);
        // Layer `l`, row of slot 2 (row 1) of three rows, block 1: the block's first page and
        // the page after it.
        assert_eq!((pages[3 + 1], pages[9 + 3 + 1]), (2, 3));
        assert_eq!(tables.appended[0].writable[3 + 1], 1);
        // Slot 2's row of one field of four columns, its live column.
        assert_eq!(tables.host_state()[4], 3);

        tables.apply(&[change(0, 1, None)], None).unwrap();
        assert_eq!(tables.host_pages(0)[3 + 1], NO_PAGE);
        assert_eq!(tables.appended[0].writable[3 + 1], 0);
    }

    /// A block off its alignment, a block of other bytes than its class's, a block stated as
    /// several pages and a position past a row are refused, and nothing changes.
    #[test]
    fn a_change_the_tables_cannot_address_changes_nothing() {
        let mut tables = PageTables::meta(&layout(), 2, 3).unwrap();
        let change = |position, pages| Change {
            imported: false,
            slot: 1,
            class: 0,
            position,
            pages: Some(pages),
            reset: false,
            writable: true,
        };

        let misaligned = change(0, vec![page(512, 8192)]);
        let short = change(0, vec![page(0, 4096)]);
        let split = change(0, vec![page(0, 4096), page(4096, 4096)]);
        let past = change(3, vec![page(0, 8192)]);
        for refused in [misaligned, short, split, past] {
            assert!(tables.apply(&[refused], None).is_err());
        }
        assert!(tables.host_pages(0).iter().all(|&entry| entry == NO_PAGE));
    }

    #[test]
    fn coalesce_writes_keeps_last_value_per_offset_in_sorted_order() {
        let mut writes = vec![
            WordWrite {
                offset: 10,
                value: 1,
            },
            WordWrite {
                offset: 3,
                value: 2,
            },
            WordWrite {
                offset: 10,
                value: 99,
            },
            WordWrite {
                offset: 7,
                value: 5,
            },
            WordWrite {
                offset: 3,
                value: 42,
            },
        ];
        coalesce_writes(&mut writes);
        assert_eq!(
            writes,
            vec![
                WordWrite {
                    offset: 3,
                    value: 42
                },
                WordWrite {
                    offset: 7,
                    value: 5
                },
                WordWrite {
                    offset: 10,
                    value: 99
                },
            ]
        );
    }

    #[test]
    fn step_desc_layout_aligns_and_packs_all_ten_fields() {
        let layout = layout();
        let shape = StepDescShape {
            max_rows: 4,
            max_tokens: 16,
        };
        let desc = StepDescLayout::new(&layout, 3, shape).unwrap();
        assert_eq!(desc.appended.len(), 1);
        assert!(desc.total_bytes() > 0);
        assert_eq!(desc.total_bytes() % STEP_DESC_ALIGN, 0);
        for off in [
            desc.appended[0].tables,
            desc.appended[0].slots,
            desc.appended[0].writable,
            desc.offsets,
            desc.lengths,
            desc.queries,
            desc.checkpoints,
            desc.pages,
            desc.checkpoint_pages,
            desc.token_pages,
        ] {
            assert_eq!(off % STEP_DESC_ALIGN, 0);
        }

        let app_data = [AppendedStepData {
            class: 0,
            tables: &[10, 11, 12, 13, 14, 15, 20, 21, 22, 23, 24, 25], // [2, 2, 3]
            slots: &[1, 2, 3, 4, 5, 6, 7, 8],                          // [2, 4]
            writable: &[1, 0, 1, 0, 1, 0],                             // [2, 3]
        }];
        let data = StepDescData {
            rows: 2,
            tokens: 4,
            appended: &app_data,
            offsets: &[0, 2, 4],
            lengths: &[10, 20],
            queries: &[2, 2],
            pages: &[1024, 2048],
            checkpoints: &[16, 0],
            checkpoint_pages: &[4096, 8192],
            token_pages: &[512, 1024, 1536, 2048],
        };
        let packed = desc.pack(&data).unwrap();
        assert_eq!(packed.len(), desc.total_bytes());
        assert_eq!(
            bytemuck::cast_slice::<u8, u32>(&packed[desc.offsets..desc.offsets + 12]),
            &[0, 2, 4]
        );
        assert_eq!(
            bytemuck::cast_slice::<u8, i64>(&packed[desc.token_pages..desc.token_pages + 32]),
            &[512, 1024, 1536, 2048]
        );

        // Exceeding max_rows is rejected cleanly.
        let bad = StepDescData { rows: 5, ..data };
        assert!(desc.pack(&bad).is_err());
    }

    #[test]
    fn table_ring_exact_mapped_bytes_uses_granularity_and_queue_depth_plus_one() {
        let g = 2 << 20;
        // queue_depth = 2 -> 3 slots, each 2 MiB -> exactly 6 MiB.
        assert_eq!(TableRing::exact_mapped_bytes(4096, 0, 2, g), 3 * g);
        // queue_depth = 0 -> clamped to 1 -> 2 slots -> exactly 4 MiB.
        assert_eq!(TableRing::exact_mapped_bytes(4096, 1024, 0, g), 2 * g);
        // Payload slightly over 2 MiB -> 4 MiB per slot * 4 slots (queue_depth=3) = 16 MiB.
        assert_eq!(TableRing::exact_mapped_bytes(g + 4096, 0, 3, g), 4 * 2 * g);
    }

    /// The tables of `layout` given one block of each class at byte `at`: each page's address as
    /// a kernel reads it (its entry times its alignment), appended classes' layer by layer, then
    /// the overwritten classes' layer fields in order.
    fn addresses(layout: &CacheLayout, at: u64) -> Vec<Vec<u64>> {
        let mut tables = PageTables::meta(layout, 1, 1).unwrap();
        let changes: Vec<Change> = layout
            .classes
            .iter()
            .enumerate()
            .map(|(class, shape)| {
                let [(bytes, _)] = shape.pages()[..] else {
                    panic!("a block of class {class} is one page");
                };
                Change {
                    imported: false,
                    slot: 1,
                    class: class as u8,
                    position: 0,
                    pages: Some(vec![page(at, bytes)]),
                    reset: false,
                    writable: true,
                }
            })
            .collect();
        tables.apply(&changes, None).unwrap();

        let mut addresses: Vec<Vec<u64>> = layout
            .appended()
            .map(|(class, appended)| {
                let entries = tables.host_pages(class);
                // `[layers, 2 rows, 1 block]`: slot 1's row is row 0.
                (0..appended.layers as usize)
                    .map(|layer| u64::from(entries[layer * 2]) * appended.align)
                    .collect()
            })
            .collect();
        // `[2 rows, 2 columns, fields]`: slot 1's live column is its first `fields` words.
        let state = tables.host_state();
        addresses.push(
            layout
                .fields
                .iter()
                .enumerate()
                .map(|(field, page)| u64::from(state[field]) * page.align)
                .collect(),
        );
        addresses
    }

    /// A kernel reads each page of a placed block at the block's offset plus the page's place in
    /// it, the place [`CacheLayout`] states: the same address the tables gave a page the buffer
    /// pool placed there on its own. Every page lies at a multiple of its alignment, inside its
    /// block, apart from the block's other pages.
    #[test]
    fn a_kernel_reads_each_page_of_a_block_at_its_place_in_the_block() {
        let field = |name: &str, dims: &[usize]| StateField {
            name: name.to_owned(),
            dtype: DType::BF16,
            dims: dims.to_vec(),
        };
        let attention = |heads: usize, width: usize, layers: u32| {
            let fields = vec![
                field("keys", &[heads, width]),
                field("values", &[heads, width]),
            ];
            ContextLayout::appended_planes("kv", (0, 0), layers, fields)
        };
        let gated_delta = vec![
            vec![
                field("window", &[3, 2048]),
                field("matrices", &[8, 128, 128]),
            ];
            30
        ];
        let hybrid = [
            attention(1, 256, 10),
            ContextLayout::overwritten("gated_delta", 0, gated_delta),
        ];
        let dense = [attention(2, 128, 36)];

        // A block 64 MiB into the arena, a multiple of every class's alignment.
        let at = 64 << 20;
        for contexts in [&hybrid[..], &dense[..]] {
            let layout = CacheLayout::new(contexts, 64, DType::BF16).unwrap();
            let read = addresses(&layout, at);

            let mut placed: Vec<Vec<(u64, u64, u64)>> = layout
                .appended()
                .map(|(_, appended)| {
                    (0..appended.layers)
                        .map(|layer| {
                            (
                                at + appended.layer_offset(layer),
                                appended.bytes,
                                appended.align,
                            )
                        })
                        .collect()
                })
                .collect();
            placed.push(
                layout
                    .overwritten()
                    .flat_map(|(_, overwritten)| {
                        overwritten
                            .pages()
                            .zip(&overwritten.offsets)
                            .map(|(page, &offset)| (at + offset, page.bytes, page.align))
                            .collect::<Vec<_>>()
                    })
                    .collect(),
            );

            for (class, (read, placed)) in read.iter().zip(&placed).enumerate() {
                let expected: Vec<u64> = placed.iter().map(|&(address, ..)| address).collect();
                assert_eq!(read, &expected, "class {class}");
                let block = layout
                    .classes
                    .get(class)
                    .map_or(0, |shape| shape.pages()[0].0);
                let mut ranges: Vec<(u64, u64)> = placed
                    .iter()
                    .map(|&(address, bytes, align)| {
                        assert!(
                            address.is_multiple_of(align),
                            "a page at {address}, align {align}"
                        );
                        (address, address + bytes)
                    })
                    .collect();
                ranges.sort_unstable();
                for pair in ranges.windows(2) {
                    assert!(pair[0].1 <= pair[1].0, "pages {pair:?} overlap");
                }
                if let (Some(first), Some(last)) = (ranges.first(), ranges.last()) {
                    assert!(first.0 >= at && (block == 0 || last.1 <= at + block));
                }
            }
        }
    }

    /// Minimal PTX write/read kernels used by GPU fault-isolation tests below.
    const PROBE_PTX: &[u8] = b"\
.version 7.0
.target sm_80
.address_size 64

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

    fn launch_write_u32(
        device: DeviceId,
        stream: &Stream,
        mut addr: u64,
        mut val: u32,
    ) -> platform::Result<()> {
        let handle = Device::new(device)?;
        let lib = Library::load(&handle, PROBE_PTX)?;
        let kernel = lib.kernel("write_u32")?;
        let mut params: [*mut c_void; 2] = [
            std::ptr::from_mut(&mut addr).cast(),
            std::ptr::from_mut(&mut val).cast(),
        ];
        // SAFETY: `params` matches `write_u32(u64, u32)`.
        unsafe {
            kernel.launch_ex(
                stream,
                &LaunchConfig::new([1, 1, 1], [1, 1, 1]),
                &mut params,
            )
        }?;
        stream.synchronize()
    }

    fn launch_read_u32(
        device: DeviceId,
        stream: &Stream,
        mut src: u64,
        mut dst: u64,
    ) -> platform::Result<()> {
        let handle = Device::new(device)?;
        let lib = Library::load(&handle, PROBE_PTX)?;
        let kernel = lib.kernel("read_u32")?;
        let mut params: [*mut c_void; 2] = [
            std::ptr::from_mut(&mut src).cast(),
            std::ptr::from_mut(&mut dst).cast(),
        ];
        // SAFETY: `params` matches `read_u32(u64, u64)`.
        unsafe {
            kernel.launch_ex(
                stream,
                &LaunchConfig::new([1, 1, 1], [1, 1, 1]),
                &mut params,
            )
        }?;
        stream.synchronize()
    }

    fn assert_illegal_address(err: platform::Error, label: &str) {
        match err {
            platform::Error::Driver { code: 700, .. } => {}
            other => panic!("{label}: expected CUDA_ERROR_ILLEGAL_ADDRESS (700), got {other:?}"),
        }
    }

    fn run_in_child_process(test_name: &str, mode_env: &str, mode: &str) {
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

    /// The device tables hold, word for word, what the host tables hold after a block crossing's
    /// changes: every request slot's new key/value block and new state checkpoint column, written
    /// through a staging ring too small for one crossing's runs, so that its parts reuse regions
    /// only once the device has passed the copies that read them.
    #[test]
    #[ignore = "requires a CUDA device"]
    fn the_device_tables_hold_the_host_tables_after_a_crossing_through_a_full_ring() {
        let field = |name: &str, dims: &[usize]| StateField {
            name: name.to_owned(),
            dtype: DType::BF16,
            dims: dims.to_vec(),
        };
        let keys = vec![field("keys", &[1, 64]), field("values", &[1, 64])];
        let contexts = [
            ContextLayout::appended_planes("kv", (0, 0), 4, keys),
            ContextLayout::overwritten(
                "conv",
                0,
                vec![vec![field("window", &[2, 128]), field("matrix", &[4, 128])]; 6],
            ),
        ];
        let layout = CacheLayout::new(&contexts, 16, DType::BF16).unwrap();
        let (slots, width) = (32_u32, 16_u32);
        let device = DeviceId(0);
        let stream = Stream::new(device).unwrap();
        // A ring of 512 bytes: a crossing's 32 state columns of 12 fields (48 bytes each) and
        // 32 x 4 page-table runs pass through it in several parts.
        let mut tables = PageTables::open(&layout, (slots, width), (device, &stream), 512).unwrap();

        let (Class::Appended(kv), Class::Overwritten(state)) =
            (&layout.classes[0], &layout.classes[1])
        else {
            panic!("an appended and an overwritten class");
        };
        let (kv_bytes, state_bytes) = (kv.block_bytes(), state.bytes);
        let mut next = 64_u64 << 20;
        let mut place = |bytes: u64| {
            let at = next;
            next += bytes.next_multiple_of(4 << 20);
            page(at, bytes)
        };
        let change = |slot, class, position, block: Page| Change {
            imported: false,
            slot,
            class,
            position,
            pages: Some(vec![block]),
            reset: false,
            writable: true,
        };
        // Every slot's first block and live state, then the crossing: its second block and its
        // checkpoint after the first block.
        let opening: Vec<Change> = (1..=slots)
            .flat_map(|slot| {
                [
                    change(slot, 0, 0, place(kv_bytes)),
                    change(slot, 1, 0, place(state_bytes)),
                ]
            })
            .collect();
        let crossing: Vec<Change> = (1..=slots)
            .flat_map(|slot| {
                [
                    change(slot, 0, 1, place(kv_bytes)),
                    change(slot, 1, 1, place(state_bytes)),
                ]
            })
            .collect();
        for changes in [opening, crossing] {
            tables.apply(&changes, Some(&stream)).unwrap();
        }
        stream.synchronize().unwrap();

        // The active slot's hardware-RO `table_ro` read back whole.
        let words = PageTables::bytes(&layout, slots, width) as usize / 4;
        let mut device_words = vec![0_u32; words];
        let ro = tables
            .ring
            .as_ref()
            .unwrap()
            .ro_lease(tables.active_slot())
            .unwrap();
        platform::copy_to_host(
            bytemuck::cast_slice_mut(&mut device_words),
            &ro.slice(0, (words * 4) as u64).unwrap(),
            &stream,
        )
        .unwrap();

        let pages = &tables.appended[0].pages;
        let writable = &tables.appended[0].writable;
        let state_at = tables.state_offset() / 4;
        assert_eq!(&device_words[..pages.len()], &pages[..]);
        assert_eq!(
            &device_words[pages.len()..pages.len() + writable.len()],
            &writable[..]
        );
        assert_eq!(
            &device_words[state_at..state_at + tables.state.len()],
            &tables.state[..]
        );
        // The crossing's column of the last slot names its checkpoint's pages.
        let fields = tables.aligns.len();
        let row = (slots as usize - 1) * tables.columns * fields;
        assert!(
            tables.state[row + fields..row + 2 * fields]
                .iter()
                .all(|&entry| entry != NO_PAGE)
        );
        // Also verify duplicate writes to the same slot/position in one `apply` keep the final
        // value on the device (no scatter race between earlier and later writes).
        let pages_len = tables.appended[0].pages.len();
        let final_kv = place(kv_bytes);
        let final_state = place(state_bytes);
        let duplicate = vec![
            change(1, 0, 1, place(kv_bytes)),
            change(1, 1, 1, place(state_bytes)),
            change(1, 0, 1, final_kv),
            change(1, 1, 1, final_state),
        ];
        tables.apply(&duplicate, Some(&stream)).unwrap();
        stream.synchronize().unwrap();

        let mut after_dup = vec![0_u32; words];
        let ro = tables
            .ring
            .as_ref()
            .unwrap()
            .ro_lease(tables.active_slot())
            .unwrap();
        platform::copy_to_host(
            bytemuck::cast_slice_mut(&mut after_dup),
            &ro.slice(0, (words * 4) as u64).unwrap(),
            &stream,
        )
        .unwrap();
        assert_eq!(&after_dup[..pages_len], &tables.appended[0].pages[..]);
        assert_eq!(
            &after_dup[state_at..state_at + tables.state.len()],
            &tables.state[..]
        );
    }

    /// Multi-slot `TableRing` (`queue_depth = 2`, depth 3) rotates across slots with `Behind`
    /// read-lease gating, catches up lagging slots across multiple generations via coalesced
    /// deltas, prunes retired history, and stages all 10 merged `StepDesc` fields bit-identical
    /// in `table_ro`.
    #[test]
    #[ignore = "requires a CUDA device"]
    fn table_ring_rotates_with_behind_leases_catches_up_deltas_and_stages_step_desc() {
        let layout = layout();
        let (slots, width) = (4_u32, 3_u32);
        let device = DeviceId(0);
        let stream = Stream::new(device).unwrap();
        let shape = StepDescShape {
            max_rows: 4,
            max_tokens: 8,
        };
        let mut tables = PageTables::open_ring(
            &layout,
            (slots, width),
            shape,
            2,
            (device, &stream),
            64 << 10,
        )
        .unwrap();
        assert_eq!(tables.ring_depth(), 3);
        assert_eq!(tables.active_slot(), 0);

        let change = |slot, class, position, offset, bytes| Change {
            slot,
            class,
            position,
            pages: Some(vec![page(offset, bytes)]),
            reset: false,
            imported: false,
            writable: true,
        };

        // Step 0 on slot 0.
        tables
            .apply(
                &[change(1, 0, 0, 8 << 10, 8192), change(1, 1, 0, 512, 512)],
                Some(&stream),
            )
            .unwrap();
        let app0 = [AppendedStepData {
            class: 0,
            tables: &[2, NO_PAGE, NO_PAGE, 3, NO_PAGE, NO_PAGE], // [2, 1, 3]
            slots: &[32, 33, 48, 49],                            // [2, 2]
            writable: &[1, 0, 0],                                // [1, 3]
        }];
        let step0 = StepDescData {
            rows: 1,
            tokens: 2,
            appended: &app0,
            offsets: &[0, 2],
            lengths: &[2],
            queries: &[2],
            pages: &[512],
            checkpoints: &[16],
            checkpoint_pages: &[1024],
            token_pages: &[2048, 2560],
        };
        let view0 = tables.stage_step(&step0, &stream).unwrap();
        assert_eq!(view0.slot, 0);
        tables.record_read(0, &stream).unwrap();

        // Step 1 rotates to slot 1 and applies another change.
        let s1 = tables
            .advance_slot(&[change(2, 0, 1, 16 << 10, 8192)], &stream)
            .unwrap();
        assert_eq!(s1, 1);
        tables.record_read(1, &stream).unwrap();

        // Step 2 rotates to slot 2 and overwrites slot 1's position 0 -> tests delta coalescing.
        let s2 = tables
            .advance_slot(&[change(1, 0, 0, 24 << 10, 8192)], &stream)
            .unwrap();
        assert_eq!(s2, 2);
        tables.record_read(2, &stream).unwrap();

        // Step 3 wraps around to slot 0 (draining slot 0's Behind lease and catching up gen 1 -> 3).
        let s3 = tables.advance_slot(&[], &stream).unwrap();
        assert_eq!(s3, 0);
        stream.synchronize().unwrap();
        assert!(!tables.slot_busy(0).unwrap());

        // Read back slot 0's PageTables from `table_ro`: must match latest host mirror verbatim.
        let words = PageTables::bytes(&layout, slots, width) as usize / 4;
        let mut device_words = vec![0_u32; words];
        let ro0 = tables.ring.as_ref().unwrap().ro_lease(0).unwrap();
        platform::copy_to_host(
            bytemuck::cast_slice_mut(&mut device_words),
            &ro0.slice(0, (words * 4) as u64).unwrap(),
            &stream,
        )
        .unwrap();
        assert_eq!(device_words, tables.host_snapshot_words());

        // Re-stage StepDesc on slot 0 and verify all 10 fields via `table_ro` tensors.
        let view3 = tables.stage_step(&step0, &stream).unwrap();
        stream.synchronize().unwrap();
        assert_eq!(view3.slot, 0);
        assert_eq!(view3.appended.len(), 1);

        let read_u32 = |t: &Tensor, len: usize| -> Vec<u32> {
            let op = ops::operand(t).unwrap();
            let lease = op.lease().unwrap();
            let mut out = vec![0_u32; len];
            platform::copy_to_host(
                bytemuck::cast_slice_mut(&mut out),
                &lease.slice(0, (len * 4) as u64).unwrap(),
                &stream,
            )
            .unwrap();
            out
        };
        let read_i64 = |t: &Tensor, len: usize| -> Vec<i64> {
            let op = ops::operand(t).unwrap();
            let lease = op.lease().unwrap();
            let mut out = vec![0_i64; len];
            platform::copy_to_host(
                bytemuck::cast_slice_mut(&mut out),
                &lease.slice(0, (len * 8) as u64).unwrap(),
                &stream,
            )
            .unwrap();
            out
        };

        assert_eq!(read_u32(&view3.appended[0].tables, 6), app0[0].tables);
        assert_eq!(read_u32(&view3.appended[0].slots, 4), app0[0].slots);
        assert_eq!(read_u32(&view3.appended[0].writable, 3), app0[0].writable);
        assert_eq!(read_u32(&view3.offsets, 2), step0.offsets);
        assert_eq!(read_u32(&view3.lengths, 1), step0.lengths);
        assert_eq!(read_u32(&view3.queries, 1), step0.queries);
        assert_eq!(read_u32(&view3.checkpoints, 1), step0.checkpoints);
        assert_eq!(read_i64(view3.pages.as_ref().unwrap(), 1), step0.pages);
        assert_eq!(
            read_i64(view3.checkpoint_pages.as_ref().unwrap(), 1),
            step0.checkpoint_pages
        );
        assert_eq!(
            read_i64(view3.token_pages.as_ref().unwrap(), 2),
            step0.token_pages
        );
    }

    /// Hardware fault-isolation test for `TableRing`:
    /// - kernel write to `table_ro` (`PageTables` or `StepDesc`) faults with 700;
    /// - kernel write to the leading or trailing `GuardPage` flanking a slot faults with 700;
    /// - kernel read from a flanking `GuardPage` faults with 700.
    #[test]
    #[ignore = "requires a CUDA device"]
    fn table_ring_hardware_fault_isolation() {
        const MODE_ENV: &str = "HLSE_TABLE_RING_FAULT_MODE";
        const TEST_NAME: &str = "memory::pool::tables::tests::table_ring_hardware_fault_isolation";
        if let Ok(mode) = std::env::var(MODE_ENV) {
            let layout = layout();
            let device = DeviceId(0);
            let stream = Stream::new(device).unwrap();
            let shape = StepDescShape {
                max_rows: 2,
                max_tokens: 4,
            };
            let tables =
                PageTables::open_ring(&layout, (2, 3), shape, 2, (device, &stream), 64 << 10)
                    .unwrap();
            let ring = tables.ring.as_ref().unwrap();
            let ro0 = ring.ro_lease(0).unwrap();
            let err = match mode.as_str() {
                "write_table_ro" => launch_write_u32(device, &stream, ro0.address(), 0xDEAD_BEEF)
                    .expect_err("write to table_ro must fault"),
                "write_step_desc_ro" => launch_write_u32(
                    device,
                    &stream,
                    ro0.address() + ring.step_desc_offset as u64,
                    0xDEAD_BEEF,
                )
                .expect_err("write to StepDesc table_ro must fault"),
                "write_guard_before" => {
                    launch_write_u32(device, &stream, ring.guard_before_address(1), 0x1234)
                        .expect_err("write to leading GuardPage must fault")
                }
                "read_guard_after" => {
                    let scratch = platform::DeviceAllocation::linear(device, 64).unwrap();
                    launch_read_u32(
                        device,
                        &stream,
                        ring.guard_after_address(1),
                        scratch.address(),
                    )
                    .expect_err("read from trailing GuardPage must fault")
                }
                other => panic!("unexpected mode {other}"),
            };
            assert_illegal_address(err, &mode);
            return;
        }

        for mode in [
            "write_table_ro",
            "write_step_desc_ro",
            "write_guard_before",
            "read_guard_after",
        ] {
            run_in_child_process(TEST_NAME, MODE_ENV, mode);
        }
    }

    #[test]
    fn scatter_u32_ptx_declares_expected_entry() {
        let ptx = std::str::from_utf8(SCATTER_U32_PTX).expect("valid UTF-8 PTX");
        assert!(ptx.contains(".version 7.0"));
        assert!(ptx.contains(".visible .entry scatter_u32("));
    }

    /// Overwritten checkpoint columns (`position >= 1`) in the device state table are write
    /// targets for recurrent kernels: read-only checkpoints (`writable: false`, such as pinned
    /// prefix checkpoints or published checkpoints in `ImmutableArena`) must remain `NO_PAGE` so
    /// no kernel ever writes to a read-only page, while live state (`position: 0`) and writable
    /// private checkpoints remain populated.
    #[test]
    fn non_writable_overwritten_checkpoints_are_cleared_while_writable_and_live_pages_remain() {
        let layout = layout();
        // 1 slot -> 2 rows, width 2 -> 3 columns (live 0, checkpoints 1 and 2), 1 state field.
        let mut tables = PageTables::meta(&layout, 1, 2).unwrap();
        let state_change = |position, offset, writable| Change {
            imported: false,
            slot: 1,
            class: 1,
            position,
            pages: Some(vec![page(offset, 512)]),
            reset: false,
            writable,
        };

        tables
            .apply(
                &[
                    state_change(0, 1536, true),
                    state_change(1, 2560, true),
                    state_change(2, 3584, false),
                ],
                None,
            )
            .unwrap();
        assert_eq!(tables.host_state()[0], 3);
        assert_eq!(tables.host_state()[1], 5);
        assert_eq!(tables.host_state()[2], NO_PAGE);

        // Publishing/relocating checkpoint 1 marks it read-only and clears its device write slot
        // while leaving the live state column untouched.
        tables.apply(&[state_change(1, 4608, false)], None).unwrap();
        assert_eq!(tables.host_state()[0], 3);
        assert_eq!(tables.host_state()[1], NO_PAGE);
        assert_eq!(tables.host_state()[2], NO_PAGE);
    }

    #[test]
    fn delta_history_stays_bounded_by_entries_and_words() {
        let mut tables = PageTables::meta(&layout(), 2, 4).unwrap();
        let total_words = 128;
        let steps = (MAX_HISTORY_ENTRIES as u64) + 32;
        for step in 1..=steps {
            tables.record_history(
                step,
                vec![WordWrite {
                    offset: step as u32,
                    value: (step * 7) as u32,
                }],
            );
            tables.prune_history(0, total_words);
            assert!(tables.history.len() <= MAX_HISTORY_ENTRIES);
            assert!(tables.history_words * 2 <= total_words);
        }
        assert_eq!(tables.history.len(), MAX_HISTORY_ENTRIES);
        assert_eq!(
            tables.history.front().map(|&(g, _)| g),
            Some(steps - MAX_HISTORY_ENTRIES as u64 + 1)
        );
        // Word-budget overflow clears retained deltas so a lagging slot falls back to full rebuild.
        tables.record_history(
            steps + 1,
            vec![
                WordWrite {
                    offset: 0,
                    value: 1,
                };
                total_words
            ],
        );
        tables.prune_history(0, total_words);
        assert!(tables.history.is_empty());
        assert_eq!(tables.history_words, 0);
    }
}
