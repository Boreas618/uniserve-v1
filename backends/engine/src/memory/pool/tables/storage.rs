//! Static-dispatched storage backends ([`PageTableStorage`]), dense GPU mirror
//! ([`DenseTableMirror`]), and hardware write-protected [`TableRing`] + [`StepDescLayout`] for
//! [`PageTable`](super::PageTable).
//!
//! Hot-path invariants:
//! - Every [`TableRing`] slot is flanked by unmapped guard segments (`SegmentKind::Guard`) and
//!   reused only after draining its attached `Event<Pending>` read leases.
//! - Base writes flow strictly through base-private `Lease<ReadWrite>` handles (`table_rw`), never
//!   entering `ops::Tensor` or `Handles<ObjectEntry>`.
//! - `scatter_u32.ptx` always launches with `LaunchConfig::pdl = false` to forbid cross-alias
//!   `table_rw -> table_ro` PDL overlap on Blackwell.
//! - Steady-state per-step updates reuse pre-allocated scratch buffers with zero `cuMemMap`, zero
//!   `stream.synchronize()`, and bounded host delta history ([`MAX_HISTORY_ENTRIES`]).

use std::collections::VecDeque;
use std::ffi::c_void;
use std::sync::Arc;
use std::sync::atomic::{Ordering, fence};

use hlse_core::dual_pool::{TableRingInput, TableRingModel, TableRingOutput, TableSync};
use hlse_core::machine::Machine;
use platform::{
    Access, CopyBatch, Device, DeviceId, DualMapping, Event, Function, LaunchConfig, Lease,
    Library, Pending, PinnedBuffer, ReadWrite, SegmentKind, Stream,
};
use storage::runtime::Page;
use tensor::{DType, Tensor};

use super::TableEntry;
use crate::error::{Error, Result};
use crate::memory::allocation::Storage;
use crate::memory::pool::layout::CacheLayout;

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
pub(super) const STEP_DESC_ALIGN: usize = 256;

/// Upper bound on retained [`TableRing`] delta batches in host memory.
///
/// When serving drives updates on a single active slot without rotating idle slots,
/// `ring.min_synced_gen()` remains at an older slot's generation. Capping both batch count and
/// retained word count (`words * 2 <= total_words`) guarantees bounded host RAM and fast lookup
/// on every step; any lagged slot that later becomes active via `advance_slot` catches up
/// transparently through a single contiguous host snapshot transfer.
pub(super) const MAX_HISTORY_ENTRIES: usize = 64;

/// Minimal PTX kernel scattering `(word_offset: u32, value: u32)` pairs from the device staging
/// ring into a [`TableRing`] slot's base-private `table_rw` in one stream-ordered launch.
pub(super) const SCATTER_U32_PTX: &[u8] = include_bytes!("../scatter_u32.ptx");

/// One 32-bit word update at a word offset from the start of a [`TableRing`] slot's page tables.
#[repr(C, align(8))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WordWrite {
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
pub(super) struct AppendedStepOffsets {
    pub(super) class: u8,
    pub(super) layers: usize,
    /// `[layers, max_rows, width]` U32 gathered page tables.
    pub(super) tables: usize,
    /// `[layers, max_tokens]` U32 per-token cache slot mapping.
    pub(super) slots: usize,
    /// `[max_rows, width]` U32 per-block writable bits.
    pub(super) writable: usize,
}

/// Exact 256-byte-aligned byte layout of all 10 merged per-step descriptor fields inside each
/// [`TableRing`] slot:
///
/// - Per appended class: `tables`, `slots`, `writable`.
/// - Shared step row metadata: `offsets`, `lengths`, `queries`, `checkpoints`.
/// - Recurrent state metadata (when `fields > 0`): `pages`, `checkpoint_pages`, `token_pages`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct StepDescLayout {
    pub(super) max_rows: usize,
    pub(super) max_tokens: usize,
    pub(super) width: usize,
    pub(super) fields: usize,
    pub(super) appended: Vec<AppendedStepOffsets>,
    /// `[max_rows + 1]` U32 (`query_offsets`).
    pub(super) offsets: usize,
    /// `[max_rows]` U32 (`seq_lens`).
    pub(super) lengths: usize,
    /// `[max_rows]` U32 (`queries`).
    pub(super) queries: usize,
    /// `[max_rows]` U32 (`checkpoints`).
    pub(super) checkpoints: usize,
    /// `[fields, max_rows]` I64 (`state_pages`).
    pub(super) pages: usize,
    /// `[fields, max_rows]` I64 (`checkpoint_pages`).
    pub(super) checkpoint_pages: usize,
    /// `[fields, max_tokens]` I64 (`token_pages`).
    pub(super) token_pages: usize,
    /// Total 256-byte-aligned byte footprint of the merged `StepDesc` inside one ring slot.
    pub(super) total_bytes: usize,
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
                .and_then(|v| v.checked_mul(8))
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

    /// Validates `data` against this layout and packs all 10 fields in place into `buf` (zero
    /// per-step allocation once `buf` is sized to `self.total_bytes`).
    pub(super) fn pack_into(&self, data: &StepDescData<'_>, buf: &mut Vec<u8>) -> Result<()> {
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
                "StepDesc row metadata lengths (lengths={}, queries={}, checkpoints={}) must equal \
                 rows={}",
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
                "StepDesc state arrays (pages={}, checkpoint_pages={}, token_pages={}) do not \
                 match fields={} (expected {}, {}, {})",
                data.pages.len(),
                data.checkpoint_pages.len(),
                data.token_pages.len(),
                self.fields,
                expected_pages,
                expected_pages,
                expected_token_pages
            )));
        }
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
                    "StepDesc appended class {} slice lengths (tables={}, slots={}, writable={}) \
                     do not match expected ({}, {}, {})",
                    item.class,
                    item.tables.len(),
                    item.slots.len(),
                    item.writable.len(),
                    expected_tables,
                    expected_slots,
                    expected_writable
                )));
            }
        }

        if buf.len() != self.total_bytes {
            buf.resize(self.total_bytes, 0);
        }
        buf.fill(0);
        let mut put = |at: usize, bytes: &[u8]| {
            buf[at..at + bytes.len()].copy_from_slice(bytes);
        };

        for (spec, item) in self.appended.iter().zip(data.appended) {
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

        Ok(())
    }
}

/// Host payload for one appended class's per-step descriptor arrays.
pub struct AppendedStepData<'a> {
    pub class: u8,
    /// `[layers, rows, width]` U32 gathered page tables.
    pub tables: &'a [u32],
    /// `[layers, tokens]` I64 per-token cache slot mapping.
    pub slots: &'a [i64],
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
/// `StepDesc` writes strictly through base-private `Lease<ReadWrite>` handles in stream order
/// without copy-engine H2D handoffs on the compute stream for sparse or small updates.
///
/// A region returns only once the stream is observed past the point recorded after its copy or
/// scatter launch, and the held `Event<Pending>` keeps the host ring and base-private
/// `Lease<ReadWrite>` alive until that point. A write that finds no free region waits for the
/// oldest held point.
struct Staging {
    memory: Arc<PinnedBuffer>,
    scatter: Function,
    /// Where the next region begins (rounded up to 8-byte alignment before allocation).
    head: usize,
    /// The regions held, oldest first: their bytes `[start, end)` and their copy/scatter work
    /// behind the point recorded after it.
    held: VecDeque<(usize, usize, Event<Pending>)>,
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
        let mut issued = Event::recording(stream);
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
        // linear table storage (leased above), and `pairs` lies inside the device-mapped pinned
        // host ring held by `issued`.
        unsafe { self.scatter.launch_ex(stream, &config, &mut params) }?;

        let done = issued.record()?;
        self.held.push_back((start, start + bytes, done));
        Ok(())
    }

    fn copy_contiguous(
        &mut self,
        table_rw: &Lease<ReadWrite>,
        offset: u64,
        words: &[u32],
        stream: &Stream,
    ) -> Result<()> {
        self.copy_bytes(table_rw, offset, bytemuck::cast_slice(words), stream)
    }

    /// Scatters `writes` into base-private `table_rw` on `stream` via one `scatter_u32` launch
    /// (`LaunchConfig::pdl = false`) reading `(offset, value)` pairs zero-copy from device-mapped
    /// pinned host memory (`CU_MEMHOSTALLOC_DEVICEMAP`) with zero copy-engine H2D handoffs.
    fn scatter(
        &mut self,
        table_rw: &Lease<ReadWrite>,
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
        // Hold the pinned host staging slice and `table_rw`'s write lease until `stream` passes
        // the `scatter_u32` launch below.
        issued.hold(ring.slice(start as u64, bytes as u64)?);
        issued.hold(table_rw.clone());

        let count = u32::try_from(writes.len())
            .map_err(|_| Error::Invalid("table scatter count exceeds u32".into()))?;
        let threads = 256_u32;
        let grid = count.div_ceil(threads);
        #[expect(
            clippy::disallowed_methods,
            reason = "base scatter_u32 micro-kernel writes table_rw via Lease<ReadWrite>"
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

        let done = issued.record()?;
        self.held.push_back((start, start + bytes, done));
        Ok(())
    }
}

/// Per-slot physical `Event<Pending>` read-lease handles inside [`TableRing`]; slot generation,
/// cursor, and lease-count decisions are owned exclusively by the Verus-verified
/// [`TableRingModel`].
struct RingSlot {
    /// Outstanding read leases recorded behind GPU work reading this slot's `table_ro`.
    /// This slot is not overwritten until every lease here has completed.
    read_leases: Vec<Event<Pending>>,
}

/// Hardware write-protected `N = queue_depth + 1` slot ring for page tables and merged per-step
/// [`StepDescView`]s, driven directly by the Verus-verified [`TableRingModel`].
///
/// Layout inside `mapping` (`2 * depth + 1` segments):
/// `[Guard(g), DualReadOnly(slot_bytes), Guard(g), DualReadOnly(slot_bytes), Guard(g), ...]`.
pub(crate) struct TableRing {
    device: DeviceId,
    mapping: Arc<DualMapping>,
    pub(super) step_desc_offset: usize,
    pub(super) step_desc: StepDescLayout,
    slots: Vec<RingSlot>,
    model: TableRingModel,
}

impl TableRing {
    /// Exact mapped physical bytes of a `TableRing` with `tables_bytes`, `step_desc_bytes`,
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

    pub(crate) fn mapped_bytes(&self) -> usize {
        self.mapping.mapped_bytes()
    }

    pub(crate) fn ro_lease(&self, slot: usize) -> Result<Lease> {
        self.check_slot(slot)?;
        Ok(self.mapping.segment_ro_lease(Self::segment_index(slot))?)
    }

    fn rw_lease(&self, slot: usize) -> Result<Lease<ReadWrite>> {
        self.check_slot(slot)?;
        Ok(self
            .mapping
            .segment_write_lease(Self::segment_index(slot))?)
    }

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

    pub(crate) fn record_read(&mut self, slot: usize, stream: &Stream) -> Result<()> {
        let ro = self.ro_lease(slot)?;
        let mut issued = Event::recording(stream);
        issued.hold(ro);
        let pending = issued.record()?;
        self.attach_read_lease(slot, pending)
    }

    pub(crate) fn attach_read_lease(&mut self, slot: usize, pending: Event<Pending>) -> Result<()> {
        self.check_slot(slot)?;
        let _ = self.poll_slot(slot)?;
        self.model.take(TableRingInput::GrantReadLease { slot });
        if let Some(TableRingOutput::Refused { rule }) = self.model.next() {
            return Err(Error::Invariant(format!(
                "TableRingModel refused GrantReadLease({slot}): {rule:?}"
            )));
        }
        self.slots[slot].read_leases.push(pending);
        Ok(())
    }

    fn poll_slot(&mut self, slot: usize) -> Result<bool> {
        self.check_slot(slot)?;
        let leases = &mut self.slots[slot].read_leases;
        let mut completed = 0_usize;
        let mut remaining = Vec::with_capacity(leases.len());
        for mut pending in leases.drain(..) {
            if pending.is_complete()? {
                completed += 1;
            } else {
                remaining.push(pending);
            }
        }
        *leases = remaining;
        for _ in 0..completed {
            self.model.take(TableRingInput::ReturnReadLease { slot });
            let _ = self.model.next();
        }
        Ok(self.model.slot_leases(slot) > 0)
    }

    pub(crate) fn slot_busy(&mut self, slot: usize) -> Result<bool> {
        self.poll_slot(slot)
    }

    pub(crate) fn drain_slot(&mut self, slot: usize) -> Result<()> {
        self.check_slot(slot)?;
        let leases = std::mem::take(&mut self.slots[slot].read_leases);
        for pending in leases {
            pending.wait()?;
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

    /// Records a bounded delta-history overflow inside [`TableRingModel`] so lagging slots fall
    /// back to [`TableSync::FullRebuild`].
    fn record_host_overflow(&mut self) {
        self.model.take(TableRingInput::HostOverflow);
        let _ = self.model.next();
    }

    /// Drains the next cursor slot's `Event<Pending>` read leases, then asks [`TableRingModel`] to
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

    /// Drains the currently active slot's `Event<Pending>` read leases, then asks [`TableRingModel`]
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
                self.ro_tensor(slot, base + spec.slots, &[spec.layers, tokens], DType::I64)?;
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
    pub(super) fn guard_before_address(&self, slot: usize) -> u64 {
        let guard_seg = 2 * slot;
        self.mapping.kernel_address() + self.mapping.segment_offset(guard_seg).unwrap() as u64
    }

    #[cfg(test)]
    pub(super) fn guard_after_address(&self, slot: usize) -> u64 {
        let guard_seg = 2 * slot + 2;
        self.mapping.kernel_address() + self.mapping.segment_offset(guard_seg).unwrap() as u64
    }
}

/// Maximum capacity retained by a recycled `WordWrite` delta buffer across steps so steady-state
/// `TableRing` updates avoid per-step heap allocations without pinning huge transient admission
/// buffers indefinitely.
const MAX_RECYCLED_HISTORY_CAP: usize = 4096;

/// How [`DeltaHistory::gather_since`] resolved pending updates for a ring slot.
pub(super) enum GatheredUpdates {
    /// Delta history does not cover `slot_gen` or delta size exceeds half the full table: use a
    /// contiguous full-table snapshot copy.
    Snapshot,
    /// Steady-state single-generation update: borrow `history.entries[index].1` in place with zero
    /// copy or allocation.
    Single(usize),
    /// Multi-generation coalesced updates written into the caller's scratch slice.
    Scratch,
}

/// Bounded delta log `(generation, coalesced WordWrites)` kept for lagging [`TableRing`] slots,
/// recycling retired batch buffers to avoid steady-state per-step heap allocations.
#[derive(Default)]
pub(super) struct DeltaHistory {
    pub(super) entries: VecDeque<(u64, Vec<WordWrite>)>,
    pub(super) words: usize,
    pool: Vec<Vec<WordWrite>>,
}

impl DeltaHistory {
    /// Appends one coalesced generation delta batch directly from `updates`, reusing a recycled
    /// batch buffer when available.
    pub(super) fn record_slice(&mut self, generation: u64, updates: &[WordWrite]) {
        let mut batch = self.pool.pop().unwrap_or_default();
        batch.clear();
        batch.extend_from_slice(updates);
        coalesce_writes(&mut batch);
        self.words = self.words.saturating_add(batch.len());
        self.entries.push_back((generation, batch));
    }

    /// Appends one already-coalesced generation delta batch.
    #[cfg(test)]
    pub(super) fn record(&mut self, generation: u64, updates: Vec<WordWrite>) {
        self.words = self.words.saturating_add(updates.len());
        self.entries.push_back((generation, updates));
    }

    /// Prunes entries already synchronized on every ring slot (`entry_gen <= min_gen`) OR
    /// exceeding [`MAX_HISTORY_ENTRIES`] or half the full table size (`words * 2 > total_words`).
    /// Returns `true` when word-budget pruning overflowed retained deltas needed by a lagging slot
    /// (clearing the history so [`TableRingModel`] transitions lagging slots to
    /// [`TableSync::FullRebuild`]).
    pub(super) fn prune(&mut self, min_gen: u64, total_words: usize) -> bool {
        let mut word_overflow = false;
        while let Some(&(entry_gen, _)) = self.entries.front() {
            let retired = entry_gen <= min_gen;
            let over_entries = self.entries.len() > MAX_HISTORY_ENTRIES;
            let over_words = self.words.saturating_mul(2) > total_words;
            if !retired && !over_entries && !over_words {
                break;
            }
            if over_words && !retired && !over_entries {
                word_overflow = true;
            }
            if let Some((_, mut batch)) = self.entries.pop_front() {
                self.words = self.words.saturating_sub(batch.len());
                if batch.capacity() <= MAX_RECYCLED_HISTORY_CAP
                    && self.pool.len() < MAX_HISTORY_ENTRIES
                {
                    batch.clear();
                    self.pool.push(batch);
                }
            }
        }
        if word_overflow {
            while let Some((_, mut batch)) = self.entries.pop_front() {
                self.words = self.words.saturating_sub(batch.len());
                if batch.capacity() <= MAX_RECYCLED_HISTORY_CAP
                    && self.pool.len() < MAX_HISTORY_ENTRIES
                {
                    batch.clear();
                    self.pool.push(batch);
                }
            }
        }
        word_overflow
    }

    /// Resolves pending deltas for `(from_gen, ..]` according to [`TableRingModel`]'s
    /// [`TableSync::ReplayDelta`] command, borrowing a single-generation batch in place or
    /// coalescing multi-generation deltas into `out`.
    pub(super) fn gather_replay(
        &self,
        from_gen: u64,
        total_words: usize,
        out: &mut Vec<WordWrite>,
    ) -> GatheredUpdates {
        let start = self
            .entries
            .partition_point(|&(entry_gen, _)| entry_gen <= from_gen);
        let pending = self.entries.len().saturating_sub(start);
        if pending == 0 {
            out.clear();
            return GatheredUpdates::Scratch;
        }
        if pending == 1 {
            // Steady-state single-generation update: borrow the already-sorted and deduplicated
            // history entry in place with zero copy or allocation.
            if self.entries[start].1.len().saturating_mul(2) > total_words {
                GatheredUpdates::Snapshot
            } else {
                GatheredUpdates::Single(start)
            }
        } else {
            out.clear();
            for (_, batch) in self.entries.range(start..) {
                out.extend_from_slice(batch);
            }
            coalesce_writes(out);
            if out.len().saturating_mul(2) > total_words {
                GatheredUpdates::Snapshot
            } else {
                GatheredUpdates::Scratch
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

/// Dense GPU-layout host mirror owned by [`PageTable`](super::PageTable) whenever its storage
/// backend exposes device or meta tensors.
///
/// Precomputes `word_offsets` and reuses `scratch_writes` / `scratch_updates` across steps to keep
/// steady-state table synchronization free of heap allocations.
pub struct DenseTableMirror {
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
    /// Reusable scratch buffer of `(word_offset, value)` writes passed to [`PageTableStorage`].
    scratch_updates: Vec<WordWrite>,
}

impl DenseTableMirror {
    /// Logical byte footprint of dense page tables for `layout`, `slots`, and `width`.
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

    pub(super) fn new(layout: &CacheLayout, slots: u32, width: u32) -> Result<Self> {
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
        })
    }

    pub(super) fn pages_offset(&self, index: usize) -> usize {
        pages_offset(&self.appended, self.slots, self.width, index)
    }

    pub(super) fn writable_offset(&self, index: usize) -> usize {
        let rows = self.slots + 1;
        self.pages_offset(index) + self.appended[index].layers * rows * self.width * 4
    }

    pub(super) fn state_offset(&self) -> usize {
        self.pages_offset(self.appended.len())
    }

    pub(super) fn aligns_offset(&self) -> usize {
        self.state_offset() + self.state.len() * 4
    }

    pub(super) fn total_words(&self) -> usize {
        (self.aligns_offset() + self.aligns.len() * 4) / 4
    }

    pub(super) fn appended_index(&self, class: u8) -> Result<usize> {
        self.appended
            .iter()
            .position(|appended| appended.class == class)
            .ok_or_else(|| Error::Invalid(format!("class {class} is no appended class")))
    }

    pub(super) fn row(&self, slot: u32) -> Result<usize> {
        let slot = slot as usize;
        if slot == 0 || slot > self.slots {
            return Err(Error::Invalid(format!(
                "request slot {slot} is outside the tables' slots 1..={}",
                self.slots
            )));
        }
        Ok(slot - 1)
    }

    pub(super) fn fill_snapshot_words(&self, out: &mut Vec<u32>) {
        out.clear();
        out.reserve(self.total_words());
        for appended in &self.appended {
            out.extend_from_slice(&appended.pages);
            out.extend_from_slice(&appended.writable);
        }
        out.extend_from_slice(&self.state);
        out.extend_from_slice(&self.aligns);
    }

    /// Validates all `entries` atomically, applies them to the host mirror, and populates
    /// `self.scratch_updates` when `collect_updates` is true (zero per-step heap allocations).
    /// Returns whether `self.scratch_updates` is non-empty.
    pub(super) fn apply_entries(
        &mut self,
        entries: &[TableEntry],
        collect_updates: bool,
    ) -> Result<bool> {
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
        if collect_updates {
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

        Ok(!self.scratch_updates.is_empty())
    }

    pub(super) fn scratch_updates(&self) -> &[WordWrite] {
        &self.scratch_updates
    }
}

/// The byte offset of appended class `index`'s page table in a slot; `appended.len()` gives the
/// state table's offset.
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
        let at = block.offset + offset;
        let entry = at / align.max(1);
        match u32::try_from(entry) {
            Ok(entry) if at.is_multiple_of(align) && entry != NO_PAGE => emit(index, entry),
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

/// Static-dispatched storage backend for [`PageTable`](super::PageTable).
pub trait PageTableStorage: Sized {
    /// Dense mirror state carried by [`PageTable`](super::PageTable) beside this backing:
    /// `()` (ZST) for [`HostTableStorage`], [`DenseTableMirror`] for device and meta backings.
    type Mirror;

    /// Whether this backing holds device storage requiring a CUDA stream on updates.
    fn has_device(&self) -> bool;

    /// Whether device tables are backed by hardware read-only [`DualMapping`] [`TableRing`].
    fn is_dual_protected(&self) -> bool {
        false
    }

    /// Number of slots in the underlying [`TableRing`] (`0` when not ring-backed).
    fn ring_depth(&self) -> usize {
        0
    }

    /// Currently active [`TableRing`] slot (`0` when not ring-backed).
    fn active_slot(&self) -> usize {
        0
    }

    /// Exact physical GPU bytes mapped by the underlying table backing (`0` for host/meta).
    fn mapped_bytes(&self) -> usize {
        0
    }

    /// Builds a U32 tensor view over `slot` at byte `offset` with `shape`.
    fn slot_tensor(&self, slot: usize, offset: usize, shape: &[usize]) -> Result<Tensor>;

    /// Applies coalesced word updates (with optional full-table snapshot fallback) to device
    /// storage on `stream`.
    fn sync_words(
        &mut self,
        updates: &[WordWrite],
        total_words: usize,
        snapshot: impl FnOnce(&mut Vec<u32>),
        stream: Option<&Stream>,
    ) -> Result<()>;

    fn record_read(&mut self, _slot: usize, _stream: &Stream) -> Result<()> {
        Err(Error::State("PageTable storage holds no TableRing"))
    }

    fn attach_read_lease(&mut self, _slot: usize, _pending: Event<Pending>) -> Result<()> {
        Err(Error::State("PageTable storage holds no TableRing"))
    }

    fn slot_busy(&mut self, _slot: usize) -> Result<bool> {
        Err(Error::State("PageTable storage holds no TableRing"))
    }

    fn drain_slot(&mut self, _slot: usize) -> Result<()> {
        Err(Error::State("PageTable storage holds no TableRing"))
    }

    fn advance_and_sync(
        &mut self,
        _updates: &[WordWrite],
        _total_words: usize,
        _snapshot: impl FnOnce(&mut Vec<u32>),
        _stream: &Stream,
    ) -> Result<usize> {
        Err(Error::State("PageTable storage holds no TableRing"))
    }

    fn stage_step(&mut self, _data: &StepDescData<'_>, _stream: &Stream) -> Result<StepDescView> {
        Err(Error::State(
            "PageTable storage holds no TableRing for staging StepDesc",
        ))
    }
}

/// Zero-sized host-only storage backing used by worker threads and runners.
#[derive(Clone, Copy, Debug, Default)]
pub struct HostTableStorage;

impl PageTableStorage for HostTableStorage {
    type Mirror = ();

    fn has_device(&self) -> bool {
        false
    }

    fn slot_tensor(&self, _slot: usize, _offset: usize, _shape: &[usize]) -> Result<Tensor> {
        Err(Error::State("host PageTable holds no device tensors"))
    }

    fn sync_words(
        &mut self,
        _updates: &[WordWrite],
        _total_words: usize,
        _snapshot: impl FnOnce(&mut Vec<u32>),
        _stream: Option<&Stream>,
    ) -> Result<()> {
        Ok(())
    }
}

/// Zero-sized meta storage backing for CPU tests and profile runs, producing aligned
/// `ops::meta_at` tensors and performing no device transfers.
#[derive(Clone, Copy, Debug, Default)]
pub struct MetaTableStorage;

impl PageTableStorage for MetaTableStorage {
    type Mirror = DenseTableMirror;

    fn has_device(&self) -> bool {
        false
    }

    fn slot_tensor(&self, _slot: usize, offset: usize, shape: &[usize]) -> Result<Tensor> {
        Ok(ops::meta_at(
            ops::allocator::ALIGNMENT + offset as u64,
            shape,
            DType::U32,
        )?)
    }

    fn sync_words(
        &mut self,
        _updates: &[WordWrite],
        _total_words: usize,
        _snapshot: impl FnOnce(&mut Vec<u32>),
        stream: Option<&Stream>,
    ) -> Result<()> {
        if stream.is_some() {
            return Err(Error::Invalid(
                "device tables are written on a stream exactly when they are on a device".into(),
            ));
        }
        Ok(())
    }
}

/// Hardware write-protected [`DualMapping`] [`TableRing`] storage backing driven directly by the
/// Verus-verified [`TableRingModel`] with bounded delta history and pre-allocated host scratch
/// buffers (zero per-step heap allocations).
pub struct TableRingStorage {
    pub(super) ring: TableRing,
    staging: Staging,
    pub(super) history: DeltaHistory,
    scratch_updates: Vec<WordWrite>,
    scratch_words: Vec<u32>,
    scratch_snapshot: Vec<u32>,
    scratch_step_desc: Vec<u8>,
}

impl TableRingStorage {
    /// Opens and initializes all ring slots coherent at generation 0 on `stream` (synchronized
    /// once at startup before serving begins).
    pub(super) fn open(
        mirror: &DenseTableMirror,
        layout: &CacheLayout,
        (slots, width): (u32, u32),
        step_desc: StepDescShape,
        queue_depth: usize,
        (device, stream): (DeviceId, &Stream),
        staging_bytes: usize,
    ) -> Result<Self> {
        let tables_bytes = DenseTableMirror::bytes(layout, slots, width) as usize;
        let desc_layout = StepDescLayout::new(layout, width, step_desc)?;
        let desc_bytes = desc_layout.total_bytes();
        let ring = TableRing::open(device, tables_bytes, desc_layout, queue_depth)?;

        let mut issued = Event::recording(stream);
        for slot in 0..ring.depth() {
            let rw = ring.rw_lease(slot)?;
            let whole = rw.slice(0, tables_bytes as u64)?;
            issued.join(platform::fill_u32(&whole, NO_PAGE, stream)?)?;
            for index in 0..mirror.appended.len() {
                let offset = mirror.writable_offset(index);
                let bits = bytemuck::cast_slice::<u32, u8>(&mirror.appended[index].writable);
                let to = whole.slice(offset as u64, bits.len() as u64)?;
                issued.join(platform::copy_from_host(&to, bits, stream)?)?;
            }
            if !mirror.aligns.is_empty() {
                let aligns = bytemuck::cast_slice::<u32, u8>(&mirror.aligns);
                let to = whole.slice(mirror.aligns_offset() as u64, aligns.len() as u64)?;
                issued.join(platform::copy_from_host(&to, aligns, stream)?)?;
            }
            if desc_bytes > 0 {
                let desc_rw = rw.slice(ring.step_desc_offset as u64, desc_bytes as u64)?;
                issued.join(platform::fill_u8(&desc_rw, 0, stream)?)?;
            }
        }
        issued.wait()?;

        // Allocated before the tables serve: a page-locked allocation while collectives run on the
        // device can deadlock with them (`runner::step::commit`).
        let staging = Staging::new(device, staging_bytes)?;
        Ok(Self {
            ring,
            staging,
            history: DeltaHistory::default(),
            scratch_updates: Vec::new(),
            scratch_words: Vec::new(),
            scratch_snapshot: Vec::new(),
            scratch_step_desc: vec![0_u8; desc_bytes],
        })
    }

    /// Executes the exact [`TableSync`] plan emitted by [`TableRingModel`] for `slot`, then prunes
    /// retired or excess history entries (notifying [`TableRingModel`] on word-budget overflow).
    fn execute_slot_sync(
        &mut self,
        slot: usize,
        sync: TableSync,
        total_words: usize,
        snapshot: impl FnOnce(&mut Vec<u32>),
        stream: &Stream,
    ) -> Result<()> {
        if sync != TableSync::UpToDate {
            let gathered = match sync {
                TableSync::UpToDate => unreachable!(),
                TableSync::FullRebuild { .. } => GatheredUpdates::Snapshot,
                TableSync::ReplayDelta { from_gen, .. } => {
                    self.history
                        .gather_replay(from_gen, total_words, &mut self.scratch_updates)
                }
            };

            let table_rw = self.ring.rw_lease(slot)?;
            match gathered {
                GatheredUpdates::Snapshot => {
                    snapshot(&mut self.scratch_snapshot);
                    self.staging
                        .copy_contiguous(&table_rw, 0, &self.scratch_snapshot, stream)?;
                }
                GatheredUpdates::Single(idx) => {
                    let updates: &[WordWrite] = &self.history.entries[idx].1;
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
                            self.staging.copy_contiguous(
                                &table_rw,
                                u64::from(first) * 4,
                                &self.scratch_words,
                                stream,
                            )?;
                        } else {
                            let limit = self.staging.capacity() / std::mem::size_of::<WordWrite>();
                            for chunk in updates.chunks(limit) {
                                self.staging.scatter(&table_rw, chunk, stream)?;
                            }
                        }
                    }
                }
                GatheredUpdates::Scratch => {
                    if !self.scratch_updates.is_empty() {
                        let first = self.scratch_updates[0].offset;
                        let last = self.scratch_updates[self.scratch_updates.len() - 1].offset;
                        let contiguous = self.scratch_updates.len() > 256
                            && (last - first) as usize + 1 == self.scratch_updates.len();
                        if contiguous {
                            self.scratch_words.clear();
                            self.scratch_words
                                .extend(self.scratch_updates.iter().map(|write| write.value));
                            self.staging.copy_contiguous(
                                &table_rw,
                                u64::from(first) * 4,
                                &self.scratch_words,
                                stream,
                            )?;
                        } else {
                            let limit = self.staging.capacity() / std::mem::size_of::<WordWrite>();
                            for chunk in self.scratch_updates.chunks(limit) {
                                self.staging.scatter(&table_rw, chunk, stream)?;
                            }
                        }
                    }
                }
            }
        }

        let min_gen = self.ring.min_synced_gen();
        if self.history.prune(min_gen, total_words) {
            self.ring.record_host_overflow();
        }
        Ok(())
    }
}

impl PageTableStorage for TableRingStorage {
    type Mirror = DenseTableMirror;

    fn has_device(&self) -> bool {
        true
    }

    fn is_dual_protected(&self) -> bool {
        true
    }

    fn ring_depth(&self) -> usize {
        self.ring.depth()
    }

    fn active_slot(&self) -> usize {
        self.ring.active_slot()
    }

    fn mapped_bytes(&self) -> usize {
        self.ring.mapped_bytes()
    }

    fn slot_tensor(&self, slot: usize, offset: usize, shape: &[usize]) -> Result<Tensor> {
        self.ring.ro_tensor(slot, offset, shape, DType::U32)
    }

    fn sync_words(
        &mut self,
        updates: &[WordWrite],
        total_words: usize,
        snapshot: impl FnOnce(&mut Vec<u32>),
        stream: Option<&Stream>,
    ) -> Result<()> {
        let Some(stream) = stream else {
            return Err(Error::Invalid(
                "device tables are written on a stream exactly when they are on a device".into(),
            ));
        };
        if !updates.is_empty() {
            let generation = self.ring.record_host_delta()?;
            self.history.record_slice(generation, updates);
        }
        let (slot, sync) = self.ring.sync_active()?;
        self.execute_slot_sync(slot, sync, total_words, snapshot, stream)
    }

    fn record_read(&mut self, slot: usize, stream: &Stream) -> Result<()> {
        self.ring.record_read(slot, stream)
    }

    fn attach_read_lease(&mut self, slot: usize, pending: Event<Pending>) -> Result<()> {
        self.ring.attach_read_lease(slot, pending)
    }

    fn slot_busy(&mut self, slot: usize) -> Result<bool> {
        self.ring.slot_busy(slot)
    }

    fn drain_slot(&mut self, slot: usize) -> Result<()> {
        self.ring.drain_slot(slot)
    }

    fn advance_and_sync(
        &mut self,
        updates: &[WordWrite],
        total_words: usize,
        snapshot: impl FnOnce(&mut Vec<u32>),
        stream: &Stream,
    ) -> Result<usize> {
        if !updates.is_empty() {
            let generation = self.ring.record_host_delta()?;
            self.history.record_slice(generation, updates);
        }
        let (slot, sync) = self.ring.acquire_next()?;
        self.execute_slot_sync(slot, sync, total_words, snapshot, stream)?;
        Ok(slot)
    }

    fn stage_step(&mut self, data: &StepDescData<'_>, stream: &Stream) -> Result<StepDescView> {
        let slot = self.ring.active_slot();
        self.ring.drain_slot(slot)?;
        self.ring
            .step_desc
            .pack_into(data, &mut self.scratch_step_desc)?;
        let rw = self.ring.rw_lease(slot)?;
        self.staging.copy_bytes(
            &rw,
            self.ring.step_desc_offset as u64,
            &self.scratch_step_desc,
            stream,
        )?;
        self.ring.step_desc_view(slot, data.rows, data.tokens)
    }
}

/// Unprotected linear device storage backing (`write_protection = "off"`).
pub struct LinearTableStorage {
    linear: Arc<Storage>,
    staging: Staging,
    scratch_updates: Vec<WordWrite>,
    scratch_words: Vec<u32>,
}

impl LinearTableStorage {
    pub(super) fn open(
        mirror: &DenseTableMirror,
        layout: &CacheLayout,
        (slots, width): (u32, u32),
        (device, stream): (DeviceId, &Stream),
        staging_bytes: usize,
    ) -> Result<Self> {
        let tables_bytes = DenseTableMirror::bytes(layout, slots, width) as usize;
        let storage = Storage::linear(device, tables_bytes.max(4))?;

        let mut issued = Event::recording(stream);
        let whole = storage.lease().slice(0, tables_bytes as u64)?;
        issued.join(platform::fill_u32(&whole, NO_PAGE, stream)?)?;
        for index in 0..mirror.appended.len() {
            let offset = mirror.writable_offset(index);
            let bits = bytemuck::cast_slice::<u32, u8>(&mirror.appended[index].writable);
            let to = whole.slice(offset as u64, bits.len() as u64)?;
            issued.join(platform::copy_from_host(&to, bits, stream)?)?;
        }
        if !mirror.aligns.is_empty() {
            let aligns = bytemuck::cast_slice::<u32, u8>(&mirror.aligns);
            let to = whole.slice(mirror.aligns_offset() as u64, aligns.len() as u64)?;
            issued.join(platform::copy_from_host(&to, aligns, stream)?)?;
        }
        issued.wait()?;

        Ok(Self {
            linear: storage,
            staging: Staging::new(device, staging_bytes)?,
            scratch_updates: Vec::new(),
            scratch_words: Vec::new(),
        })
    }
}

impl PageTableStorage for LinearTableStorage {
    type Mirror = DenseTableMirror;

    fn has_device(&self) -> bool {
        true
    }

    fn mapped_bytes(&self) -> usize {
        self.linear.bytes()
    }

    fn slot_tensor(&self, _slot: usize, offset: usize, shape: &[usize]) -> Result<Tensor> {
        // SAFETY: `linear` owns this storage for as long as the tensor's lease lives.
        Ok(unsafe { self.linear.external(offset, shape, DType::U32)? })
    }

    fn sync_words(
        &mut self,
        updates: &[WordWrite],
        _total_words: usize,
        _snapshot: impl FnOnce(&mut Vec<u32>),
        stream: Option<&Stream>,
    ) -> Result<()> {
        let Some(stream) = stream else {
            return Err(Error::Invalid(
                "device tables are written on a stream exactly when they are on a device".into(),
            ));
        };
        if updates.is_empty() {
            return Ok(());
        }
        self.scratch_updates.clear();
        self.scratch_updates.extend_from_slice(updates);
        coalesce_writes(&mut self.scratch_updates);

        let dst = self.linear.lease();
        let first = self.scratch_updates[0].offset;
        let last = self.scratch_updates[self.scratch_updates.len() - 1].offset;
        // Small contiguous runs (<= 256 words) stay on zero-copy `scatter_linear` so they avoid a
        // Compute <-> Copy Engine H2D handoff on the compute stream.
        let contiguous = self.scratch_updates.len() > 256
            && (last - first) as usize + 1 == self.scratch_updates.len();
        if contiguous {
            self.scratch_words.clear();
            self.scratch_words
                .extend(self.scratch_updates.iter().map(|write| write.value));
            self.staging.copy_bytes(
                &dst,
                u64::from(first) * 4,
                bytemuck::cast_slice(&self.scratch_words),
                stream,
            )?;
        } else {
            let limit = self.staging.capacity() / std::mem::size_of::<WordWrite>();
            for chunk in self.scratch_updates.chunks(limit) {
                self.staging.scatter_linear(&dst, chunk, stream)?;
            }
        }
        Ok(())
    }
}

/// Static enum dispatch over [`TableRingStorage`], [`LinearTableStorage`], and
/// [`MetaTableStorage`] for runtime-configured cache owners (`KvCacheMemory`).
pub enum DeviceTableStorage {
    Ring(Box<TableRingStorage>),
    Linear(LinearTableStorage),
    Meta(MetaTableStorage),
}

impl PageTableStorage for DeviceTableStorage {
    type Mirror = DenseTableMirror;

    fn has_device(&self) -> bool {
        match self {
            Self::Ring(ring) => ring.has_device(),
            Self::Linear(linear) => linear.has_device(),
            Self::Meta(meta) => meta.has_device(),
        }
    }

    fn is_dual_protected(&self) -> bool {
        match self {
            Self::Ring(ring) => ring.is_dual_protected(),
            Self::Linear(linear) => linear.is_dual_protected(),
            Self::Meta(meta) => meta.is_dual_protected(),
        }
    }

    fn ring_depth(&self) -> usize {
        match self {
            Self::Ring(ring) => ring.ring_depth(),
            Self::Linear(linear) => linear.ring_depth(),
            Self::Meta(meta) => meta.ring_depth(),
        }
    }

    fn active_slot(&self) -> usize {
        match self {
            Self::Ring(ring) => ring.active_slot(),
            Self::Linear(linear) => linear.active_slot(),
            Self::Meta(meta) => meta.active_slot(),
        }
    }

    fn mapped_bytes(&self) -> usize {
        match self {
            Self::Ring(ring) => ring.mapped_bytes(),
            Self::Linear(linear) => linear.mapped_bytes(),
            Self::Meta(meta) => meta.mapped_bytes(),
        }
    }

    fn slot_tensor(&self, slot: usize, offset: usize, shape: &[usize]) -> Result<Tensor> {
        match self {
            Self::Ring(ring) => ring.slot_tensor(slot, offset, shape),
            Self::Linear(linear) => linear.slot_tensor(slot, offset, shape),
            Self::Meta(meta) => meta.slot_tensor(slot, offset, shape),
        }
    }

    fn sync_words(
        &mut self,
        updates: &[WordWrite],
        total_words: usize,
        snapshot: impl FnOnce(&mut Vec<u32>),
        stream: Option<&Stream>,
    ) -> Result<()> {
        match self {
            Self::Ring(ring) => ring.sync_words(updates, total_words, snapshot, stream),
            Self::Linear(linear) => linear.sync_words(updates, total_words, snapshot, stream),
            Self::Meta(meta) => meta.sync_words(updates, total_words, snapshot, stream),
        }
    }

    fn record_read(&mut self, slot: usize, stream: &Stream) -> Result<()> {
        match self {
            Self::Ring(ring) => ring.record_read(slot, stream),
            Self::Linear(linear) => linear.record_read(slot, stream),
            Self::Meta(meta) => meta.record_read(slot, stream),
        }
    }

    fn attach_read_lease(&mut self, slot: usize, pending: Event<Pending>) -> Result<()> {
        match self {
            Self::Ring(ring) => ring.attach_read_lease(slot, pending),
            Self::Linear(linear) => linear.attach_read_lease(slot, pending),
            Self::Meta(meta) => meta.attach_read_lease(slot, pending),
        }
    }

    fn slot_busy(&mut self, slot: usize) -> Result<bool> {
        match self {
            Self::Ring(ring) => ring.slot_busy(slot),
            Self::Linear(linear) => linear.slot_busy(slot),
            Self::Meta(meta) => meta.slot_busy(slot),
        }
    }

    fn drain_slot(&mut self, slot: usize) -> Result<()> {
        match self {
            Self::Ring(ring) => ring.drain_slot(slot),
            Self::Linear(linear) => linear.drain_slot(slot),
            Self::Meta(meta) => meta.drain_slot(slot),
        }
    }

    fn advance_and_sync(
        &mut self,
        updates: &[WordWrite],
        total_words: usize,
        snapshot: impl FnOnce(&mut Vec<u32>),
        stream: &Stream,
    ) -> Result<usize> {
        match self {
            Self::Ring(ring) => ring.advance_and_sync(updates, total_words, snapshot, stream),
            Self::Linear(linear) => linear.advance_and_sync(updates, total_words, snapshot, stream),
            Self::Meta(meta) => meta.advance_and_sync(updates, total_words, snapshot, stream),
        }
    }

    fn stage_step(&mut self, data: &StepDescData<'_>, stream: &Stream) -> Result<StepDescView> {
        match self {
            Self::Ring(ring) => ring.stage_step(data, stream),
            Self::Linear(linear) => linear.stage_step(data, stream),
            Self::Meta(meta) => meta.stage_step(data, stream),
        }
    }
}
