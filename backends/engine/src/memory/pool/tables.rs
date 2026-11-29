//! The rank's device tables: the copy of its host tables ([`crate::memory::tables`]) the kernels
//! address the arena through.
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
//! page: a bucket's padding rows gather it. The tables are kept on the host always and mirrored on
//! the device of an arena that holds one; a change writes the entries it touches, once, on the
//! stream of the batch that reads them next.
//!
//! The words a write touches are staged in page-locked host memory and applied in stream order
//! ([`Staging`]): the write returns at once, whatever the batch the stream still runs, so a step
//! whose placement changed many rows (a block crossing, where every request gains a new block and
//! checkpoint column) launches behind the batch before it rather than after it ends. A single
//! contiguous run copies directly in one `cuMemcpyAsync`; multi-run updates copy one contiguous
//! `(word_offset, value)` list to a mirrored device staging ring and scatter on the GPU in one
//! launch, avoiding both the hundreds of per-range `cuMemcpyAsync` calls and host-ended
//! `cuMemcpyBatchAsync_v2`.

use std::collections::VecDeque;
use std::ffi::c_void;
use std::sync::Arc;

use platform::{
    Behind, CopyBatch, Device, DeviceAllocation, DeviceId, Function, LaunchConfig, Lease, Library,
    PinnedBuffer, Stream,
};
use storage::runtime::Page;
use tensor::{DType, Tensor};

use super::layout::CacheLayout;
use crate::error::{Error, Result};
use crate::memory::allocation::Storage;
use crate::memory::tables::Change;

/// A table entry that names no page (`evoserve` kernels read `u32::MAX` as none).
pub(crate) const NO_PAGE: u32 = u32::MAX;

/// The page-locked and device-staging bytes a rank's tables stage their writes in: a block
/// crossing of 128 request slots touches ~9,344 words (~75 KiB of `(offset, value)` pairs), far
/// within it; a write larger than the ring is staged in parts, each waiting for room.
pub(crate) const STAGING_BYTES: usize = 4 << 20;

/// One 32-bit word update at a word offset from the start of [`PageTables::device`].
#[repr(C, align(8))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct WordWrite {
    offset: u32,
    value: u32,
}

/// Minimal PTX kernel scattering `(word_offset: u32, value: u32)` pairs from the device staging
/// ring into the page-table storage in one stream-ordered launch.
const SCATTER_U32_PTX: &[u8] = br#"
.version 7.0
.target sm_80
.address_size 64

.visible .entry scatter_u32(
    .param .u64 param_dst,
    .param .u64 param_pairs,
    .param .u32 param_count
)
{
    .reg .pred %p<2>;
    .reg .b32  %r<6>;
    .reg .b64  %rd<8>;

    mov.u32        %r0, %ctaid.x;
    mov.u32        %r1, %ntid.x;
    mov.u32        %r2, %tid.x;
    mad.lo.u32     %r3, %r0, %r1, %r2;
    ld.param.u32   %r4, [param_count];
    setp.ge.u32    %p0, %r3, %r4;
    @%p0 bra       DONE;

    ld.param.u64   %rd0, [param_dst];
    ld.param.u64   %rd1, [param_pairs];

    mul.wide.u32   %rd2, %r3, 8;
    add.u64        %rd3, %rd1, %rd2;
    ld.global.v2.u32 {%r5, %r2}, [%rd3];

    mul.wide.u32   %rd4, %r5, 4;
    add.u64        %rd5, %rd0, %rd4;
    st.global.u32  [%rd5], %r2;

DONE:
    ret;
}
"#;

/// Page-locked host ring and mirrored device staging ring that apply table writes in stream order
/// without issuing hundreds of per-range `cuMemcpyAsync` calls or host-ended `cuMemcpyBatchAsync_v2`.
///
/// Both buffers share the same `[start, end)` ring offsets and [`held`]: a region returns only
/// once the stream is observed past the point recorded after its copy (and scatter launch), and
/// the held [`Behind`] keeps the host ring, device ring, and tables' [`Lease`]s alive until that
/// point. A write that finds no free region waits for the oldest held point.
struct Staging {
    memory: Arc<PinnedBuffer>,
    device: Arc<DeviceAllocation>,
    scatter: Function,
    /// Where the next region begins (rounded up to 8-byte alignment before allocation).
    head: usize,
    /// The regions held, oldest first: their bytes `[start, end)` and their copy/scatter work
    /// behind the point recorded after it.
    held: VecDeque<(usize, usize, Behind)>,
}

impl Staging {
    /// A mirrored host/device ring of `bytes` bytes on `device`, with the `scatter_u32` kernel
    /// loaded in `device`'s primary context.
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
            device: Arc::new(DeviceAllocation::linear(device, bytes)?),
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

    /// Copies one contiguous run of 32-bit words directly to `tables` at `offset` via the pinned
    /// ring in one `CopyBatch`, holding the ring and tables leases until `stream` passes the copy.
    fn copy_contiguous(
        &mut self,
        tables: &Lease,
        offset: u64,
        words: &[u32],
        stream: &Stream,
    ) -> Result<()> {
        let bytes = words.len() * 4;
        let start = self.region(bytes)?;
        let ring = self.memory.lease();
        // SAFETY: `[start, start + bytes)` lies inside the unleased region returned by `region`.
        unsafe {
            std::ptr::copy_nonoverlapping(
                words.as_ptr().cast::<u8>(),
                self.memory.as_ptr().add(start),
                bytes,
            );
        }
        let mut batch = CopyBatch::new();
        batch.push(
            tables.slice(offset, bytes as u64)?,
            ring.slice(start as u64, bytes as u64)?,
        )?;
        let copies = batch.submit(stream)?.behind()?;
        self.held.push_back((start, start + bytes, copies));
        Ok(())
    }

    /// Scatters `writes` into `tables` on `stream` with one contiguous `CopyBatch` into the
    /// mirrored device staging ring followed by one `scatter_u32` launch. `writes.len() * 8` must
    /// fit the ring and every `offset` in `writes` must be unique.
    fn scatter(&mut self, tables: &Lease, writes: &[WordWrite], stream: &Stream) -> Result<()> {
        let bytes = std::mem::size_of_val(writes);
        let start = self.region(bytes)?;
        let ring = self.memory.lease();
        let dev_ring = self.device.lease();
        // SAFETY: `[start, start + bytes)` lies inside the unleased region returned by `region`.
        unsafe {
            std::ptr::copy_nonoverlapping(
                writes.as_ptr().cast::<u8>(),
                self.memory.as_ptr().add(start),
                bytes,
            );
        }
        let mut batch = CopyBatch::new();
        batch.push(
            dev_ring.slice(start as u64, bytes as u64)?,
            ring.slice(start as u64, bytes as u64)?,
        )?;
        let mut issued = batch.submit(stream)?;
        // Hold `tables`'s lease alongside the host and device staging leases until the scatter
        // kernel below passes the stream point.
        issued.hold(tables.clone());

        let count = u32::try_from(writes.len())
            .map_err(|_| Error::Invalid("table scatter count exceeds u32".into()))?;
        let threads = 256_u32;
        let grid = count.div_ceil(threads);
        let mut dst = tables.address();
        let mut pairs = self.device.address() + start as u64;
        let mut n = count;
        let mut params: [*mut c_void; 3] = [
            std::ptr::from_mut(&mut dst).cast(),
            std::ptr::from_mut(&mut pairs).cast(),
            std::ptr::from_mut(&mut n).cast(),
        ];
        let config = LaunchConfig::new([grid, 1, 1], [threads, 1, 1]);
        // SAFETY: `params` matches `scatter_u32(u64 dst, u64 pairs, u32 count)`, `dst` is the
        // tables' device storage (leased above), `pairs` holds `count` valid unique `(offset,
        // value)` entries in the leased device staging region, and the stream orders the launch
        // after the copy above.
        unsafe { self.scatter.launch_ex(stream, &config, &mut params) }?;

        let done = issued.behind()?;
        self.held.push_back((start, start + bytes, done));
        Ok(())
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

/// The device tables: see the module documentation.
pub(crate) struct PageTables {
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
    /// Every table on the device in one storage, in the order: each appended class's pages and
    /// writable bits, the state table, the alignments; `None` for tables that hold no device.
    device: Option<Arc<Storage>>,
    /// Where the writes to the device tables are staged; `None` for tables that hold no device.
    staging: Option<Staging>,
}

impl PageTables {
    /// The device bytes of the tables of `layout` for `slots` request slots and rows of `width`
    /// blocks.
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

        let appended = layout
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

        Ok(Self {
            slots,
            width,
            columns: width + 1,
            appended,
            overwritten,
            state: vec![NO_PAGE; rows * fields * (width + 1)],
            aligns,
            device: None,
            staging: None,
        })
    }

    /// The tables as [`Self::meta`] makes them, mirrored on `device`: allocated there and
    /// initialized on `stream`, which is synchronized before returning, their writes staged in
    /// `staging` page-locked bytes ([`STAGING_BYTES`] when serving).
    pub(crate) fn open(
        layout: &CacheLayout,
        (slots, width): (u32, u32),
        (device, stream): (DeviceId, &Stream),
        staging: usize,
    ) -> Result<Self> {
        let mut tables = Self::meta(layout, slots, width)?;
        let storage = Storage::linear(device, Self::bytes(layout, slots, width) as usize)?;

        // Every word but the writable bits and the alignments names no page: the whole storage
        // is filled with `NO_PAGE`, then the writable bits cleared and the alignments written.
        let words = Self::bytes(layout, slots, width) as usize / 4;
        let whole = storage.lease().slice(0, words as u64 * 4)?;
        let mut issued = platform::fill_u32(&whole, NO_PAGE, stream)?;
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

        tables.device = Some(storage);
        // Allocated before the tables serve: a page-locked allocation while collectives run on
        // the device can deadlock with them (`runner::step::readback`).
        tables.staging = Some(Staging::new(device, staging)?);
        Ok(tables)
    }

    /// The byte offset of appended class `index`'s page table in the device storage.
    fn pages_offset(&self, index: usize) -> usize {
        pages_offset(&self.appended, self.slots, self.width, index)
    }

    /// The byte offset of appended class `index`'s writable bits in the device storage.
    fn writable_offset(&self, index: usize) -> usize {
        let rows = self.slots + 1;
        self.pages_offset(index) + self.appended[index].layers * rows * self.width * 4
    }

    /// The byte offset of the state table in the device storage.
    fn state_offset(&self) -> usize {
        self.pages_offset(self.appended.len())
    }

    /// The byte offset of the alignments in the device storage.
    fn aligns_offset(&self) -> usize {
        self.state_offset() + self.state.len() * 4
    }

    /// The tensor of `shape` U32 at `offset` of the device storage, or a meta tensor.
    fn tensor(&self, offset: usize, shape: &[usize]) -> Result<Tensor> {
        match &self.device {
            // SAFETY: the tables own the storage for as long as they live, and its holder keeps
            // them for as long as a tensor over them is in use; only `apply` writes it, in stream
            // order.
            Some(storage) => unsafe { storage.external(offset, shape, DType::U32) },
            None => Ok(ops::meta_at(0, shape, DType::U32)?),
        }
    }

    /// The index of appended class `class` among the appended classes.
    fn appended_index(&self, class: u8) -> Result<usize> {
        self.appended
            .iter()
            .position(|appended| appended.class == class)
            .ok_or_else(|| Error::Invalid(format!("class {class} is no appended class")))
    }

    /// Appended class `class`'s page table, `[layers, slots + 1, width]` U32.
    pub(crate) fn pages(&self, class: u8) -> Result<Tensor> {
        let index = self.appended_index(class)?;
        let shape = [self.appended[index].layers, self.slots + 1, self.width];
        self.tensor(self.pages_offset(index), &shape)
    }

    /// Appended class `class`'s writable bits, `[slots + 1, width]` U32.
    pub(crate) fn writable(&self, class: u8) -> Result<Tensor> {
        let index = self.appended_index(class)?;
        self.tensor(self.writable_offset(index), &[self.slots + 1, self.width])
    }

    /// The state table, `[slots + 1, columns, fields]` U32, and the alignments, `[fields]` U32;
    /// `None` for a model of no overwritten context.
    pub(crate) fn state(&self) -> Result<Option<(Tensor, Tensor)>> {
        if self.aligns.is_empty() {
            return Ok(None);
        }
        let fields = self.aligns.len();
        let table = self.tensor(self.state_offset(), &[self.slots + 1, self.columns, fields])?;
        let aligns = self.tensor(self.aligns_offset(), &[fields])?;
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
    ///
    /// # Errors
    ///
    /// A slot outside the tables' slots or a field outside the state table's.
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

    /// Writes `changes` into the tables: each change of an appended class sets the entry of its
    /// block in every layer's table to its page's index (or [`NO_PAGE`]) and the block's writable
    /// bit, each change of an overwritten class sets the column of its position of every field
    /// of the class. Every change is checked first, and nothing changes when one is refused.
    ///
    /// # Errors
    ///
    /// A change of a slot outside the tables' slots, of a position past a row, of pages other than
    /// one block of its class, or of a page that does not lie at its class's alignment; tables on
    /// a device written without a stream, or the reverse.
    pub(crate) fn apply(&mut self, changes: &[Change], stream: Option<&Stream>) -> Result<()> {
        if self.device.is_some() != stream.is_some() {
            return Err(Error::Invalid(
                "device tables are written on a stream exactly when they are on a device".into(),
            ));
        }

        // Every write as `(table, word, value)`: table `i < appended` its page table, `appended +
        // i` its writable bits, `2 · appended` the state table.
        let count = self.appended.len();
        let mut writes = Vec::new();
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
                if position >= self.width {
                    return Err(refusal(format!("a row holds {} blocks", self.width)));
                }
                let entries = indices(
                    change.pages.as_deref(),
                    (appended.block, &appended.offsets),
                    |_| appended.align,
                )
                .map_err(refusal)?;
                let rows = self.slots + 1;
                for (layer, entry) in entries.into_iter().enumerate() {
                    let word = (layer * rows + row) * self.width + position;
                    writes.push((index, word, entry));
                }
                let writable = u32::from(change.pages.is_some() && change.writable);
                writes.push((count + index, row * self.width + position, writable));
                continue;
            }

            let Some((_, first, block)) = self
                .overwritten
                .iter()
                .find(|(class, ..)| *class == change.class)
            else {
                return Err(refusal("the arena holds no such class".to_owned()));
            };
            if position >= self.columns {
                return Err(refusal(format!(
                    "a state row holds {} columns",
                    self.columns
                )));
            }
            let entries = indices(
                change.pages.as_deref(),
                (block.bytes, &block.offsets),
                |field| block.aligns[field],
            )
            .map_err(refusal)?;
            let fields = self.aligns.len();
            for (field, entry) in entries.into_iter().enumerate() {
                let word = (row * self.columns + position) * fields + first + field;
                writes.push((2 * count, word, entry));
            }
        }

        // Apply every write to the host mirror, collecting `(storage_word_offset, value)` pairs
        // only when a device mirror is present.
        let device_present = self.device.is_some() && self.staging.is_some() && stream.is_some();
        let mut table_word_offsets = Vec::new();
        if device_present {
            table_word_offsets.resize(2 * count + 1, 0_usize);
            for index in 0..count {
                let pages_at = pages_offset(&self.appended, self.slots, self.width, index);
                let writable_at =
                    pages_at + self.appended[index].layers * (self.slots + 1) * self.width * 4;
                table_word_offsets[index] = pages_at / 4;
                table_word_offsets[count + index] = writable_at / 4;
            }
            table_word_offsets[2 * count] =
                pages_offset(&self.appended, self.slots, self.width, count) / 4;
        }

        let mut updates = if device_present {
            Vec::with_capacity(writes.len())
        } else {
            Vec::new()
        };
        for (table, word, value) in writes {
            let host = match table {
                index if index < count => &mut self.appended[index].pages,
                index if index < 2 * count => &mut self.appended[index - count].writable,
                _ => &mut self.state,
            };
            host[word] = value;
            if device_present {
                let offset = u32::try_from(table_word_offsets[table] + word).map_err(|_| {
                    Error::Invalid("device table word offset exceeds 32-bit scatter range".into())
                })?;
                updates.push(WordWrite { offset, value });
            }
        }

        if let (Some(storage), Some(staging), Some(stream)) =
            (&self.device, self.staging.as_mut(), stream)
        {
            if updates.is_empty() {
                return Ok(());
            }
            let tables = storage.lease();
            // Stable sort by word offset, then keep the last write for each duplicate offset so
            // parallel GPU scatter stores never race on the same word.
            updates.sort_by_key(|write| write.offset);
            let mut unique = 0;
            for i in 0..updates.len() {
                if unique > 0 && updates[unique - 1].offset == updates[i].offset {
                    updates[unique - 1] = updates[i];
                } else {
                    updates[unique] = updates[i];
                    unique += 1;
                }
            }
            updates.truncate(unique);

            let first = updates[0].offset;
            let last = updates[updates.len() - 1].offset;
            let contiguous = (last - first) as usize + 1 == updates.len();
            if contiguous {
                let words: Vec<u32> = updates.iter().map(|write| write.value).collect();
                let limit = staging.capacity() / 4;
                let mut at = 0;
                while at < words.len() {
                    let part = (words.len() - at).min(limit);
                    let offset = (u64::from(first) + at as u64) * 4;
                    staging.copy_contiguous(&tables, offset, &words[at..at + part], stream)?;
                    at += part;
                }
            } else {
                let limit = staging.capacity() / std::mem::size_of::<WordWrite>();
                for chunk in updates.chunks(limit) {
                    staging.scatter(&tables, chunk, stream)?;
                }
            }
        }
        Ok(())
    }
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

/// The table entries of the pages of one block, `pages` as the buffer pool placed it: one range
/// of `bytes`, page `i` at `offsets[i]` in it and at alignment `align(i)`; [`NO_PAGE`] each for
/// no block.
fn indices(
    pages: Option<&[Page]>,
    (bytes, offsets): (u64, &[u64]),
    align: impl Fn(usize) -> u64,
) -> std::result::Result<Vec<u32>, String> {
    let Some(pages) = pages else {
        return Ok(vec![NO_PAGE; offsets.len()]);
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

    offsets
        .iter()
        .enumerate()
        .map(|(index, &offset)| {
            let align = align(index);
            let at = block.offset + offset;
            let entry = at / align.max(1);
            match u32::try_from(entry) {
                Ok(entry) if at.is_multiple_of(align) && entry != NO_PAGE => Ok(entry),
                _ => Err(format!(
                    "its page at byte {at} does not lie at a multiple of its alignment {align} a \
                     table entry counts"
                )),
            }
        })
        .collect()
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
    /// block, apart from the block's other pages. Shown for Qwen3.6-35B-A3B on one of four
    /// tensor ranks (ten attention layers of one 256-wide key and value head in BF16, thirty gated
    /// delta layers of a 3 x 2048 convolution window and 8 heads of 128 x 128 state matrices) and
    /// a dense model of 36 attention layers of two 128-wide heads, in blocks of 64 positions.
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
                field("matrices", &[8, 128, 128])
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

        // The device storage read back whole.
        let words = PageTables::bytes(&layout, slots, width) as usize / 4;
        let mut device_words = vec![0_u32; words];
        let storage = tables.device.as_ref().unwrap();
        platform::copy_to_host(
            bytemuck::cast_slice_mut(&mut device_words),
            &storage.lease().slice(0, (words * 4) as u64).unwrap(),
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
        platform::copy_to_host(
            bytemuck::cast_slice_mut(&mut after_dup),
            &tables
                .device
                .as_ref()
                .unwrap()
                .lease()
                .slice(0, (words * 4) as u64)
                .unwrap(),
            &stream,
        )
        .unwrap();
        assert_eq!(&after_dup[..pages_len], &tables.appended[0].pages[..]);
        assert_eq!(
            &after_dup[state_at..state_at + tables.state.len()],
            &tables.state[..]
        );
    }
}
