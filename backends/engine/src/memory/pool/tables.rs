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
//! The words a write touches are staged in page-locked host memory and copied in stream order
//! ([`Staging`]): the write returns at once, whatever the batch the stream still runs, so a step
//! whose placement changed many rows (a block crossing, where every request gains a checkpoint
//! column) launches behind the batch before it rather than after it ends. Each run of consecutive
//! touched words is one copy; a column of the state table is one run.

use std::collections::{BTreeSet, VecDeque};
use std::sync::Arc;

use platform::{
    CopyBatch, DeviceId, Event, EventFlags, PinnedBuffer, SourceOrder, Stream, memcpy_async,
    memset_d32,
};
use storage::runtime::Page;
use tensor::{DType, Tensor};

use super::layout::CacheLayout;
use crate::error::{Error, Result};
use crate::memory::allocation::Storage;
use crate::memory::tables::Change;

/// A table entry that names no page (`evoserve` kernels read `u32::MAX` as none).
pub(crate) const NO_PAGE: u32 = u32::MAX;

/// The page-locked bytes a rank's tables stage their writes in: a block crossing of 128 request
/// slots touches about 128 runs of a few hundred bytes, far within it; a write larger than the ring
/// is staged in parts, each waiting for room.
pub(crate) const STAGING_BYTES: usize = 4 << 20;

/// Page-locked host memory the device tables' writes are staged in and the device reads in stream
/// order, a ring of regions. Each run is its own `cuMemcpyAsync`, which from page-locked memory
/// returns at once: a batched `cuMemcpyBatchAsync_v2` of host sources, read in stream order or
/// during the call, has the channel's host interface fault on GB200 with libcuda 580.82.07 once
/// several devices serve ([`platform::CopyBatch::submit`]). A write leases the region it stages its
/// words in from the moment it fills it; the lease returns only once the stream is observed past
/// the event recorded after the region's copies, and a region is filled only where no lease
/// holds a byte. A write that finds no room waits for the oldest lease's event.
struct Staging {
    memory: PinnedBuffer,
    /// Where the next region begins.
    head: usize,
    /// The regions leased, oldest first: their bytes `[start, end)` and the event recorded after
    /// their copies.
    leases: VecDeque<(usize, usize, Event)>,
}

impl Staging {
    /// A ring of `bytes` page-locked bytes, allocated through `device`'s primary context.
    fn new(device: DeviceId, bytes: usize) -> Result<Self> {
        Ok(Self {
            memory: PinnedBuffer::new(device, bytes)?,
            head: 0,
            leases: VecDeque::new(),
        })
    }

    /// The ring's bytes.
    fn capacity(&self) -> usize {
        self.memory.len()
    }

    /// The start of a region of `bytes` (at most the ring's) that no lease holds: returns every
    /// lease whose event the device passed, then waits for the oldest one until the region at
    /// the head, or at the ring's start once the head leaves too few bytes, is free.
    fn region(&mut self, bytes: usize) -> Result<usize> {
        loop {
            while let Some((_, _, event)) = self.leases.front() {
                if !event.query()? {
                    break;
                }
                self.leases.pop_front();
            }
            let start = if self.head + bytes <= self.capacity() {
                self.head
            } else {
                0
            };
            let end = start + bytes;
            if self
                .leases
                .iter()
                .all(|&(leased, until, _)| until <= start || leased >= end)
            {
                self.head = end;
                return Ok(start);
            }
            match self.leases.pop_front() {
                Some((_, _, event)) => event.synchronize()?,
                None => {
                    return Err(Error::Invalid(format!(
                        "a table write of {bytes} bytes in a staging ring of {}",
                        self.capacity()
                    )));
                }
            }
        }
    }

    /// Copies `runs`, each `(device address, words)`, through one region of the ring to the
    /// device on `stream` in stream order, and leases the region until the stream passes them.
    /// The runs' bytes fit the ring.
    fn copy(&mut self, runs: &[(u64, &[u32])], stream: &Stream) -> Result<()> {
        let bytes: usize = runs.iter().map(|(_, words)| words.len() * 4).sum();
        let start = self.region(bytes)?;

        let mut at = start;
        for &(address, words) in runs {
            let length = words.len() * 4;
            // SAFETY: `[at, at + length)` lies inside the region `region` returned, which no
            // lease holds: no copy the device has not passed reads it.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    words.as_ptr().cast::<u8>(),
                    self.memory.as_ptr().add(at),
                    length,
                );
            }
            // SAFETY: the destination is a range of the tables' storage, and the source lies in
            // the leased region, which is not filled again before the event recorded next is
            // observed passed.
            unsafe { memcpy_async(address, self.memory.address() + at as u64, length, stream) }?;
            at += length;
        }
        let event = Event::new(EventFlags::default());
        event.record(stream)?;
        self.leases.push_back((start, start + bytes, event));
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
        // SAFETY: the fill spans exactly the storage just allocated; the stream is drained below.
        unsafe { memset_d32(storage.address(), NO_PAGE, words, stream) }?;
        let mut batch = CopyBatch::new(SourceOrder::DuringCall);
        for index in 0..tables.appended.len() {
            let offset = tables.writable_offset(index);
            let bits = &tables.appended[index].writable;
            batch.push(
                storage.address() + offset as u64,
                bits.as_ptr() as u64,
                bits.len() * 4,
            );
        }
        if !tables.aligns.is_empty() {
            batch.push(
                storage.address() + tables.aligns_offset() as u64,
                tables.aligns.as_ptr() as u64,
                tables.aligns.len() * 4,
            );
        }
        // SAFETY: the destinations are distinct ranges of the storage just allocated, and the host
        // vectors are read during the call.
        unsafe { batch.submit(stream) }?;
        stream.synchronize()?;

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

        // The words each write touches, by table, written on the host.
        let mut touched: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); 2 * count + 1];
        for (table, word, value) in writes {
            let host = match table {
                index if index < count => &mut self.appended[index].pages,
                index if index < 2 * count => &mut self.appended[index - count].writable,
                _ => &mut self.state,
            };
            host[word] = value;
            touched[table].insert(word);
        }

        if let (Some(storage), Some(staging), Some(stream)) =
            (&self.device, self.staging.as_mut(), stream)
        {
            // Each run of consecutive touched words of a table is one copy, its device address
            // and its host words, in parts that each fit the staging ring.
            let mut runs: Vec<(u64, &[u32])> = Vec::new();
            let limit = staging.capacity() / 4;
            for (table, words) in touched.iter().enumerate() {
                let (offset, host) = match table {
                    index if index < count => (
                        pages_offset(&self.appended, self.slots, self.width, index),
                        &self.appended[index].pages,
                    ),
                    index if index < 2 * count => (
                        pages_offset(&self.appended, self.slots, self.width, index - count)
                            + self.appended[index - count].layers
                                * (self.slots + 1)
                                * self.width
                                * 4,
                        &self.appended[index - count].writable,
                    ),
                    _ => (
                        pages_offset(&self.appended, self.slots, self.width, count),
                        &self.state,
                    ),
                };
                for (first, end) in consecutive(words) {
                    let mut at = first;
                    while at < end {
                        let part = (end - at).min(limit);
                        runs.push((
                            storage.address() + (offset + at * 4) as u64,
                            &host[at..at + part],
                        ));
                        at += part;
                    }
                }
            }

            // As many runs a copy as the ring holds at once.
            let mut start = 0;
            while start < runs.len() {
                let mut end = start;
                let mut words = 0;
                while end < runs.len() && words + runs[end].1.len() <= limit {
                    words += runs[end].1.len();
                    end += 1;
                }
                staging.copy(&runs[start..end], stream)?;
                start = end;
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

/// The runs of consecutive numbers in `words`, each `[first, end)`, in order.
fn consecutive(words: &BTreeSet<usize>) -> Vec<(usize, usize)> {
    let mut runs: Vec<(usize, usize)> = Vec::new();
    for &word in words {
        match runs.last_mut() {
            Some((_, end)) if *end == word => *end += 1,
            _ => runs.push((word, word + 1)),
        }
    }
    runs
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
        let mut batch = CopyBatch::new(SourceOrder::DuringCall);
        batch.push(
            device_words.as_mut_ptr() as u64,
            storage.address(),
            words * 4,
        );
        // SAFETY: the destination is a host vector of the storage's size, read after the call.
        unsafe { batch.submit(&stream) }.unwrap();
        stream.synchronize().unwrap();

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
    }
}
