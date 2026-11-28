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
//! | The state table | `[slots + 1, fields, columns]` U32 | Slot `s`'s page of layer field `f` at column `k`: `k = 0` its live state, `k ≥ 1` its checkpoint after position `k · page` |
//! | The state alignments | `[fields]` U32 | The alignment layer field `f`'s entries count in |
//!
//! Row `slot − 1` is request slot `slot`'s (slots count from one); the last row, `slots`, names no
//! page: a bucket's padding rows gather it. The tables are kept on the host always and mirrored on
//! the device of an arena that holds one; a change writes the rows it touches, once, on the
//! stream of the batch that reads them next.

use std::collections::BTreeSet;
use std::sync::Arc;

use platform::{CopyBatch, DeviceId, SourceOrder, Stream, memset_d32};
use storage::runtime::Page;
use tensor::{DType, Tensor};

use super::layout::CacheLayout;
use crate::error::{Error, Result};
use crate::memory::allocation::Storage;
use crate::memory::lend;
use crate::memory::tables::Change;

/// A table entry that names no page (`evoserve` kernels read `u32::MAX` as none).
pub(crate) const NO_PAGE: u32 = u32::MAX;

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
    /// `[slots + 1, fields, columns]` row-major; empty for a model of no overwritten context.
    state: Vec<u32>,
    /// `[fields]`: every layer field's alignment.
    aligns: Vec<u32>,
    /// Every table on the device in one storage, in the order: each appended class's pages and
    /// writable bits, the state table, the alignments; `None` for tables that hold no device.
    device: Option<Arc<Storage>>,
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
        })
    }

    /// The tables as [`Self::meta`] makes them, mirrored on `device`: allocated there and
    /// initialized on `stream`, which is synchronized before returning.
    pub(crate) fn open(
        layout: &CacheLayout,
        slots: u32,
        width: u32,
        device: DeviceId,
        stream: &Stream,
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
        Ok(tables)
    }

    /// The byte offset of appended class `index`'s page table in the device storage.
    fn pages_offset(&self, index: usize) -> usize {
        let rows = self.slots + 1;
        self.appended[..index]
            .iter()
            .map(|appended| (appended.layers + 1) * rows * self.width * 4)
            .sum()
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
            // SAFETY: a meta tensor has no data and its address is never read.
            None => unsafe { lend(0, shape, DType::U32, None) },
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

    /// The state table, `[slots + 1, fields, columns]` U32, and the alignments, `[fields]` U32;
    /// `None` for a model of no overwritten context.
    pub(crate) fn state(&self) -> Result<Option<(Tensor, Tensor)>> {
        if self.aligns.is_empty() {
            return Ok(None);
        }
        let fields = self.aligns.len();
        let table = self.tensor(self.state_offset(), &[self.slots + 1, fields, self.columns])?;
        let aligns = self.tensor(self.aligns_offset(), &[fields])?;
        Ok(Some((table, aligns)))
    }

    /// Appended class `class`'s page table on the host, `[layers, slots + 1, width]` row-major.
    #[cfg(test)]
    pub(crate) fn host_pages(&self, class: u8) -> &[u32] {
        &self.appended[self.appended_index(class).unwrap()].pages
    }

    /// The state table on the host, `[slots + 1, fields, columns]` row-major.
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
        let entry = self.state[(row * fields + field) * self.columns];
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
                let word = (row * fields + first + field) * self.columns + position;
                writes.push((2 * count, word, entry));
            }
        }

        // The host rows each write touches, which are copied to the device whole.
        let mut touched = BTreeSet::new();
        for (table, word, value) in writes {
            let (host, row_words) = match table {
                index if index < count => (&mut self.appended[index].pages, self.width),
                index if index < 2 * count => {
                    (&mut self.appended[index - count].writable, self.width)
                }
                _ => (&mut self.state, self.aligns.len() * self.columns),
            };
            host[word] = value;
            touched.insert((table, word / row_words));
        }

        if let (Some(storage), Some(stream)) = (&self.device, stream) {
            let mut batch = CopyBatch::new(SourceOrder::DuringCall);
            for &(table, row) in &touched {
                let (offset, host, row_words) = match table {
                    index if index < count => (
                        self.pages_offset(index),
                        &self.appended[index].pages,
                        self.width,
                    ),
                    index if index < 2 * count => (
                        self.writable_offset(index - count),
                        &self.appended[index - count].writable,
                        self.width,
                    ),
                    _ => (
                        self.state_offset(),
                        &self.state,
                        self.aligns.len() * self.columns,
                    ),
                };
                let start = row * row_words;
                batch.push(
                    storage.address() + (offset + start * 4) as u64,
                    host[start..].as_ptr() as u64,
                    row_words * 4,
                );
            }
            // SAFETY: the destinations are distinct rows of the storage the tables own, and the
            // host rows are read during the call.
            unsafe { batch.submit(stream) }?;
        }
        Ok(())
    }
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
        let state = tables.host_state();
        let columns = 2;
        addresses.push(
            layout
                .fields
                .iter()
                .enumerate()
                .map(|(field, page)| u64::from(state[field * columns]) * page.align)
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
}
