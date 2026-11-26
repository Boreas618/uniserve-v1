//! The rank's device tables: the copy of its host tables ([`crate::memory::tables`]) the kernels
//! address the arena through.
//!
//! Every table entry is a page's index in the device arena at its alignment, its byte offset
//! divided by it, [`NO_PAGE`] where a position holds no page:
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
    /// `[layers, slots + 1, width]` row-major.
    pages: Vec<u32>,
    /// `[slots + 1, width]` row-major.
    writable: Vec<u32>,
}

/// The device tables: see the module documentation.
pub(crate) struct PageTables {
    slots: usize,
    width: usize,
    /// The state table's columns: the live page and a checkpoint after every block a row holds.
    columns: usize,
    appended: Vec<Appended>,
    /// The overwritten classes: each class's number, its first field and its fields' alignments.
    overwritten: Vec<(u8, usize, Vec<u64>)>,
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
                pages: vec![NO_PAGE; appended.layers as usize * rows * width],
                writable: vec![0; rows * width],
            })
            .collect();
        let overwritten = layout
            .overwritten()
            .map(|(class, overwritten)| {
                let aligns = overwritten.pages().map(|page| page.align).collect();
                (class, overwritten.first, aligns)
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

    /// The live page of each layer field of the state table's rows `rows`, `[fields, rows]`
    /// row-major, as `prepare_inputs` states a row's live pages: column 0, the page's index at
    /// its field's alignment, as a byte offset of the arena, and -1 where it names none. Read
    /// from the tables' host copy, which every change writes with the device's.
    ///
    /// # Errors
    ///
    /// A row past the table's.
    pub(crate) fn live_pages(&self, rows: &[u32]) -> Result<Vec<i64>> {
        let fields = self.aligns.len();
        let mut pages = vec![-1_i64; fields * rows.len()];
        for (r, &row) in rows.iter().enumerate() {
            let row = row as usize;
            if row > self.slots {
                return Err(Error::Invalid(format!(
                    "state row {row} lies past the table's {} rows",
                    self.slots + 1
                )));
            }
            for (f, align) in self.aligns.iter().enumerate() {
                let index = self.state[(row * fields + f) * self.columns];
                if index != NO_PAGE {
                    pages[f * rows.len() + r] = i64::from(index) * i64::from(*align);
                }
            }
        }
        Ok(pages)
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
                let entries = indices(change.pages.as_deref(), appended.layers, |_| appended.align)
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

            let Some((_, first, aligns)) = self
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
            let entries = indices(change.pages.as_deref(), aligns.len(), |field| aligns[field])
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

/// The table entries of one block's `pages`, `count` of them, page `i` at alignment `align(i)`:
/// [`NO_PAGE`] each for no block.
fn indices(
    pages: Option<&[Page]>,
    count: usize,
    align: impl Fn(usize) -> u64,
) -> std::result::Result<Vec<u32>, String> {
    let Some(pages) = pages else {
        return Ok(vec![NO_PAGE; count]);
    };
    if pages.len() != count {
        return Err(format!("{} pages for a block of {count}", pages.len()));
    }

    pages
        .iter()
        .enumerate()
        .map(|(index, page)| {
            let align = align(index);
            let entry = page.offset / align.max(1);
            match u32::try_from(entry) {
                Ok(entry) if page.offset.is_multiple_of(align) && entry != NO_PAGE => Ok(entry),
                _ => Err(format!(
                    "its page at byte {} does not lie at a multiple of its alignment {align} a \
                     table entry counts",
                    page.offset
                )),
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::context::{AttentionPlanes, ContextLayout, StateField};

    /// A model of two attention layers of one 64-wide head and one recurrent layer of a
    /// convolution window, in blocks of 16 positions: class 0 its keys and values, 4 KiB a page
    /// aligned at 4 KiB, class 1 its state, one page of 512 bytes.
    fn layout() -> CacheLayout {
        let field = |name: &str, dims: &[usize]| StateField {
            name: name.to_owned(),
            dtype: DType::BF16,
            dims: dims.to_vec(),
        };
        let keys = vec![field("keys", &[1, 64]), field("values", &[1, 64])];
        let contexts = [
            ContextLayout::appended_planes(
                "kv",
                (0, 0),
                AttentionPlanes {
                    layers: 2,
                    kv_heads: 1,
                    head_dim: 64,
                    index_keys: None,
                },
                keys,
            ),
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

    /// A placed block names its page index in every layer's table and is writable there; a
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
                    change(0, 1, Some(vec![page(8 << 10, 4096), page(40 << 10, 4096)])),
                    change(1, 0, Some(vec![page(1536, 512)])),
                ],
                None,
            )
            .unwrap();
        let pages = tables.host_pages(0);
        // Layer `l`, row of slot 2 (row 1) of three rows, block 1.
        assert_eq!((pages[3 + 1], pages[9 + 3 + 1]), (2, 10));
        assert_eq!(tables.appended[0].writable[3 + 1], 1);
        // Slot 2's row of one field of four columns, its live column.
        assert_eq!(tables.host_state()[4], 3);

        tables.apply(&[change(0, 1, None)], None).unwrap();
        assert_eq!(tables.host_pages(0)[3 + 1], NO_PAGE);
        assert_eq!(tables.appended[0].writable[3 + 1], 0);
    }

    /// The live pages of the state table's rows are their live columns' page indices at the
    /// field's alignment, as byte offsets of the arena, and none (-1) where a row's names none:
    /// what a snapshot copies into its rows' scratch state pages, as `prepare_inputs` states
    /// them.
    #[test]
    fn the_live_pages_of_rows_are_their_live_columns_byte_offsets() {
        let layout = layout();
        let mut tables = PageTables::meta(&layout, 2, 3).unwrap();
        let live = Change {
            slot: 2,
            class: 1,
            position: 0,
            writable: true,
            pages: Some(vec![page(1536, 512)]),
            reset: false,
        };
        tables.apply(&[live], None).unwrap();

        // Row 1 holds slot 2's state, row 0 slot 1's, which names none.
        assert_eq!(tables.live_pages(&[1, 0]).unwrap(), [1536, -1]);
        assert!(tables.live_pages(&[3]).is_err());
    }

    /// A page off its alignment, a block of other pages than its class holds and a position past
    /// a row are refused, and nothing changes.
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

        let misaligned = change(0, vec![page(512, 4096), page(4096, 4096)]);
        let short = change(0, vec![page(0, 4096)]);
        let past = change(3, vec![page(0, 4096), page(4096, 4096)]);
        for refused in [misaligned, short, past] {
            assert!(tables.apply(&[refused], None).is_err());
        }
        assert!(tables.host_pages(0).iter().all(|&entry| entry == NO_PAGE));
    }
}
