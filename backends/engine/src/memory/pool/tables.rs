//! The rank's pooled page tables: the device copy of the attention groups' entries of the rank's
//! device block table, which a forward gathers its rows from.
//!
//! The buffer pool's completions feed the rank's device block table (`memory::tables`), and its
//! changes are written here, each once, before the batch that reads them. For every
//! **attention** group the cache keeps one pooled table `[slots + 1, width]` of `u32`:
//!
//! - row `slot - 1` is request slot `slot`'s (slots count from one);
//! - entry `p` of a row is the unit of the block at position `p` of the slot's table of the
//!   group's class, which is the row's logical page `p`, so a forward addresses a token at
//!   cache position `q` through entry `q / block_size`; a position that holds no entry names
//!   unit 0, the padding unit;
//! - the last row, row `slots`, names only the padding unit: a bucket's padding rows gather it.
//!
//! The pooled tables are on the host always and mirrored on the device of a cache that holds
//! one. A secondary appended group whose layers each span `span > 1` columns expands logical page
//! `p` across `span` consecutive entries `p · span + run` mapping to `run · units + unit` (or `0`
//! on release). The state group's writable checkpoint positions (`< width`) are mirrored in a
//! dedicated `[slots + 1, width]` table initialized to [`nn::NO_SLOT`].
//!
//! Every entry of an attention group's table carries a **writable bit** beside its unit, in a
//! plane of the same layout, `[slots + 1, width]` of `u32`: `1` where a batch may write the
//! entry's block (a private block its owner was given by `Allocated`, `Cloned` or `Imported`,
//! not yet committed or replicated, as the change states it), `0` everywhere else, the padding
//! row and every position without an entry included. A kernel that computes write positions on
//! the device from a table (`prepare_inputs`) reads the bit of the entry it would write and
//! writes nothing where it is clear: the unit plane alone is what a reader addresses, so a shared
//! block stays readable and is never a write target, whatever the device computed.

use std::collections::BTreeSet;
use std::sync::Arc;

use platform::{CopyBatch, DeviceId, SourceOrder, Stream, memset_d32};
use tensor::{DType, Tensor};

use super::layout::CacheLayout;
use crate::error::{Error, Result};
use crate::memory::allocation::Storage;
use crate::memory::lend;
use crate::memory::tables::Change;

/// The pooled tables of the attention groups and, for a hybrid cache, the writable recurrent-state
/// checkpoint table.
pub(crate) struct PageTables {
    layout: Arc<CacheLayout>,
    /// Request slots: slots `1..=slots` own rows.
    slots: u32,
    /// Pages per row: the pages a request of the model's length holds.
    width: u32,
    /// Units of the pool, the padding unit included: the bound of every unit a table names.
    units: u32,
    /// Each attention group's pooled table on the host, `[slots + 1, width]` row-major, by the
    /// group's index among the attention groups.
    rows: Vec<Vec<u32>>,
    /// Each attention group's writable bits on the host, in the layout of `rows`: `1` where a
    /// batch may write the entry (module documentation).
    writable: Vec<Vec<u32>>,
    /// The state group's writable checkpoint table on the host, `[slots + 1, width]` row-major,
    /// initialized to [`nn::NO_SLOT`], when `layout` keeps a state group. Read by device
    /// `prepare_inputs` to compute `checkpoint_blocks` without host per-step lookups.
    state_rows: Option<Vec<u32>>,
    /// The pooled tables on the device in one storage, each `[slots + 1, width]`: the attention
    /// groups' tables, then the optional state table, then the attention groups' writable bits;
    /// `None` for tables that hold no device.
    device: Option<Arc<Storage>>,
}

impl PageTables {
    /// The device bytes of the pooled tables of `layout` for `slots` request slots and rows of
    /// `width` pages.
    pub(crate) fn device_bytes(layout: &CacheLayout, slots: u32, width: u32) -> u64 {
        // Per attention group its table and its writable bits, and the state group's table.
        let count =
            2 * layout.attention_groups() as u64 + u64::from(layout.state_group().is_some());
        count * (u64::from(slots) + 1) * u64::from(width) * 4
    }

    /// Tables for `slots` request slots and rows of `width` pages over a pool of `units` units,
    /// with no device: the pooled tables are on the host alone.
    pub(crate) fn meta(
        layout: Arc<CacheLayout>,
        slots: u32,
        width: u32,
        units: u32,
    ) -> Result<Self> {
        if slots == 0 || width == 0 || units == 0 {
            return Err(Error::Invalid(
                "page tables need request slots, pages per row and units".into(),
            ));
        }

        let entries = (slots as usize + 1) * width as usize;
        let rows = vec![vec![0; entries]; layout.attention_groups()];
        let writable = rows.clone();
        let state_rows = layout
            .state_group()
            .map(|_| vec![nn::NO_SLOT; entries]);

        Ok(Self {
            layout,
            slots,
            width,
            units,
            rows,
            writable,
            state_rows,
            device: None,
        })
    }

    /// Tables as [`Self::meta`] makes them, mirrored on `device`: the pooled tables are
    /// allocated there and initialized on `stream` (zeros for attention tables and their
    /// writable bits, [`nn::NO_SLOT`] for the optional state checkpoint table), which is
    /// synchronized before returning.
    pub(crate) fn open(
        layout: Arc<CacheLayout>,
        slots: u32,
        width: u32,
        units: u32,
        device: DeviceId,
        stream: &Stream,
    ) -> Result<Self> {
        let mut tables = Self::meta(layout, slots, width, units)?;

        let bytes = Self::device_bytes(&tables.layout, slots, width) as usize;
        let storage = Storage::linear(device, bytes)?;
        let entries = (slots as usize + 1) * width as usize;
        let attn_words = tables.rows.len() * entries;

        // Each fill spans its slice of the newly allocated `storage` (`device_bytes`: the
        // attention tables, the state table, the attention tables' writable bits); `stream` is
        // synchronized before returning.
        if attn_words > 0 {
            // SAFETY: the attention tables, the storage's first `attn_words` words.
            unsafe { memset_d32(storage.address(), 0, attn_words, stream) }?;
        }
        if tables.state_rows.is_some() {
            let offset = (attn_words * 4) as u64;
            // SAFETY: the state table, the `entries` words after the attention tables.
            unsafe { memset_d32(storage.address() + offset, nn::NO_SLOT, entries, stream) }?;
        }
        if attn_words > 0 {
            let offset = tables.writable_offset(0) as u64;
            // SAFETY: the writable bits, the storage's last `attn_words` words.
            unsafe { memset_d32(storage.address() + offset, 0, attn_words, stream) }?;
        }
        stream.synchronize()?;

        tables.device = Some(storage);
        Ok(tables)
    }

    /// Pages per row.
    pub(crate) fn width(&self) -> u32 {
        self.width
    }

    /// The pooled table's row that request slot `slot` owns.
    ///
    /// # Errors
    ///
    /// For a slot outside `1..=slots`.
    pub(crate) fn row(&self, slot: u32) -> Result<u32> {
        if slot == 0 || slot > self.slots {
            return Err(Error::Invalid(format!(
                "request slot {slot} is outside the page tables' slots 1..={}",
                self.slots
            )));
        }
        Ok(slot - 1)
    }

    /// The pooled table of attention group `group` as a `[slots + 1, width]` U32 tensor: on the
    /// device, or a meta tensor for tables that hold none.
    pub(crate) fn table(&self, group: usize) -> Result<Tensor> {
        if group >= self.rows.len() {
            return Err(Error::Invalid(format!(
                "the cache has no attention group {group}"
            )));
        }
        let shape = [self.slots as usize + 1, self.width as usize];

        match &self.device {
            Some(storage) => {
                let offset = group * shape[0] * shape[1] * 4;

                // SAFETY: the tables own the storage for as long as they live, and its holder
                // keeps the tables for as long as a tensor over them is in use; only the
                // row writes this value issues write it, in stream order.
                unsafe { storage.external(offset, shape.as_slice(), DType::U32) }
            }
            // SAFETY: a meta tensor has no data and its address is never read.
            None => unsafe { lend(0, shape.as_slice(), DType::U32, None) },
        }
    }

    /// The pooled table of attention group `group` on the host, `[slots + 1, width]` row-major:
    /// what the device table holds once the changes applied so far completed.
    pub(crate) fn host_table(&self, group: usize) -> Result<&[u32]> {
        self.rows
            .get(group)
            .map(Vec::as_slice)
            .ok_or_else(|| Error::Invalid(format!("the cache has no attention group {group}")))
    }

    /// The writable bits of attention group `group`'s table as a `[slots + 1, width]` U32 tensor
    /// (module documentation): on the device, or a meta tensor for tables that hold none.
    pub(crate) fn writable_table(&self, group: usize) -> Result<Tensor> {
        if group >= self.writable.len() {
            return Err(Error::Invalid(format!(
                "the cache has no attention group {group}"
            )));
        }
        let shape = [self.slots as usize + 1, self.width as usize];

        match &self.device {
            // SAFETY: as for `table`: the tables own the storage, and only the row writes of
            // `apply` write it, in stream order.
            Some(storage) => unsafe {
                storage.external(self.writable_offset(group), shape.as_slice(), DType::U32)
            },
            // SAFETY: a meta tensor has no data and its address is never read.
            None => unsafe { lend(0, shape.as_slice(), DType::U32, None) },
        }
    }

    /// The writable bits of attention group `group`'s table on the host, `[slots + 1, width]`
    /// row-major: what the device's bits are once the changes applied so far completed.
    #[cfg(test)]
    pub(crate) fn host_writable(&self, group: usize) -> &[u32] {
        &self.writable[group]
    }

    /// The byte offset of attention group `group`'s writable bits in the device storage, past
    /// every attention table and the state table.
    fn writable_offset(&self, group: usize) -> usize {
        let table_bytes = (self.slots as usize + 1) * self.width as usize * 4;
        let before = self.rows.len() + usize::from(self.state_rows.is_some()) + group;
        before * table_bytes
    }

    /// The state group's writable checkpoint table as a `[slots + 1, width]` U32 tensor
    /// (`nn::NO_SLOT` where unmapped or read-only), or `None` for a layout with no state group.
    pub(crate) fn state_table(&self) -> Result<Option<Tensor>> {
        if self.state_rows.is_none() {
            return Ok(None);
        }
        let shape = [self.slots as usize + 1, self.width as usize];
        let tensor = match &self.device {
            Some(storage) => {
                let offset = self.rows.len() * shape[0] * shape[1] * 4;
                // SAFETY: the tables own `storage` for their lifetime and write it only in stream
                // order through `apply`.
                unsafe { storage.external(offset, shape.as_slice(), DType::U32) }?
            }
            // SAFETY: a meta tensor has no backing storage and is never dereferenced.
            None => unsafe { lend(0, shape.as_slice(), DType::U32, None) }?,
        };
        Ok(Some(tensor))
    }

    /// Writes `changes`, the device block table's changes since the last batch, into the
    /// pooled tables: each change of an attention group's class sets the entry at its position
    /// of its slot's row to its run's unit (or `0`) and the entry's writable bit to whether a
    /// batch may write it, and each change of the state group's class
    /// at a checkpoint position (`position < width`) sets its writable checkpoint block (or
    /// [`nn::NO_SLOT`] when released or read-only). Every change is checked first, and nothing
    /// changes when one is refused.
    ///
    /// # Errors
    ///
    /// A change of a slot outside the tables' slots, of a position past a row's pages, or of a
    /// run outside the pool; tables on a device written without a stream, or the reverse.
    pub(crate) fn apply(&mut self, changes: &[Change], stream: Option<&Stream>) -> Result<()> {
        if self.device.is_some() != stream.is_some() {
            return Err(Error::Invalid(
                "page tables are written on a stream exactly when they are on a device".into(),
            ));
        }

        // Each attention change as `(attention group, row, entry, unit, writable bit)` and each
        // state checkpoint change as `(row, entry, block_or_no_slot)`.
        let mut entries = Vec::new();
        let mut state_entries = Vec::new();
        let state_group = self.layout.state_group();
        for change in changes {
            let refusal = |reason: String| {
                Error::Invalid(format!(
                    "the change of position {} of class {} of request slot {} is refused: \
                     {reason}",
                    change.position, change.class, change.slot
                ))
            };

            if Some(usize::from(change.class)) == state_group {
                // Positions `>= self.width` are the live block (`LIVE`) and verification token
                // blocks (`LIVE + 1 + ahead`), not checkpoint positions.
                if change.position >= self.width {
                    continue;
                }
                let row = self
                    .row(change.slot)
                    .map_err(|error| refusal(error.to_string()))?;
                let block = match change.run {
                    Some((_, first, count)) if change.writable => {
                        if first == 0
                            || u64::from(first) + u64::from(count) > u64::from(self.units)
                        {
                            return Err(refusal(format!(
                                "its state block of {count} units from unit {first} lies outside \
                                 the pool's units 1..{}",
                                self.units
                            )));
                        }
                        first
                    }
                    _ => nn::NO_SLOT,
                };
                state_entries.push((row as usize, change.position as usize, block));
                continue;
            }

            let Some(group) = self.attention_index(change.class) else {
                continue;
            };
            let group_layout = self
                .layout
                .group(group)
                .expect("attention group index within layout");
            let span = self.layout.group_span(group_layout);

            let row = self
                .row(change.slot)
                .map_err(|error| refusal(error.to_string()))?;
            let base = change.position.saturating_mul(span);
            if base >= self.width {
                return Err(refusal(format!("a row holds {} pages", self.width)));
            }
            let unit = match change.run {
                None => 0,
                Some((_, unit, 1)) if unit != 0 && unit < self.units => unit,
                Some((_, first, count)) => {
                    return Err(refusal(format!(
                        "its run of {count} units from unit {first} is not one unit of the \
                         pool's units 1..{}",
                        self.units
                    )));
                }
            };
            // A position without a unit is no write target, whatever the change states.
            let writable = u32::from(unit != 0 && change.writable);
            for run in 0..span {
                let entry = base + run;
                if entry < self.width {
                    let mapped = if unit == 0 {
                        0
                    } else {
                        run * self.units + unit
                    };
                    entries.push((group, row as usize, entry as usize, mapped, writable));
                }
            }
        }

        let width = self.width as usize;
        let mut changed = BTreeSet::new();
        for &(group, row, entry, unit, writable) in &entries {
            self.rows[group][row * width + entry] = unit;
            self.writable[group][row * width + entry] = writable;
            changed.insert((group, row));
        }
        let mut changed_state = BTreeSet::new();
        if let Some(state_rows) = self.state_rows.as_mut() {
            for &(row, entry, block) in &state_entries {
                state_rows[row * width + entry] = block;
                changed_state.insert(row);
            }
        }

        if let (Some(storage), Some(stream)) = (&self.device, stream) {
            let table_bytes = (self.slots as usize + 1) * width * 4;
            let mut batch = CopyBatch::new(SourceOrder::DuringCall);
            for &(group, row) in &changed {
                batch.push(
                    storage.address() + (group * table_bytes + row * width * 4) as u64,
                    self.rows[group][row * width..].as_ptr() as u64,
                    width * 4,
                );
                batch.push(
                    storage.address() + (self.writable_offset(group) + row * width * 4) as u64,
                    self.writable[group][row * width..].as_ptr() as u64,
                    width * 4,
                );
            }
            if let Some(state_rows) = self.state_rows.as_ref() {
                let state_offset = self.rows.len() * table_bytes;
                for &row in &changed_state {
                    batch.push(
                        storage.address() + (state_offset + row * width * 4) as u64,
                        state_rows[row * width..].as_ptr() as u64,
                        width * 4,
                    );
                }
            }

            // SAFETY: the destinations are distinct rows of the storage the tables own (one
            // per slot and table), and the host rows are read during the call.
            unsafe { batch.submit(stream) }?;
        }
        Ok(())
    }

    /// The index among the attention groups of the cache group whose class is `class`, when it
    /// is an attention group: they come first in the layout.
    fn attention_index(&self, class: u8) -> Option<usize> {
        let group = self.layout.group(class as usize)?;
        (group.attention() && (class as usize) < self.rows.len()).then_some(class as usize)
    }
}

#[cfg(test)]
mod tests {
    use crate::memory::context::StateField;
    use proto::request::PrefixCacheDtype;

    use super::*;

    /// The region of the units the changes name.
    const UNITS: u8 = 0;

    /// Tables of two request slots and rows of four pages over sixteen units: a cache of two
    /// attention layers of 4-token pages (class 0) and a recurrent state of two layers, whose
    /// blocks are two units of the pool (class 1).
    fn tables() -> PageTables {
        let state = vec![
            vec![StateField {
                name: "state".to_owned(),
                dtype: DType::U8,
                dims: vec![40],
            }];
            2
        ];
        let layout = CacheLayout::hybrid(4, 2, 1, 4, PrefixCacheDtype::BFloat16, &state)
            .expect("a hybrid layout");
        let state = layout.group(1).expect("state group");
        assert!(state.state() && state.units_per_page == 2);

        PageTables::meta(Arc::new(layout), 2, 4, 16).expect("page tables")
    }

    /// The change of `position` of `class` of `slot` to the block of `units` units from unit
    /// `first`, or to no entry for `None`.
    fn change(slot: u32, class: u8, position: u32, block: Option<(u32, u32)>) -> Change {
        Change {
            slot,
            class,
            position,
            run: block.map(|(first, units)| (UNITS, first, units)),
            reset: false,
            writable: block.is_some(),
        }
    }

    /// A slot's row is the unit of each block its table holds at that position, the padding
    /// unit everywhere else, and the last row padding alone.
    #[test]
    fn a_slots_row_is_the_units_of_its_entries() -> Result<()> {
        let mut pooled = tables();
        assert_eq!(pooled.table(0)?.dims(), [3, 4]);
        assert_eq!(pooled.table(0)?.dtype(), DType::U32);
        assert_eq!((pooled.row(1)?, pooled.row(2)?), (0, 1));
        assert!(pooled.row(0).is_err() && pooled.row(3).is_err());

        let held: Vec<Change> = (0..3)
            .map(|position| change(2, 0, position, Some((5 + position, 1))))
            .collect();
        pooled.apply(&held, None)?;
        assert_eq!(pooled.host_table(0)?, [0, 0, 0, 0, 5, 6, 7, 0, 0, 0, 0, 0]);

        // Entries that left behind a window name the padding unit again, at their positions,
        // and another slot's entries are its row's.
        let changes = [
            change(2, 0, 0, None),
            change(2, 0, 1, None),
            change(1, 0, 2, Some((3, 1))),
            change(1, 0, 3, Some((4, 1))),
        ];
        pooled.apply(&changes, None)?;
        assert_eq!(pooled.host_table(0)?, [0, 0, 3, 4, 0, 0, 7, 0, 0, 0, 0, 0]);
        Ok(())
    }

    /// An entry's writable bit is set exactly while the change states the entry writable: a
    /// committed entry keeps its unit and loses its bit, a released one loses both, and a spanned
    /// group's bit covers every column of the page.
    #[test]
    fn an_entrys_writable_bit_follows_whether_a_batch_may_write_it() -> Result<()> {
        let mut pooled = tables();
        let read_only = |slot, position, first| Change {
            writable: false,
            ..change(slot, 0, position, Some((first, 1)))
        };

        pooled.apply(&[change(1, 0, 0, Some((5, 1))), read_only(1, 1, 6)], None)?;
        assert_eq!(pooled.host_table(0)?[..4], [5, 6, 0, 0]);
        assert_eq!(pooled.host_writable(0)[..4], [1, 0, 0, 0]);

        // The block is committed (read-only from here), then released.
        pooled.apply(&[read_only(1, 0, 5)], None)?;
        assert_eq!(pooled.host_table(0)?[..4], [5, 6, 0, 0]);
        assert_eq!(pooled.host_writable(0)[..4], [0, 0, 0, 0]);
        pooled.apply(&[change(1, 0, 1, None)], None)?;
        assert_eq!(pooled.host_writable(0)[..4], [0, 0, 0, 0]);
        // The padding row is never writable.
        assert!(pooled.host_writable(0)[8..].iter().all(|bit| *bit == 0));

        let layout = CacheLayout::dense(4, 2, 1, 4, PrefixCacheDtype::BFloat16)
            .with_appended("mtp", 1, 1, 4, 0)?;
        let mut spanned = PageTables::meta(Arc::new(layout), 2, 5, 16)?;
        spanned.apply(
            &[change(1, 1, 0, Some((3, 1))), change(1, 1, 1, Some((7, 1)))],
            None,
        )?;
        assert_eq!(spanned.host_writable(1)[..5], [1, 1, 1, 1, 0]);
        Ok(())
    }

    /// A state checkpoint entry writes into the dedicated state table without disturbing attention
    /// tables, maps read-only or released entries to [`nn::NO_SLOT`], and ignores live/verification
    /// positions (`>= width`).
    #[test]
    fn state_entries_populate_only_the_writable_state_checkpoint_table() -> Result<()> {
        let mut pooled = tables();
        assert_eq!(pooled.state_table()?.expect("state table").dims(), [3, 4]);

        pooled.apply(
            &[
                change(1, 1, 1, Some((8, 2))),
                Change {
                    slot: 1,
                    class: 1,
                    position: 2,
                    run: Some((UNITS, 10, 2)),
                    reset: false,
                    writable: false,
                },
                change(1, 1, crate::batch::cache::LIVE, Some((12, 2))),
            ],
            None,
        )?;
        assert!(pooled.host_table(0)?.iter().all(|unit| *unit == 0));
        assert!(pooled.table(1).is_err());
        let state_rows = pooled.state_rows.as_deref().expect("state rows");
        assert_eq!(state_rows[0..4], [nn::NO_SLOT, 8, nn::NO_SLOT, nn::NO_SLOT]);
        Ok(())
    }

    /// A refused change names its slot, its class and its position, and writes nothing, not
    /// even the valid changes beside it.
    #[test]
    fn a_refused_change_writes_nothing() -> Result<()> {
        let mut pooled = tables();
        let valid = change(1, 0, 0, Some((1, 1)));
        let mut refused = |other: Change| {
            pooled
                .apply(&[valid, other], None)
                .expect_err("the change is refused")
                .to_string()
        };

        // Slot zero owns no row, and neither does a slot past the last.
        let slot = refused(change(0, 0, 0, Some((3, 1))));
        assert!(slot.contains("request slot 0"), "{slot}");
        assert!(refused(change(3, 0, 0, Some((3, 1)))).contains("1..=2"));
        // A position past a row's pages.
        assert!(refused(change(2, 0, 4, Some((3, 1)))).contains("4 pages"));
        // A unit outside the pool, the padding unit, and a block of two units.
        assert!(refused(change(2, 0, 0, Some((16, 1)))).contains("unit 16"));
        assert!(refused(change(2, 0, 0, Some((0, 1)))).contains("unit 0"));
        assert!(refused(change(2, 0, 0, Some((3, 2)))).contains("2 units"));

        assert!(pooled.host_table(0)?.iter().all(|unit| *unit == 0));
        assert!(pooled.host_writable(0).iter().all(|bit| *bit == 0));
        Ok(())
    }

    /// A spanned secondary attention group expands each logical page `p` across `span`
    /// consecutive sub-page entries `p * span + run -> run * units + unit` (or `0` on release),
    /// clamping trailing sub-pages past the table width.
    #[test]
    fn a_spanned_attention_group_expands_each_unit_across_its_columns() -> Result<()> {
        let layout = CacheLayout::dense(4, 2, 1, 4, PrefixCacheDtype::BFloat16)
            .with_appended("mtp", 1, 1, 4, 0)?;
        let mut pooled = PageTables::meta(Arc::new(layout), 2, 5, 16)?;

        pooled.apply(
            &[
                change(1, 1, 0, Some((3, 1))),
                change(1, 1, 1, Some((7, 1))),
                change(1, 1, 2, Some((9, 1))),
            ],
            None,
        )?;
        assert_eq!(pooled.host_table(1)?[..5], [3, 19, 7, 23, 9]);

        pooled.apply(&[change(1, 1, 1, None)], None)?;
        assert_eq!(pooled.host_table(1)?[..5], [3, 19, 0, 0, 9]);
        Ok(())
    }
}
