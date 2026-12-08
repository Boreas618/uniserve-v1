//! `PoisonPool`: `0x7FC0_0000` NaN poisoning of all unallocated and bystander KV/state blocks
//! before every sanitizer replay, and byte-exact bystander tampering verification after replay.
//!
//! Layout strategy:
//! - Before every replay run, the entire sanitizer KV/state arena is filled with the canonical
//!   IEEE-754 quiet NaN word [`POISON_WORD`] (`0x7FC0_0000`, never zero-fill).
//! - Active request slots' blocks are interleaved across slots and flanked by unallocated
//!   bystander guard blocks (leading guard, interleaved bystander guards between slots, trailing
//!   guard, plus every alignment gap and trailing arena byte).
//! - Only the active slots' own allocated blocks are zero-initialized (matching serving
//!   `KvStorage::apply` semantics for masked attention tail positions and fresh recurrent
//!   states), while **every bystander/guard block and unallocated byte stays `0x7FC0_0000`**.
//! - After candidate execution completes, every bystander range and unallocated tail is read back
//!   and verified byte-for-byte against `0x7FC0_0000`. Any single modified byte (even writing
//!   zeros) fails the sanitizer hard gate immediately.

use anyhow::Result;
use serde::{Deserialize, Serialize};
use storage::runtime::{Completion, GroupId, OwnerId, Page, Request, RequestId};

use crate::storage::pool::{CacheLayout, PageTable};

/// One block of the sanitizer's active slots: its slot, its class, its position in the slot's
/// table of the class, and its pages in the sanitizer's `PoisonPool` arena, in the order a
/// placement states them.
pub(crate) type ProbeBlock = (u32, u8, u32, Vec<storage::runtime::Page>);

/// Canonical IEEE-754 quiet NaN 32-bit word (`0x7FC0_0000`) written to every unallocated and
/// bystander block of `PoisonPool` before every replay. Never zero-fill.
pub(crate) const POISON_WORD: u32 = 0x7FC0_0000;

/// Little-endian 4-byte representation of [`POISON_WORD`].
pub(crate) const POISON_BYTES: [u8; 4] = POISON_WORD.to_le_bytes();

/// Exact byte range `(offset, len)` inside the sanitizer arena.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct ByteRange {
    pub(crate) offset: u64,
    pub(crate) bytes: u64,
}

impl ByteRange {
    pub(crate) fn end(self) -> u64 {
        self.offset + self.bytes
    }
}

/// First observed byte-exact tampering of a `PoisonPool` bystander or unallocated guard range.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct PoisonTampering {
    /// Arena byte offset of the first 32-bit word that differed from [`POISON_WORD`].
    pub(crate) first_offset: u64,
    /// Expected poison word (`0x7FC0_0000`).
    pub(crate) expected: u32,
    /// Actual 32-bit little-endian word found at `first_offset`.
    pub(crate) actual: u32,
    /// Total number of bytes that differed from the poison pattern across checked ranges.
    pub(crate) tampered_bytes: usize,
    /// Human-readable label of the poisoned region that was overwritten.
    pub(crate) region: String,
}

impl std::fmt::Display for PoisonTampering {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            formatter,
            "poison pool bystander tampering in {} at arena offset {:#x}: expected {:#010x}, \
             got {:#010x} ({} bytes modified)",
            self.region, self.first_offset, self.expected, self.actual, self.tampered_bytes
        )
    }
}

/// Complete placement of active replay blocks and bystander poison guard blocks in the sanitizer
/// arena.
#[derive(Clone, Debug)]
pub(crate) struct PoisonLayout {
    /// Active blocks mapped into the replay slots' [`PageTable`].
    pub(crate) active_blocks: Vec<ProbeBlock>,
    /// Merged contiguous byte ranges belonging strictly to active slots (the only bytes cleared
    /// to zero before replay after the whole arena is filled with `0x7FC0_0000`).
    pub(crate) active_ranges: Vec<ByteRange>,
    /// Unallocated bystander guard blocks and inter-block gaps that MUST remain byte-exact
    /// `0x7FC0_0000` throughout every replay.
    pub(crate) bystander_ranges: Vec<(String, ByteRange)>,
    /// Exact total byte extent consumed by all active and bystander blocks.
    pub(crate) total_bytes: u64,
}

impl PoisonLayout {
    /// Returns every poisoned byte range to verify after replay, including any unallocated arena
    /// tail `[self.total_bytes .. arena_held_bytes)`.
    pub(crate) fn verified_ranges(&self, arena_held_bytes: u64) -> Vec<(String, ByteRange)> {
        let mut ranges = self.bystander_ranges.clone();
        // Align tail start up to a 4-byte boundary (all pages are >= 256-byte aligned).
        let tail_start = self.total_bytes.next_multiple_of(4);
        let tail_end = arena_held_bytes & !3_u64;
        if tail_end > tail_start {
            ranges.push((
                "arena trailing guard".to_owned(),
                ByteRange {
                    offset: tail_start,
                    bytes: tail_end - tail_start,
                },
            ));
        }
        ranges
    }
}

/// Builds the [`PoisonLayout`] for active slots `1..=pages.len()` in an arena of `layout`.
///
/// Every context class (appended KV and overwritten recurrent state) receives:
/// - a leading bystander poison block before its first active block;
/// - interleaved active blocks across slots with bystander poison blocks between slots (every
///   active slot flanked by poison blocks when fitting `avail_bytes`, otherwise compact
///   leading + mid-batch + trailing poison guards while preserving >= 2 guard blocks per class);
/// - a trailing bystander poison block after its last active block.
///
/// Every alignment gap between placed pages is also tracked as a verified poison range.
pub(crate) fn build_poison_layout(
    layout: &CacheLayout,
    pages: &[u32],
    avail_bytes: Option<u64>,
) -> PoisonLayout {
    // First attempt dense per-slot bystander guards (maximum OOB + batch cross-talk sensitivity).
    let dense = build_with_density(layout, pages, true);
    if avail_bytes.is_none_or(|limit| dense.total_bytes <= limit) {
        return dense;
    }
    // Fall back to compact guards (leading + mid-batch + trailing per class) when a large
    // recurrent-state model would exceed `memory_limit` with per-slot overwritten guards.
    build_compact_poison_layout(layout, pages)
}

/// Builds the minimum-footprint compact [`PoisonLayout`] (leading + mid-batch + trailing bystander
/// guards per context class) used to compare candidate replay batches monotonically without a
/// dense-vs-compact cliff inversion.
pub(crate) fn build_compact_poison_layout(layout: &CacheLayout, pages: &[u32]) -> PoisonLayout {
    build_with_density(layout, pages, false)
}

fn build_with_density(layout: &CacheLayout, pages: &[u32], guard_every_slot: bool) -> PoisonLayout {
    let mut end = 0_u64;
    let mut active_blocks = Vec::new();
    let mut active_raw: Vec<ByteRange> = Vec::new();
    let mut bystander_ranges: Vec<(String, ByteRange)> = Vec::new();

    // Helper that places one page at its required alignment and records any alignment gap as
    // verified poison bytes.
    let place_page = |end: &mut u64,
                      bystanders: &mut Vec<(String, ByteRange)>,
                      (bytes, align): (u64, u64)|
     -> Page {
        let align = align.max(4);
        let offset = end.next_multiple_of(align);
        if offset > *end {
            let gap_start = end.next_multiple_of(4);
            let gap_end = offset & !3_u64;
            if gap_end > gap_start {
                bystanders.push((
                    "alignment guard gap".to_owned(),
                    ByteRange {
                        offset: gap_start,
                        bytes: gap_end - gap_start,
                    },
                ));
            }
        }
        *end = offset + bytes;
        Page {
            arena: 0,
            offset,
            bytes,
        }
    };

    let place_bystander_block = |end: &mut u64,
                                 bystanders: &mut Vec<(String, ByteRange)>,
                                 shape: &[(u64, u64)],
                                 label: String| {
        let mut block_start: Option<u64> = None;
        let mut block_end = *end;
        for &spec in shape {
            let page = place_page(end, bystanders, spec);
            block_start.get_or_insert(page.offset);
            block_end = page.offset + page.bytes;
        }
        if let Some(start) = block_start
            && block_end > start
        {
            bystanders.push((
                label,
                ByteRange {
                    offset: start,
                    bytes: block_end - start,
                },
            ));
        }
    };

    let mid_slot = (pages.len() / 2).max(1) as u32;

    // Appended KV classes: leading guard -> interleaved slot blocks + bystander guards -> trailing
    // guard.
    for (class, _) in layout.appended() {
        let shape = layout.classes[usize::from(class)].pages();
        place_bystander_block(
            &mut end,
            &mut bystander_ranges,
            &shape,
            format!("appended class {class} leading guard"),
        );

        let furthest = pages.iter().copied().max().unwrap_or(0);
        for position in 0..furthest {
            for (slot, &taken) in (1_u32..).zip(pages) {
                if position < taken {
                    let placed: Vec<Page> = shape
                        .iter()
                        .map(|&spec| place_page(&mut end, &mut bystander_ranges, spec))
                        .collect();
                    for page in &placed {
                        active_raw.push(ByteRange {
                            offset: page.offset,
                            bytes: page.bytes,
                        });
                    }
                    active_blocks.push((slot, class, position, placed));

                    // Place bystander guard after every active block in dense mode, or at the
                    // batch midpoint in compact mode.
                    if guard_every_slot || (pages.len() >= 2 && slot == mid_slot && position == 0) {
                        place_bystander_block(
                            &mut end,
                            &mut bystander_ranges,
                            &shape,
                            format!("appended class {class} slot {slot} pos {position} guard"),
                        );
                    }
                }
            }
        }

        place_bystander_block(
            &mut end,
            &mut bystander_ranges,
            &shape,
            format!("appended class {class} trailing guard"),
        );
    }

    // Overwritten recurrent-state classes: leading guard -> live slot blocks + bystander guards ->
    // trailing guard.
    for (class, _) in layout.overwritten() {
        let shape = layout.classes[usize::from(class)].pages();
        place_bystander_block(
            &mut end,
            &mut bystander_ranges,
            &shape,
            format!("overwritten class {class} leading guard"),
        );

        for slot in (1_u32..).take(pages.len()) {
            let placed: Vec<Page> = shape
                .iter()
                .map(|&spec| place_page(&mut end, &mut bystander_ranges, spec))
                .collect();
            for page in &placed {
                active_raw.push(ByteRange {
                    offset: page.offset,
                    bytes: page.bytes,
                });
            }
            active_blocks.push((slot, class, 0, placed));

            if guard_every_slot || (pages.len() >= 2 && slot == mid_slot) {
                place_bystander_block(
                    &mut end,
                    &mut bystander_ranges,
                    &shape,
                    format!("overwritten class {class} slot {slot} guard"),
                );
            }
        }

        place_bystander_block(
            &mut end,
            &mut bystander_ranges,
            &shape,
            format!("overwritten class {class} trailing guard"),
        );
    }

    let active_ranges = merge_ranges(active_raw);
    PoisonLayout {
        active_blocks,
        active_ranges,
        bystander_ranges,
        total_bytes: end,
    }
}

/// Coalesces overlapping or adjacent active byte ranges so zero-initialization of active blocks
/// issues the minimum number of device fills.
fn merge_ranges(mut ranges: Vec<ByteRange>) -> Vec<ByteRange> {
    if ranges.is_empty() {
        return ranges;
    }
    ranges.sort_by_key(|range| range.offset);
    let mut merged: Vec<ByteRange> = Vec::with_capacity(ranges.len());
    for range in ranges {
        if range.bytes == 0 {
            continue;
        }
        match merged.last_mut() {
            Some(prev) if range.offset <= prev.end() => {
                let new_end = prev.end().max(range.end());
                prev.bytes = new_end - prev.offset;
            }
            _ => merged.push(range),
        }
    }
    merged
}

/// Builds the sanitizer's [`PageTable`] mapping only the active slots' blocks from `poison`.
/// Every bystander guard block remains unmapped from all slot tables.
pub(crate) fn poison_tables(
    layout: &CacheLayout,
    pages: &[u32],
    poison: &PoisonLayout,
) -> Result<PageTable> {
    let slots = pages.len() as u32;
    let shapes: Vec<usize> = layout
        .classes
        .iter()
        .map(|class| class.pages().len())
        .collect();
    let mut tables = PageTable::new(GroupId(0), &[(0, 1)], &shapes);
    let mut request = 1_u64;
    let mut next_request = || {
        let id = RequestId(request);
        request += 1;
        id
    };

    for slot in 1..=slots {
        let attach = Request::Attach {
            owner: OwnerId(u64::from(slot)),
            group: GroupId(0),
        };
        tables.map(
            slot,
            next_request(),
            Some(&attach),
            &Completion::Attached { slot },
        )?;
    }

    for (slot, &taken) in (1..=slots).zip(pages) {
        let through = taken.saturating_mul(layout.positions);
        let reaches = layout
            .appended()
            .map(|(class, _)| (class, through))
            .chain(layout.overwritten().map(|(class, _)| (class, 0)))
            .collect();
        let grow = Request::Grow {
            group: GroupId(0),
            stamp: u64::from(slot),
            items: vec![(OwnerId(u64::from(slot)), reaches)],
        };
        let blocks = poison
            .active_blocks
            .iter()
            .filter(|(held, ..)| *held == slot)
            .map(|(_, class, position, pages)| (*class, *position, pages.clone()))
            .collect();
        let place = Completion::Place {
            owner: OwnerId(u64::from(slot)),
            through,
            blocks,
        };
        tables.map(slot, next_request(), Some(&grow), &place)?;
    }

    Ok(tables)
}

/// Checks `bytes` (starting at arena byte offset `base_offset`) byte-for-byte against repeating
/// [`POISON_BYTES`] (`0x7FC0_0000` little-endian). Returns `None` iff zero bytes were modified.
pub(crate) fn verify_poison_slice(
    base_offset: u64,
    bytes: &[u8],
    region: &str,
) -> Option<PoisonTampering> {
    let mut first: Option<(u64, u32)> = None;
    let mut tampered_bytes = 0_usize;

    let (chunks, remainder) = bytes.as_chunks::<4>();
    for (idx, chunk) in chunks.iter().enumerate() {
        if *chunk != POISON_BYTES {
            let actual = u32::from_le_bytes(*chunk);
            if first.is_none() {
                first = Some((base_offset + (idx as u64) * 4, actual));
            }
            for (&a, &e) in chunk.iter().zip(&POISON_BYTES) {
                if a != e {
                    tampered_bytes += 1;
                }
            }
        }
    }
    let rem_base = base_offset + (chunks.len() as u64) * 4;
    for (idx, &byte) in remainder.iter().enumerate() {
        let expected_byte = POISON_BYTES[idx % 4];
        if byte != expected_byte {
            tampered_bytes += 1;
            if first.is_none() {
                first = Some((rem_base + idx as u64, u32::from(byte)));
            }
        }
    }

    first.map(|(first_offset, actual)| PoisonTampering {
        first_offset,
        expected: POISON_WORD,
        actual,
        tampered_bytes,
        region: region.to_owned(),
    })
}
