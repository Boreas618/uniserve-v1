//! The rank's step pages: pages of the arena's layout that no request holds, after the region's
//! memory in the arena's view ([`super::arena`]).
//!
//! A step that continues its rows at a stride above one (a speculative verification) keeps the
//! recurrent state after each of its tokens, so that whichever tokens stand, the state after the
//! last of them is kept without a copy. Each request slot's state lies in a ring of `R` pages of
//! every layer field, `R` the widest stride (`hlse::progress`): its live block, which the
//! buffer pool places, and `R − 1` spare pages, which are these. The step pages are the request
//! slots' spares, `slots · (R − 1)` pages of each layer field, slot `s`'s spare `i` at page
//! `s · (R − 1) + i`.
//!
//! ## Chunk-of-slots-major VMM layout
//!
//! Step pages are partitioned into VMM-aligned chunks in virtual address order, with each chunk
//! starting and ending on a [`MAX_ALIGN`] (2 MiB) VMM boundary. The number of request slots per
//! chunk (`slots_per_chunk`) is derived directly from hardware VMM granularity and the model's
//! per-slot spare byte footprint (`ceil(MAX_ALIGN / bytes_per_slot).clamp(1, slots)`): small
//! per-slot states pack into a single 2 MiB granule without alignment waste, while large
//! multi-layer recurrent states map one slot per chunk instead of over-committing multiple slots.
//! Within each chunk, layer fields are packed in descending alignment order (so 2 MiB recurrent
//! state fields sit back to back with zero inter-field padding, followed by smaller conv state
//! fields and a single 2 MiB tail pad per chunk).
//!
//! Because all fields for slots `[c · slots_per_chunk, (c + 1) · slots_per_chunk)` live inside
//! chunk `c`, reserving the full virtual address span once keeps every `spares[field, slot, spare]`
//! byte offset and CUDA Graph pointer permanently fixed while allowing physical VMM backing to be
//! mapped incrementally as a contiguous prefix of chunks `0..mapped_chunks`.

use super::layout::{CacheLayout, MAX_ALIGN};

/// Derives how many request slots belong in each [`MAX_ALIGN`]-aligned VMM step-page chunk from
/// the VMM allocation granularity and the model's per-slot spare footprint.
///
/// - When one slot's spares already span at least one [`MAX_ALIGN`] granule, returns `1` so
///   demand mapping never over-commits multiple slots' worth of VRAM for a single active request.
/// - When one slot's spares are smaller than [`MAX_ALIGN`], packs `ceil(MAX_ALIGN / slot_bytes)`
///   slots per chunk (clamped to `slots`) so each chunk fills a full VMM granule without tail
///   padding waste.
pub(crate) fn slots_per_step_chunk(layout: &CacheLayout, spares_per_slot: u32, slots: u32) -> u32 {
    let bytes_per_slot: u64 = layout
        .fields
        .iter()
        .map(|page| page.bytes.saturating_mul(u64::from(spares_per_slot)))
        .sum();
    if bytes_per_slot == 0 {
        return slots.max(1);
    }
    u32::try_from(MAX_ALIGN.div_ceil(bytes_per_slot))
        .unwrap_or(u32::MAX)
        .clamp(1, slots.max(1))
}

/// The step-page chunks of a worker group's request slots that every rank of the group maps.
///
/// Each chunk is mapped and released on its own, so the mapped chunks form any set, not only a
/// leading run: a leaving epoch gives a chunk back once the last request whose slot row lies in
/// it left, and a new epoch maps the chunks the slot rows of its continued requests lie in. A
/// request slot is backed when its chunk is mapped; a group of no step pages backs every slot.
#[derive(Clone, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct StepChunks {
    /// Request slots per chunk; `0` for a group whose ranks keep no step pages, every slot of
    /// which is backed.
    pub(crate) slots_per_chunk: u32,
    /// The chunks of the group's step pages, mapped or not.
    pub(crate) total: u32,
    /// The chunks every rank of the group maps, by index.
    pub(crate) mapped: std::collections::BTreeSet<u32>,
}

impl StepChunks {
    /// The chunks of a group whose ranks keep no step pages: every slot is backed.
    pub(crate) fn unchunked() -> Self {
        Self::default()
    }

    /// The chunk 1-based request slot `slot` keeps its spare pages in; `None` for a group of no
    /// step pages, or for slot `0`, which names no slot.
    pub(crate) fn chunk_of(&self, slot: u32) -> Option<u32> {
        (self.slots_per_chunk > 0 && slot > 0).then(|| (slot - 1) / self.slots_per_chunk)
    }

    /// Whether every rank of the group maps the spare pages of 1-based request slot `slot`.
    pub(crate) fn backs(&self, slot: u32) -> bool {
        self.chunk_of(slot)
            .is_none_or(|chunk| self.mapped.contains(&chunk))
    }

    /// The leading request slots the mapped chunks back without a gap, `u32::MAX` for a group of
    /// no step pages: the most rows the group's `slots` region may give new owners, since the
    /// buffer pool places a new owner on any row of the region.
    pub(crate) fn leading_slots(&self) -> u32 {
        if self.slots_per_chunk == 0 {
            return u32::MAX;
        }
        let leading = (0..self.total)
            .take_while(|chunk| self.mapped.contains(chunk))
            .count() as u32;
        leading.saturating_mul(self.slots_per_chunk)
    }

    /// The chunks both `self` and `other` map: what every rank of two parts of a group maps.
    pub(crate) fn meet(self, other: &Self) -> Self {
        if self.slots_per_chunk == 0 {
            return other.clone();
        }
        if other.slots_per_chunk == 0 {
            return self;
        }
        Self {
            slots_per_chunk: self.slots_per_chunk,
            total: self.total.min(other.total),
            mapped: self.mapped.intersection(&other.mapped).copied().collect(),
        }
    }
}

/// How many step pages the rank keeps.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StepCounts {
    /// The spare pages of each layer field: the request slots times the spares of a slot's ring.
    /// Zero for a model of no overwritten context, or no strided step.
    pub pages: u32,
}

/// One [`MAX_ALIGN`]-aligned VMM chunk of step pages covering a contiguous group of request slots
/// across all layer fields.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct StepChunk {
    /// First byte offset of this chunk in the arena's view (aligned to [`MAX_ALIGN`]).
    pub(crate) offset: u64,
    /// Byte length of this chunk (a positive multiple of [`MAX_ALIGN`]).
    pub(crate) length: u64,
    /// First 0-based request slot covered by this chunk (`0` when unchunked).
    pub(crate) first_slot: u32,
    /// Number of request slots covered by this chunk (`0` when unchunked).
    pub(crate) slot_count: u32,
    /// First spare-page index covered by this chunk (`0..counts.pages`).
    pub(crate) first_page: u32,
    /// Number of spare-page indices covered by this chunk.
    pub(crate) page_count: u32,
    /// Per layer field `f`, the arena byte offset of this chunk's first spare page for field `f`.
    field_bases: Vec<u64>,
}

impl StepChunk {
    /// Exclusive end byte offset of this chunk in the arena's view.
    pub(crate) fn end(&self) -> u64 {
        self.offset + self.length
    }
}

/// Where the step pages lie in the arena's view: every offset is a byte offset of the arena.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct StepPages {
    pub(crate) counts: StepCounts,
    /// Chunk-of-slots-major VMM chunks in ascending virtual address order.
    chunks: Vec<StepChunk>,
    /// Slots per chunk (`0` when constructed without slot partitioning, e.g. single-chunk spares).
    chunk_slots: u32,
    /// Spare pages per full chunk (`counts.pages` when unchunked, `0` when empty).
    chunk_pages: u32,
    /// The first byte of the step pages (`region`) and the total reserved bytes past it.
    pub(crate) range: (u64, u64),
}

impl StepPages {
    /// Single-chunk step pages `counts` states of `layout` after `region` bytes of the region's
    /// memory (used for [`super::ShapePages`] spare segments and unslotted callers).
    pub(crate) fn new(layout: &CacheLayout, counts: StepCounts, region: u64) -> Self {
        Self::chunked(layout, counts, 0, region)
    }

    /// Chunk-of-slots-major step pages `counts` states of `layout` for `slots` request slots
    /// after `region` bytes of the region's memory.
    ///
    /// When `slots > 0` and `counts.pages` is a positive multiple of `slots`, partitions slots into
    /// [`slots_per_step_chunk`]-slot chunks so each chunk is independently mappable as a VMM
    /// segment aligned to [`MAX_ALIGN`]. Otherwise emits a single chunk covering all
    /// `counts.pages` spare pages.
    pub(crate) fn chunked(
        layout: &CacheLayout,
        counts: StepCounts,
        slots: u32,
        region: u64,
    ) -> Self {
        if counts.pages == 0 || layout.fields.is_empty() {
            return Self {
                counts,
                chunks: Vec::new(),
                chunk_slots: 0,
                chunk_pages: 0,
                range: (region, 0),
            };
        }

        // Place higher-alignment fields first within each chunk so large VMM-aligned recurrent
        // state planes pack back to back without inter-field alignment holes.
        let mut order: Vec<usize> = (0..layout.fields.len()).collect();
        order.sort_by(|&a, &b| {
            layout.fields[b]
                .align
                .cmp(&layout.fields[a].align)
                .then_with(|| a.cmp(&b))
        });

        struct ChunkSpan {
            first_slot: u32,
            slot_count: u32,
            first_page: u32,
            page_count: u32,
        }

        let (chunk_slots, chunk_pages, spans) = if slots > 0 && counts.pages.is_multiple_of(slots) {
            let spares_per_slot = counts.pages / slots;
            let step_slots = slots_per_step_chunk(layout, spares_per_slot, slots);
            let step_pages = step_slots * spares_per_slot;
            let mut spans = Vec::with_capacity(slots.div_ceil(step_slots) as usize);
            let mut first_slot = 0u32;
            while first_slot < slots {
                let slot_count = (slots - first_slot).min(step_slots);
                spans.push(ChunkSpan {
                    first_slot,
                    slot_count,
                    first_page: first_slot * spares_per_slot,
                    page_count: slot_count * spares_per_slot,
                });
                first_slot += slot_count;
            }
            (step_slots, step_pages, spans)
        } else {
            (
                0,
                counts.pages,
                vec![ChunkSpan {
                    first_slot: 0,
                    slot_count: 0,
                    first_page: 0,
                    page_count: counts.pages,
                }],
            )
        };

        let mut end = region.next_multiple_of(MAX_ALIGN);
        let mut chunks = Vec::with_capacity(spans.len());
        for ChunkSpan {
            first_slot,
            slot_count,
            first_page,
            page_count,
        } in spans
        {
            let offset = end;
            let mut pos = offset;
            let mut field_bases = vec![0u64; layout.fields.len()];
            for &field_idx in &order {
                let page = &layout.fields[field_idx];
                pos = pos.next_multiple_of(page.align);
                field_bases[field_idx] = pos;
                pos += page.bytes * u64::from(page_count);
            }
            end = pos.next_multiple_of(MAX_ALIGN);
            chunks.push(StepChunk {
                offset,
                length: end - offset,
                first_slot,
                slot_count,
                first_page,
                page_count,
                field_bases,
            });
        }

        Self {
            counts,
            chunks,
            chunk_slots,
            chunk_pages,
            range: (region, end - region),
        }
    }

    /// The total reserved bytes the step pages add to the arena's view, from `region`.
    pub(crate) fn bytes(&self) -> u64 {
        self.range.1
    }

    /// The chunk-of-slots-major VMM chunks in virtual address order.
    #[cfg(test)]
    pub(crate) fn chunks(&self) -> &[StepChunk] {
        &self.chunks
    }

    /// Per-chunk VMM segment byte lengths in virtual address order, summing to [`Self::bytes`].
    ///
    /// For any split arena `range.0` is already [`MAX_ALIGN`]-aligned so each entry equals
    /// `chunk.length`; when `range.0` has a leading alignment pad, chunk 0 absorbs that pad so
    /// the concatenated parts cover `[range.0, range.0 + bytes())` contiguously.
    pub(crate) fn chunk_lengths(&self) -> Vec<u64> {
        let mut lengths = Vec::with_capacity(self.chunks.len());
        let mut cursor = self.range.0;
        for chunk in &self.chunks {
            let end = chunk.end();
            lengths.push(end - cursor);
            cursor = end;
        }
        lengths
    }

    /// Request slots per chunk; `0` when the step pages are not partitioned by slot.
    pub(crate) fn chunk_slots(&self) -> u32 {
        self.chunk_slots
    }

    /// The chunk 1-based request slot `slot` keeps every spare page of every layer field in;
    /// `None` for slot `0` or for step pages of no chunk. Step pages not partitioned by slot lie
    /// in one chunk, which every slot needs.
    pub(crate) fn chunk_of_slot(&self, slot: u32) -> Option<usize> {
        if self.chunks.is_empty() || slot == 0 {
            return None;
        }
        if self.chunk_slots == 0 {
            return Some(0);
        }
        Some((((slot - 1) / self.chunk_slots) as usize).min(self.chunks.len() - 1))
    }

    /// The first `pages` spare pages of each layer field, `[fields, pages]` byte offsets, layer
    /// field `f`'s page `i` at `[f, i]`; `None` when the rank keeps fewer.
    pub(crate) fn spares(&self, layout: &CacheLayout, pages: u32) -> Option<Vec<i64>> {
        if pages > self.counts.pages {
            return None;
        }
        if pages == 0 {
            return Some(Vec::new());
        }
        if self.chunks.is_empty() || self.chunks[0].field_bases.len() != layout.fields.len() {
            return None;
        }
        let chunk_pages = self.chunk_pages;
        let mut out = Vec::with_capacity(layout.fields.len() * pages as usize);
        for (field_idx, page) in layout.fields.iter().enumerate() {
            for index in 0..pages {
                let chunk_idx = (index / chunk_pages) as usize;
                let local = index % chunk_pages;
                let offset =
                    self.chunks[chunk_idx].field_bases[field_idx] + u64::from(local) * page.bytes;
                out.push(offset as i64);
            }
        }
        Some(out)
    }

    /// Number of spare ring pages kept per request slot (`0` when step pages are absent or
    /// unslotted).
    pub(crate) fn spares_per_slot(&self, slots: u32) -> u32 {
        if slots == 0 || !self.counts.pages.is_multiple_of(slots) {
            return 0;
        }
        self.counts.pages / slots
    }

    /// Arena byte offset of `field_idx`'s `spare_idx`-th spare page for 1-based request `slot`, or
    /// `None` when step pages do not cover `(slot, spare_idx, field_idx)`.
    pub(crate) fn slot_spare_offset(
        &self,
        layout: &CacheLayout,
        slot: u32,
        slots: u32,
        field_idx: usize,
        spare_idx: u32,
    ) -> Option<u64> {
        let spares_per_slot = self.spares_per_slot(slots);
        if slot == 0
            || spares_per_slot == 0
            || spare_idx >= spares_per_slot
            || self.chunks.is_empty()
            || self.chunk_pages == 0
        {
            return None;
        }
        let page = layout.fields.get(field_idx)?;
        let index = (slot - 1)
            .checked_mul(spares_per_slot)?
            .checked_add(spare_idx)?;
        let chunk_idx = (index / self.chunk_pages) as usize;
        let local = index % self.chunk_pages;
        let base = *self.chunks.get(chunk_idx)?.field_bases.get(field_idx)?;
        base.checked_add(u64::from(local).checked_mul(page.bytes)?)
    }
}

#[cfg(test)]
mod tests {
    use tensor::DType;

    use super::*;
    use crate::storage::context::{ContextLayout, StateField};

    fn layout() -> CacheLayout {
        let field = |name: &str, dims: &[usize]| StateField {
            name: name.to_owned(),
            dtype: DType::BF16,
            dims: dims.to_vec(),
        };
        let contexts = [
            ContextLayout::appended_planes(
                "kv",
                (0, 0),
                2,
                vec![field("keys", &[1, 64]), field("values", &[1, 64])],
            ),
            ContextLayout::overwritten(
                "conv",
                0,
                vec![vec![field("window", &[2, 128]), field("matrix", &[4, 128])]],
            ),
        ];
        CacheLayout::new(&contexts, 16, DType::BF16).unwrap()
    }

    fn multi_layer_recurrent_layout() -> CacheLayout {
        let conv = StateField {
            name: "conv".to_owned(),
            dtype: DType::BF16,
            // 24,576 BF16 elements = 48 KiB (`align = 16 KiB`).
            dims: vec![3, 8192],
        };
        let recurrent = StateField {
            name: "recurrent".to_owned(),
            dtype: DType::BF16,
            // 1,048,576 BF16 elements = 2 MiB (`align = 2 MiB`).
            dims: vec![32, 128, 256],
        };
        let layers = vec![vec![conv, recurrent]; 30];
        let contexts = [
            ContextLayout::appended_planes(
                "kv",
                (0, 0),
                2,
                vec![
                    StateField {
                        name: "keys".to_owned(),
                        dtype: DType::BF16,
                        dims: vec![1, 64],
                    },
                    StateField {
                        name: "values".to_owned(),
                        dtype: DType::BF16,
                        dims: vec![1, 64],
                    },
                ],
            ),
            ContextLayout::overwritten("gdn", 0, layers),
        ];
        CacheLayout::new(&contexts, 16, DType::BF16).unwrap()
    }

    /// Single-chunk step pages pack higher-alignment fields first within the 2 MiB-aligned chunk,
    /// preserve per-field alignment and stride, and refuse counts past `counts.pages`.
    #[test]
    fn single_chunk_step_pages_align_and_pack_fields() {
        let layout = layout();
        let counts = StepCounts { pages: 4 };
        let pages = StepPages::new(&layout, counts, 3 << 20);

        let columns = pages.spares(&layout, 2).unwrap();
        let start = 4u64 << 20;
        // `matrix` (1024 B, align 1024) precedes `window` (512 B, align 512) inside the chunk.
        assert_eq!(columns[2], start as i64);
        assert_eq!(columns[3], (start + 1024) as i64);
        assert_eq!(columns[0], (start + 4 * 1024) as i64);
        assert_eq!(columns[1], (start + 4 * 1024 + 512) as i64);
        assert!(pages.spares(&layout, 5).is_none());
        // Leading 1 MiB alignment pad (`3 MiB -> 4 MiB`) + one 2 MiB chunk = 3 MiB.
        assert_eq!(pages.bytes(), 3 << 20);
        assert_eq!(pages.chunk_lengths(), vec![3 << 20]);
    }

    /// Chunk-of-slots-major layout places every spare page of every field of a slot inside the
    /// slot's own 2 MiB-aligned chunk, with `slots_per_chunk` derived from `MAX_ALIGN` and the
    /// model's per-slot spare footprint:
    /// - small per-slot states pack into one 2 MiB VMM granule instead of wasting alignment padding
    /// - medium per-slot states (`256 KiB/slot`) derive 8 slots/chunk (`ceil(2 MiB / 256 KiB)`)
    /// - no two pages overlap and every page lies inside its slot's own chunk.
    #[test]
    fn chunked_step_pages_keep_each_slot_inside_its_own_chunk() {
        // Tiny state (`1.5 KiB/page * 3 spares = 4.5 KiB/slot << 2 MiB`): all 20 slots fit inside
        // a single 2 MiB VMM granule with zero alignment waste.
        let tiny = layout();
        let tiny_pages = StepPages::chunked(&tiny, StepCounts { pages: 60 }, 20, 16u64 << 20);
        assert_eq!(tiny_pages.chunk_slots(), 20);
        assert_eq!(tiny_pages.chunks().len(), 1);
        assert_eq!(tiny_pages.bytes(), MAX_ALIGN);

        // Medium state (`256 KiB/slot`: `64 KiB` + `64 KiB` per page × 2 spares):
        // `ceil(2 MiB / 256 KiB) = 8` slots/chunk -> 20 slots split into 8, 8, and 4 slots.
        let medium = CacheLayout::new(
            &[ContextLayout::overwritten(
                "state",
                0,
                vec![vec![
                    StateField {
                        name: "a".to_owned(),
                        dtype: DType::BF16,
                        dims: vec![1, 32 * 1024],
                    },
                    StateField {
                        name: "b".to_owned(),
                        dtype: DType::BF16,
                        dims: vec![1, 32 * 1024],
                    },
                ]],
            )],
            16,
            DType::BF16,
        )
        .unwrap();
        let slots = 20u32;
        let spares_per_slot = 2u32;
        let total_pages = slots * spares_per_slot;
        let region = 16u64 << 20;
        let pages = StepPages::chunked(&medium, StepCounts { pages: total_pages }, slots, region);

        assert_eq!(pages.chunk_slots(), 8);
        assert_eq!(pages.chunks().len(), 3);
        assert_eq!(
            pages
                .chunks()
                .iter()
                .map(|c| (c.first_slot, c.slot_count, c.first_page, c.page_count))
                .collect::<Vec<_>>(),
            vec![(0, 8, 0, 16), (8, 8, 16, 16), (16, 4, 32, 8)]
        );
        for chunk in pages.chunks() {
            assert_eq!(chunk.offset % MAX_ALIGN, 0);
            assert_eq!(chunk.length % MAX_ALIGN, 0);
        }
        assert_eq!(
            pages.chunk_lengths().iter().sum::<u64>(),
            pages.bytes(),
            "chunk lengths sum exactly to total reserved bytes"
        );
        assert_eq!(pages.chunk_of_slot(0), None);
        assert_eq!(pages.chunk_of_slot(1), Some(0));
        assert_eq!(pages.chunk_of_slot(8), Some(0));
        assert_eq!(pages.chunk_of_slot(9), Some(1));
        assert_eq!(pages.chunk_of_slot(16), Some(1));
        assert_eq!(pages.chunk_of_slot(17), Some(2));
        assert_eq!(pages.chunk_of_slot(20), Some(2));

        let spares = pages.spares(&medium, total_pages).unwrap();
        assert_eq!(spares.len(), medium.fields.len() * total_pages as usize);
        let mut ranges: Vec<(u64, u64)> = Vec::with_capacity(spares.len());
        for (f, field) in medium.fields.iter().enumerate() {
            for slot_1based in 1..=slots {
                let s = slot_1based - 1;
                let chunk = &pages.chunks()[pages.chunk_of_slot(slot_1based).unwrap()];
                for r in 0..spares_per_slot {
                    let page_idx = s * spares_per_slot + r;
                    let off = spares[f * total_pages as usize + page_idx as usize] as u64;
                    assert_eq!(off % field.align, 0, "field {f} alignment violated");
                    assert!(
                        off >= chunk.offset && off + field.bytes <= chunk.end(),
                        "slot {slot_1based} field {f} page {r} at {off} outside chunk {:?}",
                        chunk
                    );
                    ranges.push((off, off + field.bytes));
                }
            }
        }
        ranges.sort_unstable();
        for pair in ranges.windows(2) {
            assert!(pair[0].1 <= pair[1].0, "overlapping spare pages: {pair:?}");
        }
    }

    /// A group's mapped chunks back exactly the slots that lie in them, wherever the chunks lie;
    /// the slots a new owner may take are the leading run of mapped chunks.
    #[test]
    fn mapped_chunks_back_their_own_slots_and_lead_only_without_a_gap() {
        let chunks = StepChunks {
            slots_per_chunk: 8,
            total: 4,
            mapped: std::collections::BTreeSet::from([0, 2]),
        };
        assert!(chunks.backs(1) && chunks.backs(8));
        assert!(!chunks.backs(9) && !chunks.backs(16));
        assert!(chunks.backs(17) && chunks.backs(24));
        assert!(!chunks.backs(25));
        assert_eq!(chunks.leading_slots(), 8);

        let other = StepChunks {
            slots_per_chunk: 8,
            total: 4,
            mapped: std::collections::BTreeSet::from([1, 2]),
        };
        assert_eq!(
            chunks.clone().meet(&other).mapped,
            std::collections::BTreeSet::from([2])
        );
        assert!(StepChunks::unchunked().backs(1000));
        assert_eq!(StepChunks::unchunked().leading_slots(), u32::MAX);
        assert_eq!(StepChunks::unchunked().meet(&chunks), chunks);
    }

    /// Validates multi-layer recurrent + conv chunked step-page layout (`slots = 128`,
    /// `spares = 3`, 30×(`48 KiB` conv + `2 MiB` recurrent)): because one slot's spares already
    /// exceed `MAX_ALIGN` (184.2 MiB > 2 MiB), `slots_per_step_chunk` derives 1 slot/chunk (128
    /// VMM-aligned chunks of 186 MiB each), deferring 127/128 of the reserved step-page footprint.
    #[test]
    fn multi_layer_recurrent_chunked_step_pages_bounds_initial_prefix_footprint() {
        let layout = multi_layer_recurrent_layout();
        let slots = 128u32;
        let spares_per_slot = 3u32;
        let region = 100u64 << 30;
        let pages = StepPages::chunked(
            &layout,
            StepCounts {
                pages: slots * spares_per_slot,
            },
            slots,
            region,
        );

        assert_eq!(pages.chunk_slots(), 1);
        assert_eq!(pages.chunks().len(), 128);
        assert_eq!(pages.chunks()[0].length, 186 << 20);
        assert_eq!(pages.bytes(), (128 * 186) << 20);
        let saved_coexisting = pages.bytes() - pages.chunks()[0].length;
        assert_eq!(saved_coexisting, (127 * 186) << 20);
        assert!(saved_coexisting > 23u64 << 30);

        // `slot_spare_offset` must match the flattened `spares()` table for every `(slot, spare, field)`
        // and reject out-of-range indices cleanly.
        let total = slots * spares_per_slot;
        let flat = pages.spares(&layout, total).unwrap();
        assert_eq!(pages.spares_per_slot(slots), spares_per_slot);
        for slot in [1u32, 8, 9, 128] {
            for spare in 0..spares_per_slot {
                let page_idx = ((slot - 1) * spares_per_slot + spare) as usize;
                for field in [0usize, 1, layout.fields.len() - 1] {
                    let expected = flat[field * total as usize + page_idx] as u64;
                    assert_eq!(
                        pages.slot_spare_offset(&layout, slot, slots, field, spare),
                        Some(expected)
                    );
                }
            }
        }
        assert_eq!(pages.slot_spare_offset(&layout, 0, slots, 0, 0), None);
        assert_eq!(
            pages.slot_spare_offset(&layout, 1, slots, 0, spares_per_slot),
            None
        );
        assert_eq!(
            pages.slot_spare_offset(&layout, slots + 1, slots, 0, 0),
            None
        );
    }
}
