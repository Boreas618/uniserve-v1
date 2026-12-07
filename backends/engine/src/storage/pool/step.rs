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
//! Every range starts at a multiple of [`MAX_ALIGN`], so a page at a multiple of its own bytes
//! from it lies at a multiple of its alignment, as the tables and the kernels address it.

use super::layout::{CacheLayout, MAX_ALIGN};

/// How many step pages the rank keeps.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StepCounts {
    /// The spare pages of each layer field: the request slots times the spares of a slot's ring.
    /// Zero for a model of no overwritten context, or no strided step.
    pub pages: u32,
}

/// Where the step pages lie in the arena's view: every offset is a byte offset of the arena.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct StepPages {
    pub(crate) counts: StepCounts,
    /// Per layer field, the offset of its first spare page.
    bases: Vec<u64>,
    /// The first byte of the step pages and the bytes past it they take.
    pub(crate) range: (u64, u64),
}

impl StepPages {
    /// The step pages `counts` states of `layout` after `region` bytes of the region's memory.
    pub(crate) fn new(layout: &CacheLayout, counts: StepCounts, region: u64) -> Self {
        let start = region.next_multiple_of(MAX_ALIGN);
        let mut end = start;
        // Each field's pages from the next multiple of the largest alignment.
        let bases: Vec<u64> = match counts.pages {
            0 => Vec::new(),
            count => layout
                .fields
                .iter()
                .map(|page| {
                    let at = end;
                    end = (end + page.bytes * u64::from(count)).next_multiple_of(MAX_ALIGN);
                    at
                })
                .collect(),
        };
        let bytes = if bases.is_empty() { 0 } else { end - region };

        Self {
            counts,
            bases,
            range: (region, bytes),
        }
    }

    /// The bytes the step pages add to the arena's view, from the end of the region's memory.
    pub(crate) fn bytes(&self) -> u64 {
        self.range.1
    }

    /// The first `pages` spare pages of each layer field, `[fields, pages]` byte offsets, layer
    /// field `f`'s page `i` at `[f, i]`; `None` when the rank keeps fewer.
    pub(crate) fn spares(&self, layout: &CacheLayout, pages: u32) -> Option<Vec<i64>> {
        if pages > self.counts.pages || self.bases.len() != layout.fields.len() {
            return None;
        }
        Some(
            layout
                .fields
                .iter()
                .zip(&self.bases)
                .flat_map(|(page, base)| {
                    (0..u64::from(pages)).map(move |index| (base + index * page.bytes) as i64)
                })
                .collect(),
        )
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

    /// Spare pages lie after the region's memory, each field's from a multiple of the largest
    /// alignment, a spare at its index times the page's bytes.
    #[test]
    fn a_spare_page_follows_the_region_at_its_field_s_stride() {
        let layout = layout();
        let counts = StepCounts { pages: 4 };
        let pages = StepPages::new(&layout, counts, 3 << 20);

        let columns = pages.spares(&layout, 2).unwrap();
        let start = 4u64 << 20;
        assert_eq!(columns[..2], [start as i64, (start + 512) as i64]);
        // The second field's pages from the next multiple of 2 MiB.
        assert_eq!(columns[2], (start + (2 << 20)) as i64);
        assert!(pages.spares(&layout, 5).is_none());
        assert_eq!(pages.bytes(), (4 << 20) + (1 << 20));
    }
}
