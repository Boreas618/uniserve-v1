//! The rank's step pages: pages of the arena's layout that no request holds, after the region's
//! memory in the arena's view ([`super::arena`]).
//!
//! A step needs pages of its own beside its requests':
//!
//! - **Token pages**: a step that continues its rows at a stride above one (a speculative
//!   verification) keeps the recurrent state after each of its tokens, so that whichever tokens
//!   stand, the state after the last of them goes into the row's live page (`commit`'s
//!   `state_from`, `copy_pages`). Token `t` of the step keeps layer field `f`'s state in page
//!   `t` of the field's token pages, which the commit reads in the same step: the pages are the
//!   step's, sized by the largest strided bucket's tokens, not by the requests.
//! - **Scratch pages**: a paired forward computes a served batch again with another generation's
//!   kernels and must write none of the pages requests are served from. Its rows write each
//!   layer of each appended context into that layer's scratch pages, whose table row `i` names
//!   the pages `i, i + 1, …` ([`StepPages::scratch_table`]), and advance their recurrent state in
//!   scratch state pages, one per row and layer field. A paired forward is lent views of these
//!   ranges alone, one layer's pages at a time and the scratch state pages, addressed from each
//!   range's first byte: a call it compares keeps a copy of what it writes, which a view of the
//!   whole arena would make the arena's size.
//!
//! Every range starts at a multiple of [`MAX_ALIGN`], so a page at a multiple of its own bytes
//! from it lies at a multiple of its alignment, as the tables and the kernels address it.

use super::layout::{CacheLayout, MAX_ALIGN};

/// How many step pages the rank keeps.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StepCounts {
    /// The tokens of the largest step laid out at a stride above one: its token pages per
    /// layer field. Zero for a model of no overwritten context, or no strided step.
    pub tokens: u32,
    /// The scratch pages of each layer of each appended context.
    pub scratch: u32,
    /// The rows of the largest paired forward: its scratch state pages per layer field.
    pub rows: u32,
}

/// Where the step pages lie in the arena's view: every offset is a byte offset of the arena.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct StepPages {
    pub(crate) counts: StepCounts,
    /// Per layer field, the offset of its first token page.
    tokens: Vec<u64>,
    /// Per appended class, in class order, the offset of its first scratch page: layer `l`'s
    /// page `j` at `+ (l · scratch + j) · bytes`.
    scratch: Vec<(u8, u64)>,
    /// Per layer field, the offset of its first scratch state page.
    rows: Vec<u64>,
    /// The range of the scratch state pages, `(first byte, bytes)`.
    state: (u64, u64),
    /// The first byte of the step pages and the bytes past it they take.
    pub(crate) range: (u64, u64),
}

impl StepPages {
    /// The step pages `counts` states of `layout` after `region` bytes of the region's memory.
    pub(crate) fn new(layout: &CacheLayout, counts: StepCounts, region: u64) -> Self {
        let start = region.next_multiple_of(MAX_ALIGN);
        let mut end = start;
        // Each range from the next multiple of the largest alignment.
        let take = |end: &mut u64, bytes: u64| {
            let at = *end;
            *end = (*end + bytes).next_multiple_of(MAX_ALIGN);
            at
        };

        let state = counts.tokens > 0 || counts.rows > 0;
        let tokens = match counts.tokens {
            0 => Vec::new(),
            count => layout
                .fields
                .iter()
                .map(|page| take(&mut end, page.bytes * u64::from(count)))
                .collect(),
        };
        let scratch = match counts.scratch {
            0 => Vec::new(),
            count => layout
                .appended()
                .map(|(class, appended)| {
                    let bytes = appended.bytes * u64::from(appended.layers) * u64::from(count);
                    (class, take(&mut end, bytes))
                })
                .collect(),
        };
        let first = end;
        let rows = match counts.rows {
            0 => Vec::new(),
            count => layout
                .fields
                .iter()
                .map(|page| take(&mut end, page.bytes * u64::from(count)))
                .collect(),
        };
        let state_range = (first, end - first);
        let bytes = if state || !scratch.is_empty() {
            end - region
        } else {
            0
        };

        Self {
            counts,
            tokens,
            scratch,
            rows,
            state: state_range,
            range: (region, bytes),
        }
    }

    /// The bytes the step pages add to the arena's view, from the end of the region's memory.
    pub(crate) fn bytes(&self) -> u64 {
        self.range.1
    }

    /// The token pages of a step of `tokens` tokens, `[fields, tokens]` byte offsets, layer field
    /// `f`'s state after token `t` at `[f, t]`; `None` when the rank keeps fewer token pages.
    pub(crate) fn token_pages(&self, layout: &CacheLayout, tokens: u32) -> Option<Vec<i64>> {
        if tokens > self.counts.tokens || self.tokens.len() != layout.fields.len() {
            return None;
        }
        Some(
            layout
                .fields
                .iter()
                .zip(&self.tokens)
                .flat_map(|(page, base)| {
                    (0..u64::from(tokens)).map(move |token| (base + token * page.bytes) as i64)
                })
                .collect(),
        )
    }

    /// The scratch state pages of `rows` rows, `[fields, rows]` byte offsets from the first byte
    /// of the scratch state pages ([`Self::state_range`]), or of the arena when `absolute`;
    /// `None` when the rank keeps fewer.
    pub(crate) fn state_pages(
        &self,
        layout: &CacheLayout,
        rows: u32,
        absolute: bool,
    ) -> Option<Vec<i64>> {
        if rows > self.counts.rows || self.rows.len() != layout.fields.len() {
            return None;
        }
        let from = if absolute { 0 } else { self.state.0 };
        Some(
            layout
                .fields
                .iter()
                .zip(&self.rows)
                .flat_map(|(page, base)| {
                    (0..u64::from(rows)).map(move |row| (base - from + row * page.bytes) as i64)
                })
                .collect(),
        )
    }

    /// The range of the scratch state pages, `(first byte, bytes)` of the arena.
    pub(crate) fn state_range(&self) -> (u64, u64) {
        self.state
    }

    /// The byte offset of scratch page `page` of layer `layer` of appended class `class`.
    pub(crate) fn scratch_page(
        &self,
        layout: &CacheLayout,
        class: u8,
        layer: u32,
        page: u32,
    ) -> Option<u64> {
        let (_, base) = self.scratch.iter().find(|(held, _)| *held == class)?;
        let (_, appended) = layout.appended().find(|(held, _)| *held == class)?;
        let index = u64::from(layer) * u64::from(self.counts.scratch) + u64::from(page);
        (layer < appended.layers && page < self.counts.scratch)
            .then(|| base + index * appended.bytes)
    }

    /// The range of layer `layer`'s scratch pages of appended class `class`, `(first byte,
    /// bytes)` of the arena: what a paired forward's view of the layer spans.
    pub(crate) fn scratch_range(
        &self,
        layout: &CacheLayout,
        class: u8,
        layer: u32,
    ) -> Option<(u64, u64)> {
        let (_, appended) = layout.appended().find(|(held, _)| *held == class)?;
        let first = self.scratch_page(layout, class, layer, 0)?;
        Some((first, u64::from(self.counts.scratch) * appended.bytes))
    }

    /// The scratch page table of appended class `class`, `[scratch, width]` row-major page
    /// indices from the first byte of a layer's scratch pages ([`Self::scratch_range`]), which
    /// every layer reads alike: row `i` names the scratch pages `i, i + 1, …`, the last where
    /// they run past it, so a row whose pages begin at scratch page `i` gathers row `i`. `None`
    /// for a class the rank keeps no scratch pages of.
    pub(crate) fn scratch_table(
        &self,
        layout: &CacheLayout,
        class: u8,
        width: u32,
    ) -> Option<Vec<u32>> {
        let (_, appended) = layout.appended().find(|(held, _)| *held == class)?;
        let pages = self.counts.scratch;
        if pages == 0 || !self.scratch.iter().any(|(held, _)| *held == class) {
            return None;
        }
        let step = u32::try_from(appended.bytes / appended.align).ok()?;

        let mut table = Vec::with_capacity((pages * width) as usize);
        for first in 0..pages {
            for column in 0..width {
                let page = first.saturating_add(column).min(pages - 1);
                table.push(page.checked_mul(step)?);
            }
        }
        Some(table)
    }
}

#[cfg(test)]
mod tests {
    use tensor::DType;

    use super::*;
    use crate::memory::context::{AttentionPlanes, ContextLayout, StateField};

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
                AttentionPlanes {
                    layers: 2,
                    kv_heads: 1,
                    head_dim: 64,
                    index_keys: None,
                },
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

    /// Token pages lie after the region's memory, each field's from a multiple of the largest
    /// alignment, a token's page at its index times the page's bytes.
    #[test]
    fn a_token_s_state_page_follows_the_region_at_its_field_s_stride() {
        let layout = layout();
        let counts = StepCounts {
            tokens: 4,
            scratch: 0,
            rows: 0,
        };
        let pages = StepPages::new(&layout, counts, 3 << 20);

        let columns = pages.token_pages(&layout, 2).unwrap();
        let start = 4u64 << 20;
        assert_eq!(columns[..2], [start as i64, (start + 512) as i64]);
        // The second field's pages from the next multiple of 2 MiB.
        assert_eq!(columns[2], (start + (2 << 20)) as i64);
        assert!(pages.token_pages(&layout, 5).is_none());
        assert_eq!(pages.bytes(), (4 << 20) + (1 << 20));
    }

    /// The scratch table's row `i` of each layer names that layer's scratch pages from `i` on,
    /// the last past its end, as page indices at the class's alignment.
    #[test]
    fn a_scratch_row_names_the_layer_s_pages_from_its_own_on() {
        let layout = layout();
        let counts = StepCounts {
            tokens: 0,
            scratch: 3,
            rows: 2,
        };
        let pages = StepPages::new(&layout, counts, 1 << 21);
        let table = pages.scratch_table(&layout, 0, 2).unwrap();

        // A page of 4 KiB aligned at 4 KiB: index `j` for scratch page `j` of a layer, from the
        // layer's first scratch page.
        assert_eq!(table, [0, 1, 1, 2, 2, 2]);
        assert_eq!(
            pages.scratch_range(&layout, 0, 1),
            Some(((2 << 20) + 3 * 4096, 3 * 4096))
        );
        let (state, _) = pages.state_range();
        let relative = pages.state_pages(&layout, 2, false).unwrap();
        let absolute = pages.state_pages(&layout, 2, true).unwrap();
        assert_eq!(relative[0], 0);
        assert_eq!(absolute[1] - relative[1], state as i64);
    }
}
