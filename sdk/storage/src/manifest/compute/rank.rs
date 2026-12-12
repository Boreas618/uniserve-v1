//! Per-rank region matching, read-only mapping reuse, encoded group planning, and fill generation.

use std::collections::hash_map::Entry;
use std::collections::{BTreeMap, BTreeSet, HashMap};

use super::super::layout::{Encoding, Field, Logical, Piece};
use super::super::pages::Pages;
use super::super::region::{IndexRange, atoms, volume};
use super::super::{
    Conversion, ConversionField, Error, Fill, Gpu, Mapping, Missing, Names, Reason, Result, Side,
    Staging,
};
use super::context::{Block, Candidates, Cell, Context, FieldRef, Form, SourceChunk};
use super::placement::Overlaps;
use super::runs::{product_spans, runs_one_side};

/// Per-rank output of region matching, computed independently on its own thread and merged in
/// deterministic target-rank order.
pub(super) struct RankOutput<'r> {
    pub(super) mappings: Vec<Mapping>,
    pub(super) stagings: Vec<(&'r str, Staging, Conversion)>,
    pub(super) cells: Vec<Cell>,
    pub(super) fills: Vec<Fill>,
    pub(super) missing: Vec<Missing>,
}

/// Target byte span shared by one or more fields in an encoded group, paired with the source
/// spans that satisfy every field sharing it.
struct EncodedSpan {
    storage: u32,
    start: u64,
    end: u64,
    fields: Vec<FieldRef>,
    candidates: Candidates,
}

/// Per-rank scratch builder for region matching (borrows `Overlaps` only while building).
pub(super) struct RankDraft<'c, 'o, 'r> {
    context: &'c Context<'r>,
    stored: &'o Overlaps<'r>,
    read: &'o Overlaps<'r>,
    gpu: Gpu,
    mappings: Vec<Mapping>,
    stagings: Vec<(&'r str, Staging, Conversion)>,
    staging_index: HashMap<&'r str, u32, Names>,
    cells: Vec<Cell>,
    fills: Vec<Fill>,
    missing: Vec<Missing>,
}

impl<'c, 'o, 'r> RankDraft<'c, 'o, 'r> {
    pub(super) fn new(
        context: &'c Context<'r>,
        stored: &'o Overlaps<'r>,
        read: &'o Overlaps<'r>,
        gpu: Gpu,
    ) -> Self {
        Self {
            context,
            stored,
            read,
            gpu,
            mappings: Vec::new(),
            stagings: Vec::new(),
            staging_index: HashMap::default(),
            cells: Vec::new(),
            fills: Vec::new(),
            missing: Vec::new(),
        }
    }

    pub(super) fn into_output(self) -> RankOutput<'r> {
        RankOutput {
            mappings: self.mappings,
            stagings: self.stagings,
            cells: self.cells,
            fills: self.fills,
            missing: self.missing,
        }
    }

    fn target_staging(&mut self, rank: u32, group: &'r str) -> Result<u32> {
        if let Some(&index) = self.staging_index.get(group) {
            return Ok(index);
        }
        let mut bytes = 0;
        let mut fields = Vec::new();
        let mut encoding = None;
        for &at in self.context.group_fields(Side::Target, rank, group) {
            let field = self.context.field(Side::Target, at);
            if let Encoding::Encoded {
                name, canonical, ..
            } = &field.encoding
            {
                let canonical = canonical.as_ref().ok_or_else(|| {
                    Error::Manifest(format!(
                        "field {} of group {group} has no canonical form",
                        field.tensor
                    ))
                })?;
                bytes = bytes.max(canonical.bytes().end);
                fields.push(ConversionField {
                    storage: at.storage,
                    field: at.field,
                });
                encoding = Some(name.clone());
            }
        }
        let encoding = encoding.ok_or_else(|| {
            Error::Manifest(format!("rank {rank} holds no field of group {group}"))
        })?;
        let index = self.stagings.len() as u32;
        self.stagings.push((
            group,
            Staging {
                side: Side::Target,
                rank,
                group: group.to_owned(),
                bytes,
            },
            Conversion {
                staging: index,
                encoding,
                fields,
            },
        ));
        self.staging_index.insert(group, index);
        Ok(index)
    }

    /// Returns the encoded groups and interleaved affine `(storage, field)` pairs that touch at
    /// least one unmapped chunk of `rank`: both are written whole when any chunk is unmapped, so
    /// no mapped chunk may remain overlapping them.
    fn written_whole(
        &self,
        rank: u32,
        mapped: &[Vec<Option<SourceChunk>>],
    ) -> (BTreeSet<&'r str>, BTreeSet<(usize, usize)>) {
        let target = self.context.rank(Side::Target, rank);
        let mut groups = BTreeSet::new();
        let mut interleaved = BTreeSet::new();
        for (storage, held) in target.storages.iter().enumerate() {
            for (chunk, value) in held.chunks.iter().enumerate() {
                if mapped[storage][chunk].is_some() {
                    continue;
                }
                let window = value.offset..value.offset + value.length;
                for (field_idx, field) in held.layout.fields.iter().enumerate() {
                    let bytes = field.bytes();
                    if bytes.start >= window.end || bytes.end <= window.start {
                        continue;
                    }
                    match &field.encoding {
                        Encoding::Encoded { group, .. } => {
                            groups.insert(group.as_str());
                        }
                        Encoding::Affine if field.nested_order().is_none() => {
                            interleaved.insert((storage, field_idx));
                        }
                        Encoding::Affine => {}
                    }
                }
            }
        }
        (groups, interleaved)
    }

    pub(super) fn rank(&mut self, rank: u32) -> Result<()> {
        let context = self.context;
        let target = context.rank(Side::Target, rank);
        let gpu = self.gpu;
        // Chunks a source on the same GPU holds under the same key.
        let mut has_mapped = false;
        let mut mapped: Vec<Vec<Option<SourceChunk>>> = target
            .storages
            .iter()
            .map(|storage| {
                storage
                    .chunks
                    .iter()
                    .map(|chunk| {
                        let found = context.matching_chunk(
                            chunk.binding.end(Some(gpu)).ok()?,
                            chunk.key,
                            chunk.storage_offset,
                            chunk.length,
                        );
                        has_mapped |= found.is_some();
                        found
                    })
                    .collect()
            })
            .collect();
        // An encoded field is written whole by its group's conversion, and an interleaved affine
        // field (`nested_order().is_none()`) is written whole by `encoded_needs`, so every chunk
        // touching one that is not mapped whole must be unmapped.
        if has_mapped {
            loop {
                let (written_groups, written_interleaved) = self.written_whole(rank, &mapped);
                let mut changed = false;
                for (storage, held) in target.storages.iter().enumerate() {
                    for (chunk, value) in held.chunks.iter().enumerate() {
                        if mapped[storage][chunk].is_none() {
                            continue;
                        }
                        let window = value.offset..value.offset + value.length;
                        let touches =
                            held.layout
                                .fields
                                .iter()
                                .enumerate()
                                .any(|(field_idx, field)| {
                                    let bytes = field.bytes();
                                    bytes.start < window.end
                                        && bytes.end > window.start
                                        && match &field.encoding {
                                            Encoding::Encoded { group, .. } => {
                                                written_groups.contains(group.as_str())
                                            }
                                            Encoding::Affine => {
                                                written_interleaved.contains(&(storage, field_idx))
                                            }
                                        }
                                });
                        if touches {
                            mapped[storage][chunk] = None;
                            changed = true;
                        }
                    }
                }
                if !changed {
                    break;
                }
            }
        }

        let mut encoded_needs = BTreeSet::new();
        for (storage, held) in target.storages.iter().enumerate() {
            for (chunk, value) in held.chunks.iter().enumerate() {
                if let Some((source_rank, source_storage, source_chunk)) = mapped[storage][chunk] {
                    self.mappings.push(Mapping {
                        rank,
                        storage: storage as u32,
                        chunk: chunk as u32,
                        key: value.key,
                        source_rank,
                        source_storage,
                        source_chunk,
                    });
                    continue;
                }
                let window = value.offset..value.offset + value.length;
                for piece in held.layout.pieces(&window) {
                    match piece {
                        Piece::Data {
                            field,
                            logical,
                            local: _,
                        } => {
                            let at = FieldRef {
                                rank,
                                storage: storage as u32,
                                field: field as u32,
                            };
                            self.need(at, Form::Stored, logical);
                        }
                        Piece::Padding {
                            field,
                            local,
                            counts,
                        } => {
                            let field = &held.layout.fields[field];
                            self.fill(rank, storage as u32, field, &local, &counts);
                        }
                        Piece::Encoded { field, .. } => {
                            encoded_needs.insert((storage as u32, field as u32));
                        }
                    }
                }
            }
        }
        // Encoded fields are written by group.
        let mut groups: BTreeMap<&'r str, Vec<FieldRef>> = BTreeMap::new();
        for (storage, field) in encoded_needs {
            let at = FieldRef {
                rank,
                storage,
                field,
            };
            match &context.field(Side::Target, at).encoding {
                Encoding::Encoded { group, .. } => {
                    groups.entry(group.as_str()).or_default().push(at);
                }
                // An affine field whose strides interleave has no byte
                // window of its own: it is needed whole.
                Encoding::Affine => {
                    let field = context.field(Side::Target, at);
                    for logical in product_spans(&field.logical) {
                        self.need(at, Form::Stored, logical);
                    }
                }
            }
        }
        for (group, needed) in groups {
            self.encoded_group(rank, group, &needed)?;
        }
        Ok(())
    }

    fn need(&mut self, at: FieldRef, form: Form, logical: Vec<IndexRange>) {
        let context = self.context;
        let field = context.field(Side::Target, at);
        let Some((dtype, element)) = context.values(Side::Target, at, form) else {
            return;
        };
        let overlaps = |held: &Logical| {
            logical.iter().enumerate().all(|(dim, span)| {
                held.segments[dim]
                    .iter()
                    .any(|segment| segment.span.intersect(span).is_some())
            })
        };
        let first = logical
            .first()
            .and_then(|span| Some(span.start).zip(span.last()));
        let sources: Vec<(FieldRef, Form, &Logical)> = self
            .read
            .meeting_indices(&field.tensor, first)
            .into_iter()
            .filter_map(|source| {
                let other = context.field(Side::Source, source);
                if other.logical.shape != field.logical.shape {
                    return None;
                }
                let (source_form, held) = match &other.encoding {
                    Encoding::Affine => (Form::Stored, &other.logical),
                    Encoding::Encoded { canonical, .. } => {
                        (Form::Canonical, &canonical.as_ref()?.logical)
                    }
                };
                let same_type =
                    context.values(Side::Source, source, source_form) == Some((dtype, element));
                (same_type && overlaps(held)).then_some((source, source_form, held))
            })
            .collect();
        let per_dim: Vec<Vec<IndexRange>> = logical
            .iter()
            .enumerate()
            .map(|(dim, span)| {
                let spans: Vec<IndexRange> = sources
                    .iter()
                    .flat_map(|(_, _, held)| held.segments[dim].iter().map(|segment| segment.span))
                    .collect();
                atoms(span, &spans)
            })
            .collect();
        if per_dim.iter().any(Vec::is_empty) {
            return;
        }
        let mut choice = vec![0_usize; per_dim.len()];
        loop {
            let cell: Vec<IndexRange> = choice
                .iter()
                .enumerate()
                .map(|(dim, index)| per_dim[dim][*index])
                .collect();
            let candidates: Candidates = sources
                .iter()
                .filter(|(_, _, held)| {
                    cell.iter().enumerate().all(|(dim, span)| {
                        held.segments[dim]
                            .iter()
                            .any(|segment| span.within(&segment.span))
                    })
                })
                .map(|(source, form, _)| (*source, *form))
                .collect();
            if candidates.is_empty() {
                self.missing.push(Missing {
                    rank: at.rank,
                    storage: at.storage,
                    tensor: field.tensor.clone(),
                    logical: cell,
                    reason: Reason::Absent,
                });
            } else {
                self.cells.push(Cell {
                    target: at,
                    form,
                    bytes: volume(&cell) * element,
                    what: Block::Region(cell),
                    candidates,
                    chosen: None,
                });
            }
            let mut dim = per_dim.len();
            loop {
                if dim == 0 {
                    return;
                }
                dim -= 1;
                choice[dim] += 1;
                if choice[dim] < per_dim[dim].len() {
                    break;
                }
                choice[dim] = 0;
            }
        }
    }

    fn same_sources(&self, at: FieldRef) -> Candidates {
        let context = self.context;
        let field = context.field(Side::Target, at);
        self.stored
            .meeting(field)
            .into_iter()
            .filter(|source| {
                let other = context.field(Side::Source, *source);
                // Check cheap scalar/shape comparisons before deep encoding/JSON equality.
                other.shape == field.shape
                    && other.dtype == field.dtype
                    && other.strides == field.strides
                    && other.logical == field.logical
                    && other.encoding == field.encoding
            })
            .map(|source| (source, Form::Stored))
            .collect()
    }

    /// Deduplicates `fields` by target `(storage, start, end)` byte span and intersects each
    /// span's stored-form source candidates by source `(rank, storage, start, end)` byte span.
    ///
    /// Multiple logical fields of an encoded group (such as fused projections or widened weights)
    /// share the same stored bytes; emitting one `Block::Bytes` cell per target byte span avoids
    /// overlapping writes and duplicate transfers while guaranteeing the chosen source span holds
    /// every field that shares that target span.
    fn encoded_stored_spans(&self, fields: &[FieldRef]) -> Vec<EncodedSpan> {
        let context = self.context;
        let mut by_span: BTreeMap<(u32, u64, u64), Vec<FieldRef>> = BTreeMap::new();
        for &at in fields {
            let bytes = context.field(Side::Target, at).bytes();
            by_span
                .entry((at.storage, bytes.start, bytes.end))
                .or_default()
                .push(at);
        }

        let source_span = |source: FieldRef| {
            let bytes = context.field(Side::Source, source).bytes();
            (source.rank, source.storage, bytes.start, bytes.end)
        };

        by_span
            .into_iter()
            .map(|((storage, start, end), group_fields)| {
                let mut candidates = self.same_sources(group_fields[0]);
                let mut seen_sources = BTreeSet::new();
                candidates.retain(|&(source, _)| seen_sources.insert(source_span(source)));

                for &other in &group_fields[1..] {
                    if candidates.is_empty() {
                        break;
                    }
                    let matching: BTreeSet<(u32, u32, u64, u64)> = self
                        .same_sources(other)
                        .into_iter()
                        .map(|(source, _)| source_span(source))
                        .collect();
                    candidates.retain(|&(source, _)| matching.contains(&source_span(source)));
                }

                EncodedSpan {
                    storage,
                    start,
                    end,
                    fields: group_fields,
                    candidates,
                }
            })
            .collect()
    }

    fn encoded_group(&mut self, rank: u32, group: &'r str, needed: &[FieldRef]) -> Result<()> {
        let context = self.context;
        let spans = self.encoded_stored_spans(needed);
        let disjoint = spans
            .iter()
            .try_fold(None::<(u32, u64)>, |prev, span| {
                if let Some((prev_storage, prev_end)) = prev
                    && prev_storage == span.storage
                    && span.start < prev_end
                {
                    None
                } else {
                    Some(Some((span.storage, span.end)))
                }
            })
            .is_some();

        if disjoint && spans.iter().all(|span| !span.candidates.is_empty()) {
            for span in spans {
                self.cells.push(Cell {
                    target: span.fields[0],
                    form: Form::Stored,
                    bytes: span.end - span.start,
                    what: Block::Bytes(0..span.end - span.start),
                    candidates: span.candidates,
                    chosen: None,
                });
            }
            return Ok(());
        }
        if self.split_pages(rank, needed)? {
            return Ok(());
        }

        let members = context.group_fields(Side::Target, rank, group);
        let convertible = members.iter().all(|&at| {
            matches!(
                &context.field(Side::Target, at).encoding,
                Encoding::Encoded {
                    canonical: Some(_),
                    ..
                }
            )
        });
        if !convertible {
            let mut last_written: Option<(u32, u64)> = None;
            for span in spans {
                let overlaps_prior = matches!(
                    last_written,
                    Some((prev_storage, prev_end))
                        if prev_storage == span.storage && span.start < prev_end
                );
                if span.candidates.is_empty() || overlaps_prior {
                    for &at in &span.fields {
                        let field = context.field(Side::Target, at);
                        for logical in product_spans(&field.logical) {
                            self.missing.push(Missing {
                                rank,
                                storage: at.storage,
                                tensor: field.tensor.clone(),
                                logical,
                                reason: Reason::Absent,
                            });
                        }
                    }
                    continue;
                }
                last_written = Some((span.storage, span.end));
                self.cells.push(Cell {
                    target: span.fields[0],
                    form: Form::Stored,
                    bytes: span.end - span.start,
                    what: Block::Bytes(0..span.end - span.start),
                    candidates: span.candidates,
                    chosen: None,
                });
            }
            return Ok(());
        }
        let _staging = self.target_staging(rank, group)?;
        for &member_at in members {
            let member = context.field(Side::Target, member_at);
            let Encoding::Encoded {
                canonical: Some(canonical),
                ..
            } = &member.encoding
            else {
                continue;
            };
            let boxes: Vec<Vec<IndexRange>> = product_spans(&canonical.logical);
            for logical in boxes {
                self.need(member_at, Form::Canonical, logical);
            }
        }
        Ok(())
    }

    /// Plans `needed`, the fields of one encoded group, as copies of their sources' pages when
    /// each is stored in E4M3 pages and every page of it lies whole in one page of a source
    /// ([`super::super::pages`]): the page copies its held values' E4M3 bytes and that source
    /// page's scale, and its entries no segment holds are zeroed. Consecutive pages held so by the
    /// same sources are one block ([`Block::Pages`]). Returns whether it planned them; a field of
    /// another encoding, or a page whose elements lie in several pages of every source (a page
    /// gathering entries or heads), leaves the group to its conversion and plans nothing.
    fn split_pages(&mut self, rank: u32, needed: &[FieldRef]) -> Result<bool> {
        let context = self.context;
        let mut cells = Vec::new();
        let mut fills = Vec::new();
        // Each source field met so far as its E4M3 pages; `None` for one of another encoding.
        let mut paged: HashMap<FieldRef, Option<Pages<'r>>> = HashMap::new();
        for &at in needed {
            let field = context.field(Side::Target, at);
            let Some(target) = Pages::stored(field)? else {
                return Ok(false);
            };
            let canonical = target.canonical();
            let zeroed = |offset: u64, length: u64| Fill {
                rank,
                storage: at.storage,
                offset,
                length,
                rows: 1,
                pitch: 0,
            };
            let block = |pages: std::ops::Range<u64>, bytes: u64, candidates: Candidates| Cell {
                target: at,
                form: Form::Stored,
                what: Block::Pages(pages),
                bytes,
                candidates,
                chosen: None,
            };

            // The block being gathered: its first page, its bytes and its sources.
            let mut gathered: Option<(u64, u64, Candidates)> = None;
            for page in 0..target.pages() {
                for padding in target.padding(page) {
                    fills.push(zeroed(padding.start, padding.end - padding.start));
                }
                let boxes = target.boxes(page);
                if boxes.is_empty() {
                    // A page holding no entry is padding whole, its scale included.
                    fills.push(zeroed(target.scale(page), 4));
                    if let Some((first, bytes, candidates)) = gathered.take() {
                        cells.push(block(first..page, bytes, candidates));
                    }
                    continue;
                }

                // The sources one of whose pages holds every element of this page, in E4M3 of
                // the same canonical element type.
                let first = boxes.iter().map(|logical| logical[0].start).min();
                let last = boxes.iter().filter_map(|logical| logical[0].last()).max();
                let mut candidates = Candidates::new();
                for source in self.read.meeting_indices(&field.tensor, first.zip(last)) {
                    let from = match paged.entry(source) {
                        Entry::Occupied(known) => known.into_mut(),
                        Entry::Vacant(new) => {
                            new.insert(Pages::stored(context.field(Side::Source, source))?)
                        }
                    };
                    let Some(from) = from else {
                        continue;
                    };
                    let alike = from.canonical().dtype == canonical.dtype
                        && from.canonical().element == canonical.element
                        && from.canonical().logical.shape == canonical.logical.shape;
                    if alike && from.page_holding(&boxes).is_some() {
                        candidates.push((source, Form::Stored));
                    }
                }
                if candidates.is_empty() {
                    return Ok(false);
                }

                // One E4M3 byte a held element, and the scale.
                let bytes = boxes.iter().map(|logical| volume(logical)).sum::<u64>() + 4;
                match &mut gathered {
                    Some((_, gathered_bytes, held)) if *held == candidates => {
                        *gathered_bytes += bytes;
                    }
                    _ => {
                        if let Some((first, bytes, candidates)) = gathered.take() {
                            cells.push(block(first..page, bytes, candidates));
                        }
                        gathered = Some((page, bytes, candidates));
                    }
                }
            }
            if let Some((first, bytes, candidates)) = gathered {
                cells.push(block(first..target.pages(), bytes, candidates));
            }
        }
        self.cells.extend(cells);
        self.fills.extend(fills);
        Ok(true)
    }

    fn fill(&mut self, rank: u32, storage: u32, field: &Field, local: &[u64], counts: &[u64]) {
        let strides = field.byte_strides();
        for (offset, length, rows, pitch) in
            runs_one_side(field.address(local), counts, &strides, field.element)
        {
            self.fills.push(Fill {
                rank,
                storage,
                offset,
                length,
                rows,
                pitch,
            });
        }
    }
}
