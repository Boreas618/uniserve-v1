//! A request's context as storages of a copy manifest: the paged entry
//! dimension and the E4M3 page encoding.
//!
//! A block of a context is pages, each a byte range of a retained
//! allocation that its allocator chose; a page holds parts, each one field
//! of one layer for the block's entries: an appended context's key plane
//! holds a block's positions, each entry one position's `[kv_heads,
//! head_dim]`; an overwritten context's page holds the one entry of a
//! request's state of a field. A rank states how each part lays its
//! entries out ([`Part`]): the entries a page holds, the bytes an entry
//! takes, and the fields of an entry ([`EntryField`]), each the rank's
//! slice of a logical tensor `[entries, ..entry]` (its heads of a key plane;
//! of a convolution window's row, its query, key and value channels, three
//! logical tensors side by side). This statement is the same for every
//! request; [`Part::storage`] makes it, for one request, one storage of the
//! manifest: the part's entries page after page, back to back, so that the
//! entry dimension is affine in the storage's bytes, and a chunk per piece
//! of a page that binds the page's bytes to where they lie. The page table
//! is thus the storage's chunks: pages of one size map onto pages of
//! another as any two distributions of one tensor do, the copies computed
//! in the storage's bytes and split at the chunks' bounds. A last page the
//! entries do not fill holds padding past them.
//!
//! # E4M3 pages
//!
//! A part stored in E4M3 ([`E4M3_PAGES`]) holds each page's values as E4M3
//! numbers under one F32 scale of the page: a value is `e4m3 · scale` in
//! F32, rounded to the element type the model computes it in ([`decode`]),
//! which is the encoding's canonical form. The scale is a field of the
//! page's encoding wherever it lies (the cache keeps it in a plane of its
//! own, a scale per page): the encoded field's bytes are every page's
//! values, then every page's scale, and each page's chunks bind its values
//! to the page and its scale to its place in the scale plane.
//!
//! A page quantized from its values ([`encode`]) takes its scale over every
//! element it holds on the rank (its entries of the rank's part of an
//! entry): `scale = max(max |v|, SCALE_FLOOR) / E4M3_MAX`, each value
//! `e4m3(clamp(v / scale, ±E4M3_MAX))` rounded to nearest even, in F32.
//! This is the rule of the cache's quantizing write (`kv_write_scaled`) for
//! a page written in one launch; a later write into the page keeps the
//! scale or grows it, so a page's scale bounds its values' magnitudes over
//! `E4M3_MAX` rather than equalling their largest.
//!
//! Under another layout a page holds other elements of the logical tensor,
//! and how it is brought depends on whose pages they lie in:
//!
//! - Every element the page holds lies in one page of the source (the same
//!   page; or a page of fewer entries or of fewer heads cut from it, as a
//!   smaller page size or a larger tensor-parallel degree cuts it): the page
//!   copies those elements' E4M3 bytes and the source page's scale. It
//!   decodes to the source's values bit for bit, and the scale bounds its
//!   values because it bounded every value of the source page.
//! - The page holds elements of several of the source's pages (a larger page
//!   size gathering entries, a smaller tensor-parallel degree gathering
//!   heads), each quantized under its own scale: one scale for all of them
//!   is a quantization anew, so the page converts through the canonical
//!   form, quantizing the decoded values by the rule over its own page. A
//!   source holding the values in another element type converts likewise.

use std::ops::Range;

use serde::{Deserialize, Serialize};

use super::layout::{Canonical, Encoding, Field, Logical, Segment, StorageLayout};
use super::region::IndexRange;
use super::{Binding, Chunk, Error, Result, Storage};
use crate::Key;

/// The encoding of a part stored in E4M3 with one F32 scale per page
/// (module documentation). Its canonical form's parameters are a
/// [`PageScale`].
pub const E4M3_PAGES: &str = "e4m3 pages";

/// The DLPack element type name of an E4M3 value.
pub const E4M3: &str = "float8_e4m3fn";

/// The largest finite E4M3 magnitude: a page's largest value encodes to it.
pub const E4M3_MAX: f32 = 448.0;

/// The floor under a page's largest magnitude, so that a page of zeros
/// still has a scale to divide by.
pub const SCALE_FLOOR: f32 = 1e-12;

/// The numerical parameters of an [`E4M3_PAGES`] encoding: the entries
/// one scale covers, which is one page's.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct PageScale {
    pub entries: u64,
}

/// A run of a page's bytes: `bytes` from byte `offset` of the retained
/// allocation `key`, and where the allocation resides.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Piece {
    pub key: Key,
    pub offset: u64,
    pub bytes: u64,
    pub binding: Binding,
}

/// One field of an entry of a [`Part`]: the rank's slice of the logical
/// tensor `tensor`, of which one entry has the extents `entry`.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct EntryField {
    /// The logical tensor, named alike by every layout that holds it.
    pub tensor: String,
    /// DLPack element type name and bytes per element: the stored type of
    /// a plain part, the type the model computes in for an E4M3 part.
    pub dtype: String,
    pub element: u64,
    /// The byte of the field's first element in an entry.
    pub offset: u64,
    /// One entry's logical extents, what each of its dimensions indexes,
    /// and how many consecutive indices of each a partition keeps together.
    pub entry: Vec<u64>,
    pub dims: Vec<String>,
    pub units: Vec<u64>,
    /// Per entry dimension, the logical indices the rank holds and their
    /// local positions; the rank's slice of an entry is their product.
    pub held: Vec<Vec<Segment>>,
    /// Element strides of the local entry's dimensions.
    pub strides: Vec<u64>,
}

impl EntryField {
    /// The local extents of the rank's slice of one entry.
    pub fn local(&self) -> Vec<u64> {
        self.held
            .iter()
            .map(|segments| {
                segments
                    .iter()
                    .map(|segment| segment.local + segment.span.count)
                    .max()
                    .unwrap_or(0)
            })
            .collect()
    }
}

/// How one rank lays out one part of a page, alike for every request
/// (module documentation).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Part {
    /// The part's first byte in its page.
    pub offset: u64,
    /// The entries one page holds.
    pub per_page: u64,
    /// The bytes one entry takes, entry after entry.
    pub entry_bytes: u64,
    /// The fields of an entry.
    pub fields: Vec<EntryField>,
    /// Whether the part stores its one field in E4M3, one scale per page
    /// in the cache's scale plane; its field states the type its
    /// canonical form holds.
    pub scaled: bool,
    /// Whether the part's values are its rank's own, of no split the
    /// model states over the tensor-parallel group: its logical tensors
    /// are the rank's alone, the same only on the rank of the same index of
    /// a group of as many ranks. Whoever states the part in a manifest
    /// names its tensors by the rank and the group (through the
    /// `instance` of [`Part::storage`]), so it moves between layouts of
    /// other page sizes or element types but not between other groups.
    #[serde(default)]
    pub local: bool,
}

/// What one request holds of a part on one rank: its entries
/// `first..first + entries` of a logical tensor of `extent` entries, in
/// pages whose bytes are `pages[p]`, page `p` from entry `first + p ·
/// per_page`, and of an E4M3 part each page's scale `scales[p]`.
#[derive(Debug, Clone, Copy)]
pub struct PartEntries<'a> {
    pub extent: u64,
    pub first: u64,
    pub entries: u64,
    pub pages: &'a [Vec<Piece>],
    pub scales: &'a [Piece],
}

impl Part {
    /// The part of one request (`held`) as one storage of the manifest:
    /// its entries page after page, a chunk per piece of a page, and for
    /// E4M3 every page's scale after the values, a chunk per scale (module
    /// documentation). `instance` is appended to every field's tensor name,
    /// telling apart requests' tensors of the same part (a recurrent
    /// state's live value and its checkpoints).
    ///
    /// # Errors
    ///
    /// No entries a page, fields that do not fit an entry or the logical
    /// tensor, another count of pages (or of scales) than the entries fill,
    /// a page whose pieces do not hold its entries, or an E4M3 part of
    /// other than one dense field.
    pub fn storage(&self, held: PartEntries<'_>, instance: &str) -> Result<Storage> {
        let invalid = |reason: String| Error::Manifest(format!("a page part {reason}"));
        if self.per_page == 0 || self.entry_bytes == 0 {
            return Err(invalid(
                "of pages of no entries or entries of no bytes".into(),
            ));
        }
        let pages = held.entries.div_ceil(self.per_page);
        if held.pages.len() as u64 != pages {
            return Err(invalid(format!(
                "holds {} entries in {} pages of {}",
                held.entries,
                held.pages.len(),
                self.per_page
            )));
        }
        let page_bytes = self.per_page * self.entry_bytes;
        for pieces in held.pages {
            if pieces.iter().map(|piece| piece.bytes).sum::<u64>() != page_bytes {
                return Err(invalid(format!(
                    "of {page_bytes} bytes a page holds other bytes"
                )));
            }
        }

        let values = pages * page_bytes;
        let mut chunks = Vec::new();
        for (page, pieces) in held.pages.iter().enumerate() {
            let mut offset = page as u64 * page_bytes;
            for piece in pieces {
                chunks.push(Chunk {
                    offset,
                    length: piece.bytes,
                    key: piece.key,
                    storage_offset: piece.offset,
                    binding: piece.binding.clone(),
                });
                offset += piece.bytes;
            }
        }

        let local_entries = pages * self.per_page;
        let mut fields = Vec::with_capacity(self.fields.len());
        for field in &self.fields {
            let rank = field.entry.len();
            if field.dims.len() != rank
                || field.units.len() != rank
                || field.held.len() != rank
                || field.strides.len() != rank
                || field.element == 0
                || !self.entry_bytes.is_multiple_of(field.element)
                || !field.offset.is_multiple_of(field.element)
            {
                return Err(invalid(format!(
                    "declares the entry of {} inconsistently",
                    field.tensor
                )));
            }
            let mut shape = vec![local_entries];
            shape.extend(field.local());
            let mut logical_shape = vec![held.extent];
            logical_shape.extend(&field.entry);
            let mut dims = vec!["entry".to_owned()];
            dims.extend(field.dims.iter().cloned());
            let mut units = vec![0];
            units.extend(&field.units);
            let mut segments = vec![vec![Segment {
                span: IndexRange::range(held.first, held.entries),
                local: 0,
            }]];
            segments.extend(field.held.iter().cloned());
            let logical = Logical {
                shape: logical_shape,
                dims,
                units,
                segments,
            };
            let tensor = format!("{}{instance}", field.tensor);

            if !self.scaled {
                let mut strides = vec![self.entry_bytes / field.element];
                strides.extend(&field.strides);
                fields.push(Field {
                    tensor,
                    source: String::new(),
                    dtype: field.dtype.clone(),
                    element: field.element,
                    offset: field.offset,
                    shape,
                    strides,
                    logical,
                    encoding: Encoding::Affine,
                });
                continue;
            }

            // An E4M3 part is one dense field, an E4M3 byte an element.
            let local = field.local();
            if self.fields.len() != 1
                || field.offset != 0
                || field.strides != row_major(&local)
                || local.iter().product::<u64>() != self.entry_bytes
            {
                return Err(invalid(format!(
                    "stores {} in E4M3 other than as one dense field",
                    field.tensor
                )));
            }
            if held.scales.len() as u64 != pages {
                return Err(invalid(format!(
                    "holds {pages} pages and {} scales",
                    held.scales.len()
                )));
            }
            for (page, scale) in held.scales.iter().enumerate() {
                if scale.bytes != 4 {
                    return Err(invalid("holds a scale of other than four bytes".into()));
                }
                chunks.push(Chunk {
                    offset: values + 4 * page as u64,
                    length: 4,
                    key: scale.key,
                    storage_offset: scale.offset,
                    binding: scale.binding.clone(),
                });
            }
            let parameters = serde_json::to_value(PageScale {
                entries: self.per_page,
            })
            .map_err(|error| Error::Manifest(format!("page scale parameters: {error}")))?;
            let strides = row_major(&shape);
            fields.push(Field {
                tensor: tensor.clone(),
                source: String::new(),
                dtype: E4M3.to_owned(),
                element: 1,
                offset: 0,
                // Opaque bytes: the values, then the scales.
                shape: vec![values + 4 * pages],
                strides: vec![1],
                logical: logical.clone(),
                encoding: Encoding::Encoded {
                    name: E4M3_PAGES.to_owned(),
                    group: tensor,
                    canonical: Some(Box::new(Canonical {
                        offset: 0,
                        dtype: field.dtype.clone(),
                        element: field.element,
                        shape,
                        strides,
                        logical,
                        parameters,
                    })),
                },
            });
        }

        let layout = StorageLayout {
            bytes: values + if self.scaled { 4 * pages } else { 0 },
            fields,
        };
        layout.validate()?;
        Ok(Storage { layout, chunks })
    }
}

/// Row-major element strides of `shape`.
pub fn row_major(shape: &[u64]) -> Vec<u64> {
    let mut strides = vec![1; shape.len()];
    for dim in (0..shape.len().saturating_sub(1)).rev() {
        strides[dim] = strides[dim + 1] * shape[dim + 1];
    }
    strides
}

/// An [`E4M3_PAGES`] field as its pages: its canonical form, the entries a
/// page (and so a scale) covers, its local entries, the elements of one
/// local entry, and the byte of its storage its values start at. The
/// stored values lie as the canonical form's elements do, one byte an
/// element, so they are an affine view of the storage; the scales follow
/// them, four bytes a page.
pub(super) struct Pages<'a> {
    canonical: &'a Canonical,
    per_page: u64,
    entries: u64,
    entry: u64,
    offset: u64,
}

impl<'a> Pages<'a> {
    /// `field` as its pages when it is stored in [`E4M3_PAGES`], `None` for
    /// a field of another encoding.
    ///
    /// # Errors
    ///
    /// An [`E4M3_PAGES`] field that does not lay out whole pages of values
    /// and their scales.
    pub(super) fn stored(field: &'a Field) -> Result<Option<Self>> {
        match &field.encoding {
            Encoding::Encoded { name, .. } if name == E4M3_PAGES => Self::of(field).map(Some),
            _ => Ok(None),
        }
    }

    fn of(field: &'a Field) -> Result<Self> {
        let invalid = |reason: &str| {
            Error::Manifest(format!(
                "field {} is no E4M3 page encoding: {reason}",
                field.tensor
            ))
        };
        let Encoding::Encoded {
            name,
            canonical: Some(canonical),
            ..
        } = &field.encoding
        else {
            return Err(invalid("no encoding with a canonical form"));
        };
        if name != E4M3_PAGES {
            return Err(invalid("another encoding"));
        }
        if canonical.strides != row_major(&canonical.shape) || canonical.shape.is_empty() {
            return Err(invalid("a canonical form that is not row-major"));
        }
        let PageScale { entries: per_page } = serde_json::from_value(canonical.parameters.clone())
            .map_err(|error| invalid(&format!("parameters: {error}")))?;
        let entries = canonical.shape[0];
        if per_page == 0 || !entries.is_multiple_of(per_page) {
            return Err(invalid("entries that are no whole pages"));
        }
        let entry = canonical.shape[1..].iter().product();
        let pages = Self {
            canonical,
            per_page,
            entries,
            entry,
            offset: field.offset,
        };
        if field.bytes().end - field.offset != pages.values() + 4 * pages.pages() {
            return Err(invalid("stored bytes other than its values and scales"));
        }
        Ok(pages)
    }

    /// The canonical form, whose shape, strides and logical part the stored
    /// values share.
    pub(super) fn canonical(&self) -> &'a Canonical {
        self.canonical
    }

    /// The byte of the storage the values start at: local element `i` of
    /// the canonical form is stored, as one E4M3 byte, at this byte plus
    /// `sum(i[d] · strides[d])`.
    pub(super) fn values_at(&self) -> u64 {
        self.offset
    }

    pub(super) fn pages(&self) -> u64 {
        self.entries / self.per_page
    }

    /// The bytes of every page's values, which the scales follow.
    fn values(&self) -> u64 {
        self.entries * self.entry
    }

    /// The byte of the storage page `page`'s scale lies at.
    pub(super) fn scale(&self, page: u64) -> u64 {
        self.offset + self.values() + 4 * page
    }

    /// The local entries of page `page` the field holds, in runs, each with
    /// the logical entries it holds: the segments of the entry dimension cut
    /// to the page, in local order.
    fn held(&self, page: u64) -> Vec<(Range<u64>, IndexRange)> {
        let within = page * self.per_page..(page + 1) * self.per_page;
        let mut held: Vec<(Range<u64>, IndexRange)> = self.canonical.logical.segments[0]
            .iter()
            .filter_map(|segment| {
                let locals = segment.locals();
                let start = locals.start.max(within.start);
                let end = locals.end.min(within.end);
                (start < end).then(|| {
                    (
                        start..end,
                        segment.span.narrow(start - segment.local, end - start),
                    )
                })
            })
            .collect();
        held.sort_by_key(|(locals, _)| locals.start);
        held
    }

    /// The local entries of page `page` the field holds.
    fn held_entries(&self, page: u64) -> impl Iterator<Item = u64> {
        self.held(page).into_iter().flat_map(|(locals, _)| locals)
    }

    /// The logical boxes of the elements page `page` holds: its held entries
    /// by the held indices of every other dimension. Empty for a page that
    /// holds no entry.
    pub(super) fn boxes(&self, page: u64) -> Vec<Vec<IndexRange>> {
        let mut boxes: Vec<Vec<IndexRange>> = self
            .held(page)
            .into_iter()
            .map(|(_, entries)| vec![entries])
            .collect();
        for segments in &self.canonical.logical.segments[1..] {
            boxes = boxes
                .into_iter()
                .flat_map(|prefix| {
                    segments
                        .iter()
                        .filter(|segment| !segment.span.is_empty())
                        .map(move |segment| {
                            let mut next = prefix.clone();
                            next.push(segment.span);
                            next
                        })
                })
                .collect();
        }
        boxes
    }

    /// The bytes of the storage that page `page`'s local entries the field
    /// does not hold take: its padding, in byte order.
    pub(super) fn padding(&self, page: u64) -> Vec<Range<u64>> {
        let bytes = |locals: Range<u64>| {
            self.offset + locals.start * self.entry..self.offset + locals.end * self.entry
        };
        let mut padding = Vec::new();
        let mut at = page * self.per_page;
        for (locals, _) in self.held(page) {
            if at < locals.start {
                padding.push(bytes(at..locals.start));
            }
            at = at.max(locals.end);
        }
        let end = (page + 1) * self.per_page;
        if at < end {
            padding.push(bytes(at..end));
        }
        padding
    }

    /// The one page of the field that holds every element of `boxes`
    /// (logical boxes of its tensor), whose scale therefore bounds all of
    /// them; `None` when the field does not hold them all or holds them in
    /// several pages.
    pub(super) fn page_holding(&self, boxes: &[Vec<IndexRange>]) -> Option<u64> {
        let segments = &self.canonical.logical.segments;
        let mut holding = None;
        for logical in boxes {
            if logical.len() != segments.len() {
                return None;
            }
            for (dim, span) in logical.iter().enumerate().skip(1) {
                if !segments[dim]
                    .iter()
                    .any(|segment| span.within(&segment.span))
                {
                    return None;
                }
            }
            // The local entries of the box's first and last entry, which a
            // segment numbers in the order of its logical indices.
            let entries = logical.first()?;
            let segment = segments[0]
                .iter()
                .find(|segment| entries.within(&segment.span))?;
            let first = segment.local + segment.span.position(entries.start)?;
            let last = segment.local + segment.span.position(entries.last()?)?;
            let page = first / self.per_page;
            if last / self.per_page != page || holding.is_some_and(|held| held != page) {
                return None;
            }
            holding = Some(page);
        }
        holding
    }
}

/// Reads element `index` of `bytes`, of the element type `dtype`, as F32.
fn read(dtype: &str, bytes: &[u8], index: usize) -> Result<f32> {
    let at = |width: usize| &bytes[index * width..(index + 1) * width];
    Ok(match dtype {
        "bfloat16" => half::bf16::from_le_bytes([at(2)[0], at(2)[1]]).to_f32(),
        "float16" => half::f16::from_le_bytes([at(2)[0], at(2)[1]]).to_f32(),
        "float32" => f32::from_le_bytes([at(4)[0], at(4)[1], at(4)[2], at(4)[3]]),
        other => {
            return Err(Error::Manifest(format!(
                "an E4M3 page's canonical form holds {other}, not a float type"
            )));
        }
    })
}

/// Writes `value` as element `index` of `bytes`, of the element type
/// `dtype`, rounded to nearest even.
fn write(dtype: &str, bytes: &mut [u8], index: usize, value: f32) -> Result<()> {
    match dtype {
        "bfloat16" => bytes[index * 2..index * 2 + 2]
            .copy_from_slice(&half::bf16::from_f32(value).to_le_bytes()),
        "float16" => bytes[index * 2..index * 2 + 2]
            .copy_from_slice(&half::f16::from_f32(value).to_le_bytes()),
        "float32" => bytes[index * 4..index * 4 + 4].copy_from_slice(&value.to_le_bytes()),
        other => {
            return Err(Error::Manifest(format!(
                "an E4M3 page's canonical form holds {other}, not a float type"
            )));
        }
    }
    Ok(())
}

/// The stored bytes of the [`E4M3_PAGES`] field `field` whose canonical
/// form holds `canonical` (the staging bytes from the canonical form's
/// offset): every page's values quantized by its scale, then every page's
/// scale (module documentation). Entries the field does not hold encode to
/// zero and take no part in their page's scale.
///
/// # Errors
///
/// A field of another encoding, or canonical bytes of another length.
pub fn encode(field: &Field, canonical: &[u8]) -> Result<Vec<u8>> {
    let pages = Pages::of(field)?;
    let dtype = pages.canonical.dtype.as_str();
    let length = pages.canonical.bytes();
    if canonical.len() as u64 != length.end - length.start {
        return Err(Error::Manifest(format!(
            "field {} converts {} canonical bytes, not {}",
            field.tensor,
            canonical.len(),
            length.end - length.start
        )));
    }

    let mut stored = vec![0_u8; (pages.values() + 4 * pages.pages()) as usize];
    for page in 0..pages.pages() {
        // The page's largest magnitude over its held entries, floored.
        let mut largest = 0.0_f32;
        for entry in pages.held_entries(page) {
            for element in 0..pages.entry {
                let value = read(dtype, canonical, (entry * pages.entry + element) as usize)?;
                largest = largest.max(value.abs());
            }
        }
        let scale = largest.max(SCALE_FLOOR) / E4M3_MAX;
        for entry in pages.held_entries(page) {
            for element in 0..pages.entry {
                let index = (entry * pages.entry + element) as usize;
                let value = (read(dtype, canonical, index)? / scale).clamp(-E4M3_MAX, E4M3_MAX);
                stored[index] = float8::F8E4M3::from_f32(value).to_bits();
            }
        }
        let at = (pages.values() + 4 * page) as usize;
        stored[at..at + 4].copy_from_slice(&scale.to_le_bytes());
    }
    Ok(stored)
}

/// The canonical bytes of the [`E4M3_PAGES`] field `field` whose stored
/// bytes are `stored`: each held value its E4M3 value times its page's
/// scale, in F32, rounded to the canonical element type; entries the field
/// does not hold zero.
///
/// # Errors
///
/// A field of another encoding, or stored bytes of another length.
pub fn decode(field: &Field, stored: &[u8]) -> Result<Vec<u8>> {
    let pages = Pages::of(field)?;
    if stored.len() as u64 != pages.values() + 4 * pages.pages() {
        return Err(Error::Manifest(format!(
            "field {} converts {} stored bytes, not {}",
            field.tensor,
            stored.len(),
            pages.values() + 4 * pages.pages()
        )));
    }
    let dtype = pages.canonical.dtype.as_str();
    let length = pages.canonical.bytes();
    let mut canonical = vec![0_u8; (length.end - length.start) as usize];
    for page in 0..pages.pages() {
        let at = (pages.values() + 4 * page) as usize;
        let scale =
            f32::from_le_bytes([stored[at], stored[at + 1], stored[at + 2], stored[at + 3]]);
        for entry in pages.held_entries(page) {
            for element in 0..pages.entry {
                let index = (entry * pages.entry + element) as usize;
                let value = float8::F8E4M3::from_bits(stored[index]).to_f32() * scale;
                write(dtype, &mut canonical, index, value)?;
            }
        }
    }
    Ok(canonical)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A part of entries of 2 heads of 4 elements, 4 entries a page, in
    /// bfloat16 or (`scaled`) E4M3.
    fn part(scaled: bool) -> Part {
        Part {
            offset: 0,
            per_page: 4,
            entry_bytes: if scaled { 8 } else { 16 },
            fields: vec![EntryField {
                tensor: "kv/0/keys".into(),
                dtype: "bfloat16".into(),
                element: 2,
                offset: 0,
                entry: vec![2, 4],
                dims: vec!["head".into(), "channel".into()],
                units: vec![1, 0],
                held: vec![
                    vec![Segment {
                        span: IndexRange::range(0, 2),
                        local: 0,
                    }],
                    vec![Segment {
                        span: IndexRange::range(0, 4),
                        local: 0,
                    }],
                ],
                strides: vec![4, 1],
            }],
            scaled,
            local: false,
        }
    }

    fn piece(offset: u64, bytes: u64) -> Piece {
        Piece {
            key: Key([9; 32]),
            offset,
            bytes,
            binding: Binding::Rank,
        }
    }

    /// The E4M3 field of 2 pages of the part, holding 6 entries (the last
    /// page half full).
    fn field() -> Field {
        let pages = vec![vec![piece(0, 32)], vec![piece(4096, 32)]];
        let scales = vec![piece(8192, 4), piece(8196, 4)];
        let held = PartEntries {
            extent: 64,
            first: 0,
            entries: 6,
            pages: &pages,
            scales: &scales,
        };
        let mut storage = part(true).storage(held, "").unwrap();
        storage.layout.fields.remove(0)
    }

    /// A page's largest magnitude encodes to the largest E4M3 value, every
    /// value decodes back within the format's rounding, entries the field
    /// does not hold stay zero, and every page has a scale of its own.
    #[test]
    fn a_page_s_largest_magnitude_sets_its_scale() {
        let field = field();
        // The second page's values are a hundredth of the first's.
        let values: Vec<f32> = (0..64)
            .map(|index| {
                let value = (index as f32 - 20.5) / 3.0;
                if index < 32 { value } else { value / 100.0 }
            })
            .collect();
        let mut canonical = vec![0_u8; 128];
        for (index, value) in values.iter().enumerate() {
            write("bfloat16", &mut canonical, index, *value).unwrap();
        }

        let stored = encode(&field, &canonical).unwrap();
        let scale = |page: usize| {
            f32::from_le_bytes(stored[64 + 4 * page..68 + 4 * page].try_into().unwrap())
        };
        let largest = |range: std::ops::Range<usize>| {
            range
                .map(|index| read("bfloat16", &canonical, index).unwrap().abs())
                .fold(0.0, f32::max)
        };
        assert_eq!(scale(0), largest(0..32) / E4M3_MAX);
        // The half-full page's scale is over its six held entries' elements.
        assert_eq!(scale(1), largest(32..48) / E4M3_MAX);
        let peak = (0..32)
            .max_by(|a, b| {
                let (a, b) = (
                    read("bfloat16", &canonical, *a),
                    read("bfloat16", &canonical, *b),
                );
                a.unwrap().abs().total_cmp(&b.unwrap().abs())
            })
            .unwrap();
        assert_eq!(
            float8::F8E4M3::from_bits(stored[peak]).to_f32().abs(),
            E4M3_MAX
        );

        let decoded = decode(&field, &stored).unwrap();
        for index in 0..48 {
            let (value, back) = (
                read("bfloat16", &canonical, index).unwrap(),
                read("bfloat16", &decoded, index).unwrap(),
            );
            // E4M3 keeps 3 mantissa bits: half a unit in the last place is
            // 1/16 of the magnitude, or the subnormal step of its page.
            let page = index / 32;
            let bound = value.abs() / 16.0 * 1.1 + scale(page) * 2f32.powi(-9);
            assert!(
                (value - back).abs() <= bound,
                "{index}: {value} became {back}"
            );
        }
        assert!(stored[48..64].iter().all(|byte| *byte == 0));
        assert!(decoded[96..].iter().all(|byte| *byte == 0));
    }

    /// A part of other pages than its entries fill, or of a page whose
    /// pieces do not hold its entries, is refused; a page may lie in
    /// several pieces.
    #[test]
    fn pages_the_entries_do_not_fill_are_refused() {
        let storage = |pages: Vec<Vec<Piece>>| {
            let held = PartEntries {
                extent: 64,
                first: 4,
                entries: 9,
                pages: &pages,
                scales: &[],
            };
            part(false).storage(held, "")
        };
        let whole = |count: u64| (0..count).map(|page| vec![piece(64 * page, 64)]).collect();
        assert!(storage(whole(3)).is_ok());
        assert!(storage(whole(2)).is_err());
        assert!(storage(whole(4)).is_err());
        let split = vec![
            vec![piece(0, 64)],
            vec![piece(64, 40), piece(4096, 24)],
            vec![piece(128, 64)],
        ];
        assert_eq!(storage(split).unwrap().chunks.len(), 4);
        assert!(
            storage(vec![
                vec![piece(0, 64)],
                vec![piece(64, 40)],
                vec![piece(128, 64)]
            ])
            .is_err()
        );
    }
}
