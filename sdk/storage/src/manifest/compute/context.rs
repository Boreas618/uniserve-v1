//! Immutable planning context, affine views, block/cell representations, and traffic tallies.

use std::collections::{BTreeMap, HashMap};
use std::ops::Range;

use super::super::layout::{Encoding, Field, Logical, Segment};
use super::super::pages::Pages;
use super::super::region::IndexRange;
use super::super::sources::{Load, Pair, Rates};
use super::super::{Binding, Costs, Error, Gpu, Names, Request, Result, Side};
use super::placement::{Overlaps, shared_elements};
use super::runs::{Run, for_each_region_run};
use crate::Key;
use crate::transfer::LinkEnd;

/// Where an affine view of a field lies on its rank: the field itself in
/// its storage, or an encoded field's canonical form in a staging space.
#[derive(Clone, Copy)]
pub(super) struct View<'a> {
    pub(super) offset: u64,
    pub(super) strides: &'a [u64],
    pub(super) element: u64,
    pub(super) logical: &'a Logical,
}

impl View<'_> {
    pub(super) fn address(&self, local: &[u64]) -> u64 {
        self.offset
            + local
                .iter()
                .zip(self.strides)
                .map(|(index, stride)| index * stride)
                .sum::<u64>()
                * self.element
    }

    /// The segment of dimension `dim` holding all of `span`.
    fn segment(&self, dim: usize, span: &IndexRange) -> Option<&Segment> {
        self.logical.segments[dim]
            .iter()
            .find(|segment| span.within(&segment.span))
    }

    /// The local position of `span`'s first index along `dim`, and the
    /// local step between its indices; `None` when no one segment holds it.
    pub(super) fn locate(&self, dim: usize, span: &IndexRange) -> Option<(u64, u64)> {
        let segment = self.segment(dim, span)?;
        let position = segment.span.position(span.start)?;
        Some((segment.local + position, span.step / segment.span.step))
    }
}

/// A field one side's rank holds, by its storage and index.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(super) struct FieldRef {
    pub(super) rank: u32,
    pub(super) storage: u32,
    pub(super) field: u32,
}

/// A source chunk: its rank, storage and index.
pub(super) type SourceChunk = (u32, u32, u32);

/// The source fields that hold a block, each read in a form.
pub(super) type Candidates = Vec<(FieldRef, Form)>;

/// A receiver's canonical destination group (or its affine destinations)
/// gathers each encoded source group once before copying its regions.
pub(super) type Gather<'r> = (u32, Option<&'r str>, u32, &'r str);

/// Link loads of one copy or gather, avoiding heap allocation for the common single-link case.
#[derive(Clone, Default)]
pub(super) enum Traffic {
    #[default]
    Empty,
    One(Pair, Load),
    Many(BTreeMap<Pair, Load>),
}

impl Traffic {
    pub(super) fn add(&mut self, pair: Pair, load: Load) {
        match self {
            Self::Empty => *self = Self::One(pair, load),
            Self::One(existing, existing_load) if *existing == pair => existing_load.add(load),
            Self::One(..) => {
                let Self::One(existing, existing_load) = std::mem::take(self) else {
                    unreachable!()
                };
                let mut map = BTreeMap::new();
                map.insert(existing, existing_load);
                map.entry(pair).or_default().add(load);
                *self = Self::Many(map);
            }
            Self::Many(map) => map.entry(pair).or_default().add(load),
        }
    }

    pub(super) fn len(&self) -> usize {
        match self {
            Self::Empty => 0,
            Self::One(..) => 1,
            Self::Many(map) => map.len(),
        }
    }

    pub(super) fn single_pair(&self) -> Option<&Pair> {
        match self {
            Self::One(pair, _) => Some(pair),
            Self::Many(map) if map.len() == 1 => map.keys().next(),
            _ => None,
        }
    }

    pub(super) fn all_stated(&self, links: &HashMap<Pair, f64>) -> bool {
        let stated = |pair: &Pair| links.get(pair).is_some_and(|rate| *rate > 0.0);
        match self {
            Self::Empty => true,
            Self::One(pair, _) => stated(pair),
            Self::Many(map) => map.keys().all(stated),
        }
    }

    pub(super) fn add_into(&self, target: &mut BTreeMap<Pair, Load>) {
        match self {
            Self::Empty => {}
            Self::One(pair, load) => target.entry(pair.clone()).or_default().add(*load),
            Self::Many(map) => {
                for (pair, load) in map {
                    target.entry(pair.clone()).or_default().add(*load);
                }
            }
        }
    }

    pub(super) fn into_add(self, target: &mut BTreeMap<Pair, Load>) {
        match self {
            Self::Empty => {}
            Self::One(pair, load) => target.entry(pair).or_default().add(load),
            Self::Many(map) => {
                for (pair, load) in map {
                    target.entry(pair).or_default().add(load);
                }
            }
        }
    }
}

/// How a field is read or written: as stored, or in canonical form.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(super) enum Form {
    Stored,
    Canonical,
}

/// A block of a target field's region and the sources that hold it.
#[derive(Clone)]
pub(super) struct Cell {
    pub(super) target: FieldRef,
    pub(super) form: Form,
    pub(super) what: Block,
    pub(super) bytes: u64,
    /// The sources holding the block, as fields read in a form.
    pub(super) candidates: Candidates,
    /// The chosen source.
    pub(super) chosen: Option<(FieldRef, Form)>,
}

#[derive(Clone)]
pub(super) enum Block {
    /// The logical box `logical` of the field's tensor.
    Region(Vec<IndexRange>),
    /// The bytes (relative to the field's offset) of an encoded field,
    /// copied as they are from a source of the same encoding and region.
    Bytes(Range<u64>),
    /// The pages `pages` (local page indices) of an E4M3 page field, each of
    /// which one page of the source holds whole: the page's held values copied
    /// as their E4M3 bytes from that source page, and that source page's
    /// scale copied into the page's ([`super::super::pages`]). A page is the
    /// unit a block is cut at, so its values and its scale come from one
    /// source.
    Pages(Range<u64>),
}

pub(super) struct Context<'r> {
    pub(super) request: &'r Request,
    /// Source fields by logical tensor.
    pub(super) sources: HashMap<&'r str, Vec<FieldRef>, Names>,
    /// Encoded fields by `(side, rank)` then `group`, so group staging and conversion planning
    /// resolve members in O(group size) without scanning every field or aliasing by tensor name.
    pub(super) groups: HashMap<(Side, u32), HashMap<&'r str, Vec<FieldRef>, Names>>,
    /// Source regions by GPU, retained allocation, byte offset and length.
    pub(super) chunks: HashMap<(LinkEnd, Key, u64, u64), SourceChunk>,
    /// The measured links and ends.
    pub(super) rates: Rates,
}

impl<'r> Context<'r> {
    pub(super) fn new(request: &'r Request) -> Result<Self> {
        let mut sources: HashMap<&str, Vec<FieldRef>, Names> = HashMap::default();
        let mut groups: HashMap<(Side, u32), HashMap<&str, Vec<FieldRef>, Names>> = HashMap::new();
        let mut chunks = HashMap::new();
        for (rank, source) in request.source.ranks.iter().enumerate() {
            for (storage, held) in source.storages.iter().enumerate() {
                held.layout.validate()?;
                for (field, value) in held.layout.fields.iter().enumerate() {
                    let at = FieldRef {
                        rank: rank as u32,
                        storage: storage as u32,
                        field: field as u32,
                    };
                    sources.entry(&value.tensor).or_default().push(at);
                    if let Encoding::Encoded { group, .. } = &value.encoding {
                        groups
                            .entry((Side::Source, rank as u32))
                            .or_default()
                            .entry(group.as_str())
                            .or_default()
                            .push(at);
                    }
                }
                for (chunk, value) in held.chunks.iter().enumerate() {
                    chunks
                        .entry((
                            value.binding.end(source.gpu)?,
                            value.key,
                            value.storage_offset,
                            value.length,
                        ))
                        .or_insert((rank as u32, storage as u32, chunk as u32));
                }
            }
        }
        for (rank, target) in request.target.ranks.iter().enumerate() {
            for (storage, held) in target.storages.iter().enumerate() {
                held.layout.validate()?;
                if held
                    .chunks
                    .iter()
                    .any(|chunk| matches!(chunk.binding, Binding::Remote { .. }))
                {
                    return Err(Error::Manifest(
                        "remote storage is a source; submit the request on the target host".into(),
                    ));
                }
                for (field, value) in held.layout.fields.iter().enumerate() {
                    if let Encoding::Encoded { group, .. } = &value.encoding {
                        groups
                            .entry((Side::Target, rank as u32))
                            .or_default()
                            .entry(group.as_str())
                            .or_default()
                            .push(FieldRef {
                                rank: rank as u32,
                                storage: storage as u32,
                                field: field as u32,
                            });
                    }
                }
            }
        }
        if request.gpus.len() < request.target.ranks.len() {
            return Err(Error::Manifest(format!(
                "{} target ranks cannot take {} GPUs",
                request.target.ranks.len(),
                request.gpus.len()
            )));
        }
        // Host links retain their exact endpoint. GPU UUIDs name one
        // physical allocation across hosts, whether reached by fabric or
        // READ; the Transfer Server uses fabric when available.
        let physical = |end: &LinkEnd| match end {
            LinkEnd::Remote { gpu: Some(gpu), .. } => LinkEnd::Device { gpu: *gpu },
            end => end.clone(),
        };
        let mut rates = Rates {
            links: HashMap::new(),
            egress: HashMap::new(),
            ingress: HashMap::new(),
            duplex: HashMap::new(),
            pools: request
                .bandwidths
                .pools
                .iter()
                .filter(|measured| measured.bytes_per_second > 0)
                .map(|measured| {
                    let links = measured
                        .pool
                        .links
                        .iter()
                        .map(|link| (physical(&link.source), link.destination.clone()))
                        .collect();
                    (links, measured.bytes_per_second as f64)
                })
                .collect(),
            rows: request
                .bandwidths
                .rows
                .iter()
                .map(|rows| (rows.class, rows.clone()))
                .collect(),
        };
        for measured in &request.bandwidths.links {
            let pair = (
                physical(&measured.link.source),
                measured.link.destination.clone(),
            );
            let entry = rates.links.entry(pair).or_default();
            *entry = entry.max(measured.bytes_per_second as f64);
        }
        for measured in &request.bandwidths.ends {
            let end = physical(&measured.end);
            if measured.egress > 0 {
                rates.egress.insert(end.clone(), measured.egress as f64);
            }
            if measured.ingress > 0 {
                rates.ingress.insert(end.clone(), measured.ingress as f64);
            }
            if measured.duplex > 0 {
                rates.duplex.insert(end, measured.duplex as f64);
            }
        }
        Ok(Self {
            request,
            sources,
            groups,
            chunks,
            rates,
        })
    }

    pub(super) fn target_rank_count(&self) -> usize {
        self.request.target.ranks.len()
    }

    pub(super) fn rank(&self, side: Side, rank: u32) -> &'r super::super::Rank {
        match side {
            Side::Source => &self.request.source.ranks[rank as usize],
            Side::Target => &self.request.target.ranks[rank as usize],
        }
    }

    pub(super) fn group_fields(&self, side: Side, rank: u32, group: &str) -> &[FieldRef] {
        self.groups
            .get(&(side, rank))
            .and_then(|by_group| by_group.get(group))
            .map_or(&[], Vec::as_slice)
    }

    pub(super) fn matching_chunk(
        &self,
        end: LinkEnd,
        key: Key,
        storage_offset: u64,
        length: u64,
    ) -> Option<SourceChunk> {
        self.chunks
            .get(&(end, key, storage_offset, length))
            .copied()
    }

    pub(super) fn storage_at(
        &self,
        side: Side,
        field: FieldRef,
        form: Form,
        target_gpu: Option<Gpu>,
        offset: u64,
    ) -> Result<(LinkEnd, u64)> {
        let rank = self.rank(side, field.rank);
        let gpu = match side {
            Side::Source => rank.gpu,
            Side::Target => target_gpu,
        };
        if form == Form::Canonical {
            return Ok((Binding::Rank.end(gpu)?, u64::MAX));
        }
        let chunks = &rank.storages[field.storage as usize].chunks;
        let index = chunks.partition_point(|chunk| chunk.offset + chunk.length <= offset);
        let chunk = chunks
            .get(index)
            .filter(|chunk| chunk.offset <= offset)
            .ok_or_else(|| {
                Error::Manifest(format!(
                    "byte {offset} of storage {} is in no chunk",
                    field.storage
                ))
            })?;
        Ok((
            chunk.binding.end(gpu)?,
            chunk.offset + chunk.length - offset,
        ))
    }

    pub(super) fn field(&self, side: Side, at: FieldRef) -> &'r Field {
        let epoch = match side {
            Side::Source => &self.request.source,
            Side::Target => &self.request.target,
        };
        &epoch.ranks[at.rank as usize].storages[at.storage as usize]
            .layout
            .fields[at.field as usize]
    }

    /// The element type (its DLPack name and bytes per element) of `side`'s field `at` read in
    /// `form`: the field's own as stored, its canonical form's in canonical form. A copy moves a
    /// value between two views of one element type only.
    pub(super) fn values(&self, side: Side, at: FieldRef, form: Form) -> Option<(&'r str, u64)> {
        let field = self.field(side, at);
        match (form, &field.encoding) {
            (Form::Stored, _) => Some((&field.dtype, field.element)),
            (
                Form::Canonical,
                Encoding::Encoded {
                    canonical: Some(canonical),
                    ..
                },
            ) => Some((&canonical.dtype, canonical.element)),
            (Form::Canonical, _) => None,
        }
    }

    pub(super) fn view(&self, side: Side, at: FieldRef, form: Form) -> Result<View<'r>> {
        let field = self.field(side, at);
        match (form, &field.encoding) {
            (Form::Stored, _) => Ok(View {
                offset: field.offset,
                strides: &field.strides,
                element: field.element,
                logical: &field.logical,
            }),
            (
                Form::Canonical,
                Encoding::Encoded {
                    canonical: Some(canonical),
                    ..
                },
            ) => Ok(View {
                offset: canonical.offset,
                strides: &canonical.strides,
                element: canonical.element,
                logical: &canonical.logical,
            }),
            (Form::Canonical, _) => Err(Error::Manifest(format!(
                "field {} has no canonical form",
                field.tensor
            ))),
        }
    }

    /// Visits the runs that bring target pages `pages` of the E4M3 page field `target` from the
    /// E4M3 page field `source` ([`Block::Pages`]), page by page: the runs of the page's held
    /// values from the one source page that holds them all, then the four bytes of that source
    /// page's scale into the page's scale. Each run's offsets are bytes of the two fields'
    /// storages.
    ///
    /// # Errors
    ///
    /// A field not stored in E4M3 pages, or a target page that no one page of the source holds
    /// whole (the planning chose `source` for pages it does not hold so).
    pub(super) fn page_runs(
        &self,
        (target, source): (FieldRef, FieldRef),
        pages: Range<u64>,
        mut emit: impl FnMut(Run) -> Result<()>,
    ) -> Result<()> {
        let paged = |side: Side, at: FieldRef| -> Result<Pages<'r>> {
            let field = self.field(side, at);
            Pages::stored(field)?.ok_or_else(|| {
                Error::Manifest(format!(
                    "field {} is not stored in E4M3 pages",
                    field.tensor
                ))
            })
        };
        let (into, from) = (paged(Side::Target, target)?, paged(Side::Source, source)?);
        // The stored values of both fields, one E4M3 byte an element, laid out as their
        // canonical forms.
        let values = |pages: &Pages<'r>| -> View<'r> {
            View {
                offset: pages.values_at(),
                strides: &pages.canonical().strides,
                element: 1,
                logical: &pages.canonical().logical,
            }
        };
        let (into_values, from_values) = (values(&into), values(&from));
        for page in pages {
            let boxes = into.boxes(page);
            let held = from.page_holding(&boxes).ok_or_else(|| {
                Error::Manifest(format!(
                    "page {page} of {} lies in no one page of its source",
                    self.field(Side::Target, target).tensor
                ))
            })?;
            for logical in &boxes {
                for_each_region_run(logical, &from_values, &into_values, &mut emit)?;
            }
            emit(((from.scale(held), into.scale(page)), 4, 1, (0, 0)))?;
        }
        Ok(())
    }

    /// Target rank `rank`'s costs on each of the request's GPUs, in their order: the bytes of
    /// its regions that the source ranks on that GPU hold, and how long the busiest link into
    /// that GPU takes to carry the bytes of its regions that its sources hold elsewhere (each
    /// source's shared bytes over the links from where its chunks lie, split by the chunks'
    /// lengths, at the links' measured bandwidths). A link no bandwidth is measured for carries
    /// nothing a manifest can use and adds nothing. The link time is what placing the rank on
    /// the GPU loads the links into it with, and the GPU assignment breaks ties of local bytes
    /// by it.
    ///
    /// Each target field meets its sources once and each source's shared elements are counted
    /// once for every GPU: a rank of a checkpoint of one module an expert has hundreds of
    /// thousands of fields. Every GPU's link loads add in the order of the rank's fields, their
    /// sources and the sources' chunks, as a pass per GPU adds them.
    ///
    /// The links into a GPU that a pool shares ([`Request::pools`]) carry those bytes together
    /// at the pool's measured rate, so a GPU's time is also at least each pool's bytes over its
    /// rate: host-storage copies cross the GPU's host port and its host NUMA node interconnect
    /// whatever their direction. One rank's costs see only its own copies; what two ranks placed
    /// on one host node take of its pool together is the whole host's manifest's to plan.
    fn row(&self, overlaps: &Overlaps<'_>, rank: usize) -> (Vec<u64>, Vec<f64>) {
        let gpus = &self.request.gpus;
        let receivers: Vec<LinkEnd> = gpus
            .iter()
            .map(|gpu| LinkEnd::Device { gpu: *gpu })
            .collect();
        let mut local = vec![0; gpus.len()];
        let mut loads: Vec<BTreeMap<LinkEnd, f64>> = vec![BTreeMap::new(); gpus.len()];
        for held in &self.request.target.ranks[rank].storages {
            // Whether every chunk of the target storage lies on each GPU were the rank placed
            // there: only then are a source's bytes on that GPU kept where they are.
            let held_on: Vec<bool> = receivers
                .iter()
                .zip(gpus)
                .map(|(receiver, gpu)| {
                    held.chunks
                        .iter()
                        .all(|chunk| chunk.binding.end(Some(*gpu)).ok().as_ref() == Some(receiver))
                })
                .collect();
            for field in &held.layout.fields {
                for source in &overlaps.meeting(field) {
                    let source_rank = &self.request.source.ranks[source.rank as usize];
                    let storage = &source_rank.storages[source.storage as usize];
                    let other = self.field(Side::Source, *source);
                    let shared = shared_elements(&field.logical, &other.logical) * field.element;

                    // The source's bytes count on each GPU that holds every chunk of its
                    // storage.
                    for (index, receiver) in receivers.iter().enumerate() {
                        let source_on = storage.chunks.iter().all(|chunk| {
                            chunk.binding.end(source_rank.gpu).ok().as_ref() == Some(receiver)
                        });
                        if source_on && held_on[index] {
                            local[index] += shared;
                        }
                    }

                    let total: u64 = storage.chunks.iter().map(|chunk| chunk.length).sum();
                    if shared == 0 || total == 0 {
                        continue;
                    }
                    for chunk in &storage.chunks {
                        let Ok(end) = chunk.binding.end(source_rank.gpu) else {
                            continue;
                        };
                        let bytes = shared as f64 * chunk.length as f64 / total as f64;
                        for (index, receiver) in receivers.iter().enumerate() {
                            // Bytes already on the GPU cross no link.
                            if end == *receiver {
                                continue;
                            }
                            let measured = self
                                .rates
                                .links
                                .get(&(end.clone(), receiver.clone()))
                                .is_some_and(|bandwidth| *bandwidth > 0.0);
                            if !measured {
                                continue;
                            }
                            *loads[index].entry(end.clone()).or_insert(0.0) += bytes;
                        }
                    }
                }
            }
        }
        // Each GPU's time: its busiest link's bytes over the link's rate, and at least each
        // pool's bytes over the pool's rate, for the links into the GPU a pool shares.
        let seconds = loads
            .iter()
            .zip(&receivers)
            .map(|(loads, receiver)| {
                let links = loads
                    .iter()
                    .map(|(end, bytes)| bytes / self.rates.links[&(end.clone(), receiver.clone())])
                    .fold(0.0, f64::max);
                let pools = self
                    .rates
                    .pools
                    .iter()
                    .map(|(pairs, rate)| {
                        let bytes: f64 = loads
                            .iter()
                            .filter(|(end, _)| pairs.contains(&((*end).clone(), receiver.clone())))
                            .map(|(_, bytes)| bytes)
                            .sum();
                        bytes / rate
                    })
                    .fold(0.0, f64::max);
                links.max(pools)
            })
            .collect();
        (local, seconds)
    }
}

impl Context<'_> {
    /// Each target rank's local bytes and inbound link seconds on each of the request's GPUs,
    /// each rank's on a thread of its own: a rank's costs read the request alone.
    pub(super) fn costs(&self) -> Costs {
        let overlaps = Overlaps::of(self);
        let rows: Vec<(Vec<u64>, Vec<f64>)> = std::thread::scope(|scope| {
            let computing: Vec<_> = (0..self.request.target.ranks.len())
                .map(|rank| {
                    let overlaps = &overlaps;
                    scope.spawn(move || self.row(overlaps, rank))
                })
                .collect();
            computing
                .into_iter()
                .map(|computing| {
                    // A rank's costs are sums and lookups that do not panic; a thread that did
                    // would have its panic resumed here.
                    computing
                        .join()
                        .unwrap_or_else(|panic| std::panic::resume_unwind(panic))
                })
                .collect()
        });
        let (local, seconds) = rows.into_iter().unzip();
        Costs { local, seconds }
    }
}
