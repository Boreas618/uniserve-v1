//! The computation of a [`Manifest`] (module documentation of
//! [`super`]).

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::ops::Range;
use std::time::Instant;

use super::layout::{Encoding, Field, Logical, Piece, Segment};
use super::region::{IndexRange, atoms, volume};
use super::sources::{Demand, Load, Pair, Rates};
use super::{
    Binding, Conversion, ConversionField, Copy, Costs, Endpoint, Error, Fill, Gpu, LinkLoad,
    Manifest, Mapping, Missing, Names, Planning, Reason, Request, Result, Side, Space, Staging,
};
use crate::Key;
use crate::transfer::LinkEnd;

/// Where an affine view of a field lies on its rank: the field itself in
/// its storage, or an encoded field's canonical form in a staging space.
#[derive(Clone, Copy)]
struct View<'a> {
    offset: u64,
    strides: &'a [u64],
    element: u64,
    logical: &'a Logical,
}

impl View<'_> {
    fn address(&self, local: &[u64]) -> u64 {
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
    fn locate(&self, dim: usize, span: &IndexRange) -> Option<(u64, u64)> {
        let segment = self.segment(dim, span)?;
        let position = segment.span.position(span.start)?;
        Some((segment.local + position, span.step / segment.span.step))
    }
}

/// A field one side's rank holds, by its storage and index.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
struct FieldRef {
    rank: u32,
    storage: u32,
    field: u32,
}

/// A source chunk: its rank, storage and index.
type SourceChunk = (u32, u32, u32);

/// The source fields that hold a block, each read in a form.
type Candidates = Vec<(FieldRef, Form)>;

/// A receiver's canonical destination group (or its affine destinations)
/// gathers each encoded source group once before copying its regions.
type Gather<'r> = (u32, Option<&'r str>, u32, &'r str);

/// Link loads of one copy or gather, avoiding heap allocation for the common single-link case.
#[derive(Clone, Default)]
enum Traffic {
    #[default]
    Empty,
    One(Pair, Load),
    Many(BTreeMap<Pair, Load>),
}

impl Traffic {
    fn add(&mut self, pair: Pair, load: Load) {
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

    fn len(&self) -> usize {
        match self {
            Self::Empty => 0,
            Self::One(..) => 1,
            Self::Many(map) => map.len(),
        }
    }

    fn single_pair(&self) -> Option<&Pair> {
        match self {
            Self::One(pair, _) => Some(pair),
            Self::Many(map) if map.len() == 1 => map.keys().next(),
            _ => None,
        }
    }

    fn all_stated(&self, links: &HashMap<Pair, f64>) -> bool {
        let stated = |pair: &Pair| links.get(pair).is_some_and(|rate| *rate > 0.0);
        match self {
            Self::Empty => true,
            Self::One(pair, _) => stated(pair),
            Self::Many(map) => map.keys().all(stated),
        }
    }

    fn add_into(&self, target: &mut BTreeMap<Pair, Load>) {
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

    fn into_add(self, target: &mut BTreeMap<Pair, Load>) {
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
enum Form {
    Stored,
    Canonical,
}

/// A block of a target field's region and the sources that hold it.
#[derive(Clone)]
struct Cell {
    target: FieldRef,
    form: Form,
    what: Block,
    bytes: u64,
    /// The sources holding the block, as fields read in a form.
    candidates: Candidates,
    /// The chosen source.
    chosen: Option<(FieldRef, Form)>,
}

#[derive(Clone)]
enum Block {
    /// The logical box `logical` of the field's tensor.
    Region(Vec<IndexRange>),
    /// The bytes (relative to the field's offset) of an encoded field,
    /// copied as they are from a source of the same encoding and region.
    Bytes(Range<u64>),
}

struct Context<'r> {
    request: &'r Request,
    /// Source fields by logical tensor.
    sources: HashMap<&'r str, Vec<FieldRef>, Names>,
    /// Encoded fields by `(side, rank)` then `group`, so group staging and conversion planning
    /// resolve members in O(group size) without scanning every field or aliasing by tensor name.
    groups: HashMap<(Side, u32), HashMap<&'r str, Vec<FieldRef>, Names>>,
    /// Source regions by GPU, retained allocation, byte offset and length.
    chunks: HashMap<(LinkEnd, Key, u64, u64), SourceChunk>,
    /// The measured links and ends.
    rates: Rates,
}

impl<'r> Context<'r> {
    fn new(request: &'r Request) -> Result<Self> {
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
                .rows
                .iter()
                .map(|rows| (rows.class, rows.clone()))
                .collect(),
        };
        for measured in &request.links {
            let pair = (
                physical(&measured.link.source),
                measured.link.destination.clone(),
            );
            let entry = rates.links.entry(pair).or_default();
            *entry = entry.max(measured.bytes_per_second as f64);
        }
        for measured in &request.ends {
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

    fn target_rank_count(&self) -> usize {
        self.request.target.ranks.len()
    }

    fn rank(&self, side: Side, rank: u32) -> &'r super::Rank {
        match side {
            Side::Source => &self.request.source.ranks[rank as usize],
            Side::Target => &self.request.target.ranks[rank as usize],
        }
    }

    fn group_fields(&self, side: Side, rank: u32, group: &str) -> &[FieldRef] {
        self.groups
            .get(&(side, rank))
            .and_then(|by_group| by_group.get(group))
            .map_or(&[], Vec::as_slice)
    }

    fn matching_chunk(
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

    fn storage_at(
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

    fn field(&self, side: Side, at: FieldRef) -> &'r Field {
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
    fn values(&self, side: Side, at: FieldRef, form: Form) -> Option<(&'r str, u64)> {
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

    fn view(&self, side: Side, at: FieldRef, form: Form) -> Result<View<'r>> {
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
    /// rate: on GB200, the rank's bytes from host storage cross the GPU's chip-to-chip port and
    /// its Grace whatever their direction. One rank's costs see only its own copies; what two
    /// ranks placed on one Grace take of its pool together is the whole host's manifest's to plan.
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

/// The source fields of each logical tensor ordered along the tensor's first dimension, so that
/// a target field visits only the source fields whose first-dimension indices can meet its own
/// ([`Context::costs`]). A checkpoint that stacks a layer's experts along a tensor's first
/// dimension gives each side one field per expert and rank of that one tensor: visiting every
/// source field of the tensor from every target field would be quadratic in the experts, for
/// every rank and GPU the costs are computed over. A source field the index leaves out shares
/// no element with the target field, so its costs are the same either way.
struct Overlaps<'r> {
    by_tensor: HashMap<&'r str, Ordered, Names>,
}

/// One tensor's source fields: those with first-dimension indices, as `(first index, last
/// index, position among the tensor's sources, field)` ordered by first index, the widest
/// `last - first` among them, and the fields that hold no first-dimension index (a scalar),
/// which every target field meets.
struct Ordered {
    fields: Vec<(u64, u64, usize, FieldRef)>,
    widest: u64,
    unordered: Vec<(usize, FieldRef)>,
}

impl<'r> Overlaps<'r> {
    /// The index of the source fields' regions as they are stored.
    fn of(context: &Context<'r>) -> Self {
        Self::by(context, |field| &field.logical)
    }

    /// The index of the source fields' regions as `held` states each: as stored, or in the form
    /// a copy reads it in.
    fn by(context: &Context<'r>, held: impl Fn(&'r Field) -> &'r Logical) -> Self {
        let by_tensor = context
            .sources
            .iter()
            .map(|(tensor, sources)| {
                let mut ordered = Ordered {
                    fields: Vec::with_capacity(sources.len()),
                    widest: 0,
                    unordered: Vec::new(),
                };
                for (position, source) in sources.iter().enumerate() {
                    match first_indices(held(context.field(Side::Source, *source))) {
                        Some((first, last)) => {
                            ordered.widest = ordered.widest.max(last - first);
                            ordered.fields.push((first, last, position, *source));
                        }
                        None => ordered.unordered.push((position, *source)),
                    }
                }
                ordered
                    .fields
                    .sort_unstable_by_key(|entry| (entry.0, entry.2));
                (*tensor, ordered)
            })
            .collect();
        Self { by_tensor }
    }

    /// The source fields of `field`'s tensor whose first-dimension indices can meet `field`'s,
    /// in the order the request states them, so sums over them add in one order.
    fn meeting(&self, field: &Field) -> Vec<FieldRef> {
        self.meeting_indices(&field.tensor, first_indices(&field.logical))
    }

    /// The source fields of `tensor` whose first-dimension indices can meet `indices` (the first
    /// and last index; `None` meets every field), in the order the request states them.
    fn meeting_indices(&self, tensor: &str, indices: Option<(u64, u64)>) -> Vec<FieldRef> {
        let Some(ordered) = self.by_tensor.get(tensor) else {
            return Vec::new();
        };
        let mut met: Vec<(usize, FieldRef)> = ordered.unordered.clone();
        match indices {
            Some((first, last)) => {
                // A source meets `first..=last` only if it begins at or before `last` and ends
                // at or after `first`, so it begins no earlier than `first - widest`.
                let low = ordered
                    .fields
                    .partition_point(|entry| entry.0.saturating_add(ordered.widest) < first);
                let high = ordered.fields.partition_point(|entry| entry.0 <= last);
                met.extend(
                    ordered.fields[low..high.max(low)]
                        .iter()
                        .filter(|entry| entry.1 >= first)
                        .map(|entry| (entry.2, entry.3)),
                );
            }
            None => met.extend(ordered.fields.iter().map(|entry| (entry.2, entry.3))),
        }
        met.sort_unstable_by_key(|entry| entry.0);
        met.into_iter().map(|(_, source)| source).collect()
    }
}

/// The first and last first-dimension indices `logical` holds; `None` for a tensor of no
/// dimension or one holding no index of its first.
fn first_indices(logical: &Logical) -> Option<(u64, u64)> {
    let segments = logical.segments.first()?;
    let first = segments
        .iter()
        .filter(|segment| segment.span.count > 0)
        .map(|segment| segment.span.start)
        .min()?;
    let last = segments
        .iter()
        .filter_map(|segment| segment.span.last())
        .max()?;
    Some((first, last))
}

/// The number of logical elements both parts hold.
fn shared_elements(one: &Logical, other: &Logical) -> u64 {
    if one.shape != other.shape {
        return 0;
    }
    one.segments
        .iter()
        .zip(&other.segments)
        .map(|(mine, theirs)| {
            mine.iter()
                .flat_map(|a| theirs.iter().map(move |b| (a, b)))
                .filter_map(|(a, b)| a.span.intersect(&b.span))
                .map(|span| span.count)
                .sum::<u64>()
        })
        .product()
}

/// The GPU assignment (target rank to index of a GPU) of the most bytes the ranks find on their
/// GPUs, and among the assignments of that many, of the least link load: the least sum over the
/// ranks of the busiest link into each one's GPU (`seconds[rank][gpu]`). One Hungarian solve over
/// the lexicographic cost `(−local bytes, link seconds)`: the seconds, in nanoseconds, are
/// weighted below the bytes by more than any assignment's total seconds, so they decide only
/// between assignments of equal local bytes.
///
/// # Errors
///
/// Fails when the costs exceed 128-bit arithmetic, which no request's bytes and seconds reach.
fn assignment(local: &[Vec<u64>], seconds: &[Vec<f64>], gpus: usize) -> Result<Vec<usize>> {
    let nanoseconds: Vec<Vec<i128>> = seconds
        .iter()
        .map(|row| {
            row.iter()
                .map(|seconds| i128::from(saturating_nanoseconds(*seconds)))
                .collect()
        })
        .collect();
    // An upper bound on any assignment's total nanoseconds: every rank's largest.
    let weight = nanoseconds
        .iter()
        .map(|row| row.iter().copied().max().unwrap_or(0))
        .try_fold(1_i128, i128::checked_add);
    let overflow = || Error::Manifest("the GPU assignment's costs exceed 128 bits".into());
    let weight = weight.ok_or_else(overflow)?;
    let mut cost = Vec::with_capacity(local.len());
    for (bytes, nanoseconds) in local.iter().zip(&nanoseconds) {
        let row = bytes
            .iter()
            .zip(nanoseconds)
            .map(|(bytes, nanoseconds)| {
                i128::from(*bytes)
                    .checked_mul(weight)
                    .and_then(|primary| nanoseconds.checked_sub(primary))
            })
            .collect::<Option<Vec<i128>>>()
            .ok_or_else(overflow)?;
        cost.push(row);
    }
    Ok(hungarian(&cost, gpus))
}

/// `seconds` in whole nanoseconds, rounded up, at most `u64::MAX`.
fn saturating_nanoseconds(seconds: f64) -> u64 {
    // A float cast saturates: NaN and negative values become 0, overlarge ones `u64::MAX`.
    (seconds * 1e9).ceil() as u64
}

/// The assignment of ranks (rows of `cost`) to distinct GPUs (its columns) of the least total
/// cost, by the Hungarian method.
fn hungarian(cost: &[Vec<i128>], gpus: usize) -> Vec<usize> {
    let ranks = cost.len();
    let cost = |rank: usize, gpu: usize| -> i128 { cost[rank][gpu] };
    // Potentials and matching with 1-based sentinels (rows: ranks, columns:
    // GPUs).
    let (mut u, mut v) = (vec![0_i128; ranks + 1], vec![0_i128; gpus + 1]);
    let mut matched = vec![0_usize; gpus + 1];
    let mut way = vec![0_usize; gpus + 1];
    for rank in 1..=ranks {
        matched[0] = rank;
        let mut column = 0;
        let mut least = vec![i128::MAX; gpus + 1];
        let mut visited = vec![false; gpus + 1];
        loop {
            visited[column] = true;
            let row = matched[column];
            let mut delta = i128::MAX;
            let mut next = 0;
            for gpu in 1..=gpus {
                if visited[gpu] {
                    continue;
                }
                let reduced = cost(row - 1, gpu - 1) - u[row] - v[gpu];
                if reduced < least[gpu] {
                    least[gpu] = reduced;
                    way[gpu] = column;
                }
                if least[gpu] < delta {
                    delta = least[gpu];
                    next = gpu;
                }
            }
            for gpu in 0..=gpus {
                if visited[gpu] {
                    u[matched[gpu]] += delta;
                    v[gpu] -= delta;
                } else {
                    least[gpu] -= delta;
                }
            }
            column = next;
            if matched[column] == 0 {
                break;
            }
        }
        loop {
            let previous = way[column];
            matched[column] = matched[previous];
            column = previous;
            if column == 0 {
                break;
            }
        }
    }
    let mut assignment = vec![0; ranks];
    for gpu in 1..=gpus {
        if matched[gpu] > 0 {
            assignment[matched[gpu] - 1] = gpu - 1;
        }
    }
    assignment
}

/// What placing each target rank of `request` on each of its GPUs costs ([`Costs`]).
///
/// # Errors
///
/// Fails when the request's layouts are inconsistent ([`Context::new`]).
pub(super) fn costs(request: &Request) -> Result<Costs> {
    let context = Context::new(request)?;
    Ok(context.costs())
}

/// The placement of the least cost ([`Costs`], [`assignment`]): for each target rank, the index
/// of its GPU among the GPUs the costs were computed over.
///
/// # Errors
///
/// Fails when the costs are not one row per rank of one entry per GPU, name fewer GPUs than
/// ranks, or exceed 128-bit arithmetic.
pub(super) fn place(costs: &Costs) -> Result<Vec<usize>> {
    let gpus = costs.local.first().map_or(0, Vec::len);
    let rectangular = costs.local.len() == costs.seconds.len()
        && costs
            .local
            .iter()
            .zip(&costs.seconds)
            .all(|(local, seconds)| local.len() == gpus && seconds.len() == gpus);
    if !rectangular || gpus < costs.local.len() {
        return Err(Error::Manifest(format!(
            "a placement's costs state {} ranks over {gpus} GPUs, not one entry per rank and GPU \
             with a GPU for each rank",
            costs.local.len()
        )));
    }
    assignment(&costs.local, &costs.seconds, gpus)
}

impl Context<'_> {
    /// Each target rank's local bytes and inbound link seconds on each of the request's GPUs,
    /// each rank's on a thread of its own: a rank's costs read the request alone.
    fn costs(&self) -> Costs {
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

pub(super) fn compute(request: &Request) -> Result<Manifest> {
    let started = Instant::now();
    // `request.digest()` depends only on immutable `request`; run it concurrently with planning
    // and verification so its latency overlaps with manifest construction.
    std::thread::scope(|scope| {
        let request_digest = scope.spawn(|| request.digest());
        let context = Context::new(request)?;
        // Target ranks already running on their GPUs keep them; otherwise the
        // manifest assigns every rank a GPU.
        let fixed: Option<Vec<usize>> = request
            .target
            .ranks
            .iter()
            .map(|rank| {
                rank.gpu
                    .and_then(|gpu| request.gpus.iter().position(|candidate| *candidate == gpu))
            })
            .collect();
        let assignment = match fixed {
            Some(assignment) => assignment,
            None if request.target.ranks.iter().any(|rank| rank.gpu.is_some()) => {
                return Err(Error::Manifest(
                    "target ranks name GPUs for some ranks only, or GPUs outside the request's"
                        .into(),
                ));
            }
            None => place(&context.costs())?,
        };
        let assigned = started.elapsed();
        let gpus: Vec<Gpu> = assignment.iter().map(|&gpu| request.gpus[gpu]).collect();
        let mut manifest = Draft::new(&context, gpus).build()?;
        verify(request, &manifest)?;
        let digesting = Instant::now();
        manifest.request = request_digest
            .join()
            .unwrap_or_else(|panic| std::panic::resume_unwind(panic))?;
        manifest.digest = manifest.compute_digest()?;
        manifest.planning.digest_seconds = digesting.elapsed().as_secs_f64();
        manifest.planning.assignment_seconds = assigned.as_secs_f64();
        manifest.planning.seconds = started.elapsed().as_secs_f64();
        Ok(manifest)
    })
}

/// Gates `manifest` against `request` through the Verus-verified transfer plan checker
/// (`hlse_core::transfer_plan::check_plan`), proving distinct in-range target GPUs, strictly
/// increasing copy rounds, valid non-overflowing 2D strided source/target extents within storage
/// and staging bounds, and pairwise byte-disjoint target writes across all copies, fills, and
/// read-only mapped chunks.
pub(super) fn verify(request: &Request, manifest: &Manifest) -> Result<()> {
    use hlse_core::transfer_plan::{PlanCopy, PlanMapping, Strided, TargetWrite, check_plan};

    if manifest.gpus.len() != request.target.ranks.len() {
        return Err(Error::Manifest(format!(
            "transfer plan assigns {} GPUs for {} target ranks",
            manifest.gpus.len(),
            request.target.ranks.len()
        )));
    }
    let num_gpus = u32::try_from(request.gpus.len())
        .map_err(|_| Error::Manifest("request GPU count exceeds u32".into()))?;
    let target_gpus: Vec<u32> = manifest
        .gpus
        .iter()
        .map(|gpu| {
            request
                .gpus
                .iter()
                .position(|candidate| candidate == gpu)
                .and_then(|idx| u32::try_from(idx).ok())
                .ok_or_else(|| {
                    Error::Manifest("transfer plan assigns a GPU outside the request".into())
                })
        })
        .collect::<Result<Vec<_>>>()?;

    let storage_bound = |storage: &super::Storage| -> u64 {
        let chunk_end = storage
            .chunks
            .iter()
            .map(|chunk| chunk.offset.saturating_add(chunk.length))
            .max()
            .unwrap_or(0);
        storage.layout.bytes.max(chunk_end)
    };

    let mut source_spaces: Vec<u64> = Vec::new();
    let mut source_storages: HashMap<(u32, u32), u32> = HashMap::new();
    for (rank, epoch_rank) in request.source.ranks.iter().enumerate() {
        for (storage, held) in epoch_rank.storages.iter().enumerate() {
            let id = u32::try_from(source_spaces.len())
                .map_err(|_| Error::Manifest("source space count exceeds u32".into()))?;
            source_spaces.push(storage_bound(held));
            source_storages.insert((rank as u32, storage as u32), id);
        }
    }

    let mut target_spaces: Vec<u64> = Vec::new();
    let mut target_storages: HashMap<(u32, u32), u32> = HashMap::new();
    for (rank, epoch_rank) in request.target.ranks.iter().enumerate() {
        for (storage, held) in epoch_rank.storages.iter().enumerate() {
            let id = u32::try_from(target_spaces.len())
                .map_err(|_| Error::Manifest("target space count exceeds u32".into()))?;
            target_spaces.push(storage_bound(held));
            target_storages.insert((rank as u32, storage as u32), id);
        }
    }

    let mut source_stagings: HashMap<u32, u32> = HashMap::new();
    let mut target_stagings: HashMap<u32, u32> = HashMap::new();
    for (index, staging) in manifest.stagings.iter().enumerate() {
        let staging_idx = u32::try_from(index)
            .map_err(|_| Error::Manifest("staging index exceeds u32".into()))?;
        match staging.side {
            Side::Source => {
                let id = u32::try_from(source_spaces.len())
                    .map_err(|_| Error::Manifest("source space count exceeds u32".into()))?;
                source_spaces.push(staging.bytes);
                source_stagings.insert(staging_idx, id);
            }
            Side::Target => {
                let id = u32::try_from(target_spaces.len())
                    .map_err(|_| Error::Manifest("target space count exceeds u32".into()))?;
                target_spaces.push(staging.bytes);
                target_stagings.insert(staging_idx, id);
            }
        }
    }

    let resolve_source = |endpoint: &Endpoint| -> Result<u32> {
        match endpoint.space {
            Space::Storage { storage } => source_storages
                .get(&(endpoint.rank, storage))
                .copied()
                .ok_or_else(|| {
                    Error::Manifest(format!(
                        "copy reads unknown source storage ({}, {storage})",
                        endpoint.rank
                    ))
                }),
            Space::Staging { staging } => source_stagings.get(&staging).copied().ok_or_else(|| {
                Error::Manifest(format!("copy reads unknown source staging {staging}"))
            }),
        }
    };
    let resolve_target = |endpoint: &Endpoint| -> Result<u32> {
        match endpoint.space {
            Space::Storage { storage } => target_storages
                .get(&(endpoint.rank, storage))
                .copied()
                .ok_or_else(|| {
                    Error::Manifest(format!(
                        "copy writes unknown target storage ({}, {storage})",
                        endpoint.rank
                    ))
                }),
            Space::Staging { staging } => target_stagings.get(&staging).copied().ok_or_else(|| {
                Error::Manifest(format!("copy writes unknown target staging {staging}"))
            }),
        }
    };

    let mut write_keys: Vec<(u32, u64)> =
        Vec::with_capacity(manifest.copies.len() + manifest.fills.len() + manifest.mappings.len());

    let mut plan_copies: Vec<PlanCopy> = Vec::with_capacity(manifest.copies.len());
    for copy in &manifest.copies {
        let source_space = resolve_source(&copy.source)?;
        let target_space = resolve_target(&copy.target)?;
        write_keys.push((target_space, copy.target.offset));
        plan_copies.push(PlanCopy {
            source_space,
            source: Strided {
                offset: copy.source.offset,
                length: copy.length,
                rows: copy.rows,
                pitch: copy.source_pitch,
            },
            target_space,
            target: Strided {
                offset: copy.target.offset,
                length: copy.length,
                rows: copy.rows,
                pitch: copy.target_pitch,
            },
        });
    }

    let mut plan_fills: Vec<TargetWrite> = Vec::with_capacity(manifest.fills.len());
    for fill in &manifest.fills {
        let space = target_storages
            .get(&(fill.rank, fill.storage))
            .copied()
            .ok_or_else(|| {
                Error::Manifest(format!(
                    "fill writes unknown target storage ({}, {})",
                    fill.rank, fill.storage
                ))
            })?;
        write_keys.push((space, fill.offset));
        plan_fills.push(TargetWrite {
            space,
            region: Strided {
                offset: fill.offset,
                length: fill.length,
                rows: fill.rows,
                pitch: fill.pitch,
            },
        });
    }

    let mut plan_mappings: Vec<PlanMapping> = Vec::with_capacity(manifest.mappings.len());
    for mapping in &manifest.mappings {
        let source_space = source_storages
            .get(&(mapping.source_rank, mapping.source_storage))
            .copied()
            .ok_or_else(|| {
                Error::Manifest(format!(
                    "mapping reads unknown source storage ({}, {})",
                    mapping.source_rank, mapping.source_storage
                ))
            })?;
        let target_space = target_storages
            .get(&(mapping.rank, mapping.storage))
            .copied()
            .ok_or_else(|| {
                Error::Manifest(format!(
                    "mapping writes unknown target storage ({}, {})",
                    mapping.rank, mapping.storage
                ))
            })?;
        let src_chunk = request
            .source
            .ranks
            .get(mapping.source_rank as usize)
            .and_then(|r| r.storages.get(mapping.source_storage as usize))
            .and_then(|s| s.chunks.get(mapping.source_chunk as usize))
            .ok_or_else(|| Error::Manifest("mapping names an unknown source chunk".into()))?;
        let dst_chunk = request
            .target
            .ranks
            .get(mapping.rank as usize)
            .and_then(|r| r.storages.get(mapping.storage as usize))
            .and_then(|s| s.chunks.get(mapping.chunk as usize))
            .ok_or_else(|| Error::Manifest("mapping names an unknown target chunk".into()))?;
        if src_chunk.length != dst_chunk.length {
            return Err(Error::Manifest(
                "mapping source and target chunk lengths differ".into(),
            ));
        }
        write_keys.push((target_space, dst_chunk.offset));
        plan_mappings.push(PlanMapping {
            source_space,
            source_offset: src_chunk.offset,
            target_space,
            target_offset: dst_chunk.offset,
            length: dst_chunk.length,
        });
    }

    let mut write_order: Vec<usize> = (0..write_keys.len()).collect();
    write_order.sort_unstable_by_key(|&i| write_keys[i]);

    check_plan(
        num_gpus,
        &target_gpus,
        &source_spaces,
        &target_spaces,
        &plan_copies,
        &plan_fills,
        &plan_mappings,
        &manifest.rounds.0,
        &write_order,
    )
    .map_err(|err| Error::Manifest(format!("transfer plan verification failed: {err:?}")))
}

/// One GPU assignment's manifest under construction.
struct Draft<'c, 'r> {
    context: &'c Context<'r>,
    /// The source fields of each tensor ordered along its first dimension, as stored and as a
    /// copy reads each (in canonical form when encoded), so a target region visits only the
    /// sources that can meet it: a tensor stacking a layer's experts holds a field per expert
    /// and rank on each side.
    stored: Overlaps<'r>,
    read: Overlaps<'r>,
    gpus: Vec<Gpu>,
    mappings: Vec<Mapping>,
    stagings: Vec<Staging>,
    staging_index: HashMap<(Side, u32, &'r str), u32>,
    encodes: BTreeMap<u32, Conversion>,
    decodes: BTreeMap<u32, Conversion>,
    cells: Vec<Cell>,
    fills: Vec<Fill>,
    missing: Vec<Missing>,
}

/// Per-rank output of region matching, computed independently on its own thread and merged in
/// deterministic target-rank order.
struct RankOutput<'r> {
    mappings: Vec<Mapping>,
    stagings: Vec<(&'r str, Staging, Conversion)>,
    cells: Vec<Cell>,
    fills: Vec<Fill>,
    missing: Vec<Missing>,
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
struct RankDraft<'c, 'o, 'r> {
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
    fn new(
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

    fn into_output(self) -> RankOutput<'r> {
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

    fn written_groups(&self, rank: u32, mapped: &[Vec<Option<SourceChunk>>]) -> BTreeSet<&'r str> {
        let target = self.context.rank(Side::Target, rank);
        let mut written = BTreeSet::new();
        for (storage, held) in target.storages.iter().enumerate() {
            for (chunk, value) in held.chunks.iter().enumerate() {
                if mapped[storage][chunk].is_some() {
                    continue;
                }
                let window = value.offset..value.offset + value.length;
                for field in &held.layout.fields {
                    let bytes = field.bytes();
                    if let Encoding::Encoded { group, .. } = &field.encoding
                        && bytes.start < window.end
                        && bytes.end > window.start
                    {
                        written.insert(group.as_str());
                    }
                }
            }
        }
        written
    }

    fn rank(&mut self, rank: u32) -> Result<()> {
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
        // An encoded field is written whole by its group's conversion, so
        // every chunk touching a group that is not mapped whole is written.
        if has_mapped {
            loop {
                let written = self.written_groups(rank, &mapped);
                let mut changed = false;
                for (storage, held) in target.storages.iter().enumerate() {
                    for (chunk, value) in held.chunks.iter().enumerate() {
                        if mapped[storage][chunk].is_none() {
                            continue;
                        }
                        let window = value.offset..value.offset + value.length;
                        let touches = held.layout.fields.iter().any(|field| {
                            let bytes = field.bytes();
                            bytes.start < window.end
                                && bytes.end > window.start
                                && matches!(&field.encoding, Encoding::Encoded { group, .. }
                                    if written.contains(group.as_str()))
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

impl<'c, 'r> Draft<'c, 'r> {
    fn new(context: &'c Context<'r>, gpus: Vec<Gpu>) -> Self {
        Self {
            context,
            stored: Overlaps::of(context),
            read: Overlaps::by(context, |field| match &field.encoding {
                Encoding::Encoded {
                    canonical: Some(canonical),
                    ..
                } => &canonical.logical,
                _ => &field.logical,
            }),
            gpus,
            mappings: Vec::new(),
            stagings: Vec::new(),
            staging_index: HashMap::new(),
            encodes: BTreeMap::new(),
            decodes: BTreeMap::new(),
            cells: Vec::new(),
            fills: Vec::new(),
            missing: Vec::new(),
        }
    }

    fn build(mut self) -> Result<Manifest> {
        let matching = Instant::now();
        let rank_count = self.context.target_rank_count();
        let rank_outputs: Vec<RankOutput<'r>> = if rank_count <= 1 {
            (0..rank_count)
                .map(|rank| {
                    let mut draft =
                        RankDraft::new(self.context, &self.stored, &self.read, self.gpus[rank]);
                    draft.rank(rank as u32)?;
                    Ok(draft.into_output())
                })
                .collect::<Result<Vec<_>>>()?
        } else {
            let (context, stored, read, gpus) =
                (self.context, &self.stored, &self.read, &self.gpus);
            std::thread::scope(|scope| {
                let handles: Vec<_> = (0..rank_count)
                    .map(|rank| {
                        let gpu = gpus[rank];
                        scope.spawn(move || {
                            let mut draft = RankDraft::new(context, stored, read, gpu);
                            draft.rank(rank as u32)?;
                            Ok::<_, Error>(draft.into_output())
                        })
                    })
                    .collect();
                handles
                    .into_iter()
                    .map(|handle| {
                        handle
                            .join()
                            .unwrap_or_else(|panic| std::panic::resume_unwind(panic))
                    })
                    .collect::<Result<Vec<_>>>()
            })?
        };
        for (rank, draft) in rank_outputs.into_iter().enumerate() {
            let rank = rank as u32;
            self.mappings.extend(draft.mappings);
            let base = self.stagings.len() as u32;
            for (local_idx, (group, staging, mut conversion)) in
                draft.stagings.into_iter().enumerate()
            {
                let global = base + local_idx as u32;
                self.stagings.push(staging);
                self.staging_index
                    .insert((Side::Target, rank, group), global);
                conversion.staging = global;
                self.decodes.insert(global, conversion);
            }
            self.cells.extend(draft.cells);
            self.fills.extend(draft.fills);
            self.missing.extend(draft.missing);
        }
        let regions_seconds = matching.elapsed().as_secs_f64();
        let dividing = Instant::now();
        let (links, transfer, bound) = self.choose_sources()?;
        let sources_seconds = dividing.elapsed().as_secs_f64();
        // The copies run as one task, whose fixed cost precedes its bandwidth's time.
        let makespan = if links.is_empty() {
            0.0
        } else {
            self.context.request.task_ns as f64 / 1e9 + transfer
        };
        let cutting = Instant::now();
        let copies = self.copies()?;
        let copies_seconds = cutting.elapsed().as_secs_f64();
        let scheduling = Instant::now();
        let schedule = self.schedule(copies);
        let rounds_seconds = scheduling.elapsed().as_secs_f64();
        // The copies run in their rounds, one after another, beside the copies that cross no
        // pair of GPUs: the longer of the division's time and the rounds' time, after the
        // task's fixed cost.
        let predicted = if links.is_empty() {
            0.0
        } else {
            self.context.request.task_ns as f64 / 1e9 + transfer.max(schedule.seconds)
        };
        let stagings = std::mem::take(&mut self.stagings);
        Ok(Manifest {
            request: [0; 32],
            gpus: self.gpus,
            mappings: self.mappings,
            stagings,
            encodes: self.encodes.into_values().collect(),
            copies: schedule.copies,
            rounds: crate::transfer::Rounds(schedule.starts),
            decodes: self.decodes.into_values().collect(),
            fills: merge_fills(self.fills),
            missing: self.missing,
            links,
            makespan,
            bound,
            predicted,
            planning: Planning {
                regions_seconds,
                sources_seconds,
                rounds_seconds,
                copies_seconds,
                ..Planning::default()
            },
            digest: [0; 32],
        })
    }

    /// `copies` in permutation rounds ([`super::rounds`]): a copy between two GPUs is the pair of
    /// the GPU its source bytes lie on and its target rank's GPU, at the least of the pair's
    /// link bandwidth, the source's egress and the target's ingress.
    fn schedule(&self, copies: Vec<Copy>) -> super::rounds::Schedule {
        let request = self.context.request;
        let source_end = |endpoint: &Endpoint| -> Option<LinkEnd> {
            let rank = request.source.ranks.get(endpoint.rank as usize)?;
            match endpoint.space {
                Space::Staging { .. } => rank.gpu.map(|gpu| LinkEnd::Device { gpu }),
                Space::Storage { storage } => {
                    let chunks = &rank.storages.get(storage as usize)?.chunks;
                    let index = chunks
                        .partition_point(|chunk| chunk.offset + chunk.length <= endpoint.offset);
                    chunks.get(index)?.binding.end(rank.gpu).ok()
                }
            }
        };
        let mut gpus: Vec<LinkEnd> = Vec::new();
        let mut index = |end: LinkEnd| match gpus.iter().position(|known| *known == end) {
            Some(position) => position,
            None => {
                gpus.push(end);
                gpus.len() - 1
            }
        };
        let paired: Vec<(Copy, Option<(usize, usize)>)> = copies
            .into_iter()
            .map(|copy| {
                let pair = source_end(&copy.source).and_then(|source| {
                    let target = LinkEnd::Device {
                        gpu: *self.gpus.get(copy.target.rank as usize)?,
                    };
                    matches!(source, LinkEnd::Device { .. }).then(|| (index(source), index(target)))
                });
                (copy, pair)
            })
            .collect();
        let rates = &self.context.rates;
        let rate = |source: usize, destination: usize| {
            let (from, into) = (&gpus[source], &gpus[destination]);
            let link = rates
                .links
                .get(&(from.clone(), into.clone()))
                .copied()
                .unwrap_or(0.0);
            let egress = rates.egress.get(from).copied().unwrap_or(f64::INFINITY);
            let ingress = rates.ingress.get(into).copied().unwrap_or(f64::INFINITY);
            link.min(egress).min(ingress)
        };
        super::rounds::schedule(paired, gpus.len(), rate)
    }

    /// The staging space of `side`'s rank `rank` for `group`, created with
    /// its conversion on first use.
    fn staging(&mut self, side: Side, rank: u32, group: &'r str) -> Result<u32> {
        if let Some(&index) = self.staging_index.get(&(side, rank, group)) {
            return Ok(index);
        }
        let mut bytes = 0;
        let mut fields = Vec::new();
        let mut encoding = None;
        for &at in self.context.group_fields(side, rank, group) {
            let field = self.context.field(side, at);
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
        self.stagings.push(Staging {
            side,
            rank,
            group: group.to_owned(),
            bytes,
        });
        self.staging_index.insert((side, rank, group), index);
        let conversion = Conversion {
            staging: index,
            encoding,
            fields,
        };
        match side {
            Side::Source => self.encodes.insert(index, conversion),
            Side::Target => self.decodes.insert(index, conversion),
        };
        Ok(index)
    }

    /// Bind a selected field's numerical view to retained bytes, creating
    /// canonical conversion storage only for selected sources.
    fn space(&mut self, side: Side, at: FieldRef, form: Form) -> Result<Space> {
        let field = self.context.field(side, at);
        match (form, &field.encoding) {
            (Form::Stored, _) => Ok(Space::Storage {
                storage: at.storage,
            }),
            (
                Form::Canonical,
                Encoding::Encoded {
                    group,
                    canonical: Some(_),
                    ..
                },
            ) => {
                let staging = self.staging(side, at.rank, group)?;
                Ok(Space::Staging { staging })
            }
            (Form::Canonical, _) => Err(Error::Manifest(format!(
                "field {} has no canonical form",
                field.tensor
            ))),
        }
    }

    /// Choose every block's source so that the copies finish earliest, and return the links'
    /// loads and the makespan ([`super::sources`]).
    ///
    /// The encoded groups that blocks no affine source holds need are gathered first
    /// ([`Draft::gather`]): a gather moves its whole group, a cost no division shares. Every
    /// block that several sources hold over distinct links is then divided among them: blocks of
    /// one set of links merge into one demand, the solve divides each demand among its links,
    /// and each link's share takes the demand's blocks in order, cutting a block at the row where
    /// the share ends ([`Draft::apportion`]). A block one source holds, or one whose reading
    /// would cross several links even cut to one element, takes its first source.
    fn choose_sources(&mut self) -> Result<(Vec<LinkLoad>, f64, f64)> {
        let mut gather_cache: HashMap<(u32, u32, &'r str), Traffic> = HashMap::new();
        let mut cell_traffic = self.reachable(&mut gather_cache)?;
        let gathers = self.gather(&mut cell_traffic);
        self.refine(&mut cell_traffic)?;

        // The bytes no division moves: gathers and blocks read whole.
        let mut fixed: BTreeMap<Pair, Load> = BTreeMap::new();
        for gather in &gathers {
            let traffic = self.gather_traffic_cached(gather, &mut gather_cache)?;
            traffic.add_into(&mut fixed);
        }
        // The link each candidate of a divisible block reads over, by block; `None` for a
        // block read whole from its first source.
        let mut routes: Vec<Option<Vec<Pair>>> = Vec::with_capacity(self.cells.len());
        let mut divisible_traffic: Vec<Option<Vec<Traffic>>> = Vec::with_capacity(self.cells.len());
        let mut chosen_traffic: Vec<Option<Traffic>> = vec![None; self.cells.len()];
        let mut classes: BTreeMap<Vec<Pair>, Vec<usize>> = BTreeMap::new();
        // What the members of each class would move over each of its links, read whole from the
        // source that link reads: the held bytes per byte of the class's share of the link.
        let mut held: BTreeMap<Vec<Pair>, BTreeMap<Pair, Load>> = BTreeMap::new();
        for (index, traffic) in cell_traffic.into_iter().enumerate() {
            let single: Option<Vec<Pair>> = traffic
                .iter()
                .map(|traffic| traffic.single_pair().cloned())
                .collect();
            let mut set = single.clone().unwrap_or_default();
            set.sort();
            set.dedup();
            if set.len() > 1 {
                let per_link = held.entry(set.clone()).or_default();
                for one in &traffic {
                    one.add_into(per_link);
                }
                classes.entry(set).or_default().push(index);
                routes.push(single);
                divisible_traffic.push(Some(traffic));
            } else {
                if let Some(first) = traffic.into_iter().next() {
                    first.into_add(&mut fixed);
                }
                self.cells[index].chosen = self.cells[index].candidates.first().copied();
                routes.push(None);
                divisible_traffic.push(None);
            }
        }

        // The fixed loads, each a demand of one link, then the divisible classes.
        let mut demands: Vec<Demand> = fixed
            .iter()
            .map(|(pair, load)| Demand {
                bytes: load.bytes as f64,
                pairs: vec![pair.clone()],
                held: vec![load.ratio()],
            })
            .collect();
        for (pairs, members) in &classes {
            let per_link = &held[pairs];
            demands.push(Demand {
                bytes: members
                    .iter()
                    .map(|&index| self.cells[index].bytes as f64)
                    .sum(),
                pairs: pairs.clone(),
                held: pairs
                    .iter()
                    .map(|pair| per_link.get(pair).map_or(1.0, Load::ratio))
                    .collect(),
            });
        }
        let (division, bound) = self.context.rates.divide(&demands)?;
        for ((pairs, members), shares) in classes.iter().zip(&division[fixed.len()..]) {
            let quotas: Vec<(Pair, f64)> =
                pairs.iter().cloned().zip(shares.iter().copied()).collect();
            self.apportion(
                members,
                quotas,
                &mut routes,
                &mut divisible_traffic,
                &mut chosen_traffic,
            )?;
        }

        // The loads of the blocks as cut and chosen.
        let mut loads = fixed;
        for (index, route) in routes.iter().enumerate() {
            let cell = &self.cells[index];
            let (Some(_), Some((source, form))) = (route, cell.chosen) else {
                continue;
            };
            if let Some(cached) = chosen_traffic[index].take() {
                cached.into_add(&mut loads);
            } else {
                self.traffic(cell, source, form)?.into_add(&mut loads);
            }
        }
        let makespan = self.context.rates.makespan(&loads)?;
        let links = loads
            .into_iter()
            .map(|(pair, load)| {
                let bandwidth = self.context.rates.link(&pair)?;
                let (source, target) = pair;
                Ok(LinkLoad {
                    seconds: load.held / bandwidth,
                    source,
                    target,
                    bytes: load.bytes,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok((links, makespan, bound))
    }

    /// Drop every candidate whose reading of its block, or the gather it needs, crosses a link
    /// the request states no bandwidth for: the Transfer Server cannot copy over it. A block
    /// left with no candidate is [`Missing`] as [`Reason::Unreachable`], its logical box (an
    /// encoded block copied as its bytes, its field's boxes). Returns each kept cell's per-
    /// candidate traffic so later phases reuse it without recomputing runs.
    fn reachable(
        &mut self,
        gather_cache: &mut HashMap<(u32, u32, &'r str), Traffic>,
    ) -> Result<Vec<Vec<Traffic>>> {
        let links = &self.context.rates.links;
        let cells = std::mem::take(&mut self.cells);
        let mut kept = Vec::with_capacity(cells.len());
        let mut kept_traffic = Vec::with_capacity(cells.len());
        let mut unreached = Vec::new();
        let workers = if cells.len() >= 1024 {
            std::thread::available_parallelism().map_or(4, |n| n.get().clamp(2, 8))
        } else {
            1
        };
        if workers <= 1 {
            for mut cell in cells {
                let mut candidates = Candidates::with_capacity(cell.candidates.len());
                let mut traffics = Vec::with_capacity(cell.candidates.len());
                for &(source, form) in &cell.candidates {
                    let gather_ok = match self.gathering(&cell, source, form) {
                        Some(gather) => self
                            .gather_traffic_cached(&gather, gather_cache)?
                            .all_stated(links),
                        None => true,
                    };
                    let traffic = self.traffic(&cell, source, form)?;
                    if traffic.all_stated(links) && gather_ok {
                        candidates.push((source, form));
                        traffics.push(traffic);
                    }
                }
                if candidates.is_empty() {
                    unreached.push(cell);
                } else {
                    cell.candidates = candidates;
                    kept.push(cell);
                    kept_traffic.push(traffics);
                }
            }
        } else {
            // Partition cells into contiguous chunks and evaluate per-candidate reachability and
            // traffic read-only in parallel, then merge in exact chunk order for determinism.
            let chunk_size = cells.len().div_ceil(workers);
            let mut chunks: Vec<Vec<Cell>> = Vec::with_capacity(workers);
            let mut iter = cells.into_iter();
            while chunks.len() < workers {
                let piece: Vec<Cell> = iter.by_ref().take(chunk_size).collect();
                if piece.is_empty() {
                    break;
                }
                chunks.push(piece);
            }
            let this: &Self = self;
            let results = std::thread::scope(|scope| {
                let handles: Vec<_> = chunks
                    .into_iter()
                    .map(|chunk| {
                        scope.spawn(move || {
                            let mut local_cache: HashMap<(u32, u32, &'r str), Traffic> =
                                HashMap::new();
                            let mut local_kept = Vec::with_capacity(chunk.len());
                            let mut local_traffic = Vec::with_capacity(chunk.len());
                            let mut local_unreached = Vec::new();
                            for mut cell in chunk {
                                let mut candidates =
                                    Candidates::with_capacity(cell.candidates.len());
                                let mut traffics = Vec::with_capacity(cell.candidates.len());
                                for &(source, form) in &cell.candidates {
                                    let gather_ok = match this.gathering(&cell, source, form) {
                                        Some(gather) => this
                                            .gather_traffic_cached(&gather, &mut local_cache)?
                                            .all_stated(links),
                                        None => true,
                                    };
                                    let traffic = this.traffic(&cell, source, form)?;
                                    if traffic.all_stated(links) && gather_ok {
                                        candidates.push((source, form));
                                        traffics.push(traffic);
                                    }
                                }
                                if candidates.is_empty() {
                                    local_unreached.push(cell);
                                } else {
                                    cell.candidates = candidates;
                                    local_kept.push(cell);
                                    local_traffic.push(traffics);
                                }
                            }
                            Ok::<_, Error>((
                                local_kept,
                                local_traffic,
                                local_unreached,
                                local_cache,
                            ))
                        })
                    })
                    .collect();
                handles
                    .into_iter()
                    .map(|handle| {
                        handle
                            .join()
                            .unwrap_or_else(|panic| std::panic::resume_unwind(panic))
                    })
                    .collect::<Result<Vec<_>>>()
            })?;
            for (local_kept, local_traffic, local_unreached, local_cache) in results {
                kept.extend(local_kept);
                kept_traffic.extend(local_traffic);
                unreached.extend(local_unreached);
                for (key, value) in local_cache {
                    gather_cache.entry(key).or_insert(value);
                }
            }
        }
        for cell in unreached {
            let field = self.context.field(Side::Target, cell.target);
            let boxes = match &cell.what {
                Block::Region(logical) => vec![logical.clone()],
                Block::Bytes(_) => product_spans(&field.logical),
            };
            for logical in boxes {
                self.missing.push(Missing {
                    rank: cell.target.rank,
                    storage: cell.target.storage,
                    tensor: field.tensor.clone(),
                    logical,
                    reason: Reason::Unreachable,
                });
            }
        }
        self.cells = kept;
        Ok(kept_traffic)
    }

    /// Give the blocks `members` of one class (indices of cells) to its links by `quotas`, each
    /// link's bytes: the blocks fill one link's quota after another, smallest quota first, a
    /// block cut at the row nearest where a quota ends, so each cut moves less than a row from
    /// the solve's division. A link whose quota holds less than one row of the class's blocks
    /// takes none: copying that row would open a link the division barely uses, and its bytes
    /// go to the links that carry the division. The last, largest, link takes what rounding
    /// leaves, so rounding never opens a link. `routes` states each block's candidates' links,
    /// and grows by the pieces cut off.
    fn apportion(
        &mut self,
        members: &[usize],
        quotas: Vec<(Pair, f64)>,
        routes: &mut Vec<Option<Vec<Pair>>>,
        divisible_traffic: &mut Vec<Option<Vec<Traffic>>>,
        chosen_traffic: &mut Vec<Option<Traffic>>,
    ) -> Result<()> {
        let row = members
            .iter()
            .map(|&member| self.rows(&self.cells[member]).1)
            .min()
            .unwrap_or(1) as f64;
        let mut quotas: Vec<(Pair, f64)> = quotas
            .into_iter()
            .filter(|(_, bytes)| *bytes > 0.0)
            .collect();
        quotas.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
        let Some(largest) = quotas.last().cloned() else {
            return Err(Error::Manifest(
                "the solve gave a class's blocks no link".into(),
            ));
        };
        quotas.retain(|(_, bytes)| *bytes >= row);
        if quotas.is_empty() {
            quotas.push(largest);
        }
        let mut current = 0;
        for &member in members {
            let mut index = member;
            loop {
                let last = current + 1 == quotas.len();
                let (count, row) = self.rows(&self.cells[index]);
                // The rows of this block the current link's quota still holds.
                let rows = if last {
                    count
                } else {
                    ((quotas[current].1 / row as f64).round().max(0.0) as u64).min(count)
                };
                if rows == 0 {
                    current += 1;
                    continue;
                }
                let route = routes[index].clone();
                let pair = &quotas[current].0;
                let position = route
                    .as_ref()
                    .and_then(|pairs| pairs.iter().position(|route| route == pair))
                    .ok_or_else(|| Error::Manifest("a block's share has no source".into()))?;
                let candidate = self.cells[index].candidates[position];
                if rows == count {
                    self.cells[index].chosen = Some(candidate);
                    chosen_traffic[index] = divisible_traffic[index]
                        .take()
                        .map(|mut traffics| traffics.swap_remove(position));
                    quotas[current].1 -= self.cells[index].bytes as f64;
                    break;
                }
                let (mut head, tail) = self.cut(&self.cells[index], rows);
                head.chosen = Some(candidate);
                quotas[current].1 -= head.bytes as f64;
                self.cells[index] = head;
                divisible_traffic[index] = None;
                chosen_traffic[index] = None;
                self.cells.push(tail);
                routes.push(route);
                divisible_traffic.push(None);
                chosen_traffic.push(None);
                index = self.cells.len() - 1;
                current += 1;
            }
        }
        Ok(())
    }

    /// The rows a block is cut at: the count and bytes of the indices of its outermost
    /// dimension that holds more than one, or of the elements of an encoded field's bytes. A
    /// block of one element is one row.
    fn rows(&self, cell: &Cell) -> (u64, u64) {
        match &cell.what {
            Block::Region(logical) => logical
                .iter()
                .find(|span| span.count > 1)
                .map_or((1, cell.bytes), |span| {
                    (span.count, cell.bytes / span.count)
                }),
            Block::Bytes(range) => {
                let element = self.context.field(Side::Target, cell.target).element;
                let length = range.end - range.start;
                if element > 0 && length.is_multiple_of(element) {
                    (length / element, element)
                } else {
                    (length, 1)
                }
            }
        }
    }

    /// `cell` cut after its first `rows` rows ([`Draft::rows`]): the block of those rows and
    /// the block of the rest, with the same sources.
    fn cut(&self, cell: &Cell, rows: u64) -> (Cell, Cell) {
        let (count, row) = self.rows(cell);
        let (mut head, mut tail) = (cell.clone(), cell.clone());
        match &cell.what {
            Block::Region(logical) => {
                if let Some(dim) = logical.iter().position(|span| span.count > 1) {
                    let mut first = logical.clone();
                    let mut rest = logical.clone();
                    first[dim] = logical[dim].narrow(0, rows);
                    rest[dim] = logical[dim].narrow(rows, count - rows);
                    head.what = Block::Region(first);
                    tail.what = Block::Region(rest);
                }
            }
            Block::Bytes(range) => {
                let middle = range.start + rows * row;
                head.what = Block::Bytes(range.start..middle);
                tail.what = Block::Bytes(middle..range.end);
            }
        }
        head.bytes = rows * row;
        tail.bytes = cell.bytes - head.bytes;
        (head, tail)
    }

    /// Cut every block that several sources hold until reading it from each of them crosses
    /// one link: a source or target storage whose chunks lie at several places (some on a GPU,
    /// some in host storage) reads a block over as many links, which no one share of the solve
    /// states. Halving at rows finds the places' bounds; a block of one element stays whole.
    fn refine(&mut self, cell_traffic: &mut Vec<Vec<Traffic>>) -> Result<()> {
        let cells = std::mem::take(&mut self.cells);
        let traffics = std::mem::take(cell_traffic);
        self.cells.reserve(cells.len());
        cell_traffic.reserve(traffics.len());
        for (cell, traffic) in cells.into_iter().zip(traffics) {
            self.refine_cell(cell, Some(traffic), cell_traffic)?;
        }
        Ok(())
    }

    fn refine_cell(
        &mut self,
        cell: Cell,
        cached: Option<Vec<Traffic>>,
        out_traffic: &mut Vec<Vec<Traffic>>,
    ) -> Result<()> {
        let traffic = match cached {
            Some(traffic) => traffic,
            None => cell
                .candidates
                .iter()
                .map(|&(source, form)| self.traffic(&cell, source, form))
                .collect::<Result<Vec<_>>>()?,
        };
        if cell.candidates.len() > 1 {
            let crossing = traffic.iter().any(|t| t.len() > 1);
            let (count, _) = self.rows(&cell);
            if crossing && count > 1 {
                let (head, tail) = self.cut(&cell, count / 2);
                self.refine_cell(head, None, out_traffic)?;
                return self.refine_cell(tail, None, out_traffic);
            }
        }
        self.cells.push(cell);
        out_traffic.push(traffic);
        Ok(())
    }

    /// Choose the encoded source groups to gather to their receivers, and drop every candidate
    /// that reads a group not chosen. A block no affine source holds needs one of its sources'
    /// groups gathered: such blocks are taken largest first, and one whose groups are none of
    /// those chosen chooses the group that serves the most bytes of such blocks. A gather moves
    /// its whole group, a fixed cost, so a block an affine source holds never causes one; a
    /// group gathered is a source of every block it holds.
    fn gather(&mut self, cell_traffic: &mut [Vec<Traffic>]) -> BTreeSet<Gather<'r>> {
        let groups = |cell: &Cell| -> Vec<Gather<'r>> {
            let mut groups: Vec<Gather<'r>> = cell
                .candidates
                .iter()
                .filter_map(|&(source, form)| self.gathering(cell, source, form))
                .collect();
            groups.dedup();
            groups
        };
        let mut forced: Vec<usize> = (0..self.cells.len())
            .filter(|&index| {
                let cell = &self.cells[index];
                !cell.candidates.is_empty()
                    && cell
                        .candidates
                        .iter()
                        .all(|&(source, form)| self.gathering(cell, source, form).is_some())
            })
            .collect();
        forced.sort_by_key(|&index| std::cmp::Reverse(self.cells[index].bytes));
        let mut serves: BTreeMap<Gather<'r>, u64> = BTreeMap::new();
        for &index in &forced {
            for group in groups(&self.cells[index]) {
                *serves.entry(group).or_default() += self.cells[index].bytes;
            }
        }
        let mut chosen = BTreeSet::new();
        for &index in &forced {
            let candidates = groups(&self.cells[index]);
            if candidates.iter().any(|group| chosen.contains(group)) {
                continue;
            }
            // The first of those serving the most.
            let best = candidates
                .into_iter()
                .rev()
                .max_by_key(|group| serves.get(group).copied().unwrap_or(0));
            if let Some(best) = best {
                chosen.insert(best);
            }
        }
        for (index, traffic_slot) in cell_traffic.iter_mut().enumerate().take(self.cells.len()) {
            let cell = &self.cells[index];
            let mut kept = Candidates::with_capacity(cell.candidates.len());
            let mut kept_traffic = Vec::with_capacity(traffic_slot.len());
            for (&(source, form), traffic) in
                cell.candidates.iter().zip(std::mem::take(traffic_slot))
            {
                if self
                    .gathering(cell, source, form)
                    .is_none_or(|group| chosen.contains(&group))
                {
                    kept.push((source, form));
                    kept_traffic.push(traffic);
                }
            }
            self.cells[index].candidates = kept;
            *traffic_slot = kept_traffic;
        }
        chosen
    }

    /// Cached [`Self::gather_traffic`] keyed by `(receiver_rank, source_rank, source_group)`.
    fn gather_traffic_cached<'a>(
        &self,
        gather: &Gather<'r>,
        cache: &'a mut HashMap<(u32, u32, &'r str), Traffic>,
    ) -> Result<&'a Traffic> {
        let key = (gather.0, gather.2, gather.3);
        if let std::collections::hash_map::Entry::Vacant(entry) = cache.entry(key) {
            let traffic = self.gather_traffic(gather)?;
            entry.insert(traffic);
        }
        Ok(&cache[&key])
    }

    /// The bytes gathering `gather` moves: every field of the source group on the source rank,
    /// from where its chunks lie to the receiver's GPU.
    ///
    /// The group's fields come from the context's index of encoded groups
    /// ([`Context::group_fields`]), so a gather costs its group's size: every block of every
    /// candidate asks for one while sources are chosen, and an epoch of stacked experts holds
    /// hundreds of thousands of fields on each rank.
    fn gather_traffic(&self, gather: &Gather<'r>) -> Result<Traffic> {
        let (receiver_rank, _, source_rank, group) = *gather;
        let receiver = Binding::Rank.end(Some(self.gpus[receiver_rank as usize]))?;
        let rank = self.context.rank(Side::Source, source_rank);
        let mut traffic = Traffic::Empty;
        for &at in self.context.group_fields(Side::Source, source_rank, group) {
            let storage = &rank.storages[at.storage as usize];
            let extent = storage.layout.fields[at.field as usize].bytes();
            for chunk in &storage.chunks {
                let start = extent.start.max(chunk.offset);
                let end = extent.end.min(chunk.offset + chunk.length);
                if end > start {
                    // A field's bytes in one chunk move as one contiguous copy.
                    let pair = (chunk.binding.end(rank.gpu)?, receiver.clone());
                    let load = Load::of(&self.context.rates, &pair, end - start, 1);
                    traffic.add(pair, load);
                }
            }
        }
        Ok(traffic)
    }

    /// The bytes reading `cell` from `source` in `form` moves over each link, and the held bytes
    /// of its copies there ([`Load`]): each retained chunk's actual storage link. A logical field may span device pages, offloaded host
    /// pages, and remote pages; its rank's execution GPU does not determine where those bytes
    /// reside. A source read in canonical form is read on the receiver, where its group was
    /// gathered ([`Draft::gather_traffic`]).
    fn traffic(&self, cell: &Cell, source: FieldRef, form: Form) -> Result<Traffic> {
        let mut traffic = Traffic::Empty;
        let receiver = Binding::Rank.end(Some(self.gpus[cell.target.rank as usize]))?;
        let mut accumulate =
            |((from, into), length, rows, (source_pitch, target_pitch)): Run| -> Result<()> {
                let mut row = 0;
                let mut done = 0;
                while row < rows {
                    // Encoded fields are gathered and converted on the receiver.
                    // Their subsequent canonical copies use its local link.
                    let (source_storage, source_left) = if form == Form::Canonical {
                        (receiver.clone(), u64::MAX)
                    } else {
                        self.storage_at(
                            Side::Source,
                            source,
                            form,
                            from + row * source_pitch + done,
                        )?
                    };
                    let (target_storage, target_left) = self.storage_at(
                        Side::Target,
                        cell.target,
                        cell.form,
                        into + row * target_pitch + done,
                    )?;
                    let (bytes, count) =
                        if done == 0 && length <= source_left && length <= target_left {
                            let fitting = |left: u64, pitch: u64| match pitch {
                                0 => rows - row,
                                pitch => ((left - length) / pitch + 1).min(rows - row),
                            };
                            (
                                length,
                                fitting(source_left, source_pitch)
                                    .min(fitting(target_left, target_pitch)),
                            )
                        } else {
                            ((length - done).min(source_left).min(target_left), 1)
                        };
                    // Rows at a pitch run as one pitched copy, rows whose pitches are their width
                    // as one contiguous copy.
                    let pitched = count > 1 && (source_pitch != bytes || target_pitch != bytes);
                    let pair = (source_storage, target_storage);
                    let load = if pitched {
                        Load::of(&self.context.rates, &pair, bytes, count)
                    } else {
                        Load::of(&self.context.rates, &pair, bytes * count, 1)
                    };
                    traffic.add(pair, load);
                    if done == 0 && bytes == length {
                        row += count;
                    } else {
                        done += bytes;
                        if done == length {
                            done = 0;
                            row += 1;
                        }
                    }
                }
                Ok(())
            };
        match &cell.what {
            Block::Bytes(range) => {
                accumulate((
                    (
                        self.context.field(Side::Source, source).offset + range.start,
                        self.context.field(Side::Target, cell.target).offset + range.start,
                    ),
                    range.end - range.start,
                    1,
                    (0, 0),
                ))?;
            }
            Block::Region(logical) => {
                let from_view = self.context.view(Side::Source, source, form)?;
                let into_view = self.context.view(Side::Target, cell.target, cell.form)?;
                for_each_region_run(logical, &from_view, &into_view, accumulate)?;
            }
        }
        Ok(traffic)
    }

    fn gathering(&self, cell: &Cell, source: FieldRef, form: Form) -> Option<Gather<'r>> {
        if form != Form::Canonical {
            return None;
        }
        let Encoding::Encoded { group, .. } = &self.context.field(Side::Source, source).encoding
        else {
            return None;
        };
        let target = match (
            &cell.form,
            &self.context.field(Side::Target, cell.target).encoding,
        ) {
            (Form::Canonical, Encoding::Encoded { group, .. }) => Some(group.as_str()),
            _ => None,
        };
        Some((cell.target.rank, target, source.rank, group.as_str()))
    }

    fn storage_at(
        &self,
        side: Side,
        field: FieldRef,
        form: Form,
        offset: u64,
    ) -> Result<(LinkEnd, u64)> {
        let target_gpu = (side == Side::Target).then(|| self.gpus[field.rank as usize]);
        self.context
            .storage_at(side, field, form, target_gpu, offset)
    }

    /// The byte copies of every block from its chosen source.
    fn copies(&mut self) -> Result<Vec<Copy>> {
        let cells = std::mem::take(&mut self.cells);
        // Resolve every block's source/target space sequentially first so staging indices and
        // encode/decode entries are assigned in deterministic cell order, then expand runs in
        // parallel across read-only chunks.
        let mut spaces: Vec<Option<(Space, Space)>> = Vec::with_capacity(cells.len());
        for cell in &cells {
            if let Some((source, source_form)) = cell.chosen
                && matches!(cell.what, Block::Region(_))
            {
                let target_space = self.space(Side::Target, cell.target, cell.form)?;
                let source_space = self.space(Side::Source, source, source_form)?;
                spaces.push(Some((source_space, target_space)));
            } else {
                spaces.push(None);
            }
        }

        let expand =
            |chunk: &[Cell], chunk_spaces: &[Option<(Space, Space)>]| -> Result<Vec<Copy>> {
                let mut out = Vec::with_capacity(chunk.len());
                for (cell, resolved) in chunk.iter().zip(chunk_spaces) {
                    let Some((source, source_form)) = cell.chosen else {
                        continue;
                    };
                    match &cell.what {
                        Block::Bytes(range) => {
                            let target = self.context.field(Side::Target, cell.target);
                            let from = self.context.field(Side::Source, source);
                            out.push(Copy {
                                source: Endpoint {
                                    rank: source.rank,
                                    space: Space::Storage {
                                        storage: source.storage,
                                    },
                                    offset: from.offset + range.start,
                                },
                                target: Endpoint {
                                    rank: cell.target.rank,
                                    space: Space::Storage {
                                        storage: cell.target.storage,
                                    },
                                    offset: target.offset + range.start,
                                },
                                length: range.end - range.start,
                                rows: 1,
                                source_pitch: 0,
                                target_pitch: 0,
                            });
                        }
                        Block::Region(logical) => {
                            let (source_space, target_space) = resolved.ok_or_else(|| {
                                Error::Manifest("region copy missing resolved spaces".into())
                            })?;
                            let into = self.context.view(Side::Target, cell.target, cell.form)?;
                            let from = self.context.view(Side::Source, source, source_form)?;
                            for_each_region_run(
                                logical,
                                &from,
                                &into,
                                |(offsets, length, rows, (source_pitch, target_pitch))| {
                                    out.push(Copy {
                                        source: Endpoint {
                                            rank: source.rank,
                                            space: source_space,
                                            offset: offsets.0,
                                        },
                                        target: Endpoint {
                                            rank: cell.target.rank,
                                            space: target_space,
                                            offset: offsets.1,
                                        },
                                        length,
                                        rows,
                                        source_pitch,
                                        target_pitch,
                                    });
                                    Ok(())
                                },
                            )?;
                        }
                    }
                }
                Ok(out)
            };

        let workers = if cells.len() >= 1024 {
            std::thread::available_parallelism().map_or(4, |n| n.get().clamp(2, 8))
        } else {
            1
        };
        let copies = if workers <= 1 {
            expand(&cells, &spaces)?
        } else {
            let chunk_size = cells.len().div_ceil(workers);
            let parts = std::thread::scope(|scope| {
                let handles: Vec<_> = cells
                    .chunks(chunk_size)
                    .zip(spaces.chunks(chunk_size))
                    .map(|(chunk, chunk_spaces)| scope.spawn(move || expand(chunk, chunk_spaces)))
                    .collect();
                handles
                    .into_iter()
                    .map(|handle| {
                        handle
                            .join()
                            .unwrap_or_else(|panic| std::panic::resume_unwind(panic))
                    })
                    .collect::<Result<Vec<_>>>()
            })?;
            let total: usize = parts.iter().map(Vec::len).sum();
            let mut merged = Vec::with_capacity(total);
            for part in parts {
                merged.extend(part);
            }
            merged
        };
        Ok(merge_copies(copies))
    }
}

/// Every box of a part: the product of its segments.
fn product_spans(logical: &Logical) -> Vec<Vec<IndexRange>> {
    if logical.segments.iter().all(|segments| segments.len() == 1) {
        return vec![
            logical
                .segments
                .iter()
                .map(|segments| segments[0].span)
                .collect(),
        ];
    }
    let mut boxes = vec![Vec::new()];
    for segments in &logical.segments {
        boxes = boxes
            .into_iter()
            .flat_map(|prefix| {
                segments.iter().map(move |segment| {
                    let mut next = prefix.clone();
                    next.push(segment.span);
                    next
                })
            })
            .collect();
    }
    boxes
}

/// Inline dimension capacity for stack-allocated run enumeration without heap allocations.
const STACK_DIMS: usize = 8;

/// Visits every strided run moving the logical box `logical` from `from` to `into` without
/// intermediate heap allocations for tensors of up to [`STACK_DIMS`] dimensions.
fn for_each_region_run(
    logical: &[IndexRange],
    from: &View<'_>,
    into: &View<'_>,
    emit: impl FnMut(Run) -> Result<()>,
) -> Result<()> {
    if from.element != into.element {
        return Err(Error::Manifest(
            "a block's source and target elements differ in size".into(),
        ));
    }
    if logical.len() <= STACK_DIMS {
        let n = logical.len();
        let mut dims = [(0_u64, 0_u64, 0_u64); STACK_DIMS];
        let mut source_local = [0_u64; STACK_DIMS];
        let mut target_local = [0_u64; STACK_DIMS];
        for (dim, span) in logical.iter().enumerate() {
            let missing = || Error::Manifest(format!("a block is not held along dimension {dim}"));
            let (source_start, source_step) = from.locate(dim, span).ok_or_else(missing)?;
            let (target_start, target_step) = into.locate(dim, span).ok_or_else(missing)?;
            source_local[dim] = source_start;
            target_local[dim] = target_start;
            dims[dim] = (
                span.count,
                source_step * from.strides[dim] * from.element,
                target_step * into.strides[dim] * into.element,
            );
        }
        let source_base = from.address(&source_local[..n]);
        let target_base = into.address(&target_local[..n]);
        return for_each_run_two_sides(source_base, target_base, &dims[..n], from.element, emit);
    }
    let mut dims = Vec::with_capacity(logical.len());
    let mut source_local = Vec::with_capacity(logical.len());
    let mut target_local = Vec::with_capacity(logical.len());
    for (dim, span) in logical.iter().enumerate() {
        let missing = || Error::Manifest(format!("a block is not held along dimension {dim}"));
        let (source_start, source_step) = from.locate(dim, span).ok_or_else(missing)?;
        let (target_start, target_step) = into.locate(dim, span).ok_or_else(missing)?;
        source_local.push(source_start);
        target_local.push(target_start);
        dims.push((
            span.count,
            source_step * from.strides[dim] * from.element,
            target_step * into.strides[dim] * into.element,
        ));
    }
    let source_base = from.address(&source_local);
    let target_base = into.address(&target_local);
    for_each_run_two_sides(source_base, target_base, &dims, from.element, emit)
}

type Run = ((u64, u64), u64, u64, (u64, u64));

/// Visits the strided runs covering a box whose dimension `d` has `dims[d] =
/// (count, source byte stride, target byte stride)`: the innermost
/// dimensions contiguous on both sides form a run, the next dimension its
/// rows, and the rest are enumerated.
fn for_each_run_two_sides(
    source: u64,
    target: u64,
    dims: &[(u64, u64, u64)],
    element: u64,
    mut emit: impl FnMut(Run) -> Result<()>,
) -> Result<()> {
    if dims.iter().any(|(count, _, _)| *count == 0) {
        return Ok(());
    }
    if dims.len() <= STACK_DIMS {
        let mut ordered = [(0_u64, 0_u64, 0_u64); STACK_DIMS];
        let mut len = 0;
        for &entry in dims {
            if entry.0 > 1 {
                ordered[len] = entry;
                len += 1;
            }
        }
        ordered[..len].sort_by_key(|&(_, source_stride, target_stride)| {
            (
                std::cmp::Reverse(target_stride),
                std::cmp::Reverse(source_stride),
            )
        });
        let mut length = element;
        while len > 0 {
            let (count, source_stride, target_stride) = ordered[len - 1];
            if source_stride == length && target_stride == length {
                length *= count;
                len -= 1;
            } else {
                break;
            }
        }
        let (rows, source_pitch, target_pitch) = if len > 0 {
            len -= 1;
            ordered[len]
        } else {
            (1, 0, 0)
        };
        let mut index = [0_u64; STACK_DIMS];
        loop {
            let (mut s, mut t) = (source, target);
            for position in 0..len {
                let (_, source_stride, target_stride) = ordered[position];
                s += index[position] * source_stride;
                t += index[position] * target_stride;
            }
            emit(((s, t), length, rows, (source_pitch, target_pitch)))?;
            let mut dim = len;
            loop {
                if dim == 0 {
                    return Ok(());
                }
                dim -= 1;
                index[dim] += 1;
                if index[dim] < ordered[dim].0 {
                    break;
                }
                index[dim] = 0;
            }
        }
    }
    let mut ordered: Vec<(u64, u64, u64)> = dims
        .iter()
        .copied()
        .filter(|(count, _, _)| *count > 1)
        .collect();
    ordered.sort_by_key(|&(_, source_stride, target_stride)| {
        (
            std::cmp::Reverse(target_stride),
            std::cmp::Reverse(source_stride),
        )
    });
    let mut length = element;
    while let Some(&(count, source_stride, target_stride)) = ordered.last() {
        if source_stride == length && target_stride == length {
            length *= count;
            ordered.pop();
        } else {
            break;
        }
    }
    let (rows, source_pitch, target_pitch) = ordered.pop().unwrap_or((1, 0, 0));
    let mut index = vec![0_u64; ordered.len()];
    loop {
        let (mut s, mut t) = (source, target);
        for (position, (_, source_stride, target_stride)) in ordered.iter().enumerate() {
            s += index[position] * source_stride;
            t += index[position] * target_stride;
        }
        emit(((s, t), length, rows, (source_pitch, target_pitch)))?;
        let mut dim = ordered.len();
        loop {
            if dim == 0 {
                return Ok(());
            }
            dim -= 1;
            index[dim] += 1;
            if index[dim] < ordered[dim].0 {
                break;
            }
            index[dim] = 0;
        }
    }
}

/// The strided runs covering a box of one side, as [`for_each_run_two_sides`].
fn runs_one_side(
    base: u64,
    counts: &[u64],
    strides: &[u64],
    element: u64,
) -> Vec<(u64, u64, u64, u64)> {
    let dims: Vec<(u64, u64, u64)> = counts
        .iter()
        .zip(strides)
        .map(|(count, stride)| (*count, *stride, *stride))
        .collect();
    let mut out = Vec::new();
    let _ = for_each_run_two_sides(
        base,
        base,
        &dims,
        element,
        |((offset, _), length, rows, (pitch, _))| {
            out.push((offset, length, rows, pitch));
            Ok(())
        },
    );
    out
}

/// Merge copies that continue one another into longer runs or more rows.
fn merge_copies(mut copies: Vec<Copy>) -> Vec<Copy> {
    // Disjoint target writes make `(target.rank, target.space, target.offset)` unique, so
    // unstable sort produces the exact same canonical order without merge-buffer allocation.
    copies.sort_unstable_by_key(|copy| {
        (
            copy.target.rank,
            copy.target.space,
            copy.source.rank,
            copy.source.space,
            copy.target.offset,
        )
    });
    let mut merged: Vec<Copy> = Vec::with_capacity(copies.len());
    for copy in copies {
        if let Some(last) = merged.last_mut()
            && last.target.rank == copy.target.rank
            && last.target.space == copy.target.space
            && last.source.rank == copy.source.rank
            && last.source.space == copy.source.space
        {
            // One row continuing another into one longer row.
            if last.rows == 1
                && copy.rows == 1
                && copy.target.offset == last.target.offset + last.length
                && copy.source.offset == last.source.offset + last.length
            {
                last.length += copy.length;
                continue;
            }
            // Rows continuing another's at the same pitches, both sides
            // advancing by at least a row.
            if copy.length == last.length
                && copy.source.offset > last.source.offset
                && copy.target.offset > last.target.offset
            {
                let (source_pitch, target_pitch) = if last.rows == 1 {
                    (
                        copy.source.offset - last.source.offset,
                        copy.target.offset - last.target.offset,
                    )
                } else {
                    (last.source_pitch, last.target_pitch)
                };
                let continues = source_pitch >= last.length
                    && target_pitch >= last.length
                    && copy.source.offset == last.source.offset + last.rows * source_pitch
                    && copy.target.offset == last.target.offset + last.rows * target_pitch
                    && (copy.rows == 1
                        || (copy.source_pitch == source_pitch
                            && copy.target_pitch == target_pitch));
                if continues {
                    last.source_pitch = source_pitch;
                    last.target_pitch = target_pitch;
                    last.rows += copy.rows;
                    continue;
                }
            }
        }
        merged.push(copy);
    }
    merged
}

/// Merge fills that continue one another.
fn merge_fills(mut fills: Vec<Fill>) -> Vec<Fill> {
    fills.sort_by_key(|fill| (fill.rank, fill.storage, fill.offset));
    let mut merged: Vec<Fill> = Vec::with_capacity(fills.len());
    for fill in fills {
        if let Some(last) = merged.last_mut()
            && last.rank == fill.rank
            && last.storage == fill.storage
            && last.rows == 1
            && fill.rows == 1
            && fill.offset == last.offset + last.length
        {
            last.length += fill.length;
            continue;
        }
        merged.push(fill);
    }
    merged
}
