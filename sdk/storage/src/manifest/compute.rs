//! The computation of a [`Manifest`] (module documentation of
//! [`super`]).

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::ops::Range;

use super::layout::{Encoding, Field, Logical, Piece, Segment};
use super::region::{Span, atoms, volume};
use super::{
    Binding, Conversion, ConversionField, Copy, Endpoint, Error, Fill, Gpu, LinkLoad, Manifest,
    Mapping, Missing, Reason, Request, Result, Side, Space, Staging,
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
    fn segment(&self, dim: usize, span: &Span) -> Option<&Segment> {
        self.logical.segments[dim]
            .iter()
            .find(|segment| span.within(&segment.span))
    }

    /// The local position of `span`'s first index along `dim`, and the
    /// local step between its indices; `None` when no one segment holds it.
    fn locate(&self, dim: usize, span: &Span) -> Option<(u64, u64)> {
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
type Gather = (u32, Option<String>, u32, String);

/// How a field is read or written: as stored, or in canonical form.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
enum Form {
    Stored,
    Canonical,
}

/// A block of a target field's region and the sources that hold it.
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

enum Block {
    /// The logical box `logical` of the field's tensor.
    Region(Vec<Span>),
    /// The bytes (relative to the field's offset) of an encoded field,
    /// copied as they are from a source of the same encoding and region.
    Bytes(Range<u64>),
}

struct Context<'r> {
    request: &'r Request,
    /// Source fields by logical tensor.
    sources: HashMap<&'r str, Vec<FieldRef>>,
    /// Encoded fields by `(side, rank)` then `group`, so group staging and conversion planning
    /// resolve members in O(group size) without scanning every field or aliasing by tensor name.
    groups: HashMap<(Side, u32), HashMap<&'r str, Vec<FieldRef>>>,
    /// Source regions by GPU, retained allocation, byte offset and length.
    chunks: HashMap<(LinkEnd, Key, u64, u64), SourceChunk>,
    /// Each measured link's bandwidth in bytes per second.
    bandwidth: HashMap<(LinkEnd, LinkEnd), f64>,
}

impl<'r> Context<'r> {
    fn new(request: &'r Request) -> Result<Self> {
        let mut sources: HashMap<&str, Vec<FieldRef>> = HashMap::new();
        let mut groups: HashMap<(Side, u32), HashMap<&str, Vec<FieldRef>>> = HashMap::new();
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
        let mut bandwidth: HashMap<(LinkEnd, LinkEnd), f64> = HashMap::new();
        for measured in &request.links {
            let source = match &measured.link.source {
                LinkEnd::Remote { gpu: Some(gpu), .. } => LinkEnd::Device { gpu: *gpu },
                source => source.clone(),
            };
            let pair = (source, measured.link.destination.clone());
            let entry = bandwidth.entry(pair).or_default();
            *entry = entry.max(measured.bytes_per_second as f64);
        }
        Ok(Self {
            request,
            sources,
            groups,
            chunks,
            bandwidth,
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

    fn sources_for(&self, tensor: &str) -> &[FieldRef] {
        self.sources.get(tensor).map_or(&[], Vec::as_slice)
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
                element: field.element,
                logical: &canonical.logical,
            }),
            (Form::Canonical, _) => Err(Error::Manifest(format!(
                "field {} has no canonical form",
                field.tensor
            ))),
        }
    }

    /// The bandwidth of the link `pair` when one is measured: the links a manifest copies over.
    fn measured(&self, pair: &(LinkEnd, LinkEnd)) -> Option<f64> {
        self.bandwidth
            .get(pair)
            .copied()
            .filter(|bandwidth| *bandwidth > 0.0)
    }

    /// The available route follows the Transfer Server: a remote GPU can
    /// use the fabric or READ, while remote host storage requires READ.
    fn bandwidth(&self, pair: &(LinkEnd, LinkEnd)) -> Result<f64> {
        let bandwidth = self.bandwidth.get(pair).copied().unwrap_or(0.0);
        if bandwidth > 0.0 {
            Ok(bandwidth)
        } else {
            Err(Error::Manifest(format!(
                "no bandwidth is measured from {:?} to {:?}",
                pair.0, pair.1
            )))
        }
    }

    /// The bytes of target rank `rank`'s regions that the source ranks on
    /// GPU `gpu` hold.
    fn local_bytes(&self, rank: usize, gpu: Gpu) -> u64 {
        let mut bytes = 0;
        for held in &self.request.target.ranks[rank].storages {
            for field in &held.layout.fields {
                let Some(sources) = self.sources.get(field.tensor.as_str()) else {
                    continue;
                };
                for source in sources {
                    let rank = &self.request.source.ranks[source.rank as usize];
                    if !rank.storages[source.storage as usize]
                        .chunks
                        .iter()
                        .all(|chunk| {
                            chunk.binding.end(rank.gpu).ok() == Some(LinkEnd::Device { gpu })
                        })
                        || !held.chunks.iter().all(|chunk| {
                            chunk.binding.end(Some(gpu)).ok() == Some(LinkEnd::Device { gpu })
                        })
                    {
                        continue;
                    }
                    let other = self.field(Side::Source, *source);
                    bytes += shared_elements(&field.logical, &other.logical) * field.element;
                }
            }
        }
        bytes
    }

    /// How long the busiest link into GPU `gpu` takes to carry the bytes of target rank `rank`'s
    /// regions that its sources hold elsewhere: each source's shared bytes over the links from
    /// where its chunks lie, split by the chunks' lengths, at the links' measured bandwidths. A
    /// link no bandwidth is measured for carries nothing a manifest can use and adds nothing.
    /// It is what placing the rank on `gpu` loads the links into `gpu` with, and the GPU
    /// assignment breaks ties of local bytes by it.
    fn inbound_seconds(&self, rank: usize, gpu: Gpu) -> f64 {
        let receiver = LinkEnd::Device { gpu };
        let mut loads: BTreeMap<LinkEnd, f64> = BTreeMap::new();
        for held in &self.request.target.ranks[rank].storages {
            for field in &held.layout.fields {
                let Some(sources) = self.sources.get(field.tensor.as_str()) else {
                    continue;
                };
                for source in sources {
                    let source_rank = &self.request.source.ranks[source.rank as usize];
                    let storage = &source_rank.storages[source.storage as usize];
                    let other = self.field(Side::Source, *source);
                    let shared = shared_elements(&field.logical, &other.logical) * field.element;
                    let total: u64 = storage.chunks.iter().map(|chunk| chunk.length).sum();
                    if shared == 0 || total == 0 {
                        continue;
                    }
                    for chunk in &storage.chunks {
                        let Ok(end) = chunk.binding.end(source_rank.gpu) else {
                            continue;
                        };
                        // Bytes already on the GPU cross no link.
                        if end == receiver {
                            continue;
                        }
                        let Some(bandwidth) = self
                            .bandwidth
                            .get(&(end.clone(), receiver.clone()))
                            .filter(|bandwidth| **bandwidth > 0.0)
                        else {
                            continue;
                        };
                        let bytes = shared as f64 * chunk.length as f64 / total as f64;
                        *loads.entry(end).or_insert(0.0) += bytes / bandwidth;
                    }
                }
            }
        }
        loads.into_values().fold(0.0, f64::max)
    }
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

pub(super) fn compute(request: &Request) -> Result<Manifest> {
    let context = Context::new(request)?;
    let ranks = request.target.ranks.len();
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
                "target ranks name GPUs for some ranks only, or GPUs outside the request's".into(),
            ));
        }
        None => {
            let local: Vec<Vec<u64>> = (0..ranks)
                .map(|rank| {
                    request
                        .gpus
                        .iter()
                        .map(|gpu| context.local_bytes(rank, *gpu))
                        .collect()
                })
                .collect();
            let seconds: Vec<Vec<f64>> = (0..ranks)
                .map(|rank| {
                    request
                        .gpus
                        .iter()
                        .map(|gpu| context.inbound_seconds(rank, *gpu))
                        .collect()
                })
                .collect();
            assignment(&local, &seconds, request.gpus.len())?
        }
    };
    let gpus: Vec<Gpu> = assignment.iter().map(|&gpu| request.gpus[gpu]).collect();
    let mut manifest = Draft::new(&context, gpus).build()?;
    manifest.request = request.digest()?;
    manifest.digest = manifest.compute_digest()?;
    Ok(manifest)
}

/// One GPU assignment's manifest under construction.
struct Draft<'c, 'r> {
    context: &'c Context<'r>,
    gpus: Vec<Gpu>,
    mappings: Vec<Mapping>,
    stagings: Vec<Staging>,
    staging_index: HashMap<(Side, u32, String), u32>,
    encodes: BTreeMap<u32, Conversion>,
    decodes: BTreeMap<u32, Conversion>,
    cells: Vec<Cell>,
    fills: Vec<Fill>,
    missing: Vec<Missing>,
}

impl<'c, 'r> Draft<'c, 'r> {
    fn new(context: &'c Context<'r>, gpus: Vec<Gpu>) -> Self {
        Self {
            context,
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
        for rank in 0..self.context.target_rank_count() {
            self.rank(rank as u32)?;
        }
        let links = self.choose_sources()?;
        let copies = self.copies()?;
        let stagings = std::mem::take(&mut self.stagings);
        Ok(Manifest {
            request: [0; 32],
            gpus: self.gpus,
            mappings: self.mappings,
            stagings,
            encodes: self.encodes.into_values().collect(),
            copies,
            decodes: self.decodes.into_values().collect(),
            fills: merge_fills(self.fills),
            missing: self.missing,
            links,
            digest: [0; 32],
        })
    }

    /// Map, copy or fill everything target rank `rank` holds.
    fn rank(&mut self, rank: u32) -> Result<()> {
        let context = self.context;
        let target = context.rank(Side::Target, rank);
        let gpu = self.gpus[rank as usize];
        // Chunks a source on the same GPU holds under the same key.
        let mut mapped: Vec<Vec<Option<SourceChunk>>> = target
            .storages
            .iter()
            .map(|storage| {
                storage
                    .chunks
                    .iter()
                    .map(|chunk| {
                        context.matching_chunk(
                            chunk.binding.end(Some(gpu)).ok()?,
                            chunk.key,
                            chunk.storage_offset,
                            chunk.length,
                        )
                    })
                    .collect()
            })
            .collect();
        // An encoded field is written whole by its group's conversion, so
        // every chunk touching a group that is not mapped whole is written.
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

    /// The encoded groups of target rank `rank` some chunk of which is not
    /// mapped.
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

    /// The staging space of `side`'s rank `rank` for `group`, created with
    /// its conversion on first use.
    fn staging(&mut self, side: Side, rank: u32, group: &str) -> Result<u32> {
        if let Some(&index) = self.staging_index.get(&(side, rank, group.to_owned())) {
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
                let extent = canonical
                    .shape
                    .iter()
                    .zip(&canonical.strides)
                    .map(|(extent, stride)| extent.saturating_sub(1) * stride)
                    .sum::<u64>()
                    + 1;
                bytes = bytes.max(canonical.offset + extent * field.element);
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
        self.staging_index
            .insert((side, rank, group.to_owned()), index);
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

    /// Record that target field `at` (read in `form`) needs the logical box
    /// `logical`, split into blocks each inside or outside every source.
    fn need(&mut self, at: FieldRef, form: Form, logical: Vec<Span>) {
        let context = self.context;
        let field = context.field(Side::Target, at);
        // Sources of the same tensor, element type and logical shape whose
        // region intersects `logical` on every axis (excluding disjoint slices
        // of stacked tensors so they neither slow planning nor fragment atoms),
        // read as stored when affine and in canonical form otherwise.
        let overlaps = |held: &Logical| {
            logical.iter().enumerate().all(|(dim, span)| {
                held.segments[dim]
                    .iter()
                    .any(|segment| segment.span.intersect(span).is_some())
            })
        };
        let sources: Vec<(FieldRef, Form, &Logical)> = context
            .sources_for(&field.tensor)
            .iter()
            .filter_map(|&source| {
                let other = context.field(Side::Source, source);
                if other.dtype != field.dtype || other.logical.shape != field.logical.shape {
                    return None;
                }
                // An encoded source without a canonical form gives its
                // bytes whole only (`encoded_group`).
                let (source_form, held) = match &other.encoding {
                    Encoding::Affine => (Form::Stored, &other.logical),
                    Encoding::Encoded { canonical, .. } => {
                        (Form::Canonical, &canonical.as_ref()?.logical)
                    }
                };
                overlaps(held).then_some((source, source_form, held))
            })
            .collect();
        // Each dimension's atoms against every source segment.
        let per_dim: Vec<Vec<Span>> = logical
            .iter()
            .enumerate()
            .map(|(dim, span)| {
                let spans: Vec<Span> = sources
                    .iter()
                    .flat_map(|(_, _, held)| held.segments[dim].iter().map(|segment| segment.span))
                    .collect();
                atoms(span, &spans)
            })
            .collect();
        let mut choice = vec![0_usize; per_dim.len()];
        if per_dim.iter().any(Vec::is_empty) {
            return;
        }
        loop {
            let cell: Vec<Span> = choice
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
                    bytes: volume(&cell) * field.element,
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

    /// The sources holding exactly what encoded target field `at` holds,
    /// in the same encoding: their bytes are its bytes.
    fn same_sources(&self, at: FieldRef) -> Candidates {
        let context = self.context;
        let field = context.field(Side::Target, at);
        context
            .sources_for(&field.tensor)
            .iter()
            .filter(|source| {
                let other = context.field(Side::Source, **source);
                other.encoding == field.encoding
                    && other.dtype == field.dtype
                    && other.shape == field.shape
                    && other.strides == field.strides
                    && other.logical == field.logical
            })
            .map(|source| (*source, Form::Stored))
            .collect()
    }

    /// Record that the encoded group `group` of target rank `rank` is
    /// written, `needed` being its fields that lie in written chunks: each
    /// of them copied as it is when a source holds each in the same
    /// encoding, the whole group converted from its canonical form
    /// otherwise, as the conversion writes all of it.
    fn encoded_group(&mut self, rank: u32, group: &str, needed: &[FieldRef]) -> Result<()> {
        let context = self.context;
        let same: Option<Vec<(FieldRef, Candidates)>> = needed
            .iter()
            .map(|&at| {
                let same = self.same_sources(at);
                (!same.is_empty()).then_some((at, same))
            })
            .collect();
        if let Some(same) = same {
            for (at, candidates) in same {
                let bytes = context.field(Side::Target, at).bytes();
                self.cells.push(Cell {
                    target: at,
                    form: Form::Stored,
                    bytes: bytes.end - bytes.start,
                    what: Block::Bytes(0..bytes.end - bytes.start),
                    candidates,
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
            // Without a canonical form the fields no source holds as they
            // are stored are loaded.
            for &at in needed {
                let field = context.field(Side::Target, at);
                let candidates = self.same_sources(at);
                if candidates.is_empty() {
                    for logical in product_spans(&field.logical) {
                        self.missing.push(Missing {
                            rank,
                            storage: at.storage,
                            tensor: field.tensor.clone(),
                            logical,
                            reason: Reason::Absent,
                        });
                    }
                    continue;
                }
                let bytes = field.bytes();
                self.cells.push(Cell {
                    target: at,
                    form: Form::Stored,
                    bytes: bytes.end - bytes.start,
                    what: Block::Bytes(0..bytes.end - bytes.start),
                    candidates,
                    chosen: None,
                });
            }
            return Ok(());
        }
        // The group converts from canonical once every field of it is
        // there: need each member field's canonical region by its exact
        // `FieldRef`, even when multiple groups share a logical tensor name.
        let staging = self.staging(Side::Target, rank, group)?;
        if !self.decodes.contains_key(&staging) {
            return Err(Error::Manifest(format!("group {group} has no conversion")));
        }
        for &member_at in members {
            let member = context.field(Side::Target, member_at);
            let Encoding::Encoded {
                canonical: Some(canonical),
                ..
            } = &member.encoding
            else {
                continue;
            };
            let boxes: Vec<Vec<Span>> = product_spans(&canonical.logical);
            for logical in boxes {
                self.need(member_at, Form::Canonical, logical);
            }
        }
        Ok(())
    }

    /// Zero the padding at local `local..local + counts` of `field`.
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

    /// Choose every block's source, largest first, minimizing the latest
    /// link completion; returns the links' loads.
    fn choose_sources(&mut self) -> Result<Vec<LinkLoad>> {
        let context = self.context;
        let mut order: Vec<usize> = (0..self.cells.len()).collect();
        order.sort_by_key(|&index| std::cmp::Reverse(self.cells[index].bytes));
        let mut loads = BTreeMap::new();
        let mut gathered = BTreeSet::new();
        let mut busiest = 0.0_f64;
        for index in order {
            let cell = &self.cells[index];
            let mut best = None;
            'candidates: for &(source, form) in &cell.candidates {
                let traffic = self.traffic(cell, source, form, &gathered)?;
                let mut finish = 0.0_f64;
                for (pair, bytes) in &traffic {
                    // A source over a link no one measured is one the Transfer Server cannot
                    // copy from: it copies by its calibration alone.
                    let Some(bandwidth) = context.measured(pair) else {
                        continue 'candidates;
                    };
                    let load = loads.get(pair).copied().unwrap_or(0);
                    finish = finish.max((load + bytes) as f64 / bandwidth);
                }
                let score = (busiest.max(finish), finish);
                if best.as_ref().is_none_or(|(current, _, _)| score < *current) {
                    best = Some((score, (source, form), traffic));
                }
            }
            let Some(((latest, _), chosen, traffic)) = best else {
                // No source the target reaches over a measured link holds the block: the
                // target loads it.
                self.unreached(index);
                continue;
            };
            busiest = latest;
            for (pair, bytes) in traffic {
                *loads.entry(pair).or_insert(0) += bytes;
            }
            if let Some(group) = self.gathering(cell, chosen.0, chosen.1) {
                gathered.insert(group);
            }
            self.cells[index].chosen = Some(chosen);
        }
        loads
            .into_iter()
            .map(|(pair, bytes)| {
                let bandwidth = context.bandwidth(&pair)?;
                let (source, target) = pair;
                Ok(LinkLoad {
                    seconds: bytes as f64 / bandwidth,
                    source,
                    target,
                    bytes,
                })
            })
            .collect()
    }

    /// Report the block of cell `index` as missing, no source being reachable: its logical box,
    /// or the whole field of an encoded block copied as its bytes.
    fn unreached(&mut self, index: usize) {
        let cell = &self.cells[index];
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

    /// Charge each retained chunk's actual storage link. A logical field
    /// may span device pages, offloaded host pages, and remote pages; its
    /// rank's execution GPU does not determine where those bytes reside.
    fn traffic(
        &self,
        cell: &Cell,
        source: FieldRef,
        form: Form,
        gathered: &BTreeSet<Gather>,
    ) -> Result<BTreeMap<(LinkEnd, LinkEnd), u64>> {
        let runs = match &cell.what {
            Block::Bytes(range) => vec![(
                (
                    self.context.field(Side::Source, source).offset + range.start,
                    self.context.field(Side::Target, cell.target).offset + range.start,
                ),
                range.end - range.start,
                1,
                (0, 0),
            )],
            Block::Region(logical) => region_runs(
                logical,
                &self.context.view(Side::Source, source, form)?,
                &self.context.view(Side::Target, cell.target, cell.form)?,
            )?,
        };
        let mut traffic = BTreeMap::new();
        let receiver = Binding::Rank.end(Some(self.gpus[cell.target.rank as usize]))?;
        if let Some(group) = self.gathering(cell, source, form)
            && !gathered.contains(&group)
        {
            let rank = self.context.rank(Side::Source, source.rank);
            for storage in &rank.storages {
                for field in &storage.layout.fields {
                    if !matches!(&field.encoding, Encoding::Encoded { group: name, .. } if name == &group.3)
                    {
                        continue;
                    }
                    let extent = field.bytes();
                    for chunk in &storage.chunks {
                        let start = extent.start.max(chunk.offset);
                        let end = extent.end.min(chunk.offset + chunk.length);
                        if end > start {
                            *traffic
                                .entry((chunk.binding.end(rank.gpu)?, receiver.clone()))
                                .or_insert(0) += end - start;
                        }
                    }
                }
            }
        }
        for ((from, into), length, rows, (source_pitch, target_pitch)) in runs {
            let mut row = 0;
            let mut done = 0;
            while row < rows {
                // Encoded fields are gathered and converted on the receiver.
                // Their subsequent canonical copies use its local link.
                let (source_storage, source_left) = if form == Form::Canonical {
                    (receiver.clone(), u64::MAX)
                } else {
                    self.storage_at(Side::Source, source, form, from + row * source_pitch + done)?
                };
                let (target_storage, target_left) = self.storage_at(
                    Side::Target,
                    cell.target,
                    cell.form,
                    into + row * target_pitch + done,
                )?;
                let (bytes, count) = if done == 0 && length <= source_left && length <= target_left
                {
                    let fitting = |left: u64, pitch: u64| match pitch {
                        0 => rows - row,
                        pitch => ((left - length) / pitch + 1).min(rows - row),
                    };
                    (
                        length,
                        fitting(source_left, source_pitch).min(fitting(target_left, target_pitch)),
                    )
                } else {
                    ((length - done).min(source_left).min(target_left), 1)
                };
                *traffic.entry((source_storage, target_storage)).or_insert(0) += bytes * count;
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
        }
        Ok(traffic)
    }

    fn gathering(&self, cell: &Cell, source: FieldRef, form: Form) -> Option<Gather> {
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
            (Form::Canonical, Encoding::Encoded { group, .. }) => Some(group.clone()),
            _ => None,
        };
        Some((cell.target.rank, target, source.rank, group.clone()))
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
        let mut copies = Vec::new();
        for cell in &cells {
            let Some((source, source_form)) = cell.chosen else {
                continue;
            };
            match &cell.what {
                Block::Bytes(range) => {
                    let target = self.context.field(Side::Target, cell.target);
                    let from = self.context.field(Side::Source, source);
                    copies.push(Copy {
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
                    let target_space = self.space(Side::Target, cell.target, cell.form)?;
                    let source_space = self.space(Side::Source, source, source_form)?;
                    let into = self.context.view(Side::Target, cell.target, cell.form)?;
                    let from = self.context.view(Side::Source, source, source_form)?;
                    copies.extend(region_runs(logical, &from, &into)?.into_iter().map(
                        |(offsets, length, rows, (source_pitch, target_pitch))| Copy {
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
                        },
                    ));
                }
            }
        }
        Ok(merge_copies(copies))
    }
}

/// Every box of a part: the product of its segments.
fn product_spans(logical: &Logical) -> Vec<Vec<Span>> {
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

/// The copies that move the logical box `logical` from the source view to
/// the target view.
fn region_runs(logical: &[Span], from: &View<'_>, into: &View<'_>) -> Result<Vec<Run>> {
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
    if from.element != into.element {
        return Err(Error::Manifest(
            "a block's source and target elements differ in size".into(),
        ));
    }
    let source_base = from.address(&source_local);
    let target_base = into.address(&target_local);
    Ok(runs_two_sides(
        source_base,
        target_base,
        &dims,
        from.element,
    ))
}

type Run = ((u64, u64), u64, u64, (u64, u64));

/// The strided runs covering a box whose dimension `d` has `dims[d] =
/// (count, source byte stride, target byte stride)`: the innermost
/// dimensions contiguous on both sides form a run, the next dimension its
/// rows, and the rest are enumerated.
fn runs_two_sides(source: u64, target: u64, dims: &[(u64, u64, u64)], element: u64) -> Vec<Run> {
    let mut ordered: Vec<(u64, u64, u64)> = dims
        .iter()
        .copied()
        .filter(|(count, _, _)| *count > 1)
        .collect();
    if dims.iter().any(|(count, _, _)| *count == 0) {
        return Vec::new();
    }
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
    let mut runs = Vec::new();
    let mut index = vec![0_u64; ordered.len()];
    loop {
        let (mut s, mut t) = (source, target);
        for (position, (_, source_stride, target_stride)) in ordered.iter().enumerate() {
            s += index[position] * source_stride;
            t += index[position] * target_stride;
        }
        runs.push(((s, t), length, rows, (source_pitch, target_pitch)));
        let mut dim = ordered.len();
        loop {
            if dim == 0 {
                return runs;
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

/// The strided runs covering a box of one side, as [`runs_two_sides`].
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
    runs_two_sides(base, base, &dims, element)
        .into_iter()
        .map(|((offset, _), length, rows, (pitch, _))| (offset, length, rows, pitch))
        .collect()
}

/// Merge copies that continue one another into longer runs or more rows.
fn merge_copies(mut copies: Vec<Copy>) -> Vec<Copy> {
    copies.sort_by_key(|copy| {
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
