//! The copies of a handoff between two replicas: from the units a prefill replica's owner lent
//! to the units a decode replica's owner allocated, whatever the two replicas' tensor-parallel
//! layouts.
//!
//! A KV page is split by its key and value heads: each rank of a replica holds `kv_heads`
//! consecutive heads of every layer from `kv_head_offset` on, and several ranks hold the same
//! heads when the group has more ranks than the layer has heads. A cell of a page (one layer's
//! keys or values) is `[block_size, kv_heads, head_dim]`, row-major, so the bytes of a range of
//! heads are one strided run of `block_size` rows. The copies read each head from one rank of
//! the lender that holds it and write it into every rank of the borrower that needs it: per
//! destination rank, layer and plane, one span per range of heads one source rank holds, a
//! pitched copy unless the range is the whole cell on both sides. Consecutive units of one
//! column are consecutive cells of its storage, so the spans of consecutive pages merge.
//!
//! Beside the planes a cell has its two written flags, copied from the rank that holds the
//! destination's first head; an FP8 cell's scale, which covers every head of the cell, copied
//! when one source rank holds all of the destination's heads and refused otherwise (no single
//! scale states two source cells' values); and the layer's index keys, which every rank holds
//! whole, copied from that same rank.

use std::collections::{BTreeMap, HashMap};

use hlse::kv::Transport;
use storage::protocol::{Key, PageLayout, PageShape, Region, Span, UnitLayout, UnitRun, planes};

use super::hosts::Here;
use super::polling;
use crate::buffer_pool::{NamedPage, NamedRun};

/// Where a rank states the units of a device region lie: its deployment, the
/// region, the device memory and the part (the rank's index in its group).
pub(in crate::server) type Place = (String, String, String, u32);

/// Where a part of a host region lies: its index, the endpoint of its host's
/// Storage Server (none for this host) and its bytes of a unit.
pub(super) type PartHost = (u32, Option<String>, u64);

/// Transfer spans grouped by target host endpoint (`None` for this host).
pub(super) type PlannedTransfers = BTreeMap<Option<String>, Vec<(Span, Here)>>;

/// One rank's part of a region's units, as the rank stated it (`Request::Place`): the Storage
/// Server of its host (`None` for this host), the runs of storage its units lie in, and how its
/// units lay out the pages of each class, when it states that. A side of a handoff is the ranks
/// of its region, by part.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub(in crate::server) struct Rank {
    pub(super) endpoint: Option<String>,
    pub(super) runs: Vec<UnitRun>,
    pub(super) layout: Option<UnitLayout>,
}

impl Rank {
    /// The one field a rank's units of an arena region hold, which its pages lie in.
    pub(super) fn sole_field(&self) -> Result<&str, String> {
        let mut fields = self.runs.iter().map(|run| run.field.as_str());
        let first = fields
            .next()
            .ok_or("a rank of the handoff placed no unit of its region")?;
        if fields.any(|field| field != first) {
            return Err(format!(
                "a rank holds its units in fields {first} and others with no layout of its pages: a \
                 page's bytes name no one of them"
            ));
        }
        Ok(first)
    }
}

/// One page a handoff copies: its class and the units its block takes on each side, in page
/// order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Page {
    pub(super) class: u8,
    pub(super) source: Vec<u32>,
    pub(super) destination: Vec<u32>,
}

/// `region` of the rank whose Storage Server is `endpoint`, as a span names it: a region of
/// another host is that host's ([`Region::Remote`], reached over `transport`), one of this host
/// (`None`) is named as it is.
pub(super) fn region_at(endpoint: Option<&str>, region: Region, transport: Transport) -> Region {
    match endpoint {
        Some(endpoint) => Region::Remote {
            endpoint: endpoint.to_owned(),
            region: Box::new(region),
            transport,
        },
        None => region,
    }
}

/// Where one cell of a rank lies: its storage and the cell's first byte.
struct Cell {
    key: storage::Key,
    location: storage::Location,
    offset: u64,
}

/// Runs of one rank indexed by field name and sorted by starting unit so multi-thousand-segment
/// lookups resolve in O(log segments) instead of scanning every run per page.
pub(super) struct RunIndex<'a> {
    by_field: HashMap<&'a str, Vec<&'a UnitRun>>,
}

impl<'a> RunIndex<'a> {
    pub(super) fn new(runs: &'a [UnitRun]) -> Self {
        let mut by_field: HashMap<&'a str, Vec<&'a UnitRun>> = HashMap::new();
        for run in runs {
            by_field.entry(run.field.as_str()).or_default().push(run);
        }
        for field_runs in by_field.values_mut() {
            field_runs.sort_unstable_by_key(|run| run.first);
        }
        Self { by_field }
    }

    pub(super) fn fields(&self) -> Vec<&'a str> {
        let mut fields: Vec<&'a str> = self.by_field.keys().copied().collect();
        fields.sort_unstable();
        fields
    }

    /// The bytes one unit of `field` holds, as its first run states them; `None` for a field
    /// no run holds.
    pub(super) fn unit_bytes(&self, field: &str) -> Option<u64> {
        self.by_field.get(field)?.first().map(|run| run.bytes)
    }

    pub(super) fn find(&self, field: &str, unit: u32) -> Option<&'a UnitRun> {
        let runs = self.by_field.get(field)?;
        let pos = runs.partition_point(|run| run.first <= unit);
        let run = runs.get(pos.checked_sub(1)?)?;
        (unit < run.first + run.count).then_some(*run)
    }

    /// Where byte `byte` of a rank's part of a region lies in `field`: the storage and the byte's
    /// offset in it, and the bytes left of its run from there, which lie one after another in
    /// that storage (consecutive units of a run are consecutive bytes of its storage).
    pub(super) fn byte_at(&self, field: &str, byte: u64) -> Result<((Region, u64), u64), String> {
        let unit_bytes = self
            .unit_bytes(field)
            .filter(|bytes| *bytes > 0)
            .ok_or_else(|| format!("no run of the rank holds {field}"))?;
        let unit = u32::try_from(byte / unit_bytes)
            .map_err(|_| format!("byte {byte} lies past every unit of the rank"))?;
        let run = self
            .find(field, unit)
            .ok_or_else(|| format!("unit {unit}'s {field} lies in no run of its rank"))?;
        let within = byte % unit_bytes;
        let storage = Region::Tensor {
            key: run.key,
            at: Some(run.location),
        };
        let offset = run.offset + u64::from(unit - run.first) * run.bytes + within;
        let left = u64::from(run.first + run.count - unit) * run.bytes - within;
        Ok(((storage, offset), left))
    }
}

/// The cell of `field` of unit `unit` in `runs`, which hold `bytes` bytes a cell.
fn cell(runs: &RunIndex<'_>, field: &str, unit: u32, bytes: u64) -> Result<Cell, String> {
    let run = runs
        .find(field, unit)
        .ok_or_else(|| format!("unit {unit}'s {field} lies in no run of its rank"))?;
    if run.bytes != bytes {
        return Err(format!(
            "{field} holds {} bytes a unit, where its layout states {bytes}",
            run.bytes
        ));
    }
    Ok(Cell {
        key: run.key,
        location: run.location,
        offset: run.offset + u64::from(unit - run.first) * run.bytes,
    })
}

/// A class's page layout on a rank; `None` for a rank that states no layout or none of the
/// class.
fn class_of(rank: &Rank, class: u8) -> Option<&PageLayout> {
    rank.layout
        .as_ref()?
        .classes
        .iter()
        .find(|page| page.class == class)
}

/// The columns a rank lays its units' layers out in: one for a rank that states no layout.
fn columns(rank: &Rank) -> u32 {
    rank.layout.as_ref().map_or(1, |layout| layout.columns)
}

/// The bytes of one plane cell of a page.
fn plane_bytes(page: &PageLayout) -> u64 {
    u64::from(page.block_size) * u64::from(page.kv_heads) * u64::from(page.head_bytes)
}

/// Where layer `layer` lies in a page of `page` on a rank of `columns` columns: the unit of the
/// page and its column; `None` when the rank holds no such layer.
fn layer_at(page: &PageLayout, columns: u32, layer: u32) -> Option<(usize, u32)> {
    let index = page.layers.iter().position(|held| *held == layer)? as u32;
    Some(((index / columns.max(1)) as usize, index % columns.max(1)))
}

/// The spans that copy `pages` from the lender's ranks `source` into the borrower's ranks
/// `destination`, by part, each end of another host reached over `transport`.
///
/// # Errors
///
/// When the two layouts do not hold one content (another page size, head size, head count, a
/// layer or an FP8 representation only one side has), a destination head no source rank
/// holds, an FP8 destination cell whose heads two source cells hold, or a unit no run holds.
pub(super) fn spans(
    source: &BTreeMap<u32, Rank>,
    destination: &BTreeMap<u32, Rank>,
    pages: &[Page],
    transport: Transport,
) -> Result<Vec<Span>, String> {
    let source_runs: BTreeMap<u32, RunIndex<'_>> = source
        .iter()
        .map(|(&part, rank)| (part, RunIndex::new(&rank.runs)))
        .collect();
    let indexed_source = IndexedSource {
        ranks: source,
        runs: &source_runs,
    };
    let mut placed = Vec::new();
    let classes: std::collections::BTreeSet<u8> = pages.iter().map(|page| page.class).collect();
    for (part, to) in destination {
        let to_runs = RunIndex::new(&to.runs);
        let target = IndexedTarget {
            part: *part,
            rank: to,
            runs: &to_runs,
        };
        for &class in &classes {
            let wanted = class_of(to, class)
                .ok_or_else(|| format!("rank {part} lays out no page of class {class}"))?;
            for &layer in &wanted.layers {
                for (plane, values) in planes::VALUES.iter().enumerate() {
                    // Each page's cell takes the same sequence of spans, which are laid out
                    // span by span over the pages so that consecutive units' spans meet.
                    let mut cells = Vec::new();
                    for page in pages.iter().filter(|page| page.class == class) {
                        let mut copies = Vec::new();
                        copy_cell(
                            &indexed_source,
                            &target,
                            (class, layer, plane, values),
                            page,
                            transport,
                            &mut copies,
                        )?;
                        cells.push(copies);
                    }
                    let each = cells.first().map_or(0, Vec::len);
                    for index in 0..each {
                        placed.extend(cells.iter().filter_map(|copies| copies.get(index)).cloned());
                    }
                }
            }
        }
    }
    Ok(merge(placed))
}

/// A lender's ranks paired with their pre-built [`RunIndex`]es.
struct IndexedSource<'a> {
    ranks: &'a BTreeMap<u32, Rank>,
    runs: &'a BTreeMap<u32, RunIndex<'a>>,
}

/// One destination rank paired with its pre-built [`RunIndex`].
struct IndexedTarget<'a> {
    part: u32,
    rank: &'a Rank,
    runs: &'a RunIndex<'a>,
}

/// The spans of one cell of one destination rank: layer `layer`'s plane `plane` (keys or
/// values, whose storage is `values`) of `page`, and the cell's flag, scale and index keys.
fn copy_cell(
    source: &IndexedSource<'_>,
    target: &IndexedTarget<'_>,
    (class, layer, plane, values): (u8, u32, usize, &str),
    page: &Page,
    transport: Transport,
    placed: &mut Vec<Span>,
) -> Result<(), String> {
    let (source, source_runs) = (source.ranks, source.runs);
    let (part, to, to_runs) = (target.part, target.rank, target.runs);
    let wanted =
        class_of(to, class).ok_or_else(|| format!("rank {part} holds no class {class}"))?;
    let (unit, column) = layer_at(wanted, columns(to), layer)
        .ok_or_else(|| format!("rank {part} holds no layer {layer}"))?;
    let destination_unit = *page
        .destination
        .get(unit)
        .ok_or_else(|| format!("the destination page holds no unit {unit}"))?;
    let destination_bytes = plane_bytes(wanted);
    let row = u64::from(wanted.kv_heads) * u64::from(wanted.head_bytes);

    // The source ranks that hold the layer, each with its page layout and where the layer lies.
    let holders: Vec<(u32, &Rank, &RunIndex<'_>, &PageLayout, u32, u32)> = source
        .iter()
        .filter_map(|(held, rank)| {
            let layout = class_of(rank, class)?;
            let (unit, column) = layer_at(layout, columns(rank), layer)?;
            let source_unit = *page.source.get(unit)?;
            let runs = source_runs.get(held)?;
            Some((*held, rank, runs, layout, source_unit, column))
        })
        .collect();
    let holder = |head: u32| {
        holders.iter().find(|(_, _, _, layout, ..)| {
            layout.kv_head_offset <= head && head < layout.kv_head_offset + layout.kv_heads
        })
    };
    for (_, _, _, layout, ..) in &holders {
        let same = layout.block_size == wanted.block_size
            && layout.head_bytes == wanted.head_bytes
            && layout.total_kv_heads == wanted.total_kv_heads
            && layout.quantized == wanted.quantized;
        if !same {
            return Err(format!(
                "the replicas hold class {class} in other representations: pages of {} and {} \
                 tokens, heads of {} and {} bytes, {} and {} heads, FP8 {} and {}",
                layout.block_size,
                wanted.block_size,
                layout.head_bytes,
                wanted.head_bytes,
                layout.total_kv_heads,
                wanted.total_kv_heads,
                layout.quantized,
                wanted.quantized
            ));
        }
    }

    let destination_field = planes::field(values, column);
    let destination_cell = cell(
        to_runs,
        &destination_field,
        destination_unit,
        destination_bytes,
    )?;
    let end = wanted.kv_head_offset + wanted.kv_heads;
    let mut head = wanted.kv_head_offset;
    while head < end {
        let (_, from, from_runs, layout, source_unit, source_column) = holder(head)
            .ok_or_else(|| format!("no rank of the lender holds head {head} of layer {layer}"))?;
        let last = end.min(layout.kv_head_offset + layout.kv_heads);
        let heads = u64::from(last - head);
        let source_row = u64::from(layout.kv_heads) * u64::from(layout.head_bytes);
        let source_field = planes::field(values, *source_column);
        let source_cell = cell(from_runs, &source_field, *source_unit, plane_bytes(layout))?;
        let whole = heads == u64::from(layout.kv_heads) && heads == u64::from(wanted.kv_heads);
        let source_offset = source_cell.offset
            + u64::from(head - layout.kv_head_offset) * u64::from(layout.head_bytes);
        let destination_offset = destination_cell.offset
            + u64::from(head - wanted.kv_head_offset) * u64::from(wanted.head_bytes);
        let span = if whole {
            Span {
                source: tensor(&source_cell),
                source_offset,
                destination: tensor(&destination_cell),
                destination_offset,
                bytes: destination_bytes,
                rows: 1,
                source_pitch: 0,
                destination_pitch: 0,
            }
        } else {
            Span {
                source: tensor(&source_cell),
                source_offset,
                destination: tensor(&destination_cell),
                destination_offset,
                bytes: heads * u64::from(wanted.head_bytes),
                rows: u64::from(wanted.block_size),
                source_pitch: source_row,
                destination_pitch: row,
            }
        };
        placed.push(Span {
            source: region_at(from.endpoint.as_deref(), span.source, transport),
            destination: region_at(to.endpoint.as_deref(), span.destination, transport),
            ..span
        });
        head = last;
    }

    // The cell's flag, scale and index keys come from the rank that holds its first head.
    let (_, from, from_runs, layout, source_unit, source_column) = holder(wanted.kv_head_offset)
        .ok_or_else(|| format!("no rank of the lender holds layer {layer}"))?;
    let mut whole_cell = |name: &str, bytes: u64, source_bytes: u64| -> Result<(), String> {
        let source_cell = cell(
            from_runs,
            &planes::field(name, *source_column),
            *source_unit,
            source_bytes,
        )?;
        let destination_cell = cell(
            to_runs,
            &planes::field(name, column),
            destination_unit,
            bytes,
        )?;
        placed.push(Span {
            source: region_at(from.endpoint.as_deref(), tensor(&source_cell), transport),
            source_offset: source_cell.offset,
            destination: region_at(to.endpoint.as_deref(), tensor(&destination_cell), transport),
            destination_offset: destination_cell.offset,
            bytes,
            rows: 1,
            source_pitch: 0,
            destination_pitch: 0,
        });
        Ok(())
    };
    whole_cell(planes::FLAGS[plane], 1, 1)?;
    if wanted.quantized {
        let inside = layout.kv_head_offset <= wanted.kv_head_offset
            && end <= layout.kv_head_offset + layout.kv_heads;
        if !inside {
            return Err(format!(
                "the FP8 cell of layer {layer} on rank {part} holds heads of two cells of the \
                 lender, whose scales differ"
            ));
        }
        whole_cell(planes::SCALES[plane], 4, 4)?;
    }
    // The index keys are one per cell, not per plane: copied with the keys' plane.
    if plane == 0 && wanted.index_bytes > 0 {
        if layout.index_bytes != wanted.index_bytes {
            return Err(format!(
                "the replicas keep {} and {} bytes of index keys a page of layer {layer}",
                layout.index_bytes, wanted.index_bytes
            ));
        }
        whole_cell(planes::INDEX_KEYS, wanted.index_bytes, layout.index_bytes)?;
    }
    Ok(())
}

/// A cell's storage as a span names it.
fn tensor(cell: &Cell) -> Region {
    Region::Tensor {
        key: cell.key,
        at: Some(cell.location),
    }
}

/// `placed` with each span that continues the one before it joined to it: the same storages
/// and hosts, the next rows at the same pitches, or the next bytes of a plain copy.
pub(super) fn merge(placed: Vec<Span>) -> Vec<Span> {
    let mut merged: Vec<Span> = Vec::with_capacity(placed.len());
    for next in placed {
        if let Some(span) = merged.last_mut()
            && span.source == next.source
            && span.destination == next.destination
        {
            let following = &next;
            let plain = span.rows == 1 && following.rows == 1 && span.source_pitch == 0;
            if plain
                && following.source_pitch == 0
                && following.source_offset == span.source_offset + span.bytes
                && following.destination_offset == span.destination_offset + span.bytes
            {
                span.bytes += following.bytes;
                continue;
            }
            let pitched = span.source_pitch > 0
                && span.bytes == following.bytes
                && span.source_pitch == following.source_pitch
                && span.destination_pitch == following.destination_pitch;
            if pitched
                && following.source_offset == span.source_offset + span.rows * span.source_pitch
                && following.destination_offset
                    == span.destination_offset + span.rows * span.destination_pitch
            {
                span.rows += following.rows;
                continue;
            }
        }
        merged.push(next);
    }
    merged
}

/// Converts one pool page of `deployment` into a `(region, first_unit, unit_count)` run using
/// `part_bytes`, failing if the region is unknown or the page does not cover whole units.
pub(super) fn units(
    part_bytes: &BTreeMap<(String, String), u64>,
    deployment: &str,
    page: &NamedPage,
) -> Result<NamedRun, String> {
    let (region, offset, bytes) = page;
    let part = *part_bytes
        .get(&(deployment.to_owned(), region.clone()))
        .ok_or_else(|| format!("no session of {deployment} stated a region {region}"))?;
    let whole = part > 0 && offset % part == 0 && bytes % part == 0;
    let first = u32::try_from(offset / part.max(1)).ok();
    let count = u32::try_from(bytes / part.max(1)).ok();
    match (whole, first, count) {
        (true, Some(first), Some(count)) => Ok((region.clone(), first, count)),
        _ => Err(format!(
            "the page of {region} at byte {offset} of {bytes} bytes covers no whole units of \
             {part} bytes, which its ranks place"
        )),
    }
}

/// Converts `pages` of `deployment` into unit runs, in order ([`units`]).
pub(super) fn runs(
    part_bytes: &BTreeMap<(String, String), u64>,
    deployment: &str,
    pages: &[NamedPage],
) -> Result<Vec<NamedRun>, String> {
    pages
        .iter()
        .map(|page| units(part_bytes, deployment, page))
        .collect()
}

/// The ranks of a deployment's memory that placed a region's units, by rank index.
pub(super) fn ranks<'a>(
    places: &'a BTreeMap<Place, Rank>,
    deployment: &str,
    region: &str,
    memory: &str,
) -> BTreeMap<u32, &'a Rank> {
    places
        .iter()
        .filter(|((of, name, at, _), _)| of == deployment && name == region && at == memory)
        .map(|((_, _, _, rank), placed)| (*rank, placed))
        .collect()
}

/// The tensor byte ranges, on this host, of `pages` of `deployment`'s regions in `memories`
/// (every memory that maps a region when `memories` is empty): per local rank of each, every
/// field's bytes of the units the page covers, as `(tensor key, location, first byte, end)`.
pub(super) fn run_bytes(
    part_bytes: &BTreeMap<(String, String), u64>,
    places: &BTreeMap<Place, Rank>,
    deployment: &str,
    memories: &[String],
    pages: &[NamedPage],
) -> Vec<(Key, storage::Location, u64, u64)> {
    let Ok(runs) = runs(part_bytes, deployment, pages) else {
        return page_bytes(places, deployment, memories, pages);
    };
    let mut bytes = Vec::new();
    for ((of, region, memory, _), rank) in places {
        if of != deployment
            || rank.endpoint.is_some()
            || !(memories.is_empty() || memories.iter().any(|named| named == memory))
        {
            continue;
        }
        for (named, first, count) in &runs {
            if named != region {
                continue;
            }
            let end = first.saturating_add(*count);
            for run in &rank.runs {
                let (from, to) = (
                    (*first).max(run.first),
                    end.min(run.first.saturating_add(run.count)),
                );
                if from >= to {
                    continue;
                }
                let start = run.offset + u64::from(from - run.first) * run.bytes;
                let stop = start + u64::from(to - from) * run.bytes;
                bytes.push((run.key, run.location, start, stop));
            }
        }
    }
    bytes
}

/// [`run_bytes`] for pages that lie inside units (an arena region's): per local rank that maps
/// each page's region in `memories`, the page's bytes in the rank's sole field of the region.
fn page_bytes(
    places: &BTreeMap<Place, Rank>,
    deployment: &str,
    memories: &[String],
    pages: &[NamedPage],
) -> Vec<(Key, storage::Location, u64, u64)> {
    let mut bytes = Vec::new();
    for ((of, region, memory, _), rank) in places {
        if of != deployment
            || rank.endpoint.is_some()
            || !(memories.is_empty() || memories.iter().any(|named| named == memory))
        {
            continue;
        }
        let Some(field) = rank.runs.first().map(|run| run.field.as_str()) else {
            continue;
        };
        if rank.runs.iter().any(|run| run.field != field) {
            continue;
        }
        let indexed = RunIndex::new(&rank.runs);
        let Some(unit_bytes) = indexed.unit_bytes(field).filter(|bytes| *bytes > 0) else {
            continue;
        };
        for (named, offset, length) in pages {
            if named != region {
                continue;
            }
            let mut done = 0;
            while done < *length {
                let byte = offset + done;
                let within = byte % unit_bytes;
                let Some((unit, run)) = u32::try_from(byte / unit_bytes)
                    .ok()
                    .and_then(|unit| indexed.find(field, unit).map(|run| (unit, run)))
                else {
                    break;
                };
                let stretch = (length - done).min(run.bytes - within);
                let start = run.offset + u64::from(unit - run.first) * run.bytes + within;
                bytes.push((run.key, run.location, start, start + stretch));
                done += stretch;
            }
        }
    }
    bytes
}

/// Builds transfer spans across local and remote Transfer Servers for a pool task's block copies.
pub(super) fn transfer_blocks(
    part_bytes: &BTreeMap<(String, String), u64>,
    places: &BTreeMap<Place, Rank>,
    deployment: &str,
    copies: &[polling::Copy],
) -> Result<PlannedTransfers, String> {
    let mut tasks: PlannedTransfers = BTreeMap::new();
    for polling::Copy {
        reads,
        writes,
        from: (from, _),
        to: (to, _),
        ..
    } in copies
    {
        let Some(to) = to.first() else {
            // The slot row: memory of the ranks' own processes.
            continue;
        };
        let (reads, writes) = (
            runs(part_bytes, deployment, reads)?,
            runs(part_bytes, deployment, writes)?,
        );
        for write in &writes {
            let (region, first, count) = write;
            let read = match (reads.iter().find(|read| *read == write), reads.as_slice()) {
                (Some(read), _) | (None, [read]) => read,
                _ => return Err(format!("no run the copy reads fills {region}'s")),
            };
            let (source_region, source_first, source_count) = read;
            if source_count != count {
                return Err(format!(
                    "{count} units of {region} would hold {source_count} of {source_region}"
                ));
            }

            // The content is read from a memory that holds it and whose
            // ranks placed the region's units.
            let destinations = ranks(places, deployment, region, to);
            let source = from
                .iter()
                .map(|memory| (memory, ranks(places, deployment, source_region, memory)))
                .find(|(_, sources)| !sources.is_empty());
            let Some((from, sources)) = source else {
                if destinations.is_empty() && read == write {
                    continue;
                }
                return Err(format!(
                    "no rank of a memory that holds {source_region}'s units placed them"
                ));
            };
            if destinations.is_empty() {
                return Err(format!("no rank of {to} placed the units of {region}"));
            }
            for (rank, destination) in destinations {
                let source = sources.get(&rank).ok_or_else(|| {
                    format!("rank {rank} of {from} placed no unit of {source_region}")
                })?;
                let (source_at, at) = (&source.endpoint, &destination.endpoint);
                let firsts = (*source_first, *first);
                for mut span in unit_spans(&source.runs, &destination.runs, firsts, *count)? {
                    let here = match (source_at, at) {
                        (source_at, at) if source_at == at => Here::Neither,
                        // A media deployment's products cross hosts over NIXL.
                        (Some(endpoint), _) => {
                            span.source = Region::Remote {
                                endpoint: endpoint.clone(),
                                region: Box::new(span.source),
                                transport: Transport::Nixl,
                            };
                            Here::Neither
                        }
                        (None, _) => Here::Source(Transport::Nixl),
                    };
                    tasks.entry(at.clone()).or_default().push((span, here));
                }
            }
        }
    }
    Ok(tasks)
}

/// The key of unit `unit` of a block of `key` in the remote store: the
/// block's key for its first unit, and a key derived from it for each other
/// one, so that every unit is one object of the store.
pub(super) fn unit_key(key: &Key, unit: u32) -> Key {
    if unit == 0 {
        return *key;
    }
    let mut digest = storage::key::Digest::new(b"hlse block unit");
    digest.bytes(&key.0);
    digest.number(u64::from(unit));
    digest.key()
}

/// What a part of a host region is to the connector: a pool of pages of one
/// unit's bytes of the part each, whose layout is the region's name, so
/// that a region of one name on every host stores its blocks under the same
/// objects.
pub(super) fn part_shape(region: &str, rank: u32, bytes: u64) -> PageShape {
    let mut layout = storage::key::Digest::new(b"hlse host region");
    layout.text(region);
    PageShape {
        layout: layout.key(),
        kv_head_offset: rank,
        kv_head_count: 1,
        page_bytes: bytes,
    }
}

/// Spans that copy `count` units from the runs of one memory (`from`),
/// from unit `firsts.0` on, into the runs of another (`to`), from unit
/// `firsts.1` on: per field the destination holds, one span per stretch of
/// units one run of each holds.
pub(super) fn unit_spans(
    from: &[UnitRun],
    to: &[UnitRun],
    firsts: (u32, u32),
    count: u32,
) -> Result<Vec<Span>, String> {
    let from = RunIndex::new(from);
    let to = RunIndex::new(to);
    spans_indexed(&from, &to, firsts, count)
}

/// [`unit_spans`] over pre-indexed runs so callers copying many unit pairs across segmented ranks
/// resolve each stretch in O(log segments) instead of rescanning every run per unit.
pub(super) fn spans_indexed(
    from: &RunIndex<'_>,
    to: &RunIndex<'_>,
    (source_first, first): (u32, u32),
    count: u32,
) -> Result<Vec<Span>, String> {
    let fields = to.fields();
    let mut spans = Vec::new();
    for field in fields {
        let mut done = 0;
        while done < count {
            let (read, unit) = (source_first + done, first + done);
            let (Some(source), Some(destination)) = (from.find(field, read), to.find(field, unit))
            else {
                return Err(format!(
                    "unit {read}'s {field}, or unit {unit}'s it fills, lies in no run of its rank"
                ));
            };
            if source.bytes != destination.bytes {
                return Err(format!(
                    "the ranks hold {field} at {} and {} bytes a unit",
                    source.bytes, destination.bytes
                ));
            }
            let stretch = (count - done)
                .min(source.first + source.count - read)
                .min(destination.first + destination.count - unit);
            spans.push(Span {
                source: Region::Tensor {
                    key: source.key,
                    at: Some(source.location),
                },
                source_offset: source.offset + u64::from(read - source.first) * source.bytes,
                destination: Region::Tensor {
                    key: destination.key,
                    at: Some(destination.location),
                },
                destination_offset: destination.offset
                    + u64::from(unit - destination.first) * destination.bytes,
                bytes: u64::from(stretch) * source.bytes,
                rows: 1,
                source_pitch: 0,
                destination_pitch: 0,
            });
            done += stretch;
        }
    }
    Ok(spans)
}

/// Keeps of the parts `hosts` states one of each part index, this host's
/// where it holds one: the parts a read of a copy all of them hold takes.
pub(super) fn one_of_each(hosts: &mut Vec<PartHost>) {
    hosts.sort_by_key(|(part, at, _)| (*part, at.is_some()));
    hosts.dedup_by_key(|(part, ..)| *part);
}

#[cfg(test)]
mod tests {
    use super::*;
    use storage::{Key, Location};

    /// The demonstration's shapes: four key/value
    /// heads a layer, two layers here, a head of 128 BF16 elements, pages of 64 tokens.
    const HEADS: u32 = 4;
    const LAYERS: u32 = 2;
    const HEAD_BYTES: u32 = 256;
    const BLOCK: u32 = 64;
    /// The units of each rank's region: unit 0 is padding.
    const UNITS: u32 = 8;

    /// The heads a rank of a group of `ranks` holds: a share of the heads, or one head held by
    /// several ranks when the group has more ranks than heads.
    fn heads(rank: u32, ranks: u32) -> (u32, u32) {
        if ranks <= HEADS {
            let each = HEADS / ranks;
            (rank * each, each)
        } else {
            (rank / (ranks / HEADS), 1)
        }
    }

    fn layout(rank: u32, ranks: u32, quantized: bool) -> UnitLayout {
        let (offset, count) = heads(rank, ranks);
        UnitLayout {
            columns: LAYERS,
            classes: vec![PageLayout {
                class: 0,
                block_size: BLOCK,
                layers: (0..LAYERS).collect(),
                kv_heads: count,
                kv_head_offset: offset,
                total_kv_heads: HEADS,
                head_bytes: HEAD_BYTES,
                quantized,
                index_bytes: 0,
            }],
            arena: Vec::new(),
        }
    }

    /// One storage per field of a rank, keyed by the rank's side and part, `[columns, units,
    /// cell]`.
    fn runs(side: u8, rank: u32, ranks: u32, quantized: bool) -> Vec<UnitRun> {
        let (_, count) = heads(rank, ranks);
        let plane = u64::from(BLOCK * count * HEAD_BYTES);
        let mut fields: Vec<(&str, u64)> = vec![
            (planes::VALUES[0], plane),
            (planes::VALUES[1], plane),
            (planes::FLAGS[0], 1),
            (planes::FLAGS[1], 1),
        ];
        if quantized {
            fields.extend([(planes::SCALES[0], 4), (planes::SCALES[1], 4)]);
        }
        let mut runs = Vec::new();
        for (index, (name, bytes)) in fields.into_iter().enumerate() {
            for column in 0..LAYERS {
                runs.push(UnitRun {
                    field: planes::field(name, column),
                    key: key(side, rank, index as u8),
                    location: Location::Host { numa_node: None },
                    first: 0,
                    count: UNITS,
                    offset: u64::from(column) * u64::from(UNITS) * bytes,
                    bytes,
                });
            }
        }
        runs
    }

    fn key(side: u8, rank: u32, field: u8) -> Key {
        let mut key = [0; 32];
        key[0] = side;
        key[1] = rank as u8;
        key[2] = field;
        Key(key)
    }

    /// The bytes of every storage of a side, by key.
    type Memory = BTreeMap<Key, Vec<u8>>;

    fn storages(side: u8, ranks: u32, quantized: bool) -> Memory {
        let mut memory = Memory::new();
        for rank in 0..ranks {
            for run in runs(side, rank, ranks, quantized) {
                let end = (run.offset + u64::from(run.count) * run.bytes) as usize;
                let storage = memory.entry(run.key).or_default();
                storage.resize(storage.len().max(end), 0);
            }
        }
        memory
    }

    /// The byte of head `head`, token `token`, element byte `byte` of layer `layer`'s plane
    /// `plane` of page `page`: the logical content every layout holds a part of.
    fn content(page: u32, layer: u32, plane: u32, token: u32, head: u32, byte: u32) -> u8 {
        (page * 131 + layer * 31 + plane * 17 + token * 7 + head * 5 + byte) as u8
    }

    /// Writes `pages` (each a unit of the side) as a group of `ranks` lays them out.
    fn write(memory: &mut Memory, side: u8, ranks: u32, pages: &[u32], quantized: bool) {
        for rank in 0..ranks {
            let (offset, count) = heads(rank, ranks);
            let held = runs(side, rank, ranks, quantized);
            let indexed = RunIndex::new(&held);
            for (page, unit) in pages.iter().enumerate() {
                for layer in 0..LAYERS {
                    for plane in 0..2 {
                        let field = planes::field(planes::VALUES[plane], layer);
                        let bytes = u64::from(BLOCK * count * HEAD_BYTES);
                        let at = cell(&indexed, &field, *unit, bytes).unwrap();
                        let storage = memory.get_mut(&at.key).unwrap();
                        for token in 0..BLOCK {
                            for local in 0..count {
                                for byte in 0..HEAD_BYTES {
                                    let index = at.offset as usize
                                        + ((token * count + local) * HEAD_BYTES + byte) as usize;
                                    storage[index] = content(
                                        page as u32,
                                        layer,
                                        plane as u32,
                                        token,
                                        offset + local,
                                        byte,
                                    );
                                }
                            }
                        }
                        let flag = planes::field(planes::FLAGS[plane], layer);
                        let at = cell(&indexed, &flag, *unit, 1).unwrap();
                        memory.get_mut(&at.key).unwrap()[at.offset as usize] = 1;
                        if quantized {
                            let scale = planes::field(planes::SCALES[plane], layer);
                            let at = cell(&indexed, &scale, *unit, 4).unwrap();
                            let storage = memory.get_mut(&at.key).unwrap();
                            storage[at.offset as usize] = 9 + page as u8;
                        }
                    }
                }
            }
        }
    }

    /// Runs `spans` as the Transfer Server runs them: row by row at the pitches.
    fn run(spans: &[Span], from: &Memory, into: &mut Memory) {
        // A region of another host is that host's tensor.
        let tensor = |region: &Region| match region {
            Region::Remote { region, .. } => region.as_ref().clone(),
            region => region.clone(),
        };
        for span in spans {
            let (Region::Tensor { key: source, .. }, Region::Tensor { key: target, .. }) =
                (tensor(&span.source), tensor(&span.destination))
            else {
                panic!("a handoff's span names tensors");
            };
            for row in 0..span.rows {
                let start = (span.source_offset + row * span.source_pitch) as usize;
                let bytes = from[&source][start..start + span.bytes as usize].to_vec();
                let at = (span.destination_offset + row * span.destination_pitch) as usize;
                into.get_mut(&target).unwrap()[at..at + bytes.len()].copy_from_slice(&bytes);
            }
        }
    }

    fn side(
        endpoint: Option<&str>,
        runs: &[Vec<UnitRun>],
        layouts: &[UnitLayout],
    ) -> BTreeMap<u32, Rank> {
        (0..runs.len() as u32)
            .map(|part| {
                let index = part as usize;
                (
                    part,
                    Rank {
                        endpoint: endpoint.map(str::to_owned),
                        runs: runs[index].clone(),
                        layout: Some(layouts[index].clone()),
                    },
                )
            })
            .collect()
    }

    /// Lends three pages laid out by `from` ranks into the units a group of `to` ranks
    /// allocated, and compares what the copies wrote with the same pages written directly in
    /// the destination's layout. Returns the spans.
    fn transfer(from: u32, to: u32, quantized: bool) -> Vec<Span> {
        let (source_pages, destination_pages) = ([2, 3, 6], [4, 5, 1]);
        let mut lent = storages(1, from, quantized);
        write(&mut lent, 1, from, &source_pages, quantized);

        let source_runs: Vec<_> = (0..from)
            .map(|rank| runs(1, rank, from, quantized))
            .collect();
        let source_layouts: Vec<_> = (0..from)
            .map(|rank| layout(rank, from, quantized))
            .collect();
        let destination_runs: Vec<_> = (0..to).map(|rank| runs(2, rank, to, quantized)).collect();
        let destination_layouts: Vec<_> = (0..to).map(|rank| layout(rank, to, quantized)).collect();
        let pages: Vec<Page> = source_pages
            .iter()
            .zip(destination_pages)
            .map(|(source, destination)| Page {
                class: 0,
                source: vec![*source],
                destination: vec![destination],
            })
            .collect();
        let placed = spans(
            &side(Some("lender:1"), &source_runs, &source_layouts),
            &side(None, &destination_runs, &destination_layouts),
            &pages,
            Transport::Nixl,
        )
        .unwrap();

        let mut imported = storages(2, to, quantized);
        run(&placed, &lent, &mut imported);
        let mut expected = storages(2, to, quantized);
        write(&mut expected, 2, to, &destination_pages, quantized);
        assert_eq!(
            imported, expected,
            "prefill tp={from} into decode tp={to}: the copies write the destination's layout"
        );
        placed
    }

    /// The demonstration's four pairs of layouts: each destination rank ends up with the pages
    /// as its own layout writes them, heads gathered from several source ranks (2 into 4: half
    /// of one source cell), merged into one destination cell (4 into 1), repeated over the
    /// ranks that hold one head (1 into 8), and every combination of them.
    #[test]
    fn a_handoff_reshards_each_page_s_heads_between_two_tensor_parallel_layouts() {
        for (from, to) in [(2, 4), (4, 1), (1, 8), (8, 2), (2, 2)] {
            let placed = transfer(from, to, false);
            assert!(placed.iter().all(|span| matches!(
                &span.source,
                Region::Remote { endpoint, .. } if endpoint == "lender:1"
            )));
            assert!(
                placed
                    .iter()
                    .all(|span| matches!(span.destination, Region::Tensor { .. }))
            );
        }
    }

    /// Between two equal layouts every cell is one plain copy, and the copies of consecutive
    /// units join: pages 2 and 3 of the source land in units 4 and 5, one span per field and
    /// column for them, beside the third page's own.
    #[test]
    fn equal_layouts_copy_whole_cells_and_join_consecutive_units() {
        let placed = transfer(2, 2, false);
        assert!(placed.iter().all(|span| span.rows == 1));
        let planes = placed
            .iter()
            .filter(|span| span.bytes >= u64::from(BLOCK * HEAD_BYTES));
        // Per rank, layer and plane: the two joined pages and the third.
        assert_eq!(planes.count(), 2 * LAYERS as usize * 2 * 2);
    }

    /// An FP8 page's scale states its cell's every head: a destination cell whose heads one
    /// source cell holds takes its scale, one whose heads two source cells hold is refused.
    #[test]
    fn an_fp8_cell_takes_its_scale_from_the_one_source_cell_holding_its_heads() {
        transfer(1, 4, true);
        transfer(2, 4, true);
        let source_runs: Vec<_> = (0..4).map(|rank| runs(1, rank, 4, true)).collect();
        let source_layouts: Vec<_> = (0..4).map(|rank| layout(rank, 4, true)).collect();
        let destination_runs = vec![runs(2, 0, 1, true)];
        let destination_layouts = vec![layout(0, 1, true)];
        let page = Page {
            class: 0,
            source: vec![1],
            destination: vec![1],
        };
        let refused = spans(
            &side(None, &source_runs, &source_layouts),
            &side(None, &destination_runs, &destination_layouts),
            &[page],
            Transport::Nixl,
        );
        assert!(refused.unwrap_err().contains("scales differ"));
    }

    /// Pages of other sizes hold other tokens: no copy between them is made.
    #[test]
    fn layouts_of_other_page_sizes_are_refused() {
        let source_runs = vec![runs(1, 0, 1, false)];
        let mut other = layout(0, 1, false);
        other.classes[0].block_size = 32;
        let source_layouts = vec![other];
        let destination_runs = vec![runs(2, 0, 1, false)];
        let destination_layouts = vec![layout(0, 1, false)];
        let page = Page {
            class: 0,
            source: vec![1],
            destination: vec![1],
        };
        let refused = spans(
            &side(None, &source_runs, &source_layouts),
            &side(None, &destination_runs, &destination_layouts),
            &[page],
            Transport::Nixl,
        );
        assert!(refused.unwrap_err().contains("other representations"));
    }
}
