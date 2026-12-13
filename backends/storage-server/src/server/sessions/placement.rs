//! Where the ranks of a replica place their units, and the copies of a pool task's blocks
//! between places of one layout.
//!
//! Each rank states its part of a region's units (`Request::Place`): the runs of storage they lie
//! in, on its host or another host's, and for a device arena how its pages lay out
//! ([`Rank::layout`], the copy manifest's statement of each class's pages,
//! `storage::protocol::UnitLayout::paged`). A byte of a rank's part lies in one run
//! ([`RunIndex::byte_at`]); a block of whole units is copied unit by unit, field by field
//! ([`unit_spans`]); a pool task's copies between the device and host tiers or another host's
//! tier name each unit's bytes on every rank ([`transfer_blocks`]). The copies of a handoff
//! between replicas of other layouts are a copy manifest's (`super::arena`).

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use hlse::kv::Transport;
use storage::protocol::{Key, PageShape, Region, Span, UnitLayout, UnitRun};

use super::hosts::Here;
use super::polling;
use crate::buffer_pool::{NamedPage, NamedRun};

/// Where a rank states the units of a region lie: its deployment, its epoch (`Some(epoch)` for
/// a device region, so two epochs sharing a region name such as dual-arena `kv_rw` keep distinct
/// placements; `None` for a host region, whose parts are shared across epochs), the region, the
/// device memory or host name, and the part (the rank's index in its group).
pub(in crate::server) type Place = (String, Option<u64>, String, String, u32);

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
    /// The host region of this host's pool whose part this rank's units are, for a lender whose
    /// blocks were swapped out to host memory: its runs then name the rank's part of that region
    /// by the key [`super::arena::host_part_key`] makes, which the copies of a handoff name as
    /// [`Region::Part`]. `None` for a rank that states its units' storage itself.
    #[serde(default)]
    pub(super) host_part: Option<String>,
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
fn runs(
    part_bytes: &BTreeMap<(String, String), u64>,
    deployment: &str,
    pages: &[NamedPage],
) -> Result<Vec<NamedRun>, String> {
    pages
        .iter()
        .map(|page| units(part_bytes, deployment, page))
        .collect()
}

/// Resolves placed ranks preferring `epoch` and falling back to the newest placed epoch when
/// `epoch` has no placements for `(deployment, region, memory)`.
fn resolve_ranks<'a>(
    places: &'a BTreeMap<Place, Arc<Rank>>,
    deployment: &str,
    epoch: u64,
    region: &str,
    memory: &str,
) -> BTreeMap<u32, &'a Arc<Rank>> {
    let own = ranks(places, deployment, Some(epoch), region, memory);
    if !own.is_empty() {
        own
    } else {
        ranks(places, deployment, None, region, memory)
    }
}

/// The ranks of a deployment's memory that placed a region's units, by rank index. When `epoch`
/// is `Some(epoch)`, matches only placements of that epoch via an O(log N + k) prefix range; when
/// `None`, falls back to the newest epoch that placed `(deployment, region, memory)`.
pub(super) fn ranks<'a>(
    places: &'a BTreeMap<Place, Arc<Rank>>,
    deployment: &str,
    epoch: Option<u64>,
    region: &str,
    memory: &str,
) -> BTreeMap<u32, &'a Arc<Rank>> {
    let target = epoch.or_else(|| {
        let start = (
            deployment.to_owned(),
            None,
            String::new(),
            String::new(),
            0u32,
        );
        places
            .range(start..)
            .take_while(|((of, ..), _)| of == deployment)
            .filter(|((_, _, name, at, _), _)| name == region && at == memory)
            .filter_map(|((_, at_epoch, ..), _)| *at_epoch)
            .max()
    });
    let Some(target) = target else {
        return BTreeMap::new();
    };
    let low = (
        deployment.to_owned(),
        Some(target),
        region.to_owned(),
        memory.to_owned(),
        0u32,
    );
    let high = (
        deployment.to_owned(),
        Some(target),
        region.to_owned(),
        memory.to_owned(),
        u32::MAX,
    );
    places
        .range(low..=high)
        .map(|((_, _, _, _, rank), placed)| (*rank, placed))
        .collect()
}

/// All placed ranks across every region of `(deployment, epoch, memory)`, returning
/// `(region, part, rank)`. Used by cross-host streaming follow so the receiver learns the
/// lender's full region/rank layout even before the first block commits.
pub(super) fn memory_ranks<'a>(
    places: &'a BTreeMap<Place, Arc<Rank>>,
    deployment: &str,
    epoch: Option<u64>,
    memory: &str,
) -> Vec<(String, u32, &'a Arc<Rank>)> {
    let target = epoch.or_else(|| {
        let start = (
            deployment.to_owned(),
            None,
            String::new(),
            String::new(),
            0u32,
        );
        places
            .range(start..)
            .take_while(|((of, ..), _)| of == deployment)
            .filter(|((_, _, _, at, _), _)| at == memory)
            .filter_map(|((_, at_epoch, ..), _)| *at_epoch)
            .max()
    });
    let Some(target) = target else {
        return Vec::new();
    };
    let start = (
        deployment.to_owned(),
        Some(target),
        String::new(),
        String::new(),
        0u32,
    );
    places
        .range(start..)
        .take_while(|((of, at_epoch, ..), _)| of == deployment && *at_epoch == Some(target))
        .filter(|((_, _, _, at, _), _)| at == memory)
        .map(|((_, _, region, _, rank), placed)| (region.clone(), *rank, placed))
        .collect()
}

/// The tensor byte ranges, on this host, of `pages` of `deployment`'s regions in `memories`
/// (every memory that maps a region when `memories` is empty): per local rank of each, every
/// field's bytes of the units the page covers, as `(tensor key, location, first byte, end)`.
pub(super) fn run_bytes(
    part_bytes: &BTreeMap<(String, String), u64>,
    places: &BTreeMap<Place, Arc<Rank>>,
    deployment: &str,
    memories: &[String],
    pages: &[NamedPage],
) -> Vec<(Key, storage::Location, u64, u64)> {
    let Ok(runs) = runs(part_bytes, deployment, pages) else {
        return page_bytes(places, deployment, memories, pages);
    };
    let mut bytes = Vec::new();
    for ((of, _, region, memory, _), rank) in places {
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
    places: &BTreeMap<Place, Arc<Rank>>,
    deployment: &str,
    memories: &[String],
    pages: &[NamedPage],
) -> Vec<(Key, storage::Location, u64, u64)> {
    let mut bytes = Vec::new();
    for ((of, _, region, memory, _), rank) in places {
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
    places: &BTreeMap<Place, Arc<Rank>>,
    deployment: &str,
    epoch: u64,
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

            // The content is read from a memory that holds it and whose ranks placed the region's
            // units: prefer the requesting session's epoch, falling back to any placed epoch for
            // cross-epoch crossings such as media `Replicate`.
            let destinations = resolve_ranks(places, deployment, epoch, region, to);
            let source = from
                .iter()
                .map(|memory| {
                    (
                        memory,
                        resolve_ranks(places, deployment, epoch, source_region, memory),
                    )
                })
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
