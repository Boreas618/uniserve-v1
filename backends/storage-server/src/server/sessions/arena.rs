//! The copies of a migration's arena pages between replicas of any two layouts, through a copy
//! manifest.
//!
//! A page of a device arena lies inside a rank's units, at any offset its allocator chose, and
//! holds parts, each one field of one layer for the block's entries. Each rank states its
//! classes' pages in the copy manifest's vocabulary (`storage::protocol::UnitLayout::paged`,
//! `storage::manifest::pages`): the parts of a page, the logical tensors each part's entries
//! hold, and where an E4M3 part's scales lie (a scale plane, one F32 per index of its
//! alignment, the part's at its page's offset shifted by the part's place in the page, over the
//! alignment). For one import, every part of every page of each side's ranks becomes one
//! storage of a copy manifest ([`Part::storage`]): an appended class's blocks are the request's
//! consecutive entries, its page table the storage's chunks; an overwritten class's every block
//! is a state of its own. The manifest between the lender's ranks and the importer's, whose
//! ranks keep their GPUs, then states the copies: heads resharded between tensor-parallel
//! layouts, entries re-paged between page sizes, an E4M3 page copied with its scale, or cut from
//! a lender's page that holds all of its entries and heads (a smaller page size, more
//! tensor-parallel ranks) with that page's scale.
//!
//! The manifest plans by what this host's Transfer Server measured of its links (a lender of
//! another host reached at the READ rate the calibration timed into each importing GPU,
//! [`storage::manifest::weights::add_remote_links`]): a region several of the lender's ranks
//! hold (heads replicated over a group larger than their count) is read from the source whose
//! links carry it soonest.
//!
//! A lender whose blocks were swapped out to a host region of this host's pool (a request a
//! cross-layout switch handed over while the device was short of memory) is read from there: each
//! of its ranks is its part of the region ([`host_rank`]), on no GPU, its pages laid out as its
//! device arena states them, since a host block holds its device pages byte for byte, followed
//! by the scale of each of its parts stored in E4M3 ([`host_scale`]). The manifest reads those
//! parts, the scales with their pages, over the host-to-GPU links the calibration measured, and
//! the Transfer Server copies them as host region parts ([`Region::Part`]).
//!
//! The import refuses what the manifest cannot bring by copies alone: a part whose encoding
//! converts between the two sides, and a region no lender's rank holds. A part converts where an
//! importer's E4M3 page would hold entries or heads of several of the lender's pages (a larger
//! page size, fewer tensor-parallel ranks), each quantized under its own scale, so that one
//! scale over them is a quantization anew, or where the two sides store it in other element
//! types; its refusal states which ([`conversion`]). A missing region is a defect of the two
//! layouts' statements, not an outcome of a running request's move: its refusal states the
//! request's missing logical region and both layouts ([`layouts`]).

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::sync::Arc;

use hlse::kv::Transport;
use storage::Location;
use storage::key::Digest;
use storage::manifest::pages::{E4M3_PAGES, Part, PartEntries, Piece};
use storage::manifest::{
    Binding, ConversionField, Encoding, Epoch, Field, Gpu, Manifest, Rank as ManifestRank, Request,
    Side as ManifestSide, Storage,
};
use storage::protocol::{
    ArenaClass, Bandwidths, Link, LinkBandwidth, LinkClass, LinkEnd, PoolKind, Region, Span,
};

use super::CopyCosts;
use super::placement::{self, Rank, RunIndex};
use crate::buffer_pool::NamedPage;

/// The entries a logical tensor of an appended class holds: a request's positions are numbered
/// by `u32`, so no field holds more entries than positions.
const ENTRIES: u64 = 1 << 32;

/// Placed ranks of one region, keyed by part index and shared via `Arc` across concurrent import
/// plans so 64-request layout switches never deep-clone rank run/layout tables on the main loop.
pub(super) type RankMap = BTreeMap<u32, Arc<Rank>>;

/// The lender's ranks by the region they place their units of. A lent block's pages name the
/// region they lie in ([`NamedPage`]), and the plan reads each block from the ranks of that
/// region: one importing block may read lent blocks of two regions, as a request's committed
/// blocks lie in one region and its tail in another, when the importer's blocks each hold more
/// positions than the lender's.
pub(super) type Lender = BTreeMap<String, RankMap>;

/// The blocks an import copies of one class: the lender's and the importer's pages of each
/// block, by the block's position in its own side's table, each block's pages in the order the
/// class numbers them. The two sides' blocks need not pair by position: each side's appended
/// blocks hold the request positions their table positions and their class's positions a block
/// state, and the plan copies by those positions, so the lent blocks are those holding the
/// positions the imported blocks hold, whatever either side's block size.
pub(super) struct Blocks<'a> {
    pub(super) class: u8,
    pub(super) lent: BTreeMap<u32, &'a [NamedPage]>,
    pub(super) imported: BTreeMap<u32, &'a [NamedPage]>,
}

/// The field a lender's rank of a host region holds its part's units in ([`host_rank`]): one
/// field, since a host block holds its device pages byte for byte and then their scales.
const HOST_FIELD: &str = "host-part";

/// The key the copy manifest of a handoff names rank `rank`'s part of host region `region` of
/// this host's pool by: a key no retained tensor has (the digest of its own tag), which the plan
/// names as [`Region::Part`] once the manifest bound its copies ([`plan`]).
pub(super) fn host_part_key(region: &str, rank: u32) -> storage::Key {
    let mut digest = Digest::new(b"hlse.handoff.host-part");
    digest.text(region);
    digest.number(u64::from(rank));
    storage::Key(digest.finish())
}

/// Rank `rank` of a lender whose blocks of `classes` lie in host region `region` of this host's
/// pool, as the copy manifest of a handoff reads it: its units are its part of the region, `units`
/// units of `part_bytes` bytes each from unit 0 (the offsets a lent block's pages name), on the
/// host, on no GPU; its pages lay out as `classes` state them, the lender's own description of
/// its device arena's pages, since a host block holds its device pages byte for byte in the order
/// the class states them, then the scales of its parts stored in E4M3 ([`host_scale`],
/// `engine::storage::pool::layout::Class::host_bytes`).
pub(super) fn host_rank(
    region: &str,
    rank: u32,
    endpoint: Option<String>,
    (units, part_bytes): (u32, u64),
    classes: Vec<ArenaClass>,
) -> Rank {
    Rank {
        endpoint,
        runs: vec![storage::protocol::UnitRun {
            field: HOST_FIELD.to_owned(),
            key: host_part_key(region, rank),
            location: Location::Host { numa_node: None },
            first: 0,
            count: units,
            offset: 0,
            bytes: part_bytes,
        }],
        layout: Some(storage::protocol::UnitLayout { paged: classes }),
        host_part: Some(region.to_owned()),
    }
}

/// The description rank `rank` states of arena class `class`; `None` for a rank that describes
/// no page of it.
pub(super) fn described(rank: &Rank, class: u8) -> Option<&ArenaClass> {
    rank.layout
        .as_ref()?
        .paged
        .iter()
        .find(|described| described.class == class)
}

/// Maximum number of per-class copy templates kept in [`TemplateCache`] before FIFO eviction.
const MAX_TEMPLATES: usize = 64;

/// One elementary 1D or 2D strided byte-copy step inside a single block's page layout, produced
/// once by running [`Manifest::compute`] on a 1-block synthetic probe.
#[derive(Clone, Debug)]
struct TemplateCopy {
    src_rank_idx: usize,
    src_page_idx: usize,
    src_rel_off: u64,
    dst_rank_idx: usize,
    dst_page_idx: usize,
    dst_rel_off: u64,
    bytes: u64,
    rows: u64,
    src_pitch: u64,
    dst_pitch: u64,
}

/// Verified per-block copy template for one arena class between a fixed `(source layout/GPUs,
/// target layout/GPUs, calibration)` pair.
#[derive(Clone, Debug)]
struct ClassTemplate {
    copies: Vec<TemplateCopy>,
    moved_per_block: u64,
    minimum_per_block: u64,
    transfer_secs_per_block: f64,
}

/// Bounded in-memory cache of verified 1-block [`ClassTemplate`]s reused across concurrent
/// migration imports sharing the same layout, GPU topology, and link calibration.
#[derive(Default)]
pub(super) struct TemplateCache {
    entries: HashMap<[u8; 32], ClassTemplate>,
    order: VecDeque<[u8; 32]>,
}

impl TemplateCache {
    pub(super) fn new() -> Self {
        Self::default()
    }

    fn get(&self, key: &[u8; 32]) -> Option<&ClassTemplate> {
        self.entries.get(key)
    }

    fn insert(&mut self, key: [u8; 32], template: ClassTemplate) -> &ClassTemplate {
        if !self.entries.contains_key(&key) {
            if self.order.len() >= MAX_TEMPLATES
                && let Some(oldest) = self.order.pop_front()
            {
                self.entries.remove(&oldest);
            }
            self.order.push_back(key);
        }
        self.entries.entry(key).or_insert(template)
    }
}

/// Pre-indexed view of one rank for fast template instantiation.
struct RankView<'a> {
    part: u32,
    field: &'a str,
    runs: RunIndex<'a>,
    gpu: Option<Gpu>,
    endpoint: Option<&'a str>,
    host_part: Option<&'a str>,
}

/// Builds the full link bandwidth table for a migration manifest, adding calibrated remote-source
/// and remote-target links beyond local `bandwidths.links`.
fn build_links(
    source: &[&RankMap],
    source_epoch: &Epoch,
    destination: &RankMap,
    target_epoch: &Epoch,
    gpus: &[Gpu],
    bandwidths: &Bandwidths,
) -> Vec<LinkBandwidth> {
    // The lender's GPUs of another host, which this host's calibration states no link from
    // until a copy timed one: they are reached at the READ rate it timed into each importing GPU.
    // The source epoch states the ranks of `source` in its order, each map's in theirs.
    let remote_sources: Vec<Gpu> = source
        .iter()
        .flat_map(|ranks| ranks.values())
        .zip(&source_epoch.ranks)
        .filter(|(rank, _)| rank.endpoint.is_some())
        .filter_map(|(_, stated)| stated.gpu)
        .collect();
    let mut links = bandwidths.links.clone();
    storage::manifest::weights::add_remote_links(
        &mut links,
        &remote_sources,
        gpus,
        &bandwidths.reads,
    );
    // Symmetrically, importing GPUs of another host (e.g. a TP4 -> TP8 expansion whose added
    // ranks live on a peer host) are connected only when a real cross-host READ bandwidth has
    // been measured into each remote destination GPU (fetched from that peer's `TransferListing`
    // before planning). Unmeasured destination GPUs receive no fabricated link.
    let remote_targets: Vec<Gpu> = destination
        .values()
        .zip(&target_epoch.ranks)
        .filter(|(rank, _)| rank.endpoint.is_some())
        .filter_map(|(_, stated)| stated.gpu)
        .collect();
    if !remote_targets.is_empty() {
        let source_gpus: Vec<Gpu> = source_epoch
            .ranks
            .iter()
            .filter_map(|stated| stated.gpu)
            .collect();
        storage::manifest::weights::add_remote_links(
            &mut links,
            &source_gpus,
            &remote_targets,
            &bandwidths.reads,
        );
    }
    // A lender's host-region ranks on another host (swapped out or transferred lends borrowed
    // across hosts) bind as `LinkEnd::Remote { endpoint, gpu: None }`. Connect each distinct
    // remote host endpoint to every target GPU that has a calibrated rate: its local H2D link
    // when the target GPU lives on that same host (executed as a local H2D copy there), or its
    // calibrated cross-host READ rate otherwise.
    let mut remote_host_endpoints: Vec<&str> = Vec::new();
    for (rank, stated) in source
        .iter()
        .flat_map(|ranks| ranks.values())
        .zip(&source_epoch.ranks)
    {
        if stated.gpu.is_none()
            && let Some(endpoint) = rank.endpoint.as_deref()
            && !remote_host_endpoints.contains(&endpoint)
        {
            remote_host_endpoints.push(endpoint);
        }
    }
    for endpoint in remote_host_endpoints {
        for (dst_rank, &destination_gpu) in destination.values().zip(gpus) {
            let source_end = LinkEnd::Remote {
                endpoint: endpoint.to_owned(),
                gpu: None,
            };
            let dest_end = LinkEnd::Device {
                gpu: destination_gpu,
            };
            let stated = links.iter().any(|measured| {
                measured.link.source == source_end && measured.link.destination == dest_end
            });
            if stated {
                continue;
            }
            let same_host = dst_rank.endpoint.as_deref() == Some(endpoint);
            let h2d = same_host
                .then(|| {
                    links
                        .iter()
                        .find(|measured| {
                            measured.link.source == LinkEnd::Host
                                && measured.link.destination == dest_end
                                && measured.bytes_per_second > 0
                        })
                        .map(|measured| measured.bytes_per_second)
                })
                .flatten();
            let rate = h2d.or_else(|| {
                bandwidths
                    .reads
                    .iter()
                    .find(|read| read.destination == dest_end && read.bytes_per_second > 0)
                    .map(|read| read.bytes_per_second)
            });
            if let Some(bytes_per_second) = rate {
                links.push(LinkBandwidth {
                    link: Link {
                        source: source_end,
                        destination: dest_end,
                    },
                    bytes_per_second,
                });
            }
        }
    }
    // Symmetrically, when a local host-region source feeds a remote target GPU (e.g. a TP8
    // import orchestrated on the lender's host targeting peer GPUs), connect `LinkEnd::Host` to
    // any remote target GPU not already covered by a stated H2D link via its calibrated READ rate.
    let has_local_host_source = source
        .iter()
        .flat_map(|ranks| ranks.values())
        .zip(&source_epoch.ranks)
        .any(|(rank, stated)| stated.gpu.is_none() && rank.endpoint.is_none());
    if has_local_host_source {
        for &destination_gpu in &remote_targets {
            let dest_end = LinkEnd::Device {
                gpu: destination_gpu,
            };
            let stated = links.iter().any(|measured| {
                measured.link.source == LinkEnd::Host && measured.link.destination == dest_end
            });
            if !stated
                && let Some(read) = bandwidths
                    .reads
                    .iter()
                    .find(|read| read.destination == dest_end && read.bytes_per_second > 0)
            {
                links.push(LinkBandwidth {
                    link: Link {
                        source: LinkEnd::Host,
                        destination: dest_end,
                    },
                    bytes_per_second: read.bytes_per_second,
                });
            }
        }
    }
    links
}

/// The copy plan of `blocks` from the lender's ranks `source`, by the region each lent block lies
/// in, into the importer's ranks `destination` ([`Plan`]): its spans, by part, each end of
/// another host reached over `transport`, every rank of both sides describing each block's
/// class, planned by this host's `calibration`. `top` is the request position past the last one
/// the import brings: each side's appended blocks hold, as storages of the manifest, the entries
/// of the positions below it, so a last page's padding is neither read nor written. An importing
/// block also holds no position past the last one the lent blocks of its class hold: the
/// importer's last block may reach past the lender's when its blocks hold more positions, and
/// those positions are past the request's end.
///
/// # Errors
///
/// A rank that describes no page of a block's class, or holds its arena on no GPU; a block of
/// another count of pages than a side describes, or a page of other bytes; an appended class's
/// blocks that hold no position below `top`, or whose positions a part's
/// entries do not divide; a byte no run of its rank holds; a region of a destination part no
/// lender's rank holds over a measured link (stated with both layouts); a part whose encoding
/// converts between the two sides.
/// Token-position coverage of an import copy plan.
///
/// Production imports (`imports.rs`) can only construct [`ImportSpan::WholeBlocks`], copying every
/// position of every imported block including zeroed tail padding. Destination `PageTable` entries
/// installed by `Completion::Imported` (`reset = false`) rely on this invariant on hybrid
/// (overwritten + appended) arenas so recycled pages never expose stale non-finite values in tail
/// padding. Partial-prefix planning (`Prefix`) is compiled only under `#[cfg(test)]` and is
/// explicitly refused on hybrid layouts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ImportSpan {
    /// Copies every position of every imported block (including tail padding).
    WholeBlocks,
    /// Copies only token positions strictly below `top` (unit tests only; refused on hybrid
    /// overwritten + appended arenas).
    #[cfg(test)]
    Prefix(u32),
}

impl ImportSpan {
    fn top(self) -> u32 {
        match self {
            Self::WholeBlocks => u32::MAX,
            #[cfg(test)]
            Self::Prefix(top) => top,
        }
    }

    fn is_whole_blocks(self) -> bool {
        matches!(self, Self::WholeBlocks)
    }
}

#[cfg(test)]
pub(super) fn plan(
    source: &Lender,
    destination: &RankMap,
    blocks: &[Blocks<'_>],
    (span, transport): (ImportSpan, Transport),
    calibration: &CopyCosts,
) -> Result<Plan, String> {
    plan_uncached(source, destination, blocks, (span, transport), calibration)
}

/// [`plan`] accelerated by a verified 1-block [`TemplateCache`] for full-block unscaled imports
/// where each class's lent blocks lie in one region ([`ImportSpan::WholeBlocks`], matching block
/// sizes, disjoint source/target storage keys — covering both single-arena device lends and
/// per-class host-swapped lends), falling back cleanly to [`plan_uncached`] for re-paged,
/// E4M3-scaled, mixed-region-within-a-class, overlapping-storage, or test-only partial-prefix
/// imports.
pub(super) fn plan_cached(
    source: &Lender,
    destination: &RankMap,
    blocks: &[Blocks<'_>],
    (span, transport): (ImportSpan, Transport),
    calibration: &CopyCosts,
    cache: &mut TemplateCache,
) -> Result<Plan, String> {
    if let Some(plan) = try_plan_cached(
        source,
        destination,
        blocks,
        (span, transport),
        calibration,
        cache,
    )? {
        return Ok(plan);
    }
    plan_uncached(source, destination, blocks, (span, transport), calibration)
}

/// Past the last request position the lent blocks of each class of `blocks` hold, by class: the
/// lender's last block's end, its position in the table times the positions a block of the class
/// holds as the lender's ranks describe it. An overwritten class (no positions a block) has none.
fn lent_ends(source: &Lender, blocks: &[Blocks<'_>]) -> BTreeMap<u8, u32> {
    let mut ends = BTreeMap::new();
    for class_blocks in blocks {
        let positions = source
            .values()
            .flat_map(BTreeMap::values)
            .find_map(|rank| described(rank, class_blocks.class))
            .map_or(0, |class| class.positions);
        let Some(&last) = class_blocks.lent.keys().next_back() else {
            continue;
        };
        if positions > 0 {
            let end = (u64::from(last) + 1).saturating_mul(positions);
            ends.insert(class_blocks.class, u32::try_from(end).unwrap_or(u32::MAX));
        }
    }
    ends
}

fn plan_uncached(
    source: &Lender,
    destination: &RankMap,
    blocks: &[Blocks<'_>],
    (span, transport): (ImportSpan, Transport),
    costs: &CopyCosts,
) -> Result<Plan, String> {
    if !span.is_whole_blocks() {
        let has_overwritten = destination
            .values()
            .filter_map(|rank| rank.layout.as_ref())
            .flat_map(|layout| &layout.paged)
            .any(|class| class.positions == 0);
        let has_appended = destination
            .values()
            .filter_map(|rank| rank.layout.as_ref())
            .flat_map(|layout| &layout.paged)
            .any(|class| class.positions > 0);
        if has_overwritten && has_appended {
            return Err(
                "partial-top import is forbidden on hybrid (overwritten + appended) arenas: \
                 Completion::Imported sets reset=false and requires ImportSpan::WholeBlocks \
                 to preserve zeroed tail padding"
                    .to_owned(),
            );
        }
    }
    let top = span.top();
    let bandwidths = &costs.bandwidths;
    let task_ns = costs.task_ns.unwrap_or_default();
    // Each region's ranks read the lent blocks that lie in it.
    let regions: Vec<&RankMap> = source.values().collect();
    let mut source_epoch = Epoch { ranks: Vec::new() };
    for (region, ranks) in source {
        let lying: Vec<Blocks<'_>> = blocks
            .iter()
            .map(|class_blocks| Blocks {
                class: class_blocks.class,
                lent: class_blocks
                    .lent
                    .iter()
                    .filter(|(_, pages)| pages.first().is_some_and(|page| page.0 == *region))
                    .map(|(&position, &pages)| (position, pages))
                    .collect(),
                imported: BTreeMap::new(),
            })
            .filter(|class_blocks| !class_blocks.lent.is_empty())
            .collect();
        source_epoch
            .ranks
            .extend(epoch(ranks, &lying, KvTransferRole::Lent, |_| top)?.ranks);
    }
    let ends = lent_ends(source, blocks);
    let target_epoch = epoch(destination, blocks, KvTransferRole::Imported, |class| {
        ends.get(&class).map_or(top, |&end| top.min(end))
    })?;
    let gpus = target_epoch
        .ranks
        .iter()
        .map(|rank| {
            rank.gpu
                .ok_or("an importing rank holds its arena on no GPU")
        })
        .collect::<Result<Vec<Gpu>, _>>()?;

    let links = build_links(
        &regions,
        &source_epoch,
        destination,
        &target_epoch,
        &gpus,
        bandwidths,
    );
    let request = Request {
        source: source_epoch,
        target: target_epoch,
        gpus,
        bandwidths: Bandwidths {
            links,
            ends: bandwidths.ends.clone(),
            reads: Vec::new(),
            pools: bandwidths.pools.clone(),
            rows: bandwidths.rows.clone(),
        },
        task_ns,
    };

    let manifest = Manifest::compute(&request)
        .map_err(|error| format!("the handoff's copy plan cannot be computed: {error}"))?;
    if let Some(missing) = manifest.missing.first() {
        return Err(format!(
            "no rank of the lender holds {:?} of {} that importing rank {} needs ({:?}); {}",
            missing.logical,
            missing.tensor,
            missing.rank,
            missing.reason,
            layouts(&regions, destination, blocks)
        ));
    }
    if let Some(converted) = conversion(&request, &manifest) {
        return Err(format!(
            "the import converts {converted}, which copies alone do not bring; {}",
            layouts(&regions, destination, blocks)
        ));
    }

    // Destination storage of another host is that host's: its key names it there, covering both
    // the rank's arena runs and every E4M3 scale plane retained on that remote host.
    let remote: HashMap<storage::Key, &str> = destination
        .values()
        .filter_map(|rank| Some((rank.endpoint.as_deref()?, rank)))
        .flat_map(|(endpoint, rank)| {
            let runs = rank.runs.iter().map(move |run| (run.key, endpoint));
            let scales = rank
                .layout
                .iter()
                .flat_map(|layout| &layout.paged)
                .flat_map(|class| &class.scales)
                .map(move |plane| (plane.key, endpoint));
            runs.chain(scales)
        })
        .collect();
    // A lender's rank of a host region holds its units in its part of the region, which the
    // manifest names by the rank's key ([`host_part_key`]) and the Transfer Server by the part.
    let parts: HashMap<storage::Key, Region> = regions
        .iter()
        .flat_map(|ranks| ranks.iter())
        .filter_map(|(&part, rank)| Some((part, rank, rank.host_part.as_ref()?)))
        .flat_map(|(part, rank, region)| {
            rank.runs.iter().map(move |run| {
                let named = Region::Part {
                    region: region.clone(),
                    rank: part,
                };
                (run.key, named)
            })
        })
        .collect();
    let mut placed = Vec::new();
    for span in manifest.bind(&request, &request.source).spans() {
        let (_, mut span) = span.map_err(|error| format!("a copy of the handoff: {error}"))?;
        match &mut span.source {
            Region::Tensor { key, .. } => {
                if let Some(part) = parts.get(key) {
                    span.source = part.clone();
                }
            }
            Region::Remote {
                region,
                transport: crossing,
                ..
            } => {
                *crossing = transport;
                if let Region::Tensor { key, .. } = region.as_ref()
                    && let Some(part) = parts.get(key)
                {
                    **region = part.clone();
                }
            }
            _ => {}
        }
        if let Region::Tensor { key, .. } = &span.destination
            && let Some(endpoint) = remote.get(key)
        {
            span.destination = placement::region_at(Some(endpoint), span.destination, transport);
        }
        placed.push(span);
    }
    // The copies write apart from one another, so their order is free: in the order of their
    // storages and bytes, copies that continue one another join.
    placed.sort_by_key(|span| {
        (
            stored(&span.source),
            stored(&span.destination),
            span.source_offset,
            span.destination_offset,
        )
    });

    // Every byte of the importer's storages arrives once at least, but for the chunks the
    // manifest maps from storage the importing GPU already retains.
    let mapped: std::collections::HashSet<(u32, u32, u32)> = manifest
        .mappings
        .iter()
        .map(|mapping| (mapping.rank, mapping.storage, mapping.chunk))
        .collect();
    let mut minimum = 0;
    for (rank, stated) in (0..).zip(&request.target.ranks) {
        for (storage, held) in (0..).zip(&stated.storages) {
            for (chunk, piece) in (0..).zip(&held.chunks) {
                if !mapped.contains(&(rank, storage, chunk)) {
                    minimum += piece.length;
                }
            }
        }
    }
    Ok(Plan {
        spans: placement::merge(placed),
        moved: manifest
            .copies
            .iter()
            .map(storage::manifest::Copy::bytes)
            .sum(),
        minimum,
        bound: manifest.makespan,
    })
}

fn synthetic_key(side: u8, rank_idx: usize, page_idx: usize) -> storage::Key {
    let mut bytes = [0u8; 32];
    bytes[0] = side;
    bytes[1..5].copy_from_slice(&(rank_idx as u32).to_le_bytes());
    bytes[5..9].copy_from_slice(&(page_idx as u32).to_le_bytes());
    storage::Key(bytes)
}

fn decode_synthetic_key(region: &Region, expected_side: u8) -> Option<(usize, usize)> {
    let key = stored(region)?;
    if key.0[0] != expected_side {
        return None;
    }
    let rank_idx = u32::from_le_bytes(key.0[1..5].try_into().ok()?) as usize;
    let page_idx = u32::from_le_bytes(key.0[5..9].try_into().ok()?) as usize;
    Some((rank_idx, page_idx))
}

fn hash_link_end(digest: &mut Digest, end: &LinkEnd) {
    match end {
        LinkEnd::Host => digest.number(0),
        LinkEnd::Device { gpu } => {
            digest.number(1);
            digest.bytes(gpu);
        }
        LinkEnd::Remote { endpoint, gpu } => {
            digest.number(2);
            digest.text(endpoint);
            match gpu {
                Some(gpu) => {
                    digest.number(1);
                    digest.bytes(gpu);
                }
                None => digest.number(0),
            }
        }
    }
}

fn hash_arena_class(digest: &mut Digest, class: &ArenaClass) {
    digest.number(u64::from(class.class));
    digest.number(class.positions);
    digest.number(class.pages.len() as u64);
    for page in &class.pages {
        digest.number(page.bytes);
        digest.number(page.parts.len() as u64);
        for part in &page.parts {
            digest.number(part.offset);
            digest.number(part.per_page);
            digest.number(part.entry_bytes);
            digest.number(u64::from(part.scaled));
            digest.number(u64::from(part.local));
            digest.number(part.fields.len() as u64);
            for field in &part.fields {
                digest.text(&field.tensor);
                digest.text(&field.dtype);
                digest.number(field.element);
                digest.number(field.offset);
                digest.numbers(&field.entry);
                digest.number(field.dims.len() as u64);
                for dim in &field.dims {
                    digest.text(dim);
                }
                digest.numbers(&field.units);
                digest.number(field.held.len() as u64);
                for dim_segs in &field.held {
                    digest.number(dim_segs.len() as u64);
                    for seg in dim_segs {
                        digest.number(seg.span.start);
                        digest.number(seg.span.count);
                        digest.number(seg.span.step);
                        digest.number(seg.local);
                    }
                }
                digest.numbers(&field.strides);
            }
        }
    }
}

fn hash_calibration(digest: &mut Digest, costs: &CopyCosts) {
    let bandwidths = &costs.bandwidths;
    let task_ns = costs.task_ns.unwrap_or_default();
    digest.number(bandwidths.links.len() as u64);
    for link in &bandwidths.links {
        hash_link_end(digest, &link.link.source);
        hash_link_end(digest, &link.link.destination);
        digest.number(link.bytes_per_second);
    }
    digest.number(bandwidths.ends.len() as u64);
    for end in &bandwidths.ends {
        hash_link_end(digest, &end.end);
        digest.number(end.egress);
        digest.number(end.ingress);
        digest.number(end.duplex);
    }
    digest.number(bandwidths.reads.len() as u64);
    for read in &bandwidths.reads {
        hash_link_end(digest, &read.destination);
        digest.number(read.bytes_per_second);
    }
    digest.number(bandwidths.pools.len() as u64);
    for pool in &bandwidths.pools {
        match &pool.pool.kind {
            PoolKind::HostNode { numa_node } => {
                digest.number(0);
                digest.number(u64::from(*numa_node));
            }
            PoolKind::HostPort { gpu } => {
                digest.number(1);
                digest.bytes(gpu);
            }
        }
        digest.number(pool.pool.links.len() as u64);
        for link in &pool.pool.links {
            hash_link_end(digest, &link.source);
            hash_link_end(digest, &link.destination);
        }
        digest.number(pool.bytes_per_second);
    }
    digest.number(bandwidths.rows.len() as u64);
    for row in &bandwidths.rows {
        let class_tag = match row.class {
            LinkClass::Within => 0,
            LinkClass::Peer => 1,
            LinkClass::HostToDevice => 2,
            LinkClass::DeviceToHost => 3,
        };
        digest.number(class_tag);
        digest.number(row.contiguous);
        digest.number(row.rows.len() as u64);
        for &(width, bps) in &row.rows {
            digest.number(width);
            digest.number(bps);
        }
    }
    digest.number(task_ns);
}

fn template_key(
    class: u8,
    src_views: &[RankView<'_>],
    src_descs: &[&ArenaClass],
    dst_views: &[RankView<'_>],
    dst_descs: &[&ArenaClass],
    calibration: &CopyCosts,
) -> [u8; 32] {
    let mut digest = Digest::new(b"hlse-arena-import-template-v2");
    digest.number(u64::from(class));
    digest.number(src_views.len() as u64);
    for (view, desc) in src_views.iter().zip(src_descs) {
        digest.number(u64::from(view.part));
        match view.gpu {
            Some(gpu) => {
                digest.number(1);
                digest.bytes(&gpu);
            }
            None => digest.number(0),
        }
        match view.endpoint {
            Some(endpoint) => {
                digest.number(1);
                digest.text(endpoint);
            }
            None => digest.number(0),
        }
        digest.number(u64::from(view.host_part.is_some()));
        hash_arena_class(&mut digest, desc);
    }
    digest.number(dst_views.len() as u64);
    for (view, desc) in dst_views.iter().zip(dst_descs) {
        digest.number(u64::from(view.part));
        match view.gpu {
            Some(gpu) => {
                digest.number(1);
                digest.bytes(&gpu);
            }
            None => digest.number(0),
        }
        match view.endpoint {
            Some(endpoint) => {
                digest.number(1);
                digest.text(endpoint);
            }
            None => digest.number(0),
        }
        hash_arena_class(&mut digest, desc);
    }
    hash_calibration(&mut digest, calibration);
    digest.finish()
}

fn build_probe_epoch(
    views: &[RankView<'_>],
    descs: &[&ArenaClass],
    side_tag: u8,
    side: KvTransferRole,
) -> Result<Epoch, String> {
    let rank_count = views.len();
    let mut ranks = Vec::with_capacity(rank_count);
    for (rank_idx, (view, desc)) in views.iter().zip(descs).enumerate() {
        let location = match view.gpu {
            Some(gpu) => Location::Device { gpu },
            None => Location::Host { numa_node: None },
        };
        let binding = match (side, view.endpoint) {
            (KvTransferRole::Lent, Some(endpoint)) => Binding::Remote {
                endpoint: endpoint.to_owned(),
                at: location,
            },
            _ => Binding::Local { at: location },
        };
        let mut storages = Vec::new();
        for (page_idx, page) in desc.pages.iter().enumerate() {
            let key = synthetic_key(side_tag, rank_idx, page_idx);
            for layout in &page.parts {
                let piece = vec![Piece {
                    key,
                    offset: layout.offset,
                    bytes: layout.per_page * layout.entry_bytes,
                    binding: binding.clone(),
                }];
                let owner = if layout.local {
                    format!("#{}/{rank_count}", view.part)
                } else {
                    String::new()
                };
                if desc.appended() {
                    let one = PartEntries {
                        extent: ENTRIES,
                        first: 0,
                        entries: layout.per_page,
                        pages: std::slice::from_ref(&piece),
                        scales: &[],
                    };
                    storages.push(
                        layout
                            .storage(one, &owner)
                            .map_err(|error| error.to_string())?,
                    );
                } else {
                    let one = PartEntries {
                        extent: 1,
                        first: 0,
                        entries: 1,
                        pages: std::slice::from_ref(&piece),
                        scales: &[],
                    };
                    storages.push(
                        layout
                            .storage(one, &format!("@0{owner}"))
                            .map_err(|error| error.to_string())?,
                    );
                }
            }
        }
        ranks.push(ManifestRank {
            gpu: view.gpu,
            storages,
        });
    }
    Ok(Epoch { ranks })
}

/// Borrowed per-side rank map, views, and arena class descriptors used to build one template.
struct SideClasses<'a> {
    ranks: &'a RankMap,
    views: &'a [RankView<'a>],
    descs: &'a [&'a ArenaClass],
}

fn build_class_template(
    src: SideClasses<'_>,
    dst: SideClasses<'_>,
    blocks: &[Blocks<'_>],
    costs: &CopyCosts,
) -> Result<Option<ClassTemplate>, String> {
    let bandwidths = &costs.bandwidths;
    let task_ns = costs.task_ns.unwrap_or_default();
    let source = src.ranks;
    let destination = dst.ranks;
    let source_epoch = build_probe_epoch(src.views, src.descs, 0, KvTransferRole::Lent)?;
    let target_epoch = build_probe_epoch(dst.views, dst.descs, 1, KvTransferRole::Imported)?;
    let gpus: Vec<Gpu> = dst
        .views
        .iter()
        .map(|view| {
            view.gpu
                .ok_or("an importing rank holds its arena on no GPU")
        })
        .collect::<Result<Vec<_>, _>>()?;
    let links = build_links(
        &[source],
        &source_epoch,
        destination,
        &target_epoch,
        &gpus,
        bandwidths,
    );
    let request = Request {
        source: source_epoch,
        target: target_epoch,
        gpus,
        bandwidths: Bandwidths {
            links,
            ends: bandwidths.ends.clone(),
            reads: Vec::new(),
            pools: bandwidths.pools.clone(),
            rows: bandwidths.rows.clone(),
        },
        task_ns,
    };

    let manifest = Manifest::compute(&request)
        .map_err(|error| format!("the handoff's copy plan cannot be computed: {error}"))?;
    if let Some(missing) = manifest.missing.first() {
        return Err(format!(
            "no rank of the lender holds {:?} of {} that importing rank {} needs ({:?}); {}",
            missing.logical,
            missing.tensor,
            missing.rank,
            missing.reason,
            layouts(&[source], destination, blocks)
        ));
    }
    if let Some(converted) = conversion(&request, &manifest) {
        return Err(format!(
            "the import converts {converted}, which copies alone do not bring; {}",
            layouts(&[source], destination, blocks)
        ));
    }
    if !manifest.mappings.is_empty() || !manifest.stagings.is_empty() {
        return Ok(None);
    }

    let mut probe_spans = Vec::with_capacity(manifest.copies.len());
    for span in manifest.bind(&request, &request.source).spans() {
        let (_, span) = span.map_err(|error| format!("a copy of the handoff: {error}"))?;
        probe_spans.push(span);
    }
    probe_spans.sort_by_key(|span| {
        (
            stored(&span.source),
            stored(&span.destination),
            span.source_offset,
            span.destination_offset,
        )
    });
    let merged = placement::merge(probe_spans);

    let mut copies = Vec::with_capacity(merged.len());
    for span in merged {
        let Some((src_rank_idx, src_page_idx)) = decode_synthetic_key(&span.source, 0) else {
            return Ok(None);
        };
        let Some((dst_rank_idx, dst_page_idx)) = decode_synthetic_key(&span.destination, 1) else {
            return Ok(None);
        };
        copies.push(TemplateCopy {
            src_rank_idx,
            src_page_idx,
            src_rel_off: span.source_offset,
            dst_rank_idx,
            dst_page_idx,
            dst_rel_off: span.destination_offset,
            bytes: span.bytes,
            rows: span.rows,
            src_pitch: span.source_pitch,
            dst_pitch: span.destination_pitch,
        });
    }

    let moved_per_block: u64 = manifest
        .copies
        .iter()
        .map(storage::manifest::Copy::bytes)
        .sum();
    let minimum_per_block: u64 = request
        .target
        .ranks
        .iter()
        .flat_map(|rank| &rank.storages)
        .flat_map(|held| &held.chunks)
        .map(|chunk| chunk.length)
        .sum();
    let task_secs = task_ns as f64 / 1e9;
    let transfer_secs_per_block = if manifest.makespan > 0.0 {
        (manifest.makespan - task_secs).max(0.0)
    } else {
        0.0
    };

    Ok(Some(ClassTemplate {
        copies,
        moved_per_block,
        minimum_per_block,
        transfer_secs_per_block,
    }))
}

/// Resolves one template copy entry at `(src_base, dst_base)` against both sides' `RunIndex`es,
/// splitting cleanly at any run boundary identically to `storage::manifest::BoundManifest::spans`.
fn emit_template_copy(
    (src_view, src_base): (&RankView<'_>, u64),
    (dst_view, dst_base): (&RankView<'_>, u64),
    entry: &TemplateCopy,
    transport: Transport,
    placed: &mut Vec<Span>,
) -> Result<(), String> {
    let mut row = 0u64;
    let mut done = 0u64;
    while row < entry.rows {
        let s_off = src_base + row * entry.src_pitch + done;
        let d_off = dst_base + row * entry.dst_pitch + done;
        let ((src_region, src_at), src_left) = src_view.runs.byte_at(src_view.field, s_off)?;
        let ((dst_region, dst_at), dst_left) = dst_view.runs.byte_at(dst_view.field, d_off)?;
        let src_region = match src_view.host_part {
            Some(region) => Region::Part {
                region: region.to_owned(),
                rank: src_view.part,
            },
            None => src_region,
        };
        let source = placement::region_at(src_view.endpoint, src_region, transport);
        let destination = placement::region_at(dst_view.endpoint, dst_region, transport);
        if done == 0 && entry.bytes <= src_left && entry.bytes <= dst_left {
            let left = entry.rows - row;
            let fitting = |held: u64, pitch: u64| match pitch {
                0 => left,
                pitch => ((held - entry.bytes) / pitch + 1).min(left),
            };
            let rows = fitting(src_left, entry.src_pitch).min(fitting(dst_left, entry.dst_pitch));
            placed.push(Span {
                source,
                source_offset: src_at,
                destination,
                destination_offset: dst_at,
                bytes: entry.bytes,
                rows,
                source_pitch: if rows > 1 { entry.src_pitch } else { 0 },
                destination_pitch: if rows > 1 { entry.dst_pitch } else { 0 },
            });
            row += rows;
        } else {
            let bytes = (entry.bytes - done).min(src_left).min(dst_left);
            if bytes == 0 {
                return Err("a copy of the handoff reaches past its region".into());
            }
            placed.push(Span {
                source,
                source_offset: src_at,
                destination,
                destination_offset: dst_at,
                bytes,
                rows: 1,
                source_pitch: 0,
                destination_pitch: 0,
            });
            done += bytes;
            if done == entry.bytes {
                done = 0;
                row += 1;
            }
        }
    }
    Ok(())
}

fn build_rank_views(ranks: &RankMap, require_gpu: bool) -> Option<Vec<RankView<'_>>> {
    let mut views = Vec::with_capacity(ranks.len());
    for (&part, rank) in ranks {
        let field = rank.sole_field().ok()?;
        let gpu = rank.runs.iter().find_map(|run| match run.location {
            Location::Device { gpu } => Some(gpu),
            Location::Host { .. } => None,
        });
        if require_gpu && gpu.is_none() {
            return None;
        }
        if gpu.is_none() && rank.host_part.is_none() {
            return None;
        }
        views.push(RankView {
            part,
            field,
            runs: RunIndex::new(&rank.runs),
            gpu,
            endpoint: rank.endpoint.as_deref(),
            host_part: rank.host_part.as_deref(),
        });
    }
    Some(views)
}

/// If all `pages` form one contiguous byte run (a single host unit or adjacent host units),
/// returns `(start_offset, total_bytes)`.
fn contiguous_host_block(pages: &[NamedPage]) -> Option<(u64, u64)> {
    let first = pages.first()?;
    let mut total = first.2;
    for next in &pages[1..] {
        if first.1.checked_add(total) != Some(next.1) {
            return None;
        }
        total = total.checked_add(next.2)?;
    }
    Some((first.1, total))
}

/// Returns the single source region name that holds every lent page of `class_blocks`, or `None`
/// if `class_blocks.lent` is empty or mixes multiple source regions.
fn class_sole_source_region<'a>(class_blocks: &'a Blocks<'_>) -> Option<&'a str> {
    let mut region: Option<&str> = None;
    for pages in class_blocks.lent.values() {
        for (name, _, _) in *pages {
            match region {
                None => region = Some(name.as_str()),
                Some(prev) if prev == name => {}
                Some(_) => return None,
            }
        }
    }
    region
}

fn try_plan_cached(
    source: &Lender,
    destination: &RankMap,
    blocks: &[Blocks<'_>],
    (span, transport): (ImportSpan, Transport),
    calibration: &CopyCosts,
    cache: &mut TemplateCache,
) -> Result<Option<Plan>, String> {
    if !span.is_whole_blocks() || blocks.is_empty() || source.is_empty() || destination.is_empty() {
        return Ok(None);
    }

    let Some(dst_views) = build_rank_views(destination, true) else {
        return Ok(None);
    };

    // Disjoint storage keys guarantee zero in-place chunk `mappings` in `Manifest::compute`.
    let dst_keys: HashSet<storage::Key> = destination
        .values()
        .flat_map(|rank| rank.runs.iter().map(|run| run.key))
        .collect();
    if source
        .values()
        .flat_map(BTreeMap::values)
        .flat_map(|rank| rank.runs.iter().map(|run| run.key))
        .any(|key| dst_keys.contains(&key))
    {
        return Ok(None);
    }

    // Validate fast-path eligibility across every class before allocating or mutating the cache.
    let mut src_views_by_region: HashMap<&str, (&RankMap, Vec<RankView<'_>>)> = HashMap::new();
    let mut per_class: Vec<(&str, bool, Vec<&ArenaClass>, Vec<&ArenaClass>)> =
        Vec::with_capacity(blocks.len());
    for class_blocks in blocks {
        if class_blocks.lent.is_empty()
            || class_blocks.lent.len() != class_blocks.imported.len()
            || !class_blocks.lent.keys().eq(class_blocks.imported.keys())
        {
            return Ok(None);
        }
        let Some(region_name) = class_sole_source_region(class_blocks) else {
            return Ok(None);
        };
        let Some(src_ranks) = source.get(region_name) else {
            return Ok(None);
        };
        if src_ranks.is_empty() {
            return Ok(None);
        }
        if !src_views_by_region.contains_key(region_name) {
            let Some(views) = build_rank_views(src_ranks, false) else {
                return Ok(None);
            };
            src_views_by_region.insert(region_name, (src_ranks, views));
        }
        let src_views = &src_views_by_region[region_name].1;
        let all_host = src_views.iter().all(|view| view.host_part.is_some());
        let any_host = src_views.iter().any(|view| view.host_part.is_some());
        if any_host && !all_host {
            return Ok(None);
        }

        let mut src_descs = Vec::with_capacity(src_ranks.len());
        for rank in src_ranks.values() {
            let Some(desc) = described(rank, class_blocks.class) else {
                return Ok(None);
            };
            src_descs.push(desc);
        }
        let mut dst_descs = Vec::with_capacity(destination.len());
        for rank in destination.values() {
            let Some(desc) = described(rank, class_blocks.class) else {
                return Ok(None);
            };
            dst_descs.push(desc);
        }

        let positions = src_descs[0].positions;
        let check_descs = |descs: &[&ArenaClass],
                           pages_by_pos: &BTreeMap<u32, &[NamedPage]>,
                           host_packed: bool| {
            for desc in descs {
                if desc.positions != positions {
                    return false;
                }
                let mut total_page_bytes = 0u64;
                for page in &desc.pages {
                    let Some(sum) = total_page_bytes.checked_add(page.bytes) else {
                        return false;
                    };
                    total_page_bytes = sum;
                    for part in &page.parts {
                        if part.scaled {
                            return false;
                        }
                        if positions > 0
                            && (part.per_page == 0 || !positions.is_multiple_of(part.per_page))
                        {
                            return false;
                        }
                    }
                }
                for pages in pages_by_pos.values() {
                    if host_packed {
                        // A host-swapped block packs all device pages sequentially inside its
                        // host unit(s); contiguous unit(s) covering `total_page_bytes` hit the
                        // template directly, while fragmented multi-unit blocks fall back cleanly.
                        let Some((_, held)) = contiguous_host_block(pages) else {
                            return false;
                        };
                        if held < total_page_bytes {
                            return false;
                        }
                    } else {
                        if pages.len() != desc.pages.len() {
                            return false;
                        }
                        for ((_, _, bytes), expected) in pages.iter().zip(&desc.pages) {
                            if *bytes != expected.bytes {
                                return false;
                            }
                        }
                    }
                }
            }
            true
        };
        if !check_descs(&src_descs, &class_blocks.lent, all_host)
            || !check_descs(&dst_descs, &class_blocks.imported, false)
        {
            return Ok(None);
        }
        per_class.push((region_name, all_host, src_descs, dst_descs));
    }

    let mut placed = Vec::new();
    let mut total_moved = 0u64;
    let mut total_minimum = 0u64;
    let mut total_transfer_secs = 0.0f64;

    for (class_blocks, (region_name, all_host, src_descs, dst_descs)) in
        blocks.iter().zip(per_class)
    {
        let (src_ranks, src_views) = &src_views_by_region[region_name];
        let key = template_key(
            class_blocks.class,
            src_views,
            &src_descs,
            &dst_views,
            &dst_descs,
            calibration,
        );
        let template = if let Some(cached) = cache.get(&key) {
            cached
        } else {
            let Some(built) = build_class_template(
                SideClasses {
                    ranks: src_ranks,
                    views: src_views,
                    descs: &src_descs,
                },
                SideClasses {
                    ranks: destination,
                    views: &dst_views,
                    descs: &dst_descs,
                },
                blocks,
                calibration,
            )?
            else {
                return Ok(None);
            };
            cache.insert(key, built)
        };

        // Precompute each rank's sequential device-page offsets inside a contiguous host block.
        let host_page_offsets: Vec<Vec<u64>> = if all_host {
            src_descs
                .iter()
                .map(|desc| {
                    let mut off = 0u64;
                    desc.pages
                        .iter()
                        .map(|page| {
                            let start = off;
                            off += page.bytes;
                            start
                        })
                        .collect()
                })
                .collect()
        } else {
            Vec::new()
        };

        let block_count = class_blocks.imported.len() as u64;
        total_moved += template.moved_per_block * block_count;
        total_minimum += template.minimum_per_block * block_count;
        total_transfer_secs += template.transfer_secs_per_block * (block_count as f64);

        placed.reserve(class_blocks.imported.len() * template.copies.len());
        for (lent_pages, imp_pages) in class_blocks
            .lent
            .values()
            .zip(class_blocks.imported.values())
        {
            for entry in &template.copies {
                let src_base = if all_host {
                    lent_pages[0].1
                        + host_page_offsets[entry.src_rank_idx][entry.src_page_idx]
                        + entry.src_rel_off
                } else {
                    lent_pages[entry.src_page_idx].1 + entry.src_rel_off
                };
                let dst_base = imp_pages[entry.dst_page_idx].1 + entry.dst_rel_off;
                emit_template_copy(
                    (&src_views[entry.src_rank_idx], src_base),
                    (&dst_views[entry.dst_rank_idx], dst_base),
                    entry,
                    transport,
                    &mut placed,
                )?;
            }
        }
    }

    placed.sort_unstable_by_key(|span| {
        (
            stored(&span.source),
            stored(&span.destination),
            span.source_offset,
            span.destination_offset,
        )
    });
    let bound = if total_moved == 0 {
        0.0
    } else {
        calibration.task_ns.unwrap_or_default() as f64 / 1e9 + total_transfer_secs
    };
    Ok(Some(Plan {
        spans: placement::merge(placed),
        moved: total_moved,
        minimum: total_minimum,
        bound,
    }))
}

/// The copies of an import's blocks between the lender's ranks and the importer's ([`plan`]),
/// with what they cost: what every cross-layout move of a running request records.
#[derive(Debug)]
pub(super) struct Plan {
    /// The copies, joined where they continue one another.
    pub(super) spans: Vec<Span>,
    /// The bytes the copies move.
    pub(super) moved: u64,
    /// The fewest bytes any copies could move: every byte of the importer's blocks once, but for
    /// what the manifest maps from storage the importing GPU already retains. A region several
    /// lender's ranks hold arrives once; `moved` exceeds it only where the manifest copies a byte
    /// to two of the importer's storages that each need it.
    pub(super) minimum: u64,
    /// The seconds the copies take at least at the rates this host's Transfer Server measured
    /// ([`storage::manifest::Manifest::makespan`]).
    pub(super) bound: f64,
}

/// What the first conversion the manifest of `request` plans converts and why, as a refusal
/// states it; `None` for a manifest of copies alone. A tensor both sides store in E4M3 pages of
/// one element type converts because a page of the importer's would hold entries or heads of
/// several of the lender's pages, each quantized under its own scale: one scale over them is a
/// quantization anew (`storage::manifest::pages`). Any other conversion is between the two
/// sides' encodings or element types, which the refusal names.
fn conversion<'a>(request: &'a Request, manifest: &'a Manifest) -> Option<String> {
    let converted = manifest.encodes.first().or(manifest.decodes.first())?;
    let staging = manifest.stagings.get(converted.staging as usize)?;
    let epoch = match staging.side {
        ManifestSide::Source => &request.source,
        ManifestSide::Target => &request.target,
    };
    let fields = |member: &ConversionField| {
        epoch
            .ranks
            .get(staging.rank as usize)?
            .storages
            .get(member.storage as usize)?
            .layout
            .fields
            .get(member.field as usize)
    };
    let tensor = converted
        .fields
        .first()
        .and_then(fields)
        .map_or(staging.group.as_str(), |field| field.tensor.as_str());

    // A field of the tensor on each side, and the element type a side's E4M3 pages of it decode
    // to when it stores the tensor so.
    let held = |epoch: &'a Epoch| {
        epoch
            .ranks
            .iter()
            .flat_map(|rank| &rank.storages)
            .flat_map(|storage| &storage.layout.fields)
            .find(|field| field.tensor == tensor)
    };
    let (lent, imported) = (held(&request.source), held(&request.target));
    let pages = |field: Option<&'a Field>| match &field?.encoding {
        Encoding::Encoded {
            name,
            canonical: Some(canonical),
            ..
        } if name == E4M3_PAGES => Some(canonical.dtype.as_str()),
        _ => None,
    };
    if let (Some(lent), Some(imported)) = (pages(lent), pages(imported))
        && lent == imported
    {
        return Some(format!(
            "{tensor}: a page of the importer's would hold entries or heads of several of the \
             lender's pages (a larger page size, or fewer tensor-parallel ranks), each quantized \
             under its own scale, and one scale over them is a quantization anew"
        ));
    }

    // Otherwise the two sides store the tensor in other encodings or element types.
    let stored = |field: Option<&'a Field>| match field {
        Some(Field {
            encoding:
                Encoding::Encoded {
                    name,
                    canonical: Some(canonical),
                    ..
                },
            ..
        }) if name == E4M3_PAGES => format!("E4M3 pages of {}", canonical.dtype),
        Some(Field {
            encoding: Encoding::Encoded { name, .. },
            ..
        }) => format!("the encoding {name}"),
        Some(field) => field.dtype.clone(),
        None => "nothing".to_owned(),
    };
    Some(format!(
        "{tensor}, which the lender stores as {} and the importer as {}",
        stored(lent),
        stored(imported)
    ))
}

/// Both sides' layouts of the classes of `blocks`, as a refusal states them: per side, its
/// ranks, and per class the positions a block holds, a page's bytes and each part's logical
/// tensors with the entries a page holds, its entry bytes and whether E4M3 scales it. The
/// lender's are those of its ranks of the first of the regions `source` its lent blocks lie in,
/// which every region's ranks describe alike.
fn layouts(source: &[&RankMap], destination: &RankMap, blocks: &[Blocks<'_>]) -> String {
    let none = BTreeMap::new();
    let source = source.first().copied().unwrap_or(&none);
    let side = |ranks: &RankMap| {
        let classes: Vec<String> = blocks
            .iter()
            .map(|block| {
                let pages: Vec<String> = ranks
                    .values()
                    .next()
                    .and_then(|rank| described(rank, block.class))
                    .map(|class| {
                        class
                            .pages
                            .iter()
                            .map(|page| {
                                let parts: Vec<String> = page
                                    .parts
                                    .iter()
                                    .map(|part| {
                                        let tensors: Vec<&str> = part
                                            .fields
                                            .iter()
                                            .map(|field| field.tensor.as_str())
                                            .collect();
                                        format!(
                                            "{} ({} entries of {} bytes{})",
                                            tensors.join("+"),
                                            part.per_page,
                                            part.entry_bytes,
                                            if part.scaled { ", E4M3" } else { "" }
                                        )
                                    })
                                    .collect();
                                format!("page of {} bytes: {}", page.bytes, parts.join(", "))
                            })
                            .collect()
                    })
                    .unwrap_or_default();
                let positions = ranks
                    .values()
                    .next()
                    .and_then(|rank| described(rank, block.class))
                    .map_or(0, |class| class.positions);
                format!(
                    "class {} of {positions} positions a block, {}",
                    block.class,
                    pages.join("; ")
                )
            })
            .collect();
        format!("{} ranks, {}", ranks.len(), classes.join(" | "))
    };
    format!(
        "the lender's layout: {}; the importer's layout: {}",
        side(source),
        side(destination)
    )
}

/// The retained storage a span's region names.
fn stored(region: &Region) -> Option<storage::Key> {
    match region {
        Region::Tensor { key, .. } => Some(*key),
        Region::Part { region, rank } => Some(host_part_key(region, *rank)),
        Region::Remote { region, .. } => stored(region),
        _ => None,
    }
}

/// Which side of the handoff an epoch states.
#[derive(Clone, Copy, PartialEq, Eq)]
enum KvTransferRole {
    Lent,
    Imported,
}

/// The ranks of one side as the source or target epoch of the handoff's copy manifest: per
/// rank, in part order, its GPU and a storage for each part of each page of each class's
/// blocks, an appended class's holding the entries of the request's positions below `top` of
/// the class.
fn epoch(
    ranks: &RankMap,
    blocks: &[Blocks<'_>],
    side: KvTransferRole,
    top: impl Fn(u8) -> u32,
) -> Result<Epoch, String> {
    let mut stated = Vec::with_capacity(ranks.len());
    for (&part, rank) in ranks {
        let field = rank.sole_field()?;
        let runs = RunIndex::new(&rank.runs);
        let gpu = rank.runs.iter().find_map(|run| match run.location {
            Location::Device { gpu } => Some(gpu),
            Location::Host { .. } => None,
        });
        // Only a lender's rank of a host region holds its units on no GPU: the manifest reads it
        // over the host's links into the importing GPUs.
        let host = match side {
            KvTransferRole::Lent => rank.host_part.as_deref(),
            KvTransferRole::Imported => None,
        };
        if gpu.is_none() && host.is_none() {
            return Err(format!("rank {part} holds its arena on no GPU"));
        }
        let located = Located {
            field,
            runs: &runs,
            endpoint: rank.endpoint.as_deref(),
            side,
        };

        let mut storages = Vec::new();
        for class_blocks in blocks {
            let class = class_blocks.class;
            let description = described(rank, class)
                .ok_or_else(|| format!("rank {part} describes no page of class {class}"))?;
            let held = match side {
                KvTransferRole::Lent => &class_blocks.lent,
                KvTransferRole::Imported => &class_blocks.imported,
            };
            for (index, page) in description.pages.iter().enumerate() {
                for (number, layout) in page.parts.iter().enumerate() {
                    let scales = description
                        .scales
                        .iter()
                        .find(|plane| plane.part as usize == number);
                    // The pieces of the part in each block's page, and its scale.
                    let mut pieces = Vec::with_capacity(held.len());
                    let mut page_scales = Vec::new();
                    for (position, pages) in held {
                        let length = layout.per_page * layout.entry_bytes;
                        let Some(region) = host else {
                            let (_, at, bytes) = pages.get(index).ok_or_else(|| {
                                format!(
                                    "a block of class {class} at {position} of {} pages, where \
                                     rank {part} describes {}",
                                    pages.len(),
                                    description.pages.len()
                                )
                            })?;
                            if *bytes != page.bytes {
                                return Err(format!(
                                    "a page of {bytes} bytes, where rank {part} describes {}",
                                    page.bytes
                                ));
                            }
                            pieces.push(located.pieces(at + layout.offset, length)?);
                            if layout.scaled {
                                let plane = scales.ok_or_else(|| {
                                    format!(
                                        "rank {part} states no scale plane of part {number} of \
                                         class {class}"
                                    )
                                })?;
                                // The plane holds one F32 per index of its alignment: the
                                // page's layer page at `at + plane.offset` is index
                                // `(at + offset) / align`.
                                page_scales.push(Piece {
                                    key: plane.key,
                                    offset: 4 * ((at + plane.offset) / plane.align.max(1)),
                                    bytes: 4,
                                    binding: located.binding(plane.location),
                                });
                            }
                            continue;
                        };
                        // A host block holds its device pages' bytes, then the scale of each part
                        // stored in E4M3, which the device arena keeps in its scale planes.
                        let lent = |error: String| {
                            format!(
                                "the lent block of class {class} at {position} in host region \
                                 {region}: {error}"
                            )
                        };
                        let start: u64 = description.pages[..index]
                            .iter()
                            .map(|page| page.bytes)
                            .sum();
                        let ranges =
                            host_range(pages, description, (start, page.bytes)).map_err(lent)?;
                        pieces.push(located.pieces_within(&ranges, layout.offset, length)?);
                        if layout.scaled {
                            let at = host_scale(description, index, number);
                            let ranges = host_range(pages, description, (at, 4)).map_err(lent)?;
                            let found = located.pieces_within(&ranges, 0, 4)?;
                            let Ok([scale]) = <[Piece; 1]>::try_from(found) else {
                                return Err(lent(format!(
                                    "the scale of part {number} of page {index} lies across \
                                     two runs of its units"
                                )));
                            };
                            page_scales.push(scale);
                        }
                    }
                    // A rank's own part names its tensors by the rank and the group: only the
                    // rank of the same part of a group of as many ranks holds them.
                    let owner = match layout.local {
                        true => format!("#{part}/{}", ranks.len()),
                        false => String::new(),
                    };
                    if description.appended() {
                        let top = top(class);
                        let positions = (description.positions, top);
                        let mut keys = held.keys().copied().enumerate();
                        let Some((mut run_idx, mut run_first)) = keys.next() else {
                            return Err("an appended class's import of no block".into());
                        };
                        let mut prev = run_first;
                        let mut run_len = 1_usize;
                        let mut added = 0_usize;
                        let first_entry = u64::from(run_first) * layout.per_page;
                        // Partition `held` into maximal consecutive block runs so cross-layout
                        // imports whose blocks are split across dual-arena regions (`kv_ro` and
                        // `kv_rw`) or partial adoptions emit one logical slice per run.
                        let mut emit_run =
                            |first_pos: u32, idx: usize, len: usize| -> Result<(), String> {
                                let run_pieces = &pieces[idx..idx + len];
                                let run_scales = page_scales.get(idx..idx + len).unwrap_or(&[]);
                                if let Some(storage) = appended(
                                    layout,
                                    (first_pos, len),
                                    (run_pieces, run_scales),
                                    positions,
                                    &owner,
                                )? {
                                    storages.push(storage);
                                    added += 1;
                                }
                                Ok(())
                            };
                        for (idx, pos) in keys {
                            if pos == prev + 1 {
                                prev = pos;
                                run_len += 1;
                            } else {
                                emit_run(run_first, run_idx, run_len)?;
                                run_first = pos;
                                run_idx = idx;
                                prev = pos;
                                run_len = 1;
                            }
                        }
                        emit_run(run_first, run_idx, run_len)?;
                        if added == 0 {
                            return Err(format!(
                                "the blocks from entry {first_entry} hold no position below the \
                                 import's top {top}"
                            ));
                        }
                    } else {
                        // An overwritten class's block is one state: a storage of one entry,
                        // its logical tensors named apart by the block's position.
                        for (block, position) in held.keys().enumerate() {
                            let one = PartEntries {
                                extent: 1,
                                first: 0,
                                entries: 1,
                                pages: &pieces[block..=block],
                                scales: page_scales.get(block..=block).unwrap_or(&[]),
                            };
                            storages.push(
                                layout
                                    .storage(one, &format!("@{position}{owner}"))
                                    .map_err(|error| error.to_string())?,
                            );
                        }
                    }
                }
            }
        }
        stated.push(ManifestRank { gpu, storages });
    }
    Ok(Epoch { ranks: stated })
}

/// The storage of an appended class's part over a consecutive run of `run_len` blocks starting
/// at block `run_first`, whose pages' pieces and scales are `pieces` and `scales`, a block
/// holding `positions` request positions: the entries of the positions below `top`, entry `e`
/// holding positions `e · every` to `(e + 1) · every` where `every = positions / per_page`.
/// Returns `Ok(None)` when the run lies completely at or past `top`. A last block that `top` ends
/// inside holds fewer entries than its pages: its pages past them take no part, and an E4M3
/// page's scale ranges over its held entries alone. `instance` follows every tensor's name.
fn appended(
    layout: &Part,
    (run_first, run_len): (u32, usize),
    (pieces, scales): (&[Vec<Piece>], &[Piece]),
    (positions, top): (u64, u32),
    instance: &str,
) -> Result<Option<Storage>, String> {
    if run_len == 0 {
        return Err("an appended class's import of no block".into());
    }
    if layout.per_page == 0 || positions == 0 || !positions.is_multiple_of(layout.per_page) {
        return Err(format!(
            "a block of {positions} positions in pages of {} entries",
            layout.per_page
        ));
    }
    let every = positions / layout.per_page;
    let first = u64::from(run_first) * layout.per_page;
    // The entries below `top`, of those the blocks hold.
    let below = u64::from(top).div_ceil(every);
    let entries = (run_len as u64 * layout.per_page).min(below.saturating_sub(first));
    if entries == 0 {
        return Ok(None);
    }
    let pages = entries.div_ceil(layout.per_page) as usize;
    let one = PartEntries {
        extent: ENTRIES,
        first,
        entries,
        pages: &pieces[..pages],
        scales: scales.get(..pages).unwrap_or(&[]),
    };
    layout
        .storage(one, instance)
        .map(Some)
        .map_err(|error| error.to_string())
}

/// Where the scale of part `number` of page `index` of a block of `class` lies in the block's host
/// copy, in bytes from its first: the copy holds the block's pages back to back, then one F32
/// for each part stored in E4M3, in the order `class` describes its parts (page by page, each
/// page's parts in order), as the engine stores a block to the host
/// (`engine::storage::pool::layout::Appended::host_scale`).
fn host_scale(class: &ArenaClass, index: usize, number: usize) -> u64 {
    let pages: u64 = class.pages.iter().map(|page| page.bytes).sum();
    let before = class.pages[..index]
        .iter()
        .flat_map(|page| &page.parts)
        .chain(&class.pages[index].parts[..number])
        .filter(|part| part.scaled)
        .count() as u64;
    pages + 4 * before
}

/// Where the `length` bytes from byte `start` of a lent block's host copy lie in a rank's part of
/// the region: the byte ranges that hold them, in order. The pool names a host block by its runs
/// of units (`pages`, each a first byte and a length in the rank's part), and the block's host copy
/// lies in them from its first byte: its pages back to back, in the order `class` states them,
/// then their scales ([`host_scale`]). The bytes past the last scale are the units' rounding,
/// which no copy reads.
fn host_range(
    pages: &[NamedPage],
    class: &ArenaClass,
    (start, length): (u64, u64),
) -> Result<Vec<(u64, u64)>, String> {
    let held: u64 = pages.iter().map(|(_, _, bytes)| bytes).sum();
    let scales = class
        .pages
        .iter()
        .flat_map(|page| &page.parts)
        .filter(|part| part.scaled)
        .count() as u64;
    let needed = class.pages.iter().map(|page| page.bytes).sum::<u64>() + 4 * scales;
    if held < needed {
        return Err(format!(
            "its units hold {held} bytes, where its pages and their scales take {needed}"
        ));
    }
    let mut ranges = Vec::new();
    // The block's byte at which the current run begins.
    let mut base = 0;
    for (_, first, bytes) in pages {
        let from = start.max(base);
        let to = (start + length).min(base + bytes);
        if from < to {
            ranges.push((first + (from - base), to - from));
        }
        base += bytes;
    }
    Ok(ranges)
}

/// Where one rank of a side holds its part of a region: the field its runs hold, its runs, and
/// the host of its Storage Server (`None` for this one).
struct Located<'a> {
    field: &'a str,
    runs: &'a RunIndex<'a>,
    endpoint: Option<&'a str>,
    side: KvTransferRole,
}

impl Located<'_> {
    /// How the manifest binds storage at `location` of this rank: a lender's rank of another
    /// host by its server, every other as local storage (an importing rank of another host is
    /// named by its server once the copies are placed, [`plan`]).
    fn binding(&self, location: Location) -> Binding {
        match (self.side, self.endpoint) {
            (KvTransferRole::Lent, Some(endpoint)) => Binding::Remote {
                endpoint: endpoint.to_owned(),
                at: location,
            },
            _ => Binding::Local { at: location },
        }
    }

    /// The pieces of the `bytes` bytes from byte `start` of a page that lies in the rank's part
    /// of the region as `ranges` (each a first byte and a length, in the page's order), each
    /// piece in one run's storage.
    fn pieces_within(
        &self,
        ranges: &[(u64, u64)],
        start: u64,
        bytes: u64,
    ) -> Result<Vec<Piece>, String> {
        let mut pieces = Vec::new();
        // The page's byte at which the current range begins.
        let mut base = 0;
        for &(first, length) in ranges {
            let from = start.max(base);
            let to = (start + bytes).min(base + length);
            if from < to {
                pieces.extend(self.pieces(first + (from - base), to - from)?);
            }
            base += length;
        }
        if base < start + bytes {
            return Err(format!(
                "bytes {start} to {} of a page of {base} bytes",
                start + bytes
            ));
        }
        Ok(pieces)
    }

    /// The pieces of the `bytes` bytes from byte `start` of the rank's part of the region, each
    /// in one run's storage.
    fn pieces(&self, start: u64, bytes: u64) -> Result<Vec<Piece>, String> {
        let mut pieces = Vec::new();
        let mut done = 0;
        while done < bytes {
            let ((region, offset), left) = self.runs.byte_at(self.field, start + done)?;
            let Region::Tensor {
                key,
                at: Some(location),
            } = region
            else {
                return Err("a run of the arena names no located storage".into());
            };
            let length = (bytes - done).min(left);
            pieces.push(Piece {
                key,
                offset,
                bytes: length,
                binding: self.binding(location),
            });
            done += length;
        }
        Ok(pieces)
    }
}

#[cfg(test)]
mod tests {
    use storage::manifest::Segment;
    use storage::manifest::pages::EntryField;
    use storage::manifest::region::IndexRange as Indices;
    use storage::protocol::{
        ArenaPage, Link, LinkBandwidth, LinkEnd, ReadBandwidth, ScalePlane, UnitLayout, UnitRun,
    };
    use storage::{Key, Location};

    use super::*;

    /// The bytes of one unit of a rank's part of the arena region. A rank's part is eight units
    /// in two storages (runs) of four, so a page across byte `4 * UNIT` crosses the end of a run.
    const UNIT: u64 = 1024;
    /// The key/value heads of the model's attention layers, the elements of a head, and the
    /// bytes of a bfloat16 element.
    const HEADS: u64 = 4;
    const HEAD_DIM: u64 = 8;
    const BF16: u64 = 2;
    /// The bytes of one layer's page of an attention block: its keys, then its values.
    const LAYER: u64 = 512;

    fn key(side: u8, part: u32, storage: u8) -> Key {
        let mut key = [0; 32];
        key[0] = side;
        key[1] = part as u8;
        key[2] = storage;
        Key(key)
    }

    /// The GPU of rank `part` of `side`.
    fn gpu(side: u8, part: u32) -> Gpu {
        [side * 16 + part as u8 + 1; 16]
    }

    /// Where byte `byte` of a rank's part lies: its storage and offset there, as the rank's two
    /// runs of four units hold it.
    fn address(side: u8, part: u32, byte: u64) -> (Key, usize) {
        let unit = byte / UNIT;
        let storage = (unit / 4) as u8;
        let offset = (unit % 4) * UNIT + byte % UNIT;
        (key(side, part, storage), offset as usize)
    }

    /// The key of the scale plane of a rank's field `field` (keys 0, values 1): one plane a
    /// field, which every layer's part of that field uses at its own offset.
    fn plane_key(side: u8, part: u32, field: u32) -> Key {
        key(side, part, 8 + field as u8)
    }

    /// A rank of `side` describing `classes`, its part on the host whose server is `endpoint`,
    /// its scale planes keyed apart from its runs.
    fn rank(side: u8, part: u32, endpoint: Option<&str>, classes: Vec<ArenaClass>) -> Rank {
        let run = |storage: u8| UnitRun {
            field: "arena/0".to_owned(),
            key: key(side, part, storage),
            location: Location::Device {
                gpu: gpu(side, part),
            },
            first: 4 * u32::from(storage),
            count: 4,
            offset: 0,
            bytes: UNIT,
        };
        let paged = classes
            .into_iter()
            .map(|mut class| {
                for plane in &mut class.scales {
                    plane.key = plane_key(side, part, plane.part % 2);
                    plane.location = Location::Device {
                        gpu: gpu(side, part),
                    };
                }
                class
            })
            .collect();
        Rank {
            endpoint: endpoint.map(str::to_owned),
            runs: vec![run(0), run(1)],
            layout: Some(UnitLayout { paged }),
            host_part: None,
        }
    }

    fn whole(extent: u64) -> Vec<Segment> {
        vec![Segment {
            span: Indices::range(0, extent),
            local: 0,
        }]
    }

    /// The heads rank `rank` of `ranks` holds of [`HEADS`]: its block, or the one head
    /// consecutive ranks share when they outnumber the heads.
    fn heads(rank: u32, ranks: u32) -> Segment {
        let (rank, ranks) = (u64::from(rank), u64::from(ranks));
        let span = match ranks <= HEADS {
            true => Indices::range(rank * HEADS / ranks, HEADS / ranks),
            false => Indices::range(rank / (ranks / HEADS), 1),
        };
        Segment { span, local: 0 }
    }

    /// An attention class of two layers on rank `rank` of `ranks`, in blocks of `positions`
    /// positions, one page a block of two layer pages of [`LAYER`] bytes back to back: each
    /// layer's keys from its first byte, then its values from byte 256, each a position's heads
    /// of the rank; in bfloat16, or in E4M3 with a scale plane a field whose indices are layer
    /// pages ([`LAYER`] bytes apart).
    fn attention(rank: u32, ranks: u32, positions: u64, scaled: bool) -> ArenaClass {
        let held = heads(rank, ranks);
        let element = if scaled { 1 } else { BF16 };
        let part = |layer: u64, plane: &str, offset: u64| Part {
            offset: layer * LAYER + offset,
            per_page: positions,
            entry_bytes: held.span.count * HEAD_DIM * element,
            fields: vec![EntryField {
                tensor: format!("kv/{layer}/{plane}/0"),
                dtype: "bfloat16".into(),
                element: BF16,
                offset: 0,
                entry: vec![HEADS, HEAD_DIM],
                dims: vec!["dim0".into(), "dim1".into()],
                units: vec![1, 0],
                held: vec![vec![held], whole(HEAD_DIM)],
                strides: vec![HEAD_DIM, 1],
            }],
            scaled,
            local: false,
        };
        // Parts layer by layer, each layer's keys then values: part `2 · layer + field`.
        let scales = match scaled {
            true => (0..4)
                .map(|part| ScalePlane {
                    part,
                    key: Key([0; 32]),
                    location: Location::Host { numa_node: None },
                    offset: u64::from(part / 2) * LAYER,
                    align: LAYER,
                })
                .collect(),
            false => Vec::new(),
        };
        ArenaClass {
            class: 0,
            // A position an entry.
            positions,
            pages: vec![ArenaPage {
                bytes: 2 * LAYER,
                parts: (0..2)
                    .flat_map(|layer| [part(layer, "keys", 0), part(layer, "values", 256)])
                    .collect(),
            }],
            scales,
        }
    }

    /// A gated delta network's class of two layers on rank `rank` of `ranks`, one page a block:
    /// each layer's convolution window (three rows of the rank's query, key and value channels
    /// side by side), then its matrices (the rank's value heads), the layers 256 bytes apart.
    fn recurrent(rank: u32, ranks: u32) -> ArenaClass {
        let share = |extent: u64| {
            let each = extent / u64::from(ranks);
            Segment {
                span: Indices::range(u64::from(rank) * each, each),
                local: 0,
            }
        };
        let row: u64 = (8 + 8 + 16) / u64::from(ranks);
        let mut parts = Vec::new();
        for layer in 0..2_u64 {
            let mut within = 0;
            let window = [8, 8, 16]
                .into_iter()
                .enumerate()
                .map(|(index, extent)| {
                    let slice = share(extent);
                    let field = EntryField {
                        tensor: format!("gdn/{layer}/conv/{index}"),
                        dtype: "bfloat16".into(),
                        element: BF16,
                        offset: within * BF16,
                        entry: vec![3, extent],
                        dims: vec!["dim0".into(), "dim1".into()],
                        units: vec![0, 1],
                        held: vec![whole(3), vec![slice]],
                        strides: vec![row, 1],
                    };
                    within += slice.span.count;
                    field
                })
                .collect();
            let matrices = EntryField {
                tensor: format!("gdn/{layer}/matrix/0"),
                dtype: "bfloat16".into(),
                element: BF16,
                offset: 0,
                entry: vec![4, 32],
                dims: vec!["dim0".into(), "dim1".into()],
                units: vec![1, 0],
                held: vec![vec![share(4)], whole(32)],
                strides: vec![32, 1],
            };
            let state = |offset: u64, fields: Vec<EntryField>, entry_bytes| Part {
                offset: layer * 512 + offset,
                per_page: 1,
                entry_bytes,
                fields,
                scaled: false,
                local: false,
            };
            parts.push(state(0, window, 3 * row * BF16));
            parts.push(state(256, vec![matrices], 4 / u64::from(ranks) * 32 * BF16));
        }
        ArenaClass {
            class: 1,
            positions: 0,
            pages: vec![ArenaPage { bytes: 1024, parts }],
            scales: Vec::new(),
        }
    }

    /// The bytes of every storage of a side, by key.
    type Memory = BTreeMap<Key, Vec<u8>>;

    fn memory(side: u8, ranks: u32) -> Memory {
        (0..ranks)
            .flat_map(|part| [0, 1, 8, 9].map(|storage| key(side, part, storage)))
            .map(|key| (key, vec![0; (4 * UNIT) as usize]))
            .collect()
    }

    /// Byte `byte` of logical element `index` of tensor `tensor`: the content every layout
    /// holds a part of.
    fn content(tensor: &str, index: &[u64], byte: u64) -> u8 {
        let mut value = tensor
            .bytes()
            .fold(17_u64, |hash, byte| hash.wrapping_mul(31) ^ u64::from(byte));
        for coordinate in index {
            value = value.wrapping_mul(1_000_003).wrapping_add(coordinate + 1);
        }
        (value.wrapping_mul(7).wrapping_add(byte) % 251) as u8
    }

    /// Writes a class's blocks, `pages[b]` the offset (in every rank's part) of block `b`'s
    /// pages, at `positions[b]`, as ranks laid out as `classes` hold them, an appended class's
    /// entries of the request positions below `top` alone; an E4M3 page's scale in its plane, a
    /// byte pattern of the page's.
    fn write(
        memory: &mut Memory,
        side: u8,
        classes: &[ArenaClass],
        (positions, pages): (&[u32], &[Vec<u64>]),
        top: u32,
    ) {
        for (part, class) in classes.iter().enumerate() {
            let part = part as u32;
            for (position, at) in positions.iter().zip(pages) {
                for (index, page) in class.pages.iter().enumerate() {
                    for (number, layout) in page.parts.iter().enumerate() {
                        let instance = match class.appended() {
                            true => String::new(),
                            false => format!("@{position}"),
                        };
                        let first = match class.appended() {
                            true => u64::from(*position) * layout.per_page,
                            false => 0,
                        };
                        for entry in 0..layout.per_page {
                            let every = class.positions / layout.per_page.max(1);
                            if class.appended() && (first + entry) * every >= u64::from(top) {
                                continue;
                            }
                            for field in &layout.fields {
                                let tensor = format!("{}{instance}", field.tensor);
                                let element = if layout.scaled { 1 } else { field.element };
                                let local = field.local();
                                let count: u64 = local.iter().product();
                                for flat in 0..count {
                                    // The local index, row-major, and its logical index.
                                    let mut rest = flat;
                                    let mut index_of = vec![0; local.len()];
                                    for dim in (0..local.len()).rev() {
                                        index_of[dim] = rest % local[dim];
                                        rest /= local[dim];
                                    }
                                    let mut logical = vec![first + entry];
                                    for (dim, at) in index_of.iter().enumerate() {
                                        logical.push(field.held[dim][0].span.index(*at));
                                    }
                                    let within: u64 = index_of
                                        .iter()
                                        .zip(&field.strides)
                                        .map(|(at, stride)| at * stride)
                                        .sum();
                                    let base = at[index]
                                        + layout.offset
                                        + entry * layout.entry_bytes
                                        + field.offset
                                        + within * element;
                                    for byte in 0..element {
                                        let (key, offset) = address(side, part, base + byte);
                                        memory.get_mut(&key).unwrap()[offset] =
                                            content(&tensor, &logical, byte);
                                    }
                                }
                            }
                        }
                        if layout.scaled {
                            let plane = class
                                .scales
                                .iter()
                                .find(|plane| plane.part as usize == number)
                                .unwrap();
                            let offset = (4 * ((at[index] + plane.offset) / plane.align)) as usize;
                            let tensor = &layout.fields[0].tensor;
                            let page_number = first / layout.per_page;
                            for byte in 0..4 {
                                memory
                                    .get_mut(&plane_key(side, part, plane.part % 2))
                                    .unwrap()[offset + byte] = content(
                                    tensor,
                                    &[page_number, u64::from(u32::MAX)],
                                    byte as u64,
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    /// What the importer laid out as `to` holds after an import cuts E4M3 pages that one rank lent
    /// in blocks of `lent_positions` positions ([`write`]) into its blocks `imported`, of the
    /// request positions below `top`: its E4M3 values of those positions as its own layout holds
    /// them, and in each of its pages' places in its scale planes the scale of the lender's page
    /// that holds the page's positions.
    fn cut_from(lent_positions: u64, to: &[ArenaClass], imported: Placed<'_>, top: u32) -> Memory {
        let mut expected = memory(2, to.len() as u32);
        write(&mut expected, 2, to, imported, top);
        for (part, class) in to.iter().enumerate() {
            for (position, at) in imported.0.iter().zip(imported.1) {
                let lender_page = u64::from(*position) * class.positions / lent_positions;
                for (number, held) in class.pages[0].parts.iter().enumerate() {
                    let plane = class
                        .scales
                        .iter()
                        .find(|plane| plane.part as usize == number)
                        .unwrap();
                    let offset = (4 * ((at[0] + plane.offset) / plane.align)) as usize;
                    let scales = expected
                        .get_mut(&plane_key(2, part as u32, plane.part % 2))
                        .unwrap();
                    for byte in 0..4 {
                        scales[offset + byte] = content(
                            &held.fields[0].tensor,
                            &[lender_page, u64::from(u32::MAX)],
                            byte as u64,
                        );
                    }
                }
            }
        }
        expected
    }

    /// Runs `spans` as the Transfer Server runs them: row by row at the pitches.
    fn run(spans: &[Span], from: &Memory, into: &mut Memory) {
        let key = |region: &Region| match region {
            Region::Remote { region, .. } => match region.as_ref() {
                Region::Tensor { key, .. } => *key,
                other => panic!("a span names a tensor, not {other:?}"),
            },
            Region::Tensor { key, .. } => *key,
            other => panic!("a span names a tensor, not {other:?}"),
        };
        for span in spans {
            for row in 0..span.rows {
                let start = (span.source_offset + row * span.source_pitch) as usize;
                let bytes = from[&key(&span.source)][start..start + span.bytes as usize].to_vec();
                let at = (span.destination_offset + row * span.destination_pitch) as usize;
                into.get_mut(&key(&span.destination)).unwrap()[at..at + bytes.len()]
                    .copy_from_slice(&bytes);
            }
        }
    }

    /// The lender's ranks `ranks`, every lent block of which lies in `region`.
    fn lender(region: &str, ranks: &RankMap) -> Lender {
        [(region.to_owned(), ranks.clone())].into()
    }

    fn side(side: u8, endpoint: Option<&str>, classes: &[ArenaClass]) -> RankMap {
        classes
            .iter()
            .enumerate()
            .map(|(part, class)| {
                (
                    part as u32,
                    Arc::new(rank(side, part as u32, endpoint, vec![class.clone()])),
                )
            })
            .collect()
    }

    /// The blocks at `positions` of `class`'s pages at `offsets` (one offset a page of a block),
    /// each page of `bytes`.
    fn named(offsets: &[Vec<u64>], bytes: u64) -> Vec<Vec<NamedPage>> {
        offsets
            .iter()
            .map(|pages| {
                pages
                    .iter()
                    .map(|offset| ("kv".to_owned(), *offset, bytes))
                    .collect()
            })
            .collect()
    }

    /// One class's blocks of a handoff: the lent blocks at `lent` (positions and page offsets)
    /// and the imported ones at `imported`.
    type Placed<'a> = (&'a [u32], &'a [Vec<u64>]);

    /// The importing host's calibration: every link of its GPUs among themselves (a copy within
    /// a GPU over the link from it to itself), and READs from another host into each.
    fn measured_links(ranks: u32) -> CopyCosts {
        let gpus: Vec<Gpu> = (0..ranks).map(|part| gpu(2, part)).collect();
        let links = gpus
            .iter()
            .flat_map(|source| {
                gpus.iter().map(move |destination| LinkBandwidth {
                    link: Link {
                        source: LinkEnd::Device { gpu: *source },
                        destination: LinkEnd::Device { gpu: *destination },
                    },
                    bytes_per_second: if source == destination {
                        2_000_000_000_000
                    } else {
                        600_000_000_000
                    },
                })
            })
            .collect();
        let reads = gpus
            .iter()
            .map(|gpu| ReadBandwidth {
                destination: LinkEnd::Device { gpu: *gpu },
                bytes_per_second: 40_000_000_000,
            })
            .collect();
        CopyCosts {
            bandwidths: Bandwidths {
                links,
                reads,
                ..Bandwidths::default()
            },
            task_ns: Some(10_000),
        }
    }

    /// The spans of the handoff of class `class`'s `lent` blocks laid out as `from` (ranks of
    /// another host) into its `imported` blocks laid out as `to` (this host's), of the request
    /// positions below `top`.
    fn plan(
        (from, to): (&[ArenaClass], &[ArenaClass]),
        (lent, imported): (Placed<'_>, Placed<'_>),
        top: u32,
    ) -> Result<Vec<Span>, String> {
        costed((from, to), (lent, imported), top).map(|plan| plan.spans)
    }

    /// The copy plan of [`plan`]'s handoff, with its costs.
    fn costed(
        (from, to): (&[ArenaClass], &[ArenaClass]),
        (lent, imported): (Placed<'_>, Placed<'_>),
        top: u32,
    ) -> Result<super::Plan, String> {
        let (lent_pages, imported_pages) = (
            named(lent.1, from[0].pages[0].bytes),
            named(imported.1, to[0].pages[0].bytes),
        );
        let blocks = Blocks {
            class: to[0].class,
            lent: lent
                .0
                .iter()
                .zip(&lent_pages)
                .map(|(position, pages)| (*position, pages.as_slice()))
                .collect(),
            imported: imported
                .0
                .iter()
                .zip(&imported_pages)
                .map(|(position, pages)| (*position, pages.as_slice()))
                .collect(),
        };
        let measured = measured_links(to.len() as u32);
        super::plan(
            &lender("kv", &side(1, Some("lender:1"), from)),
            &side(2, None, to),
            &[blocks],
            (
                if top == u32::MAX {
                    super::ImportSpan::WholeBlocks
                } else {
                    super::ImportSpan::Prefix(top)
                },
                Transport::Nixl,
            ),
            &measured,
        )
    }

    /// Lends blocks laid out as `from` into blocks laid out as `to`, of the request positions
    /// below `top`, and compares what the copies wrote with those positions written directly in
    /// the destination's layout. The lender's blocks hold every entry of theirs, so a position
    /// the import does not bring is one it must not write. Returns the spans.
    fn transfer_through(
        (from, to): (&[ArenaClass], &[ArenaClass]),
        (lent, imported): (Placed<'_>, Placed<'_>),
        top: u32,
    ) -> Vec<Span> {
        let mut source = memory(1, from.len() as u32);
        write(&mut source, 1, from, lent, u32::MAX);
        let placed = plan((from, to), (lent, imported), top).unwrap();

        let mut copied = memory(2, to.len() as u32);
        run(&placed, &source, &mut copied);
        let mut expected = memory(2, to.len() as u32);
        write(&mut expected, 2, to, imported, top);
        assert_eq!(
            copied,
            expected,
            "{} ranks into {}: the copies write the destination's layout",
            from.len(),
            to.len()
        );
        placed
    }

    /// [`transfer_through`] of every position the imported blocks hold.
    fn transfer(
        (from, to): (&[ArenaClass], &[ArenaClass]),
        (lent, imported): (Placed<'_>, Placed<'_>),
    ) -> Vec<Span> {
        let blocks = imported.0.last().map_or(0, |last| u64::from(*last) + 1);
        let top = u32::try_from(blocks * to[0].positions).unwrap_or(u32::MAX);
        let top = if to[0].appended() { top } else { u32::MAX };
        transfer_through((from, to), (lent, imported), top)
    }

    fn attention_ranks(ranks: u32, positions: u64, scaled: bool) -> Vec<ArenaClass> {
        (0..ranks)
            .map(|rank| attention(rank, ranks, positions, scaled))
            .collect()
    }

    fn recurrent_ranks(ranks: u32) -> Vec<ArenaClass> {
        (0..ranks).map(|rank| recurrent(rank, ranks)).collect()
    }

    /// Blocks at positions `0..offsets.len()`, block `b`'s one page at `offsets[b]`.
    fn blocks(offsets: &[u64]) -> (Vec<u32>, Vec<Vec<u64>>) {
        (
            (0..offsets.len() as u32).collect(),
            offsets.iter().map(|offset| vec![*offset]).collect(),
        )
    }

    /// An attention page of one rank's every head splits over two ranks' halves of them, and two
    /// ranks' halves gather into one rank's page: each destination position's heads come from
    /// the rank that holds them, a pitched copy of every position.
    #[test]
    fn attention_pages_reshard_their_heads_between_one_rank_and_two() {
        let (lent, imported) = (blocks(&[0, 1024]), blocks(&[2048, 3072]));
        let pages = (
            (&lent.0[..], &lent.1[..]),
            (&imported.0[..], &imported.1[..]),
        );

        let split = transfer(
            (&attention_ranks(1, 4, false), &attention_ranks(2, 4, false)),
            pages,
        );
        assert!(split.iter().all(|span| span.rows > 1));
        transfer(
            (&attention_ranks(2, 4, false), &attention_ranks(1, 4, false)),
            pages,
        );
    }

    /// Two heads held by four ranks, each head by two of them, gather into one rank's page and
    /// split back: a destination's heads are read from ranks that hold them.
    #[test]
    fn replicated_heads_are_read_from_ranks_that_hold_them() {
        let two_heads = |rank: u32, ranks: u32| {
            let mut class = attention(rank, ranks, 4, false);
            for page in &mut class.pages {
                for part in &mut page.parts {
                    let span = match ranks {
                        4 => Indices::range(u64::from(rank) / 2, 1),
                        _ => Indices::range(0, 2),
                    };
                    part.entry_bytes = span.count * HEAD_DIM * BF16;
                    part.fields[0].entry = vec![2, HEAD_DIM];
                    part.fields[0].held[0] = vec![Segment { span, local: 0 }];
                }
            }
            class
        };
        let four: Vec<ArenaClass> = (0..4).map(|rank| two_heads(rank, 4)).collect();
        let one = vec![two_heads(0, 1)];
        let (lent, imported) = (blocks(&[0, 1024]), blocks(&[2048, 3072]));
        let pages = (
            (&lent.0[..], &lent.1[..]),
            (&imported.0[..], &imported.1[..]),
        );
        transfer((&four, &one), pages);
        transfer((&one, &four), pages);
        transfer((&four, &four), pages);
    }

    /// Every byte of the importer's blocks arrives once: between layouts that replicate heads
    /// over more ranks than they hold, on either side, the copies move exactly the fewest bytes
    /// the importer's blocks need, in a positive time the calibrated rates bound.
    #[test]
    fn a_plan_moves_the_fewest_bytes_its_importer_needs() {
        let two_heads = |rank: u32, ranks: u32| {
            let mut class = attention(rank, ranks, 4, false);
            for page in &mut class.pages {
                for part in &mut page.parts {
                    let span = match ranks {
                        4 => Indices::range(u64::from(rank) / 2, 1),
                        _ => Indices::range(0, 2),
                    };
                    part.entry_bytes = span.count * HEAD_DIM * BF16;
                    part.fields[0].entry = vec![2, HEAD_DIM];
                    part.fields[0].held[0] = vec![Segment { span, local: 0 }];
                }
            }
            class
        };
        let four: Vec<ArenaClass> = (0..4).map(|rank| two_heads(rank, 4)).collect();
        let one = vec![two_heads(0, 1)];
        let (lent, imported) = (blocks(&[0, 1024]), blocks(&[2048, 3072]));
        let pages = (
            (&lent.0[..], &lent.1[..]),
            (&imported.0[..], &imported.1[..]),
        );
        for (from, to) in [(&four, &one), (&one, &four), (&four, &four)] {
            let plan = costed((from, to), pages, u32::MAX).unwrap();
            assert!(plan.minimum > 0);
            assert_eq!(
                plan.moved,
                plan.minimum,
                "{} ranks into {}",
                from.len(),
                to.len()
            );
            assert!(plan.bound > 0.0);
        }
    }

    /// A convolution window's row holds the rank's query, key and value channels side by side,
    /// three logical tensors: each is resharded on its own between one rank and two, the
    /// matrices by their heads, and a live state apart from a checkpoint.
    #[test]
    fn a_window_of_three_slices_reshards_each_slice_on_its_own() {
        let lent = (vec![0, 3], vec![vec![0], vec![1024]]);
        let imported = (vec![0, 3], vec![vec![2048], vec![3072]]);
        let pages = (
            (&lent.0[..], &lent.1[..]),
            (&imported.0[..], &imported.1[..]),
        );
        transfer((&recurrent_ranks(1), &recurrent_ranks(2)), pages);
        transfer((&recurrent_ranks(2), &recurrent_ranks(1)), pages);
        transfer((&recurrent_ranks(2), &recurrent_ranks(2)), pages);
    }

    /// A page across the end of a run of its rank's units continues in the next run's storage:
    /// its bytes are copied into each, whichever side the page crosses on.
    #[test]
    fn a_page_across_the_end_of_a_run_is_copied_into_each_run() {
        // Byte 4 · UNIT is where the second run begins.
        let lent = blocks(&[4 * UNIT - 200, 0]);
        let imported = blocks(&[2048, 4 * UNIT - 100]);
        let pages = (
            (&lent.0[..], &lent.1[..]),
            (&imported.0[..], &imported.1[..]),
        );
        let placed = transfer(
            (&attention_ranks(1, 4, false), &attention_ranks(2, 4, false)),
            pages,
        );
        let storages: std::collections::BTreeSet<u8> = placed
            .iter()
            .filter_map(|span| match &span.source {
                Region::Remote { region, .. } => match region.as_ref() {
                    Region::Tensor { key, .. } => Some(key.0[2]),
                    _ => None,
                },
                _ => None,
            })
            .collect();
        assert_eq!(storages.len(), 2);
    }

    /// Equal layouts copy each part whole, and consecutive bytes join: one rank's two
    /// consecutive blocks of adjacent pages are one copy.
    #[test]
    fn equal_layouts_copy_whole_parts_and_join_consecutive_ones() {
        let (lent, imported) = (blocks(&[0, 1024]), blocks(&[2048, 3072]));
        let pages = (
            (&lent.0[..], &lent.1[..]),
            (&imported.0[..], &imported.1[..]),
        );
        let one = transfer(
            (&attention_ranks(1, 4, false), &attention_ranks(1, 4, false)),
            pages,
        );
        assert_eq!(one.len(), 1);
        assert_eq!((one[0].bytes, one[0].rows), (2048, 1));
    }

    /// Blocks of 4 positions become blocks of 2 and blocks of 2 become blocks of 4, with heads
    /// resharded alike: the importer's blocks hold the lender's positions, a last block past the
    /// request's positions holding none there.
    #[test]
    fn blocks_of_one_page_size_become_blocks_of_another() {
        // Two lent blocks of 4 positions: 8 positions, four imported blocks of 2.
        let lent = blocks(&[0, 1024]);
        let imported = blocks(&[2048, 3072, 4096, 5120]);
        let pages = (
            (&lent.0[..], &lent.1[..]),
            (&imported.0[..], &imported.1[..]),
        );
        transfer(
            (&attention_ranks(2, 4, false), &attention_ranks(1, 2, false)),
            pages,
        );

        // Three lent blocks of 2 positions, the request's six, into two imported blocks of 4:
        // the second's last two positions are not written.
        let lent = blocks(&[0, 1024, 2048]);
        let imported = blocks(&[4096, 5120]);
        transfer_through(
            (&attention_ranks(1, 2, false), &attention_ranks(2, 4, false)),
            ((&lent.0, &lent.1), (&imported.0, &imported.1)),
            6,
        );
    }

    /// An import brings the request's positions below its top alone: a last block it ends inside
    /// keeps its entries past the top unwritten, however many the lender's block holds, between
    /// equal layouts and between resharded ones.
    #[test]
    fn an_import_brings_the_positions_below_its_top_alone() {
        let (lent, imported) = (blocks(&[0, 1024]), blocks(&[2048, 3072]));
        let pages = (
            (&lent.0[..], &lent.1[..]),
            (&imported.0[..], &imported.1[..]),
        );
        transfer_through(
            (&attention_ranks(1, 4, false), &attention_ranks(1, 4, false)),
            pages,
            6,
        );
        transfer_through(
            (&attention_ranks(1, 4, false), &attention_ranks(2, 4, false)),
            pages,
            5,
        );
        let Err(refused) = plan(
            (&attention_ranks(1, 4, false), &attention_ranks(1, 4, false)),
            pages,
            0,
        ) else {
            panic!("an import of no position is planned");
        };
        assert!(refused.contains("no position below"), "{refused}");
    }

    /// An E4M3 page of the same layout copies its values and its scale, which lies in the
    /// lender's scale plane at the layer page's index, into the importer's page and scale plane.
    #[test]
    fn e4m3_pages_copy_their_scales_from_plane_to_plane() {
        let (lent, imported) = (blocks(&[0, 1024]), blocks(&[2048, 3072]));
        let pages = (
            (&lent.0[..], &lent.1[..]),
            (&imported.0[..], &imported.1[..]),
        );
        let placed = transfer(
            (&attention_ranks(2, 4, true), &attention_ranks(2, 4, true)),
            pages,
        );
        assert!(placed.iter().any(|span| matches!(
            &span.destination,
            Region::Tensor { key, .. } if key.0[2] >= 8
        )));
    }

    /// A destination's region no source rank holds refuses the import, the refusal naming the
    /// region and both layouts.
    #[test]
    fn uncovered_regions_are_refused_with_both_layouts() {
        let (lent, imported) = (blocks(&[0, 1024]), blocks(&[2048, 3072]));
        let pages = (
            (&lent.0[..], &lent.1[..]),
            (&imported.0[..], &imported.1[..]),
        );
        // The lender's rank of the second half of the heads is missing.
        let half = vec![attention(0, 2, 4, false)];
        let Err(refused) = plan((&half, &attention_ranks(1, 4, false)), pages, 8) else {
            panic!("a half of the heads is planned");
        };
        assert!(refused.contains("no rank of the lender holds"), "{refused}");
        assert!(
            refused.contains("the lender's layout: 1 ranks"),
            "{refused}"
        );
        assert!(
            refused.contains("the importer's layout: 1 ranks"),
            "{refused}"
        );
    }

    /// A lender of another host reached by no READ the importing host's calibration timed
    /// reaches no importing GPU: every region it would bring is missing.
    #[test]
    fn a_lender_no_measured_link_reaches_is_refused() {
        let (lent, imported) = (blocks(&[0, 1024]), blocks(&[2048, 3072]));
        let lent_pages = named(&lent.1, 2 * LAYER);
        let imported_pages = named(&imported.1, 2 * LAYER);
        let blocks = Blocks {
            class: 0,
            lent: (0..2).zip(lent_pages.iter().map(Vec::as_slice)).collect(),
            imported: (0..2)
                .zip(imported_pages.iter().map(Vec::as_slice))
                .collect(),
        };
        let mut measured = measured_links(1);
        measured.bandwidths.reads.clear();
        let Err(refused) = super::plan(
            &lender(
                "kv",
                &side(1, Some("lender:1"), &attention_ranks(1, 4, false)),
            ),
            &side(2, None, &attention_ranks(1, 4, false)),
            &[blocks],
            (super::ImportSpan::Prefix(8), Transport::Nixl),
            &measured,
        ) else {
            panic!("an unreachable lender is planned");
        };
        assert!(refused.contains("no rank of the lender holds"), "{refused}");
    }

    /// A local lender whose importing layout spans onto remote ranks of another host (for example
    /// expanding TP4 on this host into TP8 across this host and a peer host) refuses unmeasured
    /// remote destination GPUs rather than fabricating a fallback bandwidth from local reads, and
    /// plans once real cross-host READ rates for those remote destination GPUs are measured.
    #[test]
    fn a_local_lender_reaches_remote_importing_ranks() {
        let (lent, imported) = (blocks(&[0, 1024]), blocks(&[2048, 3072]));
        let lent_pages = named(&lent.1, 2 * LAYER);
        let imported_pages = named(&imported.1, 2 * LAYER);
        let blocks = Blocks {
            class: 0,
            lent: (0..2).zip(lent_pages.iter().map(Vec::as_slice)).collect(),
            imported: (0..2)
                .zip(imported_pages.iter().map(Vec::as_slice))
                .collect(),
        };
        // Lender: 2 local ranks on this host (GPUs `(2, 0)` and `(2, 1)`).
        let lent_classes = attention_ranks(2, 4, false);
        let source: RankMap = lent_classes
            .iter()
            .enumerate()
            .map(|(part, class)| {
                (
                    part as u32,
                    Arc::new(rank(2, part as u32, None, vec![class.clone()])),
                )
            })
            .collect();
        // Importer: 4 ranks — parts 0..2 local on this host (GPUs `(2, 0..2)`), parts 2..4 remote
        // on `peer:1` (GPUs `(3, 2..4)`, absent from this host's `measured_links(2)` calibration).
        let imported_classes = attention_ranks(4, 4, false);
        let destination: RankMap = imported_classes
            .iter()
            .enumerate()
            .map(|(part, class)| {
                let p = part as u32;
                let (host_tag, endpoint) = if part < 2 {
                    (2, None)
                } else {
                    (3, Some("peer:1"))
                };
                (
                    p,
                    Arc::new(rank(host_tag, p, endpoint, vec![class.clone()])),
                )
            })
            .collect();

        // With only this host's calibration (even though host 2 has local reads), the remote
        // destination GPUs `(3, 2)` and `(3, 3)` are unmeasured and MUST be refused rather than
        // synthesized from the minimum local read rate.
        let mut measured = measured_links(2);
        let Err(refused) = super::plan(
            &lender("kv", &source),
            &destination,
            std::slice::from_ref(&blocks),
            (super::ImportSpan::Prefix(8), Transport::Nixl),
            &measured,
        ) else {
            panic!("unmeasured remote importing GPUs must be refused without fabricated fallback");
        };
        assert!(refused.contains("Unreachable"), "{refused}");

        // Once the peer host's real measured cross-host READ rates for GPUs `(3, 2)` and `(3, 3)`
        // are merged into the calibration, planning succeeds and routes those spans to `peer:1`.
        for p in 2..4u32 {
            measured.bandwidths.reads.push(ReadBandwidth {
                destination: LinkEnd::Device { gpu: gpu(3, p) },
                bytes_per_second: 12_500_000_000,
            });
        }
        let planned = super::plan(
            &lender("kv", &source),
            &destination,
            std::slice::from_ref(&blocks),
            (super::ImportSpan::Prefix(8), Transport::Nixl),
            &measured,
        )
        .expect("local lender must reach remote importing ranks once peer reads are measured");
        assert!(
            planned.spans.iter().any(|span| matches!(
                &span.destination,
                Region::Remote { endpoint, .. } if endpoint == "peer:1"
            )),
            "remote importing ranks must produce spans routed to peer:1: {:?}",
            planned.spans
        );
        assert!(
            planned
                .spans
                .iter()
                .any(|span| matches!(&span.destination, Region::Tensor { .. })),
            "local importing ranks must keep local Tensor spans: {:?}",
            planned.spans
        );
    }

    /// An E4M3 page gathering the heads of two lending ranks' pages, or a part of another element
    /// type, converts, which copies alone do not bring: the import is refused, the refusal
    /// stating why.
    #[test]
    fn conversions_are_refused() {
        let (lent, imported) = (blocks(&[0, 1024]), blocks(&[2048, 3072]));
        let pages = (
            (&lent.0[..], &lent.1[..]),
            (&imported.0[..], &imported.1[..]),
        );
        for (from, to, why) in [
            (
                attention_ranks(2, 4, true),
                attention_ranks(1, 4, true),
                "would hold entries or heads of several of the lender's pages",
            ),
            (
                attention_ranks(1, 4, false),
                attention_ranks(1, 4, true),
                "the lender stores as bfloat16 and the importer as E4M3 pages of bfloat16",
            ),
            (
                attention_ranks(1, 4, true),
                attention_ranks(1, 4, false),
                "the lender stores as E4M3 pages of bfloat16 and the importer as bfloat16",
            ),
        ] {
            let Err(refused) = plan((&from, &to), pages, 6) else {
                panic!("a conversion is planned as copies");
            };
            assert!(refused.contains("converts"), "{refused}");
            assert!(refused.contains(why), "{refused}");
        }
    }

    /// E4M3 pages one rank lends in blocks of four positions split into the pages of two
    /// tensor-parallel ranks, of blocks of two positions, or both, by copies alone, the last
    /// page each side holds partial: every importing page holds the E4M3 bytes of its positions
    /// and heads as the lender's page holding them does, and that lender page's scale in its own
    /// place of the importer's scale plane. Gathering those pages back into the lender's layout
    /// would quantize the values of several pages under one scale anew: it is refused, the
    /// refusal saying so.
    #[test]
    fn e4m3_pages_split_into_more_ranks_and_smaller_blocks_by_copies() {
        let top = 7;
        let lent = blocks(&[0, 1024]);
        let from = attention_ranks(1, 4, true);
        let mut source = memory(1, 1);
        write(&mut source, 1, &from, (&lent.0, &lent.1), u32::MAX);
        for (ranks, positions) in [(2, 4), (1, 2), (2, 2)] {
            let layout = format!("TP{ranks} blocks of {positions}");
            let to = attention_ranks(ranks, positions, true);
            let offsets: Vec<u64> = (0..8 / positions)
                .map(|block| 2048 + block * 1024)
                .collect();
            let imported = blocks(&offsets);
            let pages = (
                (&lent.0[..], &lent.1[..]),
                (&imported.0[..], &imported.1[..]),
            );

            let placed = plan((&from, &to), pages, top)
                .unwrap_or_else(|refused| panic!("{layout}: {refused}"));
            let mut copied = memory(2, ranks);
            run(&placed, &source, &mut copied);

            assert_eq!(
                copied,
                cut_from(4, &to, (&imported.0, &imported.1), top),
                "{layout}: the copies write the lender's E4M3 bytes and scales"
            );

            let Err(refused) = plan((&to, &from), (pages.1, pages.0), top) else {
                panic!("{layout} gathered into one rank's blocks of four is planned");
            };
            assert!(
                refused.contains("several of the lender's pages"),
                "{layout}: {refused}"
            );
        }
    }

    /// Non-consecutive appended blocks (for instance when dual-arena regions split a request's
    /// blocks between `kv_ro` and `kv_rw`, or when partial adoption leaves gaps) are partitioned
    /// into maximal consecutive runs and copied bit-for-bit across differing TP layouts.
    #[test]
    fn non_consecutive_appended_blocks_plan_across_tp_layouts() {
        // Non-consecutive block positions: run [0..=1] and isolated block [5].
        let lent = (vec![0, 1, 5], vec![vec![0], vec![1024], vec![2048]]);
        let imported = (vec![0, 1, 5], vec![vec![4096], vec![5120], vec![6144]]);
        let pages = (
            (&lent.0[..], &lent.1[..]),
            (&imported.0[..], &imported.1[..]),
        );
        transfer(
            (&attention_ranks(2, 4, false), &attention_ranks(1, 4, false)),
            pages,
        );
        transfer(
            (&attention_ranks(1, 4, false), &attention_ranks(2, 4, false)),
            pages,
        );
    }

    /// Cached 1-block templates produce bit-for-bit identical copied memory, exact `moved` and
    /// `minimum` costs, and reuse the cached template across subsequent imports with different
    /// block offsets and block counts (including cross-TP, replicated GQA heads, overwritten GDN,
    /// non-consecutive blocks, run-boundary crossings, and remote importing ranks), while cleanly
    /// falling back to uncached `Manifest::compute` for partial `top`, re-paged block sizes, and
    /// E4M3 scaled layouts.
    #[test]
    fn template_cache_matches_uncached_plan_across_layouts_and_reuses_templates() {
        let mut cache = TemplateCache::new();

        let assert_cached_eq = |cache: &mut TemplateCache,
                                from: &[ArenaClass],
                                to: &[ArenaClass],
                                lent: Placed<'_>,
                                imported: Placed<'_>,
                                expect_exact_spans: bool| {
            let lent_pages = named(lent.1, from[0].pages[0].bytes);
            let imported_pages = named(imported.1, to[0].pages[0].bytes);
            let blocks = Blocks {
                class: to[0].class,
                lent: lent
                    .0
                    .iter()
                    .zip(&lent_pages)
                    .map(|(p, pages)| (*p, pages.as_slice()))
                    .collect(),
                imported: imported
                    .0
                    .iter()
                    .zip(&imported_pages)
                    .map(|(p, pages)| (*p, pages.as_slice()))
                    .collect(),
            };
            let src_ranks = side(1, Some("lender:1"), from);
            let dst_ranks = side(2, None, to);
            let measured = measured_links(to.len() as u32);
            let uncached = super::plan(
                &lender("kv", &src_ranks),
                &dst_ranks,
                std::slice::from_ref(&blocks),
                (super::ImportSpan::WholeBlocks, Transport::Nixl),
                &measured,
            )
            .expect("uncached plan");
            let cached = super::plan_cached(
                &lender("kv", &src_ranks),
                &dst_ranks,
                std::slice::from_ref(&blocks),
                (super::ImportSpan::WholeBlocks, Transport::Nixl),
                &measured,
                cache,
            )
            .expect("cached plan");

            assert_eq!(cached.moved, uncached.moved);
            assert_eq!(cached.minimum, uncached.minimum);
            assert!(
                (cached.bound - uncached.bound).abs() <= 1e-9 * uncached.bound.max(1.0),
                "bound mismatch: cached={} uncached={}",
                cached.bound,
                uncached.bound
            );
            if expect_exact_spans {
                assert_eq!(cached.spans, uncached.spans);
            }

            let mut src_mem = memory(1, from.len() as u32);
            write(&mut src_mem, 1, from, lent, u32::MAX);
            let mut dst_uncached = memory(2, to.len() as u32);
            let mut dst_cached = memory(2, to.len() as u32);
            run(&uncached.spans, &src_mem, &mut dst_uncached);
            run(&cached.spans, &src_mem, &mut dst_cached);
            assert_eq!(dst_cached, dst_uncached);
        };

        // 1. Equal layout & cross-TP attention (miss then hit with different block offsets/counts).
        let (l1, i1) = (blocks(&[0, 1024]), blocks(&[2048, 3072]));
        assert_cached_eq(
            &mut cache,
            &attention_ranks(1, 4, false),
            &attention_ranks(1, 4, false),
            (&l1.0, &l1.1),
            (&i1.0, &i1.1),
            true,
        );

        // Second import of same layout with different block count and offsets matches uncached plan.
        let (l2, i2) = (
            (
                vec![0, 2, 5],
                vec![vec![1024], vec![2048], vec![4 * UNIT - 200]],
            ),
            (
                vec![0, 2, 5],
                vec![vec![0], vec![4 * UNIT - 100], vec![1024]],
            ),
        );
        assert_cached_eq(
            &mut cache,
            &attention_ranks(1, 4, false),
            &attention_ranks(1, 4, false),
            (&l2.0, &l2.1),
            (&i2.0, &i2.1),
            true,
        );

        // 2. Cross-TP attention (1 -> 2 and 2 -> 1), including run-boundary crossing.
        let (l_cross, i_cross) = (
            blocks(&[4 * UNIT - 200, 0]),
            blocks(&[2048, 4 * UNIT - 100]),
        );
        assert_cached_eq(
            &mut cache,
            &attention_ranks(1, 4, false),
            &attention_ranks(2, 4, false),
            (&l_cross.0, &l_cross.1),
            (&i_cross.0, &i_cross.1),
            true,
        );
        assert_cached_eq(
            &mut cache,
            &attention_ranks(2, 4, false),
            &attention_ranks(1, 4, false),
            (&l_cross.0, &l_cross.1),
            (&i_cross.0, &i_cross.1),
            true,
        );

        // 3. Replicated GQA heads (4 -> 1 and 4 -> 2, where LP divides replicated head sources).
        let two_heads = |rank: u32, ranks: u32| {
            let mut class = attention(rank, ranks, 4, false);
            for page in &mut class.pages {
                for part in &mut page.parts {
                    let span = match ranks {
                        4 => Indices::range(u64::from(rank) / 2, 1),
                        2 => Indices::range(u64::from(rank), 1),
                        _ => Indices::range(0, 2),
                    };
                    part.entry_bytes = span.count * HEAD_DIM * BF16;
                    part.fields[0].entry = vec![2, HEAD_DIM];
                    part.fields[0].held[0] = vec![Segment { span, local: 0 }];
                }
            }
            class
        };
        let four: Vec<ArenaClass> = (0..4).map(|r| two_heads(r, 4)).collect();
        let two: Vec<ArenaClass> = (0..2).map(|r| two_heads(r, 2)).collect();
        let one = vec![two_heads(0, 1)];
        assert_cached_eq(
            &mut cache,
            &four,
            &two,
            (&l1.0, &l1.1),
            (&i1.0, &i1.1),
            false,
        );
        assert_cached_eq(
            &mut cache,
            &four,
            &one,
            (&l1.0, &l1.1),
            (&i1.0, &i1.1),
            false,
        );

        // 4. Overwritten recurrent GDN class (positions == 0, non-zero block positions).
        let gdn_l = (vec![0, 3], vec![vec![0], vec![1024]]);
        let gdn_i = (vec![0, 3], vec![vec![2048], vec![3072]]);
        assert_cached_eq(
            &mut cache,
            &recurrent_ranks(2),
            &recurrent_ranks(1),
            (&gdn_l.0, &gdn_l.1),
            (&gdn_i.0, &gdn_i.1),
            true,
        );
        let gdn_l2 = (vec![7], vec![vec![2048]]);
        let gdn_i2 = (vec![7], vec![vec![0]]);
        assert_cached_eq(
            &mut cache,
            &recurrent_ranks(2),
            &recurrent_ranks(1),
            (&gdn_l2.0, &gdn_l2.1),
            (&gdn_i2.0, &gdn_i2.1),
            true,
        );

        // 5. Local lender -> mixed local + remote importing ranks (`peer:1`).
        let lent_pages = named(&l1.1, 2 * LAYER);
        let imported_pages = named(&i1.1, 2 * LAYER);
        let remote_blocks = Blocks {
            class: 0,
            lent: (0..2).zip(lent_pages.iter().map(Vec::as_slice)).collect(),
            imported: (0..2)
                .zip(imported_pages.iter().map(Vec::as_slice))
                .collect(),
        };
        let local_src: RankMap = attention_ranks(2, 4, false)
            .into_iter()
            .enumerate()
            .map(|(p, c)| (p as u32, Arc::new(rank(2, p as u32, None, vec![c]))))
            .collect();
        let mixed_dst: RankMap = attention_ranks(4, 4, false)
            .into_iter()
            .enumerate()
            .map(|(p, c)| {
                let (host_tag, ep) = if p < 2 {
                    (2, None)
                } else {
                    (3, Some("peer:1"))
                };
                (p as u32, Arc::new(rank(host_tag, p as u32, ep, vec![c])))
            })
            .collect();
        let mut measured = measured_links(2);
        for p in 2..4u32 {
            measured.bandwidths.reads.push(ReadBandwidth {
                destination: LinkEnd::Device { gpu: gpu(3, p) },
                bytes_per_second: 12_500_000_000,
            });
        }
        let uncached_remote = super::plan(
            &lender("kv", &local_src),
            &mixed_dst,
            std::slice::from_ref(&remote_blocks),
            (super::ImportSpan::WholeBlocks, Transport::Nixl),
            &measured,
        )
        .expect("uncached remote target");
        let cached_remote = super::plan_cached(
            &lender("kv", &local_src),
            &mixed_dst,
            std::slice::from_ref(&remote_blocks),
            (super::ImportSpan::WholeBlocks, Transport::Nixl),
            &measured,
            &mut cache,
        )
        .expect("cached remote target");
        assert_eq!(cached_remote.spans, uncached_remote.spans);
        assert_eq!(cached_remote.moved, uncached_remote.moved);
        assert_eq!(cached_remote.minimum, uncached_remote.minimum);

        // 6. Ineligible paths (partial top, E4M3 scaled, differing block sizes) bypass the cache
        // cleanly and still match `plan` verbatim.
        let mut fallback_cache = TemplateCache::new();
        let partial_src = side(1, Some("lender:1"), &attention_ranks(1, 4, false));
        let partial_dst = side(2, None, &attention_ranks(2, 4, false));
        let partial_plan = super::plan_cached(
            &lender("kv", &partial_src),
            &partial_dst,
            std::slice::from_ref(&remote_blocks),
            (super::ImportSpan::Prefix(5), Transport::Nixl),
            &measured,
            &mut fallback_cache,
        )
        .expect("partial top fallback");
        let partial_ref = super::plan(
            &lender("kv", &partial_src),
            &partial_dst,
            std::slice::from_ref(&remote_blocks),
            (super::ImportSpan::Prefix(5), Transport::Nixl),
            &measured,
        )
        .expect("partial top ref");
        assert_eq!(partial_plan.spans, partial_ref.spans);

        let scaled_src = side(1, Some("lender:1"), &attention_ranks(2, 4, true));
        let scaled_dst = side(2, None, &attention_ranks(2, 4, true));
        let scaled_plan = super::plan_cached(
            &lender("kv", &scaled_src),
            &scaled_dst,
            std::slice::from_ref(&remote_blocks),
            (super::ImportSpan::WholeBlocks, Transport::Nixl),
            &measured,
            &mut fallback_cache,
        )
        .expect("scaled fallback");
        let scaled_ref = super::plan(
            &lender("kv", &scaled_src),
            &scaled_dst,
            std::slice::from_ref(&remote_blocks),
            (super::ImportSpan::WholeBlocks, Transport::Nixl),
            &measured,
        )
        .expect("scaled ref");
        assert_eq!(scaled_plan.spans, scaled_ref.spans);
    }

    /// The host region a swap-out moved a lender's blocks to, as these tests name it.
    const SWITCH: &str = "switch";
    /// One rank's bytes of a unit of [`SWITCH`]: a block's page of `2 * LAYER` bytes (and, in
    /// E4M3, its four scales) takes two units, the rest of which is the units' rounding.
    const HOST_UNIT: u64 = 768;
    /// The units [`SWITCH`] numbers.
    const HOST_UNITS: u32 = 8;

    /// The lender's ranks laid out as `classes`, their blocks swapped out to [`SWITCH`].
    fn host_side(classes: &[ArenaClass]) -> RankMap {
        classes
            .iter()
            .enumerate()
            .map(|(part, class)| {
                let part = part as u32;
                let rank = host_rank(
                    SWITCH,
                    part,
                    None,
                    (HOST_UNITS, HOST_UNIT),
                    vec![class.clone()],
                );
                (part, Arc::new(rank))
            })
            .collect()
    }

    /// The Transfer Server's view of the importer's storages and the lender's parts of
    /// [`SWITCH`]: a host part is one storage of the region's every unit.
    fn host_memory(ranks: u32) -> Memory {
        (0..ranks)
            .map(|part| {
                let bytes = (u64::from(HOST_UNITS) * HOST_UNIT) as usize;
                (host_part_key(SWITCH, part), vec![0; bytes])
            })
            .collect()
    }

    /// Swaps out the lender's blocks as the engine's host copies do: block `b`'s device pages at
    /// `device[b]` of a rank's part of the arena go byte for byte, in the class's page order,
    /// then the scale of each part stored in E4M3 from its plane, in the class's part order, into
    /// its runs of [`SWITCH`] units `host[b]` (each a first byte and a length in the rank's part).
    fn swap_out(
        classes: &[ArenaClass],
        (device, host): (&[Vec<u64>], &[Vec<NamedPage>]),
        from: &Memory,
        into: &mut Memory,
    ) {
        for (part, class) in classes.iter().enumerate() {
            let part = part as u32;
            for (pages, runs) in device.iter().zip(host) {
                let mut bytes = Vec::new();
                for (page, at) in class.pages.iter().zip(pages) {
                    for byte in 0..page.bytes {
                        let (key, offset) = address(1, part, at + byte);
                        bytes.push(from[&key][offset]);
                    }
                }
                for (page, at) in class.pages.iter().zip(pages) {
                    for (number, layout) in page.parts.iter().enumerate() {
                        if !layout.scaled {
                            continue;
                        }
                        let plane = class
                            .scales
                            .iter()
                            .find(|plane| plane.part as usize == number)
                            .unwrap();
                        let offset = (4 * ((at + plane.offset) / plane.align)) as usize;
                        let scales = &from[&plane_key(1, part, plane.part % 2)];
                        bytes.extend_from_slice(&scales[offset..offset + 4]);
                    }
                }
                let target = into.get_mut(&host_part_key(SWITCH, part)).unwrap();
                let mut copied = 0;
                for (_, first, length) in runs {
                    let take = (*length as usize).min(bytes.len() - copied);
                    let start = *first as usize;
                    target[start..start + take].copy_from_slice(&bytes[copied..copied + take]);
                    copied += take;
                }
                assert_eq!(
                    copied,
                    bytes.len(),
                    "the host runs hold the block's host copy"
                );
            }
        }
    }

    /// The importing host's calibration of [`measured_links`] with the links its host memory
    /// reaches each importing GPU by.
    fn measured_with_host(ranks: u32) -> CopyCosts {
        let mut measured = measured_links(ranks);
        for part in 0..ranks {
            measured.bandwidths.links.push(LinkBandwidth {
                link: Link {
                    source: LinkEnd::Host,
                    destination: LinkEnd::Device { gpu: gpu(2, part) },
                },
                bytes_per_second: 400_000_000_000,
            });
        }
        measured
    }

    /// Runs `spans` whose sources are the lender's parts of [`SWITCH`] and whose destinations
    /// are the importer's storages, as the Transfer Server runs them, and returns how many spans
    /// wrote each destination byte.
    fn run_from_host(
        spans: &[Span],
        from: &Memory,
        into: &mut Memory,
    ) -> BTreeMap<(Key, u64), u32> {
        let mut written = BTreeMap::new();
        for span in spans {
            let Region::Part { region, rank } = &span.source else {
                panic!(
                    "a swapped-out lend is read from its host parts, not {:?}",
                    span.source
                );
            };
            assert_eq!(region, SWITCH);
            let Region::Tensor {
                key: destination, ..
            } = &span.destination
            else {
                panic!(
                    "an import writes the importer's storage, not {:?}",
                    span.destination
                );
            };
            let source = &from[&host_part_key(region, *rank)];
            for row in 0..span.rows {
                let start = (span.source_offset + row * span.source_pitch) as usize;
                let bytes = source[start..start + span.bytes as usize].to_vec();
                let at = span.destination_offset + row * span.destination_pitch;
                for (byte, value) in bytes.iter().enumerate() {
                    let offset = at + byte as u64;
                    into.get_mut(destination).unwrap()[offset as usize] = *value;
                    *written.entry((*destination, offset)).or_insert(0) += 1;
                }
            }
        }
        written
    }

    /// A lender's blocks that a swap-out moved to a host region reshard into the importer's
    /// layout from the host: one rank's blocks of 4 positions become two ranks' blocks of 2, read
    /// from the lender's part of the region, a page across two of its block's runs read from
    /// each, and every destination byte written exactly once with the destination's layout.
    #[test]
    fn swapped_out_blocks_reshard_from_their_host_parts() {
        let from = attention_ranks(1, 4, false);
        let to = attention_ranks(2, 2, false);
        // The lender's two blocks of 4 positions, at device pages 0 and 1024 before the swap-out;
        // the second lies in two runs of one unit, its page across both.
        let lent = blocks(&[0, 1024]);
        let host: Vec<Vec<NamedPage>> = vec![
            vec![(SWITCH.to_owned(), 0, 2 * HOST_UNIT)],
            vec![
                (SWITCH.to_owned(), 3 * HOST_UNIT, HOST_UNIT),
                (SWITCH.to_owned(), 6 * HOST_UNIT, HOST_UNIT),
            ],
        ];
        // The request's 8 positions, four imported blocks of 2.
        let imported = blocks(&[2048, 3072, 4096, 5120]);

        let mut device = memory(1, 1);
        write(&mut device, 1, &from, (&lent.0, &lent.1), u32::MAX);
        let mut parts = host_memory(1);
        swap_out(&from, (&lent.1, &host), &device, &mut parts);

        let imported_pages = named(&imported.1, to[0].pages[0].bytes);
        let blocks = Blocks {
            class: 0,
            lent: lent
                .0
                .iter()
                .copied()
                .zip(host.iter().map(Vec::as_slice))
                .collect(),
            imported: imported
                .0
                .iter()
                .copied()
                .zip(imported_pages.iter().map(Vec::as_slice))
                .collect(),
        };
        let measured = measured_with_host(2);
        let mut cache = TemplateCache::new();
        let planned = super::plan_cached(
            &lender(SWITCH, &host_side(&from)),
            &side(2, None, &to),
            std::slice::from_ref(&blocks),
            (super::ImportSpan::Prefix(8), Transport::Nixl),
            &measured,
            &mut cache,
        )
        .unwrap();

        let mut copied = memory(2, 2);
        let written = run_from_host(&planned.spans, &parts, &mut copied);
        assert!(
            written.values().all(|count| *count == 1),
            "a byte is written twice"
        );
        let mut expected = memory(2, 2);
        write(&mut expected, 2, &to, (&imported.0, &imported.1), 8);
        assert_eq!(copied, expected, "the copies write the importer's layout");
    }

    /// A lender's swapped-out or transferred host-region ranks borrowed from another host
    /// (`endpoint: Some(peer)`, `host_part: Some(SWITCH)`) plan `Region::Remote { endpoint: peer,
    /// region: Region::Part { region: SWITCH, rank } }` spans into local GPUs (over calibrated
    /// READ rates) and also into peer GPUs on `peer` itself (e.g. `dp8 -> tp8` cross-host import),
    /// copying every destination byte once with bitwise-identical output.
    #[test]
    fn remote_host_part_reshards_into_local_and_peer_gpus_via_remote_part_spans() {
        const PEER: &str = "10.0.0.2:7000";

        let from = attention_ranks(1, 4, false);
        let to = attention_ranks(2, 2, false);
        let lent = blocks(&[0, 1024]);
        let host: Vec<Vec<NamedPage>> = vec![
            vec![(SWITCH.to_owned(), 0, 2 * HOST_UNIT)],
            vec![
                (SWITCH.to_owned(), 3 * HOST_UNIT, HOST_UNIT),
                (SWITCH.to_owned(), 6 * HOST_UNIT, HOST_UNIT),
            ],
        ];
        let imported = blocks(&[2048, 3072, 4096, 5120]);

        let mut device = memory(1, 1);
        write(&mut device, 1, &from, (&lent.0, &lent.1), u32::MAX);
        let mut parts = host_memory(1);
        swap_out(&from, (&lent.1, &host), &device, &mut parts);

        let imported_pages = named(&imported.1, to[0].pages[0].bytes);
        let blocks = Blocks {
            class: 0,
            lent: lent
                .0
                .iter()
                .copied()
                .zip(host.iter().map(Vec::as_slice))
                .collect(),
            imported: imported
                .0
                .iter()
                .copied()
                .zip(imported_pages.iter().map(Vec::as_slice))
                .collect(),
        };

        // Mark every source host rank as living on `PEER`, as `sources_of` produces after
        // `Request::Borrow` of a swapped-out or transferred lend.
        let remote_host: RankMap = host_side(&from)
            .into_iter()
            .map(|(part, rank)| {
                let mut rank = (*rank).clone();
                rank.endpoint = Some(PEER.to_owned());
                (part, Arc::new(rank))
            })
            .collect();

        // Case 1: destination GPUs are all local (`dp8` on r0 importing from r1's host part).
        let mut measured = measured_with_host(2);
        for rank in 0..2 {
            measured.bandwidths.reads.push(ReadBandwidth {
                destination: LinkEnd::Device { gpu: gpu(2, rank) },
                bytes_per_second: 50_000_000_000,
            });
        }
        let mut cache = TemplateCache::new();
        let planned = super::plan_cached(
            &lender(SWITCH, &remote_host),
            &side(2, None, &to),
            std::slice::from_ref(&blocks),
            (super::ImportSpan::Prefix(8), Transport::Nixl),
            &measured,
            &mut cache,
        )
        .expect("remote host-part import into local GPUs must plan");
        assert!(!planned.spans.is_empty());
        let mut local_spans = Vec::with_capacity(planned.spans.len());
        for span in &planned.spans {
            match &span.source {
                Region::Remote {
                    endpoint,
                    region,
                    transport,
                } => {
                    assert_eq!(endpoint, PEER);
                    assert_eq!(*transport, Transport::Nixl);
                    assert!(
                        matches!(region.as_ref(), Region::Part { region, .. } if region == SWITCH),
                        "remote host-part source must rewrite inner Tensor to Part, got {:?}",
                        span.source
                    );
                    let mut unwrapped = span.clone();
                    unwrapped.source = (**region).clone();
                    local_spans.push(unwrapped);
                }
                other => panic!("expected Region::Remote(Region::Part), got {other:?}"),
            }
        }
        let mut copied = memory(2, 2);
        let written = run_from_host(&local_spans, &parts, &mut copied);
        assert!(written.values().all(|count| *count == 1));
        let mut expected = memory(2, 2);
        write(&mut expected, 2, &to, (&imported.0, &imported.1), 8);
        assert_eq!(copied, expected);

        // Case 2: mixed local (rank 0 on r0) + remote (rank 1 on PEER) destination (`tp8`),
        // where PEER's GPU has only its local H2D link in merged peer calibration.
        let mut mixed_to = side(2, None, &to);
        let mut peer_rank = (*mixed_to[&1]).clone();
        peer_rank.endpoint = Some(PEER.to_owned());
        mixed_to.insert(1, Arc::new(peer_rank));
        measured
            .bandwidths
            .reads
            .retain(|read| read.destination != LinkEnd::Device { gpu: gpu(2, 1) });
        let planned_mixed = super::plan_cached(
            &lender(SWITCH, &remote_host),
            &mixed_to,
            std::slice::from_ref(&blocks),
            (super::ImportSpan::Prefix(8), Transport::Nixl),
            &measured,
            &mut cache,
        )
        .expect("remote host-part import into mixed local + peer GPUs must plan");
        assert!(planned_mixed.spans.iter().any(|span| {
            matches!(&span.destination, Region::Tensor { .. })
                && matches!(
                    &span.source,
                    Region::Remote { endpoint, region, .. }
                        if endpoint == PEER
                            && matches!(region.as_ref(), Region::Part { region, .. } if region == SWITCH)
                )
        }));
        assert!(planned_mixed.spans.iter().any(|span| {
            matches!(&span.destination, Region::Remote { endpoint, .. } if endpoint == PEER)
                && matches!(
                    &span.source,
                    Region::Remote { endpoint, region, .. }
                        if endpoint == PEER
                            && matches!(region.as_ref(), Region::Part { region, .. } if region == SWITCH)
                )
        }));
    }

    /// A lender's E4M3 blocks that a swap-out moved to a host region carry their scales after
    /// their pages, and the plan reads them with the same copy manifest as the lender's device
    /// arena: imported into the same pages, the copies read from the host write the importer's
    /// pages and scale planes exactly as the copies of the same blocks read from the device do,
    /// every destination byte once, the scale planes among them; into pages of another
    /// tensor-parallel degree or block size, whose scales the manifest states as another
    /// encoding, both are refused alike.
    #[test]
    fn swapped_out_e4m3_blocks_import_with_their_scales_from_their_host_parts() {
        let lent = blocks(&[0, 1024]);
        let host: Vec<Vec<NamedPage>> = vec![
            vec![(SWITCH.to_owned(), 0, 2 * HOST_UNIT)],
            vec![
                (SWITCH.to_owned(), 3 * HOST_UNIT, HOST_UNIT),
                (SWITCH.to_owned(), 6 * HOST_UNIT, HOST_UNIT),
            ],
        ];
        let mut planned_layouts = 0;
        for (ranks, positions) in [(1, 4), (2, 4), (1, 2), (2, 2)] {
            let from = attention_ranks(1, 4, true);
            let to = attention_ranks(ranks, positions, true);
            let count = (8 / positions) as usize;
            let offsets: Vec<u64> = (0..count as u64).map(|block| 2048 + block * 1024).collect();
            let imported = blocks(&offsets);
            let imported_pages = named(&imported.1, to[0].pages[0].bytes);
            let imported_blocks = || -> BTreeMap<u32, &[NamedPage]> {
                imported
                    .0
                    .iter()
                    .copied()
                    .zip(imported_pages.iter().map(Vec::as_slice))
                    .collect()
            };

            let mut device = memory(1, 1);
            write(&mut device, 1, &from, (&lent.0, &lent.1), u32::MAX);
            let mut parts = host_memory(1);
            swap_out(&from, (&lent.1, &host), &device, &mut parts);

            // The same blocks lent from the device arena, and from the host region.
            let lent_pages = named(&lent.1, from[0].pages[0].bytes);
            let from_device = Blocks {
                class: 0,
                lent: (0..2).zip(lent_pages.iter().map(Vec::as_slice)).collect(),
                imported: imported_blocks(),
            };
            let from_host = Blocks {
                class: 0,
                lent: (0..2).zip(host.iter().map(Vec::as_slice)).collect(),
                imported: imported_blocks(),
            };
            let measured = measured_with_host(ranks);
            let by_device = super::plan(
                &lender("kv", &side(1, Some("lender:1"), &from)),
                &side(2, None, &to),
                &[from_device],
                (super::ImportSpan::Prefix(8), Transport::Nixl),
                &measured,
            );
            let by_host = super::plan(
                &lender(SWITCH, &host_side(&from)),
                &side(2, None, &to),
                &[from_host],
                (super::ImportSpan::Prefix(8), Transport::Nixl),
                &measured,
            );
            let layout = format!("TP{ranks} blocks of {positions}");
            let (by_device, by_host) = match (by_device, by_host) {
                (Ok(device), Ok(host)) => (device, host),
                (Err(device), Err(host)) => {
                    assert!(host.contains("converts"), "{layout}: {host}");
                    assert!(device.contains("converts"), "{layout}: {device}");
                    continue;
                }
                (device, host) => panic!(
                    "{layout}: the device's blocks are planned {:?}, the host's {:?}",
                    device.map(|_| ()),
                    host.map(|_| ())
                ),
            };
            planned_layouts += 1;

            let mut expected = memory(2, ranks);
            run(&by_device.spans, &device, &mut expected);
            let mut copied = memory(2, ranks);
            let written = run_from_host(&by_host.spans, &parts, &mut copied);
            assert!(
                written.values().all(|count| *count == 1),
                "{layout}: a byte is written twice"
            );
            assert!(
                written.keys().any(|(key, _)| key.0[2] >= 8),
                "{layout}: the import writes the importer's scale planes"
            );
            assert_eq!(
                copied, expected,
                "{layout}: the host's copies write the device's"
            );
        }
        assert!(planned_layouts >= 1, "the same pages are planned");
    }

    /// E4M3 blocks of four positions that a swap-out moved from one lending rank to a host region
    /// split into the pages of two tensor-parallel ranks, of blocks of two positions, or both, by
    /// copies alone, the last page each side holds partial: the copies read the host copy's E4M3
    /// bytes and each lender page's scale after them, every importing page holds the lender's
    /// bytes of its positions and heads and that lender page's scale, and every destination byte
    /// is written once. Swapped-out pages of two ranks' blocks of two positions gathered into one
    /// rank's blocks of four would quantize the values of several pages under one scale anew:
    /// that import is refused, the refusal saying so.
    #[test]
    fn swapped_out_e4m3_blocks_split_into_more_ranks_and_smaller_blocks() {
        let top = 7;
        let from = attention_ranks(1, 4, true);
        let lent = blocks(&[0, 1024]);
        // The second block's host copy lies in two runs of one unit.
        let host: Vec<Vec<NamedPage>> = vec![
            vec![(SWITCH.to_owned(), 0, 2 * HOST_UNIT)],
            vec![
                (SWITCH.to_owned(), 3 * HOST_UNIT, HOST_UNIT),
                (SWITCH.to_owned(), 6 * HOST_UNIT, HOST_UNIT),
            ],
        ];
        let mut device = memory(1, 1);
        write(&mut device, 1, &from, (&lent.0, &lent.1), u32::MAX);
        let mut parts = host_memory(1);
        swap_out(&from, (&lent.1, &host), &device, &mut parts);

        for (ranks, positions) in [(2, 4), (1, 2), (2, 2)] {
            let layout = format!("TP{ranks} blocks of {positions}");
            let to = attention_ranks(ranks, positions, true);
            let offsets: Vec<u64> = (0..8 / positions)
                .map(|block| 2048 + block * 1024)
                .collect();
            let imported = blocks(&offsets);
            let imported_pages = named(&imported.1, to[0].pages[0].bytes);
            let from_host = Blocks {
                class: 0,
                lent: (0..2).zip(host.iter().map(Vec::as_slice)).collect(),
                imported: imported
                    .0
                    .iter()
                    .copied()
                    .zip(imported_pages.iter().map(Vec::as_slice))
                    .collect(),
            };
            let planned = super::plan(
                &lender(SWITCH, &host_side(&from)),
                &side(2, None, &to),
                &[from_host],
                (super::ImportSpan::Prefix(top), Transport::Nixl),
                &measured_with_host(ranks),
            )
            .unwrap_or_else(|refused| panic!("{layout}: {refused}"));

            let mut copied = memory(2, ranks);
            let written = run_from_host(&planned.spans, &parts, &mut copied);
            assert!(
                written.values().all(|count| *count == 1),
                "{layout}: a byte is written twice"
            );
            assert_eq!(
                copied,
                cut_from(4, &to, (&imported.0, &imported.1), top),
                "{layout}: the host's copies write the lender's E4M3 bytes and scales"
            );
        }

        // Two ranks' four blocks of two positions, each block's host copy in two units.
        let small = attention_ranks(2, 2, true);
        let small_host: Vec<Vec<NamedPage>> = (0..4)
            .map(|block| vec![(SWITCH.to_owned(), 2 * block * HOST_UNIT, 2 * HOST_UNIT)])
            .collect();
        let into = blocks(&[2048, 3072]);
        let into_pages = named(&into.1, from[0].pages[0].bytes);
        let gathered = Blocks {
            class: 0,
            lent: (0..4).zip(small_host.iter().map(Vec::as_slice)).collect(),
            imported: into
                .0
                .iter()
                .copied()
                .zip(into_pages.iter().map(Vec::as_slice))
                .collect(),
        };
        let Err(refused) = super::plan(
            &lender(SWITCH, &host_side(&small)),
            &side(2, None, &from),
            &[gathered],
            (super::ImportSpan::Prefix(top), Transport::Nixl),
            &measured_with_host(1),
        ) else {
            panic!("swapped-out blocks of two ranks gathered into one rank's blocks are planned");
        };
        assert!(
            refused.contains("several of the lender's pages"),
            "{refused}"
        );
    }

    /// The blocks of class 0 an import copies, paired as the Storage Server pairs them
    /// (`imports::covering_reads`): every importing block of `imported` (by position, in blocks
    /// of `own` positions) with each lent block of `lent` (in blocks of `lender` positions) that
    /// holds one of its positions.
    fn paired<'a>(
        lent: &'a BTreeMap<u32, Vec<NamedPage>>,
        imported: &'a BTreeMap<u32, Vec<NamedPage>>,
        (own, lender): (u32, u32),
    ) -> Blocks<'a> {
        let last = *lent.keys().next_back().unwrap();
        let mut reads = BTreeMap::new();
        for &at in imported.keys() {
            let read = super::super::imports::covering_reads((0, at), (own, lender), last, |p| {
                lent.get(&p).cloned()
            })
            .unwrap();
            for (position, _) in read {
                reads.insert(position, lent[&position].as_slice());
            }
        }
        Blocks {
            class: 0,
            lent: reads,
            imported: imported
                .iter()
                .map(|(position, pages)| (*position, pages.as_slice()))
                .collect(),
        }
    }

    /// Pages of `bytes` named in `region` at `offsets`, by block position from 0.
    fn in_region(region: &str, offsets: &[u64], bytes: u64) -> BTreeMap<u32, Vec<NamedPage>> {
        (0..)
            .zip(offsets)
            .map(|(position, offset)| (position, vec![(region.to_owned(), *offset, bytes)]))
            .collect()
    }

    /// An import between layouts of other block sizes pairs each importing block with the lent
    /// blocks that hold its positions, and brings every position the lender holds, bit for bit,
    /// whichever side's blocks are larger: blocks of 4 positions into blocks of 2 (a lent block
    /// read by two importing blocks), and blocks of 2 into blocks of 4 (an importing block reading
    /// two lent blocks), alone and with the heads resharded, the importer's last block reaching
    /// past the lender's last when the lender's blocks hold an odd count of the importer's.
    /// E4M3 pages cut into smaller ones copy the lender page's scale; E4M3 pages that would
    /// gather two lender pages under one scale are refused.
    #[test]
    fn blocks_pair_by_the_positions_they_hold_whatever_their_sizes() {
        let measured = |ranks: usize| measured_links(ranks as u32);
        // (lender ranks, positions, blocks), (importer ranks, positions), E4M3.
        let cases = [
            ((1, 4, 2), (1, 2), false),
            ((2, 4, 2), (1, 2), false),
            ((1, 2, 3), (1, 4), false),
            ((1, 2, 4), (2, 4), false),
            ((1, 4, 2), (1, 2), true),
            ((1, 4, 2), (2, 2), true),
        ];
        for ((from_ranks, from_positions, count), (to_ranks, to_positions), scaled) in cases {
            let layout = format!(
                "TP{from_ranks} blocks of {from_positions} into TP{to_ranks} blocks of \
                 {to_positions}{}",
                if scaled { ", E4M3" } else { "" }
            );
            let from = attention_ranks(from_ranks, from_positions, scaled);
            let to = attention_ranks(to_ranks, to_positions, scaled);
            let held = (count * from_positions) as u32;
            let lent_offsets: Vec<u64> = (0..count).map(|block| block * 1024).collect();
            let lent = in_region("kv", &lent_offsets, from[0].pages[0].bytes);
            let imported_count = u64::from(held).div_ceil(to_positions);
            let imported_offsets: Vec<u64> = (0..imported_count)
                .map(|block| 4096 + block * 1024)
                .collect();
            let imported = in_region("kv", &imported_offsets, to[0].pages[0].bytes);
            let blocks = paired(
                &lent,
                &imported,
                (to_positions as u32, from_positions as u32),
            );

            let mut source = memory(1, from_ranks);
            let lent_positions: Vec<u32> = lent.keys().copied().collect();
            let lent_pages: Vec<Vec<u64>> = lent_offsets.iter().map(|at| vec![*at]).collect();
            write(
                &mut source,
                1,
                &from,
                (&lent_positions, &lent_pages),
                u32::MAX,
            );
            let planned = super::plan(
                &lender("kv", &side(1, Some("lender:1"), &from)),
                &side(2, None, &to),
                &[blocks],
                (super::ImportSpan::WholeBlocks, Transport::Nixl),
                &measured(to.len()),
            );
            let positions: Vec<u32> = imported.keys().copied().collect();
            let pages: Vec<Vec<u64>> = imported_offsets.iter().map(|at| vec![*at]).collect();
            let expected = if scaled {
                cut_from(from_positions, &to, (&positions, &pages), held)
            } else {
                let mut expected = memory(2, to_ranks);
                write(&mut expected, 2, &to, (&positions, &pages), held);
                expected
            };
            let planned = planned.unwrap_or_else(|refused| panic!("{layout}: {refused}"));
            let mut copied = memory(2, to_ranks);
            run(&planned.spans, &source, &mut copied);
            assert_eq!(
                copied, expected,
                "{layout}: the importer holds the lender's positions"
            );
        }

        // E4M3 blocks of 2 positions gathered into blocks of 4 would put two lender pages'
        // values under one scale.
        let from = attention_ranks(1, 2, true);
        let to = attention_ranks(1, 4, true);
        let lent = in_region("kv", &[0, 1024, 2048, 3072], from[0].pages[0].bytes);
        let imported = in_region("kv", &[4096, 5120], to[0].pages[0].bytes);
        let Err(refused) = super::plan(
            &lender("kv", &side(1, Some("lender:1"), &from)),
            &side(2, None, &to),
            &[paired(&lent, &imported, (4, 2))],
            (super::ImportSpan::WholeBlocks, Transport::Nixl),
            &measured(1),
        ) else {
            panic!("E4M3 pages gathered from two lender pages are planned");
        };
        assert!(
            refused.contains("several of the lender's pages"),
            "{refused}"
        );
    }

    /// An importing block whose positions lie in lent blocks of two of the lender's regions (its
    /// committed blocks in one, its tail in another) reads each from the ranks of its region:
    /// blocks of 2 positions, three in one region and the fourth in another, become blocks of 4,
    /// the second of which reads one lent block of each region.
    #[test]
    fn an_importing_block_reads_lent_blocks_of_two_regions() {
        let from = attention_ranks(1, 2, false);
        let to = attention_ranks(1, 4, false);
        let bytes = from[0].pages[0].bytes;
        let mut lent = in_region("committed", &[0, 1024, 2048], bytes);
        lent.insert(3, vec![("tail".to_owned(), 0, bytes)]);
        let imported = in_region("kv", &[4096, 5120], to[0].pages[0].bytes);
        let blocks = paired(&lent, &imported, (4, 2));
        assert_eq!(
            blocks.lent.len(),
            4,
            "the importing blocks read every lent block"
        );

        // The committed region's units are the lender's side-1 storages, the tail's side 3's.
        let mut source = memory(1, 1);
        source.extend(memory(3, 1));
        write(
            &mut source,
            1,
            &from,
            (&[0, 1, 2], &[vec![0], vec![1024], vec![2048]]),
            u32::MAX,
        );
        write(&mut source, 3, &from, (&[3], &[vec![0]]), u32::MAX);
        let regions: Lender = [
            ("committed".to_owned(), side(1, Some("lender:1"), &from)),
            ("tail".to_owned(), side(3, Some("lender:1"), &from)),
        ]
        .into();
        let planned = super::plan(
            &regions,
            &side(2, None, &to),
            &[blocks],
            (super::ImportSpan::WholeBlocks, Transport::Nixl),
            &measured_links(1),
        )
        .unwrap();
        let mut copied = memory(2, 1);
        run(&planned.spans, &source, &mut copied);
        let mut expected = memory(2, 1);
        write(
            &mut expected,
            2,
            &to,
            (&[0, 1], &[vec![4096], vec![5120]]),
            8,
        );
        assert_eq!(
            copied, expected,
            "the importer holds both regions' positions"
        );
    }

    #[test]
    fn hybrid_arena_refuses_partial_top_import_to_preserve_tail_zeroing() {
        let appended = attention_ranks(1, 4, false)[0].clone();
        let mut overwritten = appended.clone();
        overwritten.class = 1;
        overwritten.positions = 0;

        let src_rank = rank(
            1,
            0,
            Some("lender:1"),
            vec![appended.clone(), overwritten.clone()],
        );
        let dst_rank = rank(2, 0, None, vec![appended, overwritten]);
        let mut src_ranks = BTreeMap::new();
        src_ranks.insert(0, Arc::new(src_rank));
        let mut dst_ranks = BTreeMap::new();
        dst_ranks.insert(0, Arc::new(dst_rank));

        let (lent, imported) = (blocks(&[0, 1024]), blocks(&[2048, 3072]));
        let lent_pages = named(&lent.1, 2 * LAYER);
        let imported_pages = named(&imported.1, 2 * LAYER);
        let blk = Blocks {
            class: 0,
            lent: (0..2).zip(lent_pages.iter().map(Vec::as_slice)).collect(),
            imported: (0..2)
                .zip(imported_pages.iter().map(Vec::as_slice))
                .collect(),
        };
        let measured = measured_links(1);

        let err = super::plan(
            &lender("kv", &src_ranks),
            &dst_ranks,
            std::slice::from_ref(&blk),
            (super::ImportSpan::Prefix(5), Transport::Nixl),
            &measured,
        )
        .expect_err("hybrid arena must refuse partial-top import");
        assert!(
            err.contains("hybrid") && err.contains("WholeBlocks"),
            "unexpected error: {err}"
        );

        let ok = super::plan(
            &lender("kv", &src_ranks),
            &dst_ranks,
            std::slice::from_ref(&blk),
            (super::ImportSpan::WholeBlocks, Transport::Nixl),
            &measured,
        );
        assert!(
            ok.is_ok(),
            "whole-block import must succeed on hybrid arena: {ok:?}"
        );
    }

    /// Regression (E03/E04 `plan_ms`): `plan_cached` must hit `TemplateCache` for multi-region
    /// host-swapped lends (`host kv 0` for class 0 + `host kv 1` for class 1, both local and
    /// remote, including aligned host units larger than device `page.bytes`), match `plan`
    /// verbatim on `spans`/`moved`/`minimum`, and gracefully fall back for fragmented
    /// non-contiguous host units.
    #[test]
    fn template_cache_accelerates_multi_region_host_swapped_local_and_remote_imports() {
        const PEER: &str = "10.0.0.2:7000";
        const HOST_KV_0: &str = "host kv 0";
        const HOST_KV_1: &str = "host kv 1";

        let from_c0 = attention_ranks(2, 4, false);
        let to_c0 = attention_ranks(4, 4, false);
        let from_c1: Vec<ArenaClass> = from_c0
            .iter()
            .map(|cls| {
                let mut c1 = cls.clone();
                c1.class = 1;
                c1.positions = 0;
                for page in &mut c1.pages {
                    for part in &mut page.parts {
                        for field in &mut part.fields {
                            field.tensor = format!("gdn/{}", field.tensor);
                        }
                    }
                }
                c1
            })
            .collect();
        let to_c1: Vec<ArenaClass> = to_c0
            .iter()
            .map(|cls| {
                let mut c1 = cls.clone();
                c1.class = 1;
                c1.positions = 0;
                for page in &mut c1.pages {
                    for part in &mut page.parts {
                        for field in &mut part.fields {
                            field.tensor = format!("gdn/{}", field.tensor);
                        }
                    }
                }
                c1
            })
            .collect();

        let make_host_map = |region: &str, classes: &[ArenaClass], endpoint: Option<&str>| {
            classes
                .iter()
                .enumerate()
                .map(|(part, cls)| {
                    (
                        part as u32,
                        Arc::new(super::host_rank(
                            region,
                            part as u32,
                            endpoint.map(str::to_owned),
                            (64, 4 * HOST_UNIT),
                            vec![cls.clone()],
                        )),
                    )
                })
                .collect::<RankMap>()
        };
        let dst_ranks: RankMap = to_c0
            .iter()
            .zip(&to_c1)
            .enumerate()
            .map(|(part, (c0, c1))| {
                (
                    part as u32,
                    Arc::new(rank(2, part as u32, None, vec![c0.clone(), c1.clone()])),
                )
            })
            .collect();

        let mut measured = measured_with_host(4);
        for part in 0..4u32 {
            measured.bandwidths.reads.push(ReadBandwidth {
                destination: LinkEnd::Device { gpu: gpu(2, part) },
                bytes_per_second: 50_000_000_000,
            });
        }

        let dst_page_bytes = to_c0[0].pages[0].bytes;
        // Aligned host unit strictly larger than device `page.bytes` (`2 * page.bytes`), matching
        // aligned `host kv` units.
        let host_unit_bytes = from_c0[0].pages[0].bytes + HOST_UNIT;
        let run_case = |endpoint: Option<&str>| {
            let source: Lender = [
                (
                    HOST_KV_0.to_owned(),
                    make_host_map(HOST_KV_0, &from_c0, endpoint),
                ),
                (
                    HOST_KV_1.to_owned(),
                    make_host_map(HOST_KV_1, &from_c1, endpoint),
                ),
            ]
            .into();
            let mut cache = TemplateCache::new();
            for (batch_idx, base_slot) in [0u64, 3u64].into_iter().enumerate() {
                let lent_c0: Vec<Vec<NamedPage>> = (0..3u64)
                    .map(|i| {
                        vec![(
                            HOST_KV_0.to_owned(),
                            (base_slot + i) * host_unit_bytes,
                            host_unit_bytes,
                        )]
                    })
                    .collect();
                let lent_c1: Vec<Vec<NamedPage>> = (0..2u64)
                    .map(|i| {
                        vec![(
                            HOST_KV_1.to_owned(),
                            (base_slot + i) * host_unit_bytes,
                            host_unit_bytes,
                        )]
                    })
                    .collect();
                let imp_c0: Vec<Vec<NamedPage>> = (0..3u64)
                    .map(|i| vec![("kv".to_owned(), (base_slot + i) * 1024, dst_page_bytes)])
                    .collect();
                let imp_c1: Vec<Vec<NamedPage>> = (0..2u64)
                    .map(|i| vec![("kv".to_owned(), (6 + i) * 1024, dst_page_bytes)])
                    .collect();
                let blocks = vec![
                    Blocks {
                        class: 0,
                        lent: (0..3u32).zip(lent_c0.iter().map(Vec::as_slice)).collect(),
                        imported: (0..3u32).zip(imp_c0.iter().map(Vec::as_slice)).collect(),
                    },
                    Blocks {
                        class: 1,
                        lent: (0..2u32).zip(lent_c1.iter().map(Vec::as_slice)).collect(),
                        imported: (0..2u32).zip(imp_c1.iter().map(Vec::as_slice)).collect(),
                    },
                ];

                let uncached = super::plan(
                    &source,
                    &dst_ranks,
                    &blocks,
                    (super::ImportSpan::WholeBlocks, Transport::Nixl),
                    &measured,
                )
                .expect("uncached multi-region host plan");
                let cached = super::plan_cached(
                    &source,
                    &dst_ranks,
                    &blocks,
                    (super::ImportSpan::WholeBlocks, Transport::Nixl),
                    &measured,
                    &mut cache,
                )
                .expect("cached multi-region host plan");
                assert_eq!(
                    cache.entries.len(),
                    2,
                    "batch {batch_idx} (endpoint={endpoint:?}): both host classes must populate \
                     and reuse TemplateCache"
                );
                assert_eq!(cached.spans, uncached.spans);
                assert_eq!(cached.moved, uncached.moved);
                assert_eq!(cached.minimum, uncached.minimum);
            }

            // Fragmented non-contiguous host block falls back cleanly to `plan` with identical output.
            let frag_lent = [vec![
                (HOST_KV_0.to_owned(), 0, HOST_UNIT),
                (
                    HOST_KV_0.to_owned(),
                    4 * HOST_UNIT,
                    from_c0[0].pages[0].bytes,
                ),
            ]];
            let frag_imp = [vec![("kv".to_owned(), 0, dst_page_bytes)]];
            let frag_blocks = vec![Blocks {
                class: 0,
                lent: [(0, frag_lent[0].as_slice())].into(),
                imported: [(0, frag_imp[0].as_slice())].into(),
            }];
            let uncached_frag = super::plan(
                &source,
                &dst_ranks,
                &frag_blocks,
                (super::ImportSpan::WholeBlocks, Transport::Nixl),
                &measured,
            )
            .expect("uncached fragmented host plan");
            let cached_frag = super::plan_cached(
                &source,
                &dst_ranks,
                &frag_blocks,
                (super::ImportSpan::WholeBlocks, Transport::Nixl),
                &measured,
                &mut cache,
            )
            .expect("fallback fragmented host plan");
            assert_eq!(cached_frag.spans, uncached_frag.spans);
            assert_eq!(cached_frag.moved, uncached_frag.moved);
            assert_eq!(cached_frag.minimum, uncached_frag.minimum);
        };

        run_case(None);
        run_case(Some(PEER));
    }

    /// A multi-host E4M3 (FP8) cross-TP import (`TP2 -> TP4` spanning local ranks 0..2 and remote
    /// `peer:1` ranks 2..4, both from device arenas and from host-swapped blocks) wraps EVERY
    /// remote destination rank's KV data spans AND E4M3 scale-plane spans in `Region::Remote`
    /// while keeping local destination ranks' data and scale spans unwrapped `Region::Tensor`.
    #[test]
    fn e4m3_cross_tp_multi_host_wraps_remote_destination_scale_planes() {
        const REMOTE_EP: &str = "peer:1";

        let lent_pages = named(&[vec![0], vec![2 * LAYER]], 2 * LAYER);
        let imp_pages = named(&[vec![2 * LAYER], vec![4 * LAYER]], 2 * LAYER);
        let device_blocks = Blocks {
            class: 0,
            lent: (0..2).zip(lent_pages.iter().map(Vec::as_slice)).collect(),
            imported: (0..2).zip(imp_pages.iter().map(Vec::as_slice)).collect(),
        };

        let local_src: RankMap = attention_ranks(2, 4, true)
            .into_iter()
            .enumerate()
            .map(|(p, c)| (p as u32, Arc::new(rank(2, p as u32, None, vec![c]))))
            .collect();
        let mixed_dst: RankMap = attention_ranks(4, 4, true)
            .into_iter()
            .enumerate()
            .map(|(p, c)| {
                let (host_tag, ep) = if p < 2 {
                    (2, None)
                } else {
                    (3, Some(REMOTE_EP))
                };
                (p as u32, Arc::new(rank(host_tag, p as u32, ep, vec![c])))
            })
            .collect();

        let mut measured = measured_links(2);
        // Local host H2D links for local destination GPUs 0..2 and remote READ links for 2..4.
        for p in 0..2u32 {
            measured.bandwidths.links.push(LinkBandwidth {
                link: Link {
                    source: LinkEnd::Host,
                    destination: LinkEnd::Device { gpu: gpu(2, p) },
                },
                bytes_per_second: 50_000_000_000,
            });
        }
        for p in 2..4u32 {
            measured.bandwidths.reads.push(ReadBandwidth {
                destination: LinkEnd::Device { gpu: gpu(3, p) },
                bytes_per_second: 12_500_000_000,
            });
        }

        let local_scale_keys: HashSet<Key> = (0..2u32)
            .flat_map(|p| [plane_key(2, p, 0), plane_key(2, p, 1)])
            .collect();
        let remote_scale_keys: HashSet<Key> = (2..4u32)
            .flat_map(|p| [plane_key(3, p, 0), plane_key(3, p, 1)])
            .collect();

        let verify_scale_destinations = |spans: &[Span], label: &str| {
            let mut saw_local_scales = HashSet::new();
            let mut saw_remote_scales = HashSet::new();
            for span in spans {
                match &span.destination {
                    Region::Tensor { key, .. } => {
                        assert!(
                            !remote_scale_keys.contains(key),
                            "{label}: remote destination E4M3 scale plane {key:?} escaped unwrapped"
                        );
                        if local_scale_keys.contains(key) {
                            saw_local_scales.insert(*key);
                        }
                    }
                    Region::Remote {
                        endpoint,
                        region,
                        transport,
                    } => {
                        assert_eq!(endpoint, REMOTE_EP, "{label}: unexpected remote endpoint");
                        assert_eq!(*transport, Transport::Nixl);
                        if let Region::Tensor { key, .. } = region.as_ref() {
                            assert!(
                                !local_scale_keys.contains(key),
                                "{label}: local destination E4M3 scale plane wrapped as remote"
                            );
                            if remote_scale_keys.contains(key) {
                                saw_remote_scales.insert(*key);
                            }
                        }
                    }
                    other => panic!("{label}: unexpected destination region {other:?}"),
                }
            }
            assert_eq!(
                saw_local_scales, local_scale_keys,
                "{label}: missing local destination scale planes"
            );
            assert_eq!(
                saw_remote_scales, remote_scale_keys,
                "{label}: missing remote destination scale planes"
            );
        };

        // 1. Device-resident E4M3 TP2 -> mixed local+remote TP4 resharding.
        let device_plan = super::plan(
            &lender("kv", &local_src),
            &mixed_dst,
            std::slice::from_ref(&device_blocks),
            (super::ImportSpan::WholeBlocks, Transport::Nixl),
            &measured,
        )
        .expect("multi-host device E4M3 TP2 -> TP4 plan");
        verify_scale_destinations(&device_plan.spans, "device E4M3 TP2->TP4");

        // 2. Host-swapped E4M3 TP2 -> mixed local+remote TP4 resharding.
        let host_src: RankMap = attention_ranks(2, 4, true)
            .into_iter()
            .enumerate()
            .map(|(p, c)| {
                (
                    p as u32,
                    Arc::new(host_rank(
                        SWITCH,
                        p as u32,
                        None,
                        (HOST_UNITS, HOST_UNIT),
                        vec![c],
                    )),
                )
            })
            .collect();
        let host_lent_0 = vec![(SWITCH.to_owned(), 0, 2 * HOST_UNIT)];
        let host_lent_1 = vec![(SWITCH.to_owned(), 2 * HOST_UNIT, 2 * HOST_UNIT)];
        let host_blocks = Blocks {
            class: 0,
            lent: [(0, host_lent_0.as_slice()), (1, host_lent_1.as_slice())].into(),
            imported: (0..2).zip(imp_pages.iter().map(Vec::as_slice)).collect(),
        };
        let host_plan = super::plan(
            &lender(SWITCH, &host_src),
            &mixed_dst,
            std::slice::from_ref(&host_blocks),
            (super::ImportSpan::WholeBlocks, Transport::Nixl),
            &measured,
        )
        .expect("multi-host host-swapped E4M3 TP2 -> TP4 plan");
        verify_scale_destinations(&host_plan.spans, "host-swapped E4M3 TP2->TP4");
    }
}
