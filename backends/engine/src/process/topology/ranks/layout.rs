//! Session layout construction.

use std::sync::Arc;

use anyhow::{Context as _, Result};
use proto::config::{EngineArgs, EngineConfig, KvCacheConfig, WorkerGroupConfig};
use storage::runtime::{Class, Group, GroupId, HostAttachment, Medium, Open, Region, VERSIONS};

use super::load::{Loaded, LoadedRank};
use super::model::member_order;
use crate::runner::step;
use crate::storage::pool::CacheLayout;
use crate::storage::pool::layout::{Class as ArenaClass, Part};

/// The session's numbers of the deployment's worker groups `groups` and each scheduler's groups,
/// for `data_parallel` schedulers: the groups that serve requests in the order the schedulers
/// list them (each scheduler's block of consecutive serving groups,
/// [`WorkerGroupConfig::scheduler_blocks`]), then the dedicated expert groups, which no scheduler
/// lists and the session does not state.
///
/// # Errors
///
/// Serving groups that do not form `data_parallel` equal blocks, or more groups than a session
/// numbers.
pub(crate) fn group_numbers(
    groups: &[WorkerGroupConfig],
    data_parallel: usize,
) -> Result<(Vec<GroupId>, Vec<Vec<GroupId>>)> {
    let blocks = WorkerGroupConfig::scheduler_blocks(groups, data_parallel)?;
    let mut numbers: Vec<Option<GroupId>> = vec![None; groups.len()];
    let mut next: u8 = 0;
    let mut number = || -> Result<GroupId> {
        let id = GroupId(next);
        next = next
            .checked_add(1)
            .context("more worker groups than a session numbers")?;
        Ok(id)
    };

    let mut schedulers = Vec::with_capacity(blocks.len());
    for block in &blocks {
        let mut listed = Vec::with_capacity(block.len());
        for &index in block {
            let id = number()?;
            numbers[index] = Some(id);
            listed.push(id);
        }
        schedulers.push(listed);
    }
    let numbers = numbers
        .into_iter()
        .map(|id| id.map_or_else(&mut number, Ok))
        .collect::<Result<Vec<_>>>()?;
    Ok((numbers, schedulers))
}

/// The device memory the ranks of `group` address: its ranks' devices, as the deployment places
/// them. Groups of two sessions that state one memory read and write the same memory.
pub(super) fn memory(group: &WorkerGroupConfig) -> String {
    group
        .ranks
        .iter()
        .map(|rank| format!("{}/{}", rank.host, rank.device))
        .collect::<Vec<_>>()
        .join(",")
}

/// The name of the device region of scheduler `scheduler`'s arena of `layout` in units of `unit`
/// bytes, for an epoch of `config`: two epochs of one layout name one region, and any other
/// layout another, whose memory space is its own. The layout is the epoch's
/// ([`proto::config::Layout`]: its worker groups with their devices and hosts, its slots, its
/// block size and element type, its graph buckets), by which the daemon tells a target of another
/// layout to take the device memory over as the serving epoch drains, with what lays the arena's
/// pages out.
///
/// The name never covers how many units there are: an epoch numbers its arena from what its GPU's
/// quota holds, a figure measured at its start, and a successor of the same layout that measures
/// another figure still names its predecessor's region, whose numbering the buffer pool keeps
/// (`Opened::limits`).
pub(super) fn units_region(
    scheduler: usize,
    (layout, unit): (&CacheLayout, u64),
    config: &proto::config::EngineConfig,
) -> String {
    let mut digest = storage::key::Digest::new(b"hlse.arena-region");
    digest.text(&config.layout().identity());
    layout.digest(&mut digest);
    digest.number(unit);
    let digest = digest.finish();
    format!("kv {scheduler} {}", short(&digest))
}

/// The leading eight bytes of `digest` in hex: what a region's name carries of the digest of
/// what lays its units out.
pub(super) fn short(digest: &[u8; 32]) -> String {
    digest[..8]
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

/// The layout the engine epoch `launch` states to open its session with its host's buffer pool
/// (`storage::runtime::Open`, `docs/architecture.md`, "Startup"), from `ranks`, this process's
/// ranks loaded to their division: [`text_layout`] for the ranks of a text deployment, from the
/// first rank's cache layout and units, its group's width, and its request slots and their bytes,
/// which every rank of the deployment's one configuration states alike. It is the one statement of
/// a session's layout, whoever builds the ranks behind it.
///
/// # Errors
///
/// No rank, or as the layout of the ranks' kind refuses.
pub(crate) fn layout(launch: &EngineArgs, ranks: &[LoadedRank]) -> Result<Open> {
    let first = ranks.first().context("this process loaded no rank")?;
    let Loaded::Text(text) = &first.loaded;
    let cache = Arc::clone(service::lock(&text.cache).layout());
    let tensor = u32::try_from(first.model_runner.world_size())
        .context("a worker group wider than a session states")?;
    let slots = first.model_runner.slots();
    // A media runner keeps no slot state: its requests' buffers lie in its media region.
    let slot_bytes = match super::model::computes_tokens(text.model.as_ref()) {
        true => {
            step::ModelRunner::slot_bytes(&text.config, text.model.as_ref())?
                / u64::from(slots.max(1))
        }
        false => 0,
    };

    // The host tier's parts are made as the session opens, before the warm-up, whose graphs this
    // process's ranks capture then, each holding its template and executable in host memory.
    let kv = &launch.engine_config.kv_cache;
    let host = if kv.host_tier && kv.prefix_caching {
        let available = platform::host::available_memory()
            .context("reading the host's available memory, which bounds the host tier")?;
        let graphs: u64 = ranks
            .iter()
            .map(|rank| rank.model_runner.bucket_count())
            .sum();
        available.saturating_sub(graphs.saturating_mul(GRAPH_HOST_BYTES)) / HOST_SHARE
    } else {
        0
    };
    text_layout(
        launch,
        (&cache, text.units, text.unit),
        tensor,
        (slots, slot_bytes),
        host,
    )
}

/// The host memory one captured graph holds at the most: the driver's template and executable of
/// each of its segments and the base's launch table. Measured on GB200 over a start of
/// Qwen3.6-35B-A3B: 1.6 MB a draft step, 12 MB a prefill, 14 to 21 MB a verification and 18 MB a
/// prefill that scores its prompt.
const GRAPH_HOST_BYTES: u64 = 24 << 20;

/// The share of the host memory available beside the graphs that a host tier sized by
/// `host_ratio` takes at the most, as its inverse: a quarter. A target epoch of another layout
/// states host regions of its own ([`host_kv`]) beside the serving epoch's, so through an update
/// to another layout the host holds two tiers, together at most half of that memory.
const HOST_SHARE: u64 = 4;

/// The layout of a text deployment's session ([`layout`]), for ranks of the deployment's one
/// configuration whose caches are laid out as `cache` with `units` units, the padding unit
/// included, whose worker groups are `tensor` ranks wide, whose groups each hold `slots`
/// request slots, each taking `slot_bytes` of one rank's device memory, on a host whose host tier
/// may take `host` bytes when `host_ratio` sizes it:
///
/// - **Regions.** Per scheduler, the device region of its arena, the same on every rank and group
///   of it, named by the layout alone (`units_region`) and numbered `units`: every page of its
///   context classes lies in it, at the offset the queue pair's allocator chose. It states no
///   segment and asks for no unit: its memory is the segments its ranks map or create once the
///   session is open, which the head grants, and its scheduler then grows it into them by
///   `Resize`. A region an earlier epoch named keeps that epoch's numbering, which the response
///   states. Per worker group, the region of its slot rows, numbered from 1, the engine's own,
///   named by its launch generation (a standby's are not the serving engine's of the same
///   epoch). A unit's bytes are summed over the ranks of the group that hold a part of it: its
///   tensor ranks, pipeline stages or sequence members, each a part of the same size.
/// - **Host KV regions.** When the deployment keeps a host tier (`kv_cache_config.host_tier` with
///   `prefix_caching`), per context class whose page bytes carry its whole content (no field of
///   it stored in E4M3, whose scales lie beside the pages), the host region of its blocks
///   ([`host_kv`]), the deployment's on the host, shared by every scheduler and by the ranks of
///   one index of every group: a unit is one block, its pages on one rank back to back in a part,
///   and its parts are the ranks of a group. Its units are sized by [`host_blocks`].
/// - **Classes**, in the numbering the worker uses: the model's context `c` is class `c`, its pages
///   placed in the arena (an appended context's a block of positions each, an overwritten
///   context's its live value and checkpoints) and a host copy of a block one unit of its host
///   region when it has one, then the class of stored trajectories, which every session states.
///   A text deployment holds no product (no pipeline declares any) and stores no trajectory: that
///   class names no region. An image's encoder output is no class: a prefill computes it into
///   its runner's content staging.
/// - **Groups**, numbered for the session ([`group_numbers`]), each with its memory, its slot
///   region, per class its device regions, and per class with a host region the host parts its
///   ranks copy with: part `i` on the host of its rank `i` for a cache group's pages, of which
///   each rank holds its share; and **per scheduler** its groups.
///
/// The epoch states no trial: the launch states none.
///
/// # Errors
///
/// Worker groups no scheduler block holds, or a layout the regions' numbering cannot state.
pub fn text_layout(
    launch: &EngineArgs,
    (cache, units, unit): (&CacheLayout, u32, u64),
    tensor: u32,
    (slots, slot_bytes): (u32, u64),
    host: u64,
) -> Result<Open> {
    let config = &launch.engine_config;
    let groups = &config.parallel.worker_groups;
    let (numbers, schedulers) = group_numbers(groups, config.parallel.data_parallel_size.get())?;
    let tensor = u64::from(tensor.max(1));

    let mut regions: Vec<Region> = Vec::new();
    let region_index = |regions: &Vec<Region>| -> Result<u8> {
        u8::try_from(regions.len()).context("more regions than a session numbers")
    };

    // Per class with host copies, the host region of its blocks; `None` for a class without.
    let kv = &config.kv_cache;
    let host_regions: Vec<Option<u8>> = if kv.host_tier && kv.prefix_caching {
        let arenas = schedulers.len() as u64;
        let sized = host_blocks(cache, u64::from(units) * unit, tensor, (arenas, host), kv);
        let mut stated = Vec::with_capacity(sized.len());
        for (class, blocks) in sized.into_iter().enumerate() {
            let Some(blocks) = blocks else {
                stated.push(None);
                continue;
            };
            stated.push(Some(region_index(&regions)?));
            regions.push(host_kv(cache, class, tensor, blocks)?);
        }
        stated
    } else {
        vec![None; cache.classes.len()]
    };

    // Per scheduler, the region(s) of its KV units (`[kv_rw, kv_ro]` in `"always"` dual-arena mode
    // when the arena holds at least one appended KV class, single writable `kv_rw` in `"off"` mode
    // or for overwritten-only media arenas); per group, its slot rows.
    let slot_bytes = slot_bytes.max(1);
    let mut stated: Vec<Group> = Vec::new();
    for (scheduler, listed) in schedulers.iter().enumerate() {
        let name = units_region(scheduler, (cache, unit), config);
        // Under `WriteProtection::Always` (when the arena holds an appended KV class), `kv_rw`
        // (`MutableArena`) is physically epoch-private and unsegmented, so each engine names its
        // own `kv_rw` region and space while sharing the layout-named `kv_ro` (`ImmutableArena`)
        // across same-layout epochs.
        let (rw_name, kv_ro_name) =
            match super::memory::arena_write_protection(cache, kv.write_protection) {
                proto::config::WriteProtection::Always => (
                    format!("{name} rw {} {}", launch.epoch, session_engine(launch)),
                    Some(format!("{name} ro")),
                ),
                proto::config::WriteProtection::Off => (name, None),
            };
        let kv_region = region_index(&regions)?;
        regions.push(Region {
            space: rw_name.clone(),
            name: rw_name,
            tier: Medium::Device,
            unit_bytes: unit * tensor,
            part_bytes: unit,
            // The arena places pages from its first byte: no unit is the padding's.
            reserved: 0,
            // No unit enters the region before the segments behind it exist (`Resize` after the
            // grants); the numbering covers the cache.
            units: 0,
            limit: units,
            segments: Vec::new(),
            memory: String::new(),
        });
        let kv_ro_region = match kv_ro_name {
            Some(ro_name) => {
                let idx = region_index(&regions)?;
                regions.push(Region {
                    space: ro_name.clone(),
                    name: ro_name,
                    tier: Medium::Device,
                    unit_bytes: unit * tensor,
                    part_bytes: unit,
                    reserved: 0,
                    units: 0,
                    limit: units,
                    segments: Vec::new(),
                    memory: String::new(),
                });
                Some(idx)
            }
            None => None,
        };

        for id in listed {
            let index = numbers
                .iter()
                .position(|number| number == id)
                .context("a listed group is numbered")?;
            let group = &groups[index];
            let name = format!("slots {} {}", session_engine(launch), id.0);
            let slot_region = region_index(&regions)?;
            regions.push(Region {
                space: name.clone(),
                name,
                tier: Medium::Device,
                // An accounting figure: the rows are memory of the ranks' own processes.
                unit_bytes: slot_bytes * tensor,
                part_bytes: slot_bytes,
                reserved: 1,
                units: slots,
                limit: slots + 1,
                segments: Vec::new(),
                memory: String::new(),
            });
            // The host parts the group's ranks copy each class's host copies with: a KV page's
            // share of the member at position `i` of the group's member order lies in part `i` on
            // that member's host.
            let ranks: Vec<(String, u32)> = (0..)
                .zip(member_order(group))
                .map(|(part, member)| (group.ranks[member].host.clone(), part))
                .collect();
            let mut parts: Vec<Vec<(String, u32)>> = host_regions
                .iter()
                .map(|region| match region {
                    Some(_) => ranks.clone(),
                    None => Vec::new(),
                })
                .collect();
            parts.push(Vec::new());

            // Every cache group's class takes its blocks from the KV region(s) (`[kv_rw, kv_ro]`
            // in dual-arena `"always"` mode so `bands`/`slab` manage both in one ledger).
            let kv_regions = match kv_ro_region {
                Some(ro) => vec![kv_region, ro],
                None => vec![kv_region],
            };
            let mut per_class: Vec<Vec<u8>> = vec![kv_regions; cache.classes.len()];
            per_class.push(Vec::new());
            stated.push(Group {
                id: *id,
                memory: memory(group),
                slots: slot_region,
                regions: per_class,
                receives: Vec::new(),
                parts,
            });
        }
    }

    // Class `c` is the arena's class `c`, a context the model declares, its blocks pages of the
    // arena; then the stored trajectories, which a text deployment holds none of.
    let mut classes: Vec<Class> = Vec::with_capacity(cache.classes.len() + 1);
    let ranks_per_unit = u32::try_from(tensor).unwrap_or(u32::MAX);
    for (index, (class, host)) in cache.classes.iter().zip(&host_regions).enumerate() {
        let (tensors, encoding) = cache.class_digests(index, ranks_per_unit);
        let context = match class {
            ArenaClass::Appended(_) => ::storage::runtime::Context::Appended {
                positions: cache.positions,
            },
            ArenaClass::Overwritten(_) => ::storage::runtime::Context::Overwritten,
        };
        classes.push(Class {
            units: 0,
            host: host.map(|region| (region, 1)),
            tensors,
            encoding,
            context: Some(context),
            pages: class.pages(),
        });
    }
    // A text deployment stores no trajectory, so no host copy of its class is written or
    // compared: it states no tensors and no encoding.
    classes.push(Class {
        units: 0,
        host: None,
        tensors: [0; 32],
        encoding: [0; 32],
        context: None,
        pages: Vec::new(),
    });
    let trajectory =
        u8::try_from(classes.len() - 1).context("more classes than a session numbers")?;

    Ok(Open {
        oldest: VERSIONS.newest(),
        newest: Some(VERSIONS.newest()),
        epoch: launch.epoch,
        trial: false,
        regions,
        classes,
        trajectory,
        groups: stated,
        schedulers,
    })
}

/// Whether the host tier keeps copies of the blocks of `class`: a block's pages carry its whole
/// content. A field stored in E4M3 keeps its scales per page beside the arena's pages, which a
/// host copy of the pages' bytes would not carry.
fn host_copied(class: &ArenaClass) -> bool {
    match class {
        ArenaClass::Appended(appended) => !appended.parts.iter().any(Part::scaled),
        ArenaClass::Overwritten(_) => true,
    }
}

/// The bytes one block of `class` takes on one rank: its pages back to back, which a unit of its
/// host region holds.
fn block_bytes(class: &ArenaClass) -> u64 {
    class.pages().iter().map(|(bytes, _)| bytes).sum()
}

/// The units of each class's host region for a cache laid out as `cache`, whose arena takes
/// `arena_bytes` on one rank, split over `tensor` ranks, served by `arenas` schedulers each of an
/// arena of its own, on a host whose host tier may take `host` bytes, by the deployment's
/// `kv` options; `None` for a class whose blocks have no host copy ([`host_copied`]). The classes
/// with host copies share the host tier evenly, each in its own blocks:
///
/// - `host_gib` states the tier's bytes on the host: a class takes its share of them over the
///   bytes its block takes on every rank of a group;
/// - otherwise `host_ratio` times the deployment's device cache: a class takes its share of the
///   blocks of it every scheduler's arena would hold if it held that class's blocks alone. When
///   the classes' blocks would take more than `host`, every class keeps the same share of its
///   blocks that `host` holds of them all.
///
/// Every class takes at least one block. An explicit `host_gib` is kept as stated, so the host's
/// Storage Server refuses a region its available storage cannot hold.
fn host_blocks(
    cache: &CacheLayout,
    arena_bytes: u64,
    tensor: u64,
    (arenas, host): (u64, u64),
    kv: &KvCacheConfig,
) -> Vec<Option<u32>> {
    let copied: Vec<Option<u64>> = cache
        .classes
        .iter()
        .map(|class| host_copied(class).then(|| block_bytes(class).max(1)))
        .collect();
    let shares = copied.iter().flatten().count().max(1) as u64;

    // Each class's blocks as the options state them, before the host bounds them.
    let wanted: Vec<Option<(u64, u64)>> = copied
        .iter()
        .map(|bytes| {
            bytes.map(|bytes| {
                let blocks = match kv.host_gib {
                    Some(gib) => {
                        let unit = bytes.saturating_mul(tensor).saturating_mul(shares);
                        gib.get().saturating_mul(1 << 30) / unit
                    }
                    None => {
                        let device = (arena_bytes / bytes).saturating_mul(arenas);
                        (device as f64 * kv.host_ratio / shares as f64) as u64
                    }
                };
                (blocks, bytes)
            })
        })
        .collect();

    // The bytes the classes' blocks take on the host, over every part of a unit.
    let total: u128 = wanted
        .iter()
        .flatten()
        .map(|&(blocks, bytes)| u128::from(blocks) * u128::from(bytes) * u128::from(tensor))
        .sum();
    let bounded = kv.host_gib.is_none() && total > u128::from(host);
    wanted
        .into_iter()
        .map(|sized| {
            sized.map(|(blocks, _)| {
                let blocks = match bounded {
                    true => (u128::from(blocks) * u128::from(host) / total) as u64,
                    false => blocks,
                };
                u32::try_from(blocks.max(1)).unwrap_or(u32::MAX)
            })
        })
        .collect()
}

/// The host region of the blocks of class `class` of a cache laid out as `cache`, split over
/// `tensor` ranks, numbered `blocks` units: the deployment's on the host, a unit one block, whose
/// part on each rank of a group holds that rank's pages of the block back to back.
///
/// It is named by the class and what lays a part out: the class's page layout on one rank and
/// the number of ranks a block is split over (the class's encoding,
/// `CacheLayout::class_digests`) with the bytes and alignment of each of its pages. Two epochs
/// that lay a part out alike name one region, whatever else of their layouts differs, so a block
/// one stored is a hit for the other; an epoch that lays a part out otherwise (another tensor
/// degree, another element type or block size) names a region of its own, so the buffer pool
/// never sees one name stated with two shapes, and a block stored under the other layout is a
/// miss for it. The name never covers the region's units: the buffer pool keeps the numbering the
/// first epoch that named it gave.
///
/// # Errors
///
/// A cache of more ranks than a class's encoding states.
pub(super) fn host_kv(
    cache: &CacheLayout,
    class: usize,
    tensor: u64,
    blocks: u32,
) -> Result<Region> {
    let layout = &cache.classes[class];
    let ranks = u32::try_from(tensor).context("a worker group wider than a session states")?;
    let (_, encoding) = cache.class_digests(class, ranks);

    let mut digest = storage::key::Digest::new(b"hlse.host-kv");
    digest.bytes(&encoding);
    for (bytes, align) in layout.pages() {
        digest.numbers(&[bytes, align]);
    }
    digest.number(tensor);
    let name = format!("host kv {class} {}", short(&digest.finish()));

    let bytes = block_bytes(layout).max(1);
    Ok(Region {
        space: name.clone(),
        name,
        tier: Medium::Host,
        unit_bytes: bytes * tensor,
        // Each rank's pages of a block lie in the part of its index in its group.
        part_bytes: bytes,
        reserved: 0,
        units: blocks,
        limit: blocks,
        segments: Vec::new(),
        memory: String::new(),
    })
}

/// One temporary switch-time host region plan returned by [`switch_host_attachments`].
pub(crate) struct SwitchHostAttachment {
    /// Context class bound to this temporary host region.
    pub(crate) class: u8,
    /// Interface v19 attachment descriptor: `region.limit` is the sparse virtual capacity and
    /// `region.units` is the exact page-aligned active prefix to register now.
    pub(crate) attachment: HostAttachment,
    /// Total sparse `limit` byte footprint across all group ranks (`0` when growing an already
    /// attached region whose `limit` is unchanged).
    pub(crate) limit_bytes: u64,
    /// `true` when growing an already-attached temporary region's active prefix in place; `false`
    /// on first attachment.
    pub(crate) is_growth: bool,
}

/// Builds Interface v19 [`SwitchHostAttachment`] plans for temporary switch-time host offload on
/// host-copiable context classes that currently lack a steady-state (`host_tier = false`) host
/// region, reusing the exact canonical [`host_kv`] naming and group-part layout of
/// [`text_layout`].
///
/// Newly attached classes set their sparse `limit` from observed `resident_by_class` (clamped
/// proportionally within `host_budget`) while setting active `units` strictly from
/// `needed_by_class` aligned via [`crate::storage::pool::host_pages::page_aligned_units`], so
/// `cuMemHostRegister_v2` pins only the exact reclaim tail rather than the entire arena. Already
/// attached classes (`attached_units`: `class -> (current_active, limit_units)`) emit an in-place
/// growth plan only when `needed_by_class` exceeds `current_active`. Zero estimation formulas or
/// headroom multipliers are used.
#[expect(clippy::too_many_arguments)]
pub(crate) fn switch_host_attachments(
    config: &EngineConfig,
    cache: &CacheLayout,
    open: &Open,
    needed_by_class: &[u32],
    resident_by_class: &[u32],
    attached_units: &std::collections::BTreeMap<u8, (u32, u32)>,
    host_budget: u64,
    page_size: u64,
) -> Result<Vec<SwitchHostAttachment>> {
    let groups = &config.parallel.worker_groups;
    let (numbers, _) = group_numbers(groups, config.parallel.data_parallel_size.get())?;
    let tensor = groups
        .iter()
        .find(|group| group.role.serves_requests())
        .map_or(1u64, |group| (group.ranks.len() as u64).max(1));

    let build_parts = |class_u8: u8| {
        let mut parts = Vec::with_capacity(open.groups.len());
        for stated_group in &open.groups {
            let Some(position) = numbers.iter().position(|id| *id == stated_group.id) else {
                continue;
            };
            let group = &groups[position];
            let ranks: Vec<(String, u32)> = (0..)
                .zip(member_order(group))
                .map(|(part, member)| (group.ranks[member].host.clone(), part))
                .collect();
            parts.push((stated_group.id, vec![(class_u8, ranks)]));
        }
        parts
    };

    let mut plans = Vec::new();
    let mut new_wanted: Vec<(usize, u32, u64, u64)> = Vec::new();
    for (class, arena_class) in cache.classes.iter().enumerate() {
        let Ok(class_u8) = u8::try_from(class) else {
            continue;
        };
        let steady_hosted = open
            .classes
            .get(class)
            .is_some_and(|stated| stated.host.is_some());
        if steady_hosted || !host_copied(arena_class) {
            continue;
        }
        let needed = needed_by_class.get(class).copied().unwrap_or(0);
        if needed == 0 {
            continue;
        }
        let part_bytes = block_bytes(arena_class).max(1);
        if let Some(&(cur_active, limit_cap)) = attached_units.get(&class_u8) {
            let target = crate::storage::pool::host_pages::page_aligned_units(
                needed, limit_cap, part_bytes, page_size,
            );
            if target <= cur_active {
                continue;
            }
            let mut region = host_kv(cache, class, tensor, limit_cap)?;
            region.units = target;
            plans.push(SwitchHostAttachment {
                class: class_u8,
                attachment: HostAttachment {
                    region,
                    bindings: vec![(class_u8, 1)],
                    parts: build_parts(class_u8),
                },
                limit_bytes: 0,
                is_growth: true,
            });
            continue;
        }
        let limit_cap = u64::from(
            resident_by_class
                .get(class)
                .copied()
                .unwrap_or(0)
                .max(needed),
        );
        new_wanted.push((class, needed, limit_cap, part_bytes));
    }

    if new_wanted.is_empty() || host_budget == 0 {
        return Ok(plans);
    }

    let total_limit_bytes: u128 = new_wanted
        .iter()
        .map(|&(_, _, limit_cap, bytes)| {
            u128::from(limit_cap) * u128::from(bytes) * u128::from(tensor)
        })
        .sum();
    let bounded = total_limit_bytes > u128::from(host_budget);

    let mut remaining_budget = host_budget;
    for (class, needed, limit_cap, part_bytes) in new_wanted {
        let class_u8 = u8::try_from(class).context("more classes than a session numbers")?;
        let unit_bytes = part_bytes.saturating_mul(tensor).max(1);
        let max_by_budget = remaining_budget / unit_bytes;
        if max_by_budget == 0 {
            continue;
        }
        let sized = if bounded {
            ((u128::from(limit_cap) * u128::from(host_budget) / total_limit_bytes) as u64)
                .max(1)
                .min(max_by_budget)
        } else {
            limit_cap.min(max_by_budget)
        };
        let limit_units = u32::try_from(sized.max(1)).unwrap_or(u32::MAX);
        let active_units = crate::storage::pool::host_pages::page_aligned_units(
            needed,
            limit_units,
            part_bytes,
            page_size,
        );
        let limit_bytes = u64::from(limit_units).saturating_mul(unit_bytes);
        remaining_budget = remaining_budget.saturating_sub(limit_bytes);
        let mut region = host_kv(cache, class, tensor, limit_units)?;
        region.units = active_units;

        plans.push(SwitchHostAttachment {
            class: class_u8,
            attachment: HostAttachment {
                region,
                bindings: vec![(class_u8, 1)],
                parts: build_parts(class_u8),
            },
            limit_bytes,
            is_growth: false,
        });
    }
    Ok(plans)
}

/// The launch generation of the engine whose session the ranks of `launch` serve in, which names
/// the regions that are the engine's own (its slot rows, its product buffers): the scheduler
/// node's (`World::scheduler`), whose head opens the session and relays it to its peers, and so
/// the process's own on the scheduler node or alone.
pub(super) fn session_engine(launch: &EngineArgs) -> u64 {
    launch
        .world
        .as_ref()
        .map_or(launch.engine, |world| world.scheduler)
}
