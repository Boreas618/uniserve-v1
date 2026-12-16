//! Session layout construction.

use std::sync::Arc;

use anyhow::{Context as _, Result};
use proto::config::{EngineArgs, KvCacheConfig, WorkerGroupConfig};
use storage::runtime::{Class, Group, GroupId, Medium, Open, Region, VERSIONS};

use super::load::{Loaded, LoadedRank};
use super::model::member_order;
use crate::runner::step;
use crate::storage::pool::CacheLayout;
use crate::storage::pool::layout::Class as ArenaClass;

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
pub(crate) fn layout(
    launch: &EngineArgs,
    ranks: &[LoadedRank],
    host_room: Option<u64>,
) -> Result<Open> {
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

    text_layout(
        launch,
        (&cache, text.units, text.unit),
        tensor,
        (slots, slot_bytes),
        host_room,
    )
}

/// The layout of a text deployment's session ([`layout`]), for ranks of the deployment's one
/// configuration whose caches are laid out as `cache` with `units` units, the padding unit
/// included, whose worker groups are `tensor` ranks wide, whose groups each hold `slots`
/// request slots, each taking `slot_bytes` of one rank's device memory:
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
///   `prefix_caching`), per context class, the host region of its blocks ([`host_kv`]), the
///   deployment's on the host, shared by every scheduler and by the ranks of one index of every
///   group: a unit is one block whole on one rank in a part (its pages back to back, then the
///   scales of the fields it stores in E4M3, `CacheLayout`'s `Class::host_bytes`), and its parts
///   are the ranks of a group. Its units are sized by [`host_blocks`].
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
    host_room: Option<u64>,
) -> Result<Open> {
    let config = &launch.engine_config;
    let groups = &config.parallel.worker_groups;
    let (numbers, schedulers) = group_numbers(groups, config.parallel.data_parallel_size.get())?;
    let tensor = u64::from(tensor.max(1));

    let mut regions: Vec<Region> = Vec::new();
    let region_index = |regions: &Vec<Region>| -> Result<u8> {
        u8::try_from(regions.len()).context("more regions than a session numbers")
    };

    // Per class, the host region of its blocks when the deployment keeps a host tier; `None`
    // for every class of a deployment that keeps none.
    let kv = &config.kv_cache;
    let host_regions: Vec<Option<u8>> = if kv.host_tier && kv.prefix_caching {
        let arenas = schedulers.len() as u64;
        let parts_per_host = max_parts_per_host(groups, tensor);
        let sized = host_blocks(
            cache,
            u64::from(units) * unit,
            (tensor, parts_per_host),
            arenas,
            kv,
            host_room,
        );
        let mut stated = Vec::with_capacity(sized.len());
        for (class, blocks) in sized.into_iter().enumerate() {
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

/// Maximum number of distinct host-region part indices held on any single host across all worker
/// groups (`<= tensor`). On a single-host TP4 deployment every host holds all 4 parts (`4`); on a
/// 2-host TP8 deployment each host holds 4 of the 8 parts (`4`).
fn max_parts_per_host(groups: &[proto::config::WorkerGroupConfig], tensor: u64) -> u64 {
    let mut by_host: std::collections::BTreeMap<&str, std::collections::BTreeSet<usize>> =
        std::collections::BTreeMap::new();
    for group in groups {
        for (part, member) in member_order(group).into_iter().enumerate() {
            if let Some(rank) = group.ranks.get(member) {
                by_host.entry(rank.host.as_str()).or_default().insert(part);
            }
        }
    }
    by_host
        .values()
        .map(|parts| parts.len() as u64)
        .max()
        .unwrap_or(tensor)
        .clamp(1, tensor.max(1))
}

/// The units of each class's host region for a cache laid out as `cache`, whose arena takes
/// `arena_bytes` on one rank, split over `tensor` ranks (at most `parts_per_host` parts on any
/// single host), served by `arenas` schedulers each of an arena of its own, by the deployment's
/// `kv` options. A unit holds a block's host copy on one rank (`Class::host_bytes`).
///
/// The tier holds cached prefixes, and a prefix is a hit only as deep as every class holds its
/// blocks of it, so the tier is split by what a prefix takes of each class. Over a period of
/// `lcm(positions, checkpoint_interval)` positions of a prefix ([`period_blocks`]), an appended
/// class stores exactly a block every `positions` positions, and an overwritten class at most one
/// checkpoint: a step writes a request's recurrent state after the last whole block it crosses,
/// the allocator keeps it where the position is a multiple of `checkpoint_interval`, and the tier
/// stores only a full block, so the checkpoints a prefix stores lie where a block ends on a
/// multiple of the interval, one at each such position when the prefill's steps end at every one
/// and fewer when they span several. A class's units are the periods the tier holds times its
/// blocks of a period, so the appended classes hold the same prefixes and the overwritten classes
/// have room for every checkpoint those prefixes can store, which never limits how deep a prefix
/// hits:
///
/// - When `host_gib` is explicitly stated, it states the tier's exact bytes on the host: the
///   periods they hold, a period taking every class's blocks of it on every rank of a group. The
///   explicit size is never silently shrunk; the host's Storage Server admits or refuses the
///   region's parts against live available host memory less its reserve.
/// - When `host_gib` is omitted (automatic sizing via `host_ratio`), the desired size is
///   `host_ratio` times the periods of every scheduler's arena, bounded by the host's live
///   available memory room `host_room / 2` across `parts_per_host` (the structural two-epoch
///   succession coexistence invariant: predecessor and successor host tiers fit simultaneously
///   inside live available memory minus `host_reserve` without triggering direct-reclaim stalls
///   or OOM).
///
/// The checkpoint interval is the epoch's as it starts: a later change of it, which takes effect
/// at a step, keeps the regions the epoch opened. The checkpoint a request keeps where its prompt
/// ends, when that position is no multiple of the interval, is one per prefix rather than per
/// period, and takes the place of another block of its class as the tier evicts.
///
/// Every class takes at least one block.
fn host_blocks(
    cache: &CacheLayout,
    arena_bytes: u64,
    (tensor, parts_per_host): (u64, u64),
    arenas: u64,
    kv: &KvCacheConfig,
    host_room: Option<u64>,
) -> Vec<u32> {
    let blocks = period_blocks(cache, kv.checkpoint_interval.get());
    // Each class: its blocks of a period and the bytes one host copy takes on one rank.
    let copied: Vec<(u64, u64)> = cache
        .classes
        .iter()
        .zip(blocks)
        .map(|(class, blocks)| (blocks, class.host_bytes().max(1)))
        .collect();
    // The bytes one period of a prefix takes on one rank, across every class.
    let period_bytes: u128 = copied
        .iter()
        .map(|&(blocks, bytes)| u128::from(blocks) * u128::from(bytes))
        .sum::<u128>()
        .max(1);

    // When `host_gib` is omitted, cap the ratio-derived period count by `host_room / 2` per host
    // (the structural two-epoch coexistence ceiling: predecessor + successor host tiers fit
    // simultaneously in `host_room` without driving the node into reclaim stalls or OOM).
    let auto_period_cap: Option<u128> = if kv.host_gib.is_none() {
        host_room.map(|room| {
            let per_host_budget = u128::from(room / 2);
            let bytes_per_period_on_host =
                period_bytes.saturating_mul(u128::from(parts_per_host.max(1)));
            per_host_budget / bytes_per_period_on_host.max(1)
        })
    } else {
        None
    };
    let desired_auto_periods =
        arena_bytes as f64 * arenas as f64 / period_bytes as f64 * kv.host_ratio;
    if let Some(cap) = auto_period_cap
        && (desired_auto_periods as u128) > cap
    {
        let desired_bytes = (desired_auto_periods as u128)
            .saturating_mul(period_bytes)
            .saturating_mul(u128::from(parts_per_host.max(1)));
        let capped_bytes = cap
            .saturating_mul(period_bytes)
            .saturating_mul(u128::from(parts_per_host.max(1)));
        tracing::info!(
            host_ratio = kv.host_ratio,
            host_room_bytes = host_room.unwrap_or(0),
            parts_per_host,
            desired_host_bytes = desired_bytes,
            capped_host_bytes = capped_bytes,
            "clamped auto-sized host KV tier to half of live host memory room for two-epoch coexistence"
        );
    }

    copied
        .iter()
        .map(|&(blocks, _)| {
            let units = match kv.host_gib {
                Some(gib) => {
                    let tier = u128::from(gib.get()) << 30;
                    tier * u128::from(blocks) / (period_bytes * u128::from(tensor))
                }
                None => {
                    let uncapped = (desired_auto_periods * blocks as f64) as u128;
                    match auto_period_cap {
                        Some(cap) => uncapped.min(cap.saturating_mul(u128::from(blocks))),
                        None => uncapped,
                    }
                }
            };
            u32::try_from(units.max(1)).unwrap_or(u32::MAX)
        })
        .collect()
}

/// Each class's blocks of a period of a prefix in which every class of `cache` stores whole
/// blocks, when the scheduler keeps a recurrent state every `interval` positions: the period is
/// `lcm(positions, interval)` positions, of which an appended class stores a block every
/// `positions` positions and an overwritten class the one checkpoint at the period's end, the
/// first position that both ends a block and is a multiple of the interval.
fn period_blocks(cache: &CacheLayout, interval: u32) -> Vec<u64> {
    let positions = u64::from(cache.positions.max(1));
    let interval = u64::from(interval.max(1));
    let period = positions / crate::storage::allocation::gcd_u64(positions, interval) * interval;

    cache
        .classes
        .iter()
        .map(|class| match class {
            ArenaClass::Appended(_) => period / positions,
            ArenaClass::Overwritten(_) => 1,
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

    let bytes = layout.host_bytes().max(1);
    Ok(Region {
        space: name.clone(),
        name,
        tier: Medium::Host,
        unit_bytes: bytes * tensor,
        // Each rank's host copy of a block lies in the part of its index in its group.
        part_bytes: bytes,
        reserved: 0,
        units: blocks,
        limit: blocks,
        segments: Vec::new(),
        memory: String::new(),
    })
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
