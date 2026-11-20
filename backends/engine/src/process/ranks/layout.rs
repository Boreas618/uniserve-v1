//! Session layout construction.

use std::sync::Arc;

use anyhow::{Context as _, Result};
use proto::config::{EngineArgs, WorkerGroupConfig};
use storage::runtime::{Class, Group, GroupId, Medium, Open, Region, VERSIONS};

use super::load::{Loaded, LoadedRank};
use super::model::parallel_order;
use super::text::{encodes, feature_tensors};
use crate::memory::buffers::UNIT_BYTES;
use crate::memory::encoders;
use crate::memory::pool::{CacheLayout, GroupLayout, host};
use crate::runner::step::{StepRunner, vision};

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

/// The name of the device region of scheduler `scheduler`'s KV units of `layout`, for an epoch of
/// `config`: two epochs of one layout name one region, and any other layout another, whose memory
/// space is its own (`specs/buffer-pool.md` §14.1). The layout is the epoch's
/// ([`proto::config::Layout`]: its worker groups with their devices and hosts,
/// its slots, its KV block size and element type, its graph buckets), by which the daemon tells
/// a target of another layout to take the device memory over as the serving epoch drains, and what
/// lays a unit out. A data-parallel replica that runs an engine of its own states its own worker
/// groups, so two replicas' regions are two however each numbers its schedulers.
///
/// The name never covers how many units there are: an epoch numbers its cache from what its
/// GPU's quota holds, a figure measured at its start, and a successor of the same layout that
/// measures another figure still names its predecessor's region, whose numbering the buffer pool
/// keeps (`Opened::limits`).
pub(super) fn units_region(
    scheduler: usize,
    layout: &CacheLayout,
    config: &proto::config::EngineConfig,
) -> Result<String> {
    let mut digest = storage::key::Digest::new(b"uniserve.units-region");
    digest.text(&config.layout().identity());
    // Every cache group's blocks lie in the region, the state group's among them: the digest of
    // its pages names the cells its fields lie over.
    for group in 0..layout.group_count() {
        let shape = host::page_shape(layout, group)?;
        digest.bytes(&shape.layout.0);
    }
    digest.numbers(&[
        layout.unit_bytes,
        layout.plane_bytes,
        u64::from(layout.columns),
    ]);
    let digest = digest.finish();
    Ok(format!("kv {scheduler} {}", short(&digest)))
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
/// (`storage::runtime::Open`, `specs/buffer-pool.md` §11, §14.1), from `ranks`, this process's
/// ranks loaded to their division: [`text_layout`] for the ranks of a text deployment, from the
/// first rank's cache layout and units, its group's width, its request slots and their bytes,
/// and its model when it has a vision tower whose images the engine admits, which every rank of
/// the deployment's one configuration states alike; [`media_layout`] for the ranks of a media
/// deployment. It is the one statement of a session's layout, whoever builds the ranks behind
/// it.
///
/// # Errors
///
/// No rank, or as the layout of the ranks' kind refuses.
pub(crate) fn layout(launch: &EngineArgs, ranks: &[LoadedRank]) -> Result<Open> {
    let first = ranks.first().context("this process loaded no rank")?;
    match &first.loaded {
        Loaded::Text(text) => {
            let cache = Arc::clone(service::lock(&text.cache).layout());
            let tensor = u32::try_from(first.model_runner.world_size())
                .context("a worker group wider than a session states")?;
            let slots = first.model_runner.slots();
            let slot_bytes = StepRunner::slot_bytes(&text.config, text.model.as_ref())?
                / u64::from(slots.max(1));
            let images = first.model_runner.image_rows(text.model.as_ref());
            let vision = (images > 0).then_some((text.model.as_ref(), images));
            // The host tier's parts are made as the session opens, before the warm-up, whose
            // graphs this process's ranks capture then, each holding its template and executable
            // in host memory: the tier takes at most half of what the host has available beside
            // every bucket of the ranks captured at the most a graph holds.
            let available = platform::host::available_memory()
                .context("reading the host's available memory, which bounds the host tier")?;
            let graphs: u64 = ranks
                .iter()
                .map(|rank| rank.model_runner.bucket_count())
                .sum();
            let host = available.saturating_sub(graphs.saturating_mul(GRAPH_HOST_BYTES)) / 2;
            text_layout(
                launch,
                &cache,
                text.units,
                tensor,
                (slots, slot_bytes),
                vision,
                host,
            )
        }
    }
}

/// The host memory one captured graph holds at the most: the driver's template and executable of
/// each of its segments and the base's launch table. Measured on GB200 over a start of
/// Qwen3.6-35B-A3B: 1.6 MB a draft step, 12 MB a prefill, 14 to 21 MB a verification and 18 MB a
/// prefill that scores its prompt.
const GRAPH_HOST_BYTES: u64 = 24 << 20;

/// The layout of a text deployment's session ([`layout`]), for ranks of the deployment's one
/// configuration whose caches are laid out as `cache` with `units` units, the padding unit
/// included, whose worker groups are `tensor` ranks wide, whose groups each hold `slots`
/// request slots, each taking `slot_bytes` of one rank's device memory, and, when the engine
/// admits images, whose model with a vision tower and the most rows of an image it encodes are
/// `vision` (`ModelRunner::image_rows`; `None` otherwise), on a host whose host tier may take
/// `host` bytes:
///
/// - **Regions.** Per scheduler, the device region of its KV units, the same units on every rank
///   and group of it, named by the layout alone (`units_region`) and numbered `units`. It
///   states no segment and asks for no unit: its memory is the segments its ranks map or create
///   once the session is open, which the head grants, and its scheduler then grows it into them
///   by `Resize`. A region an earlier epoch named keeps that epoch's numbering, which the response
///   states. Per class of a cache group, when the deployment keeps a host tier, the host region
///   of its pages, one page a unit. Per worker group, the region of its slot rows, numbered from
///   1, the engine's own, named by its launch generation (a standby's are not the serving
///   engine's of the same epoch). A unit's bytes are summed over the ranks of the group that
///   hold a part of it: its tensor ranks, pipeline stages or sequence members, each a part of the
///   same size (`specs/engine-worker-port.md` §7.4). A model that keeps a recurrent state keeps
///   it in the same region: a block of the state group is units of it. The host regions of the
///   cache groups whose pages have host copies share the host tier's pages between them.
/// - **Encoder outputs.** When a group encodes images (a group that prefills, of a model with a
///   vision tower, [`encodes`]): per such group, the region of its encoder outputs, the engine's
///   own memory of its ranks, the same units on every rank of it (the tower is whole on each,
///   and each holds every output whole), sized by `VisionRunner::region_units`; and the host
///   region of encoder outputs ([`host_encoders`]), numbered for the outputs of every request
///   slot of each such group, and as many again for requests that resume.
/// - **Classes**, in the numbering the worker uses: cache group `g` is class `g`, each of its
///   pages' units of the KV region (a state block's units for the state group), then the class of encoder outputs when a group encodes images, sized per
///   request, with its host copies in the host region of encoder outputs; then the class of
///   stored trajectories, which every session states. A text deployment holds no product (no
///   pipeline declares any) and stores no trajectory: that class names no region.
/// - **Groups**, numbered for the session ([`group_numbers`]), each with its memory, its slot
///   region, per class its device regions, and per class with a host region the host parts its
///   ranks copy with: part `i` on the host of its rank `i` for a cache group's pages, of which
///   each rank holds its share, and part 0 on each host of its ranks for encoder outputs, which
///   each rank holds whole; and **per scheduler** its groups.
///
/// The epoch states no trial: the launch states none.
///
/// # Errors
///
/// Worker groups no scheduler block holds, a layout the regions' numbering cannot state, or a
/// vision tower that sizes no image.
pub fn text_layout(
    launch: &EngineArgs,
    cache: &CacheLayout,
    units: u32,
    tensor: u32,
    (slots, slot_bytes): (u32, u64),
    vision: Option<(&crate::package::PackageModel, u32)>,
    host: u64,
) -> Result<Open> {
    let config = &launch.engine_config;
    let groups = &config.parallel.worker_groups;
    let (numbers, schedulers) = group_numbers(groups, config.parallel.data_parallel_size.get())?;
    let tensor = u64::from(tensor.max(1));
    let kv = &config.kv_cache;

    let mut regions: Vec<Region> = Vec::new();
    let region_index = |regions: &Vec<Region>| -> Result<u8> {
        u8::try_from(regions.len()).context("more regions than a session numbers")
    };

    // The listed groups that encode images, by their index in the deployment.
    let mut encoding: Vec<usize> = Vec::new();
    for id in schedulers.iter().flatten() {
        let index = numbers
            .iter()
            .position(|number| number == id)
            .context("a listed group is numbered")?;
        if vision.is_some() && encodes(groups[index].role) {
            encoding.push(index);
        }
    }
    // The largest encoder output the session holds, the units of each group's region of them
    // on one rank, and the tensors they hold.
    let images = match vision.filter(|_| !encoding.is_empty()) {
        Some((model, rows)) => Some((
            vision::output_bytes(model, rows)?,
            vision::region_units(model, rows)?,
            feature_tensors(model),
        )),
        None => None,
    };

    // The host region of each cache group's pages: the deployment's on the host, shared by its
    // replicas' ranks of one rank index.
    let host_tier = kv.host_tier && kv.prefix_caching;
    let mut host_regions: Vec<Option<u8>> = vec![None; cache.group_count()];
    if host_tier {
        // The groups whose pages have host copies share the host tier: each takes its share of
        // `host_ratio` times the KV region's units past the padding unit, in its own pages, or
        // of the stated bytes.
        let stored = cache.stored_groups().max(1) as u64;
        let pages_of = |page_bytes: u64, group: &GroupLayout| -> u64 {
            let device_pages = u64::from(units.saturating_sub(1) / group.units_per_page.max(1));
            match kv.host_gib {
                Some(gib) => (gib.get() << 30) / (page_bytes * tensor * stored).max(1),
                None => (device_pages as f64 * kv.host_ratio) as u64 / stored,
            }
        };

        // The stored groups' pages as the ratio or the stated bytes size them, each page a part
        // on every tensor rank of the host. When sized automatically by `host_ratio` (`host_gib`
        // unset) and they exceed `host`, every group keeps the same share of its pages that
        // `host` holds of them all. An explicit `host_gib` passes through untouched so the host's
        // Storage Server refuses a region its available storage cannot hold.
        let mut sized = Vec::new();
        for index in 0..cache.group_count() {
            let Some(group) = cache.group(index) else {
                continue;
            };
            // A draft page is given up first under pressure and never stored.
            if group.draft() {
                continue;
            }
            let shape = host::page_shape(cache, index)?;
            let pages = pages_of(shape.page_bytes, group);
            sized.push((index, shape, pages));
        }
        let wanted: u64 = sized
            .iter()
            .map(|(_, shape, pages)| pages.saturating_mul(shape.page_bytes * tensor))
            .sum();
        let held = |pages: u64| -> u32 {
            let pages = match kv.host_gib.is_none() && wanted > host {
                true => (u128::from(pages) * u128::from(host) / u128::from(wanted)) as u64,
                false => pages,
            };
            u32::try_from(pages.max(1)).unwrap_or(u32::MAX)
        };
        for (index, shape, pages) in sized {
            let pages = held(pages);
            let name = format!("host kv {index} {}", short(&shape.layout.0));
            host_regions[index] = Some(region_index(&regions)?);
            regions.push(Region {
                space: name.clone(),
                name,
                tier: Medium::Host,
                unit_bytes: shape.page_bytes * tensor,
                // Each rank's share of a page lies in the part of its own rank index.
                part_bytes: shape.page_bytes,
                reserved: 0,
                units: pages,
                limit: pages,
                segments: Vec::new(),
                memory: String::new(),
            });
        }
    }

    // The host region of encoder outputs: the outputs of every request slot of each group that
    // encodes images, and as many again for requests that resume.
    let encoders_region = match &images {
        Some((largest, _, tensors)) => {
            let units = encoders::pool_pages(&[*largest], slots as usize)
                .saturating_mul(encoding.len() as u64);
            let index = region_index(&regions)?;
            regions.push(host_encoders(tensors, units)?);
            Some(index)
        }
        None => None,
    };

    // Per scheduler, the region of its KV units; per group, its slot rows and, on a group that
    // encodes images, its region of encoder outputs.
    let slot_bytes = slot_bytes.max(1);
    let mut stated: Vec<Group> = Vec::new();
    for (scheduler, listed) in schedulers.iter().enumerate() {
        let name = units_region(scheduler, cache, config)?;
        let kv_region = region_index(&regions)?;
        regions.push(Region {
            space: name.clone(),
            name,
            tier: Medium::Device,
            unit_bytes: cache.unit_bytes * tensor,
            part_bytes: cache.unit_bytes,
            // Unit 0 is the padding unit a pooled table names where a row holds no page.
            reserved: 1,
            // No unit enters the region before the segments behind it exist (`Resize` after the
            // grants); the numbering covers the cache.
            units: 0,
            limit: units,
            segments: Vec::new(),
            memory: String::new(),
        });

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
            // share of the rank at position `i` of the group's parallel order lies in part `i` on
            // that rank's host; an encoder output, which every rank holds whole, in part 0 on each
            // host of the group's ranks.
            let ranks: Vec<(String, u32)> = (0..)
                .zip(parallel_order(group))
                .map(|(part, member)| (group.ranks[member].host.clone(), part))
                .collect();
            let mut parts: Vec<Vec<(String, u32)>> = host_regions
                .iter()
                .map(|region| match region {
                    Some(_) => ranks.clone(),
                    None => Vec::new(),
                })
                .collect();
            if images.is_some() {
                let mut hosts: Vec<(String, u32)> = Vec::new();
                if encoding.contains(&index) {
                    for (host, _) in &ranks {
                        if !hosts.iter().any(|(held, _)| held == host) {
                            hosts.push((host.clone(), 0));
                        }
                    }
                }
                parts.push(hosts);
            }
            parts.push(Vec::new());

            // Every cache group's class takes its blocks from the KV region.
            let mut per_class: Vec<Vec<u8>> = vec![vec![kv_region]; cache.group_count()];
            if let Some((_, units, _)) = images {
                let outputs = if encoding.contains(&index) {
                    let name = format!("encoders {} {}", session_engine(launch), id.0);
                    let region = region_index(&regions)?;
                    regions.push(Region {
                        space: name.clone(),
                        name,
                        tier: Medium::Device,
                        unit_bytes: UNIT_BYTES * tensor,
                        part_bytes: UNIT_BYTES,
                        reserved: 0,
                        units,
                        limit: units,
                        segments: Vec::new(),
                        memory: String::new(),
                    });
                    vec![region]
                } else {
                    Vec::new()
                };
                per_class.push(outputs);
            }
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

    // Class `g` is cache group `g`; then the encoder outputs of a deployment that encodes
    // images; then the stored trajectories, which a text deployment holds none of.
    let mut classes: Vec<Class> = Vec::with_capacity(cache.group_count() + 2);
    for (index, host) in host_regions.iter().enumerate() {
        let Some(group) = cache.group(index) else {
            continue;
        };
        let ranks_per_unit = u32::try_from(tensor).unwrap_or(u32::MAX);
        let (tensors, encoding) = host::class_digests(cache, index, ranks_per_unit)?;
        classes.push(Class {
            units: group.units_per_page,
            host: host.map(|region| (region, 1)),
            tensors,
            encoding,
        });
    }
    // An encoder output's bytes are its rows in order under every parallel configuration, so
    // its class states one encoding everywhere (`crate::memory::encoders`).
    if let Some((_, _, tensors)) = images {
        classes.push(Class {
            units: 0,
            host: encoders_region.map(|region| (region, 0)),
            tensors,
            encoding: encoders::layout(),
        });
    }
    // A text deployment stores no trajectory, so no host copy of its class is written or
    // compared: it states no tensors and no encoding.
    classes.push(Class {
        units: 0,
        host: None,
        tensors: [0; 32],
        encoding: [0; 32],
    });
    let trajectory =
        u8::try_from(classes.len() - 1).context("more classes than a session numbers")?;

    Ok(Open {
        oldest: VERSIONS.oldest(),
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

/// The host region of encoder outputs of `units` units whose class's tensors `tensors` digests
/// (`storage::runtime::Class::tensors`): the deployment's on the host, its unit one part of
/// `crate::memory::encoders::PAGE_BYTES`, since an output lies whole in one rank's memory and
/// has one host copy, in the one part its process copies with. It is named by the outputs'
/// tensors, the layout of its units and its numbering, not by the ranks of a layout, so another
/// epoch of any parallel configuration that numbers it alike finds what this one stored; the
/// buffer pool keeps a region's numbering under its name.
///
/// # Errors
///
/// A region of more units than a session numbers.
pub(super) fn host_encoders(tensors: &[u8; 32], units: u64) -> Result<Region> {
    let mut digest = storage::key::Digest::new(b"uniserve.host-encoders");
    digest.bytes(tensors);
    digest.bytes(&encoders::layout());
    digest.number(units);
    let name = format!("host encoders {}", short(&digest.finish()));

    let units = u32::try_from(units.max(1)).context("a host region of more units than u32")?;
    Ok(Region {
        space: name.clone(),
        name,
        tier: Medium::Host,
        unit_bytes: encoders::PAGE_BYTES,
        part_bytes: encoders::PAGE_BYTES,
        reserved: 0,
        units,
        limit: units,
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
