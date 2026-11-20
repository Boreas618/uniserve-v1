//! Session layout construction and media slot sizing.

use std::sync::{Arc, Mutex};

use anyhow::{Context as _, Result, bail};
use platform::DeviceId;
use proto::config::{EngineArgs, WorkerGroupConfig};
use storage::runtime::{Class, Group, GroupId, Open, Region, Tier, VERSIONS};

use super::load::{
    Loaded, LoadedRank, WHOLE_SAMPLES, largest_block, request_units, reslot, sizing, slot_units,
};
use super::memory::buffer_units;
use super::model::parallel_order;
use super::text::{encodes, feature_tensors};
use super::video::{MediaRank, group_phases, held_kinds, product_ranks, slot_pages};
use crate::batch::capacity::served_phases;
use crate::batch::{Capacity, Phase};
use crate::memory::buffers::UNIT_BYTES;
use crate::memory::cache::{CacheLayout, GroupLayout, host};
use crate::memory::division;
use crate::memory::encoders;
use crate::memory::graph_pool::GraphPool;
use crate::memory::latent;
use crate::process::binding;
use crate::runner::causal_lm::CausalLmRunner;
use crate::runner::model::TextModel;
use crate::runner::vision::VisionRunner;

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

/// The memory of the main process of host `host` of the media deployment whose groups are
/// `groups`: every product buffer of that process, which each of its ranks reaches
/// (`BufferMemory::connect`), named by the devices of the deployment's serving ranks on the host.
/// Every layout over one host's devices states this one memory, however many groups it places on
/// them, and another host's process another: the buffer pool numbers a deployment's memories
/// with a bit each, so a block valid in one process's memory is not taken as valid in another's,
/// and a product a group reads in another process reaches it by a crossing
/// (`storage::runtime::Request::Replicate`).
pub(super) fn media_memory(groups: &[WorkerGroupConfig], host: &str) -> String {
    let mut devices: Vec<String> = groups
        .iter()
        .filter(|group| group.role.serves_requests())
        .flat_map(|group| group.ranks.iter())
        .filter(|rank| rank.host == host)
        .map(|rank| format!("{}/{}", rank.host, rank.device))
        .collect();
    devices.sort_unstable();
    devices.dedup();
    devices.join(",")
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
            let slot_bytes = CausalLmRunner::slot_bytes(&text.config, text.model.as_ref())?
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
        Loaded::Video(_) => media_layout(launch, ranks),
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
    vision: Option<(&dyn TextModel, u32)>,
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
            VisionRunner::output_bytes(model, rows)?,
            VisionRunner::region_units(model, rows)?,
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
                tier: Tier::Host,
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
            tier: Tier::Device,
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
                tier: Tier::Device,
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
                        tier: Tier::Device,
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

/// The layout of a media deployment's session ([`layout`]), from `ranks`, this process's ranks
/// of its media groups: every group of every host's process, stated from the deployment's one
/// configuration, the request slots each group's ranks agreed (`VideoRank::group_slots`) and the
/// sizes a denoising rank of this process states:
///
/// - **Regions.** The host region of encoder outputs when a group encodes prompts, and the host
///   region of stored trajectories when a group denoises: the deployment's on the host, numbered
///   for the outputs or trajectories every such group can have stored at once. A block of either
///   lies whole in one rank's memory and has one host copy, so a unit is one part
///   (`crate::memory::encoders::PAGE_BYTES` and a latent page), part 0 of the region, which the
///   first rank of each process maps on its own host and every rank of that process copies with
///   (`BufferMemory::part_holder`). Each is named by its class's tensors, the layout of its units
///   and its numbering, not by the ranks of a layout, so another epoch of any parallel
///   configuration that numbers it alike finds what this one stored; the buffer pool keeps a
///   region's numbering under its name. Per group, the product buffer of each of its ranks, the
///   engine's own, of [`UNIT_BYTES`] units, lying in the memory of its host's process
///   ([`media_memory`]), holding the blocks of every request slot of each product kind the rank
///   backs or receives ([`held_kinds`]) at the largest size the denoising group states, a slot's
///   units multiples of the allocation granularity of the devices ([`slot_units`]); then the region of its slot rows, a
///   unit the trajectory row of each of its denoising ranks.
/// - **Classes.** One per product of the pipeline, in its order, sized per request:
///   the conditioning with its host copies in the host encoder region and the digests its encoding
///   states, the others with none; then the class of stored trajectories, with its host copies in
///   the host latent region and the digests the denoiser states (`trajectory_digests`).
/// - **Groups.** Each with the memory its cached blocks lie in, which its loads and clones fill
///   (the process of its first text encoder rank's host, or of its first rank's for a group that
///   encodes no prompt), and its slot rows; per product class the regions its blocks lie in and
///   the regions it receives them in
///   ([`product_ranks`]): for a group whose phase writes the product, the product buffers of its
///   ranks, or for the conditioning its first text encoder rank's alone, an encoder output being
///   one rank's; for a group whose phase reads it, the regions of the groups of its scheduler
///   that write it on the hosts where its reading ranks lie, so the scheduler maps the writer's
///   completions into the reader's tables; and on each other host where its ranks read the
///   product, the product buffer of its first rank there, into which a crossing copies the block
///   (`storage::runtime::Request::Replicate`). Per class with a host region, the host parts its
///   ranks copy the class's host copies with: for the conditioning of a group that encodes
///   prompts, part 0 on the host of its first text encoder rank, which alone stores and loads
///   it; for the stored trajectories of a group that denoises, part 0 on each host of its
///   denoising ranks, whose first rank in each process saves there. **Per scheduler** its
///   groups, and the deployment's peers.
///
/// A rank backs the products its group writes. The sizes come from a rank of the group that
/// denoises, which states them for every product kind (`Capacity::media_bytes`).
///
/// # Errors
///
/// No denoising rank in the process, worker groups no scheduler block holds, a group's agreed
/// slots that are not stated, or a layout the regions' numbering cannot state.
fn media_layout(launch: &EngineArgs, ranks: &[LoadedRank]) -> Result<Open> {
    let config = &launch.engine_config;
    let groups = &config.parallel.worker_groups;
    let (numbers, schedulers) = group_numbers(groups, config.parallel.data_parallel_size.get())?;
    let firsts = WorkerGroupConfig::first_ranks(groups);

    // The sizes the group that denoises states, and the digests of the classes with host copies.
    let (sizer, sizing) = sizing(ranks)?;
    let pipeline = sizer.pipeline()?;
    let (tensors, encoding, pages) = sizing
        .trajectory
        .context("a denoising rank states its trajectory class")?;
    let conditioning = pipeline
        .kind(uniserve::video::Product::Conditioning)
        .context("the pipeline holds no conditioning")?;
    let request_units = request_units(pipeline, sizing);

    // The serving groups by their index in the deployment, each with the phases its ranks serve.
    let mut listed: Vec<(GroupId, usize)> = Vec::new();
    for id in schedulers.iter().flatten() {
        let index = numbers
            .iter()
            .position(|number| number == id)
            .context("a listed group is numbered")?;
        listed.push((*id, index));
    }
    let phases: Vec<Vec<Phase>> = groups
        .iter()
        .map(|group| group_phases(pipeline, group))
        .collect::<Result<_>>()?;
    let serves = |index: usize, phase: Phase| phases[index].contains(&phase);
    // The request slots of the group at `index`, as the ranks of every host agreed them
    // ([`fit_media_slots`]).
    let slots_of = |index: usize| -> Result<u32> {
        sizing.group_slots.get(index).copied().with_context(|| {
            format!(
                "the ranks agreed no request slots of worker group {}",
                groups[index].id
            )
        })
    };
    // The request slots of each group that serves `phase`.
    let serving = |phase: Phase| -> Result<Vec<u32>> {
        listed
            .iter()
            .filter(|(_, index)| serves(*index, phase))
            .map(|(_, index)| slots_of(*index))
            .collect()
    };

    let mut regions: Vec<Region> = Vec::new();
    let region_index = |regions: &Vec<Region>| -> Result<u8> {
        u8::try_from(regions.len()).context("more regions than a session numbers")
    };
    // A host region's one part per unit: a block of it lies whole in one rank's memory, and its
    // host copy on each host in the part 0 the first rank of that host's process maps.
    let host_region = |name: String, part_bytes: u64, units: u64| -> Result<Region> {
        let units = u32::try_from(units.max(1)).context("a host region of more units than u32")?;
        Ok(Region {
            space: name.clone(),
            name,
            tier: Tier::Host,
            unit_bytes: part_bytes,
            part_bytes,
            reserved: 0,
            units,
            limit: units,
            segments: Vec::new(),
            memory: String::new(),
        })
    };
    let conditioning_digests = sizer.conditioning_digests(sizing.model.as_ref());

    // The host region of encoder outputs: the conditioning of every request slot of each group
    // that encodes prompts, and as many again for requests that resume.
    let encoding_slots = serving(Phase::TextEncode)?;
    let encoders_region = if encoding_slots.is_empty() {
        None
    } else {
        let largest = largest_block(sizing, conditioning);
        let units = encoding_slots
            .iter()
            .map(|slots| encoders::pool_pages(&[largest], *slots as usize))
            .fold(0, u64::saturating_add);
        let index = region_index(&regions)?;
        regions.push(host_encoders(&conditioning_digests.0, units)?);
        Some(index)
    };

    // The host region of stored trajectories: every trajectory of each denoising group's slots
    // a preemption saves, and those a trial keeps beside them.
    let denoising_slots = serving(Phase::Denoise)?;
    let latents_region = if denoising_slots.is_empty() {
        None
    } else {
        let units = denoising_slots
            .iter()
            .map(|slots| latent::host::pool_pages(slot_pages(pages, *slots)))
            .fold(0, u64::saturating_add);
        let mut digest = storage::key::Digest::new(b"uniserve.host-latents");
        digest.bytes(&tensors);
        digest.bytes(&latent::host::share(&pages, WHOLE_SAMPLES));
        digest.number(units);
        let name = format!("host latents {}", short(&digest.finish()));
        let index = region_index(&regions)?;
        regions.push(host_region(name, pages.page_bytes()?, units)?);
        Some(index)
    };

    // Where each group's blocks of each product kind lie and where it receives them, by rank.
    let places = product_ranks(pipeline, groups, config.parallel.data_parallel_size.get())?;

    // Per group, the product buffer of each rank, each in its host's memory, then its slot rows.
    let mut buffers: Vec<Vec<u8>> = vec![Vec::new(); groups.len()];
    let mut slot_regions: Vec<u8> = Vec::with_capacity(listed.len());
    for &(id, index) in &listed {
        let group = &groups[index];
        let slots = slots_of(index)?;
        for (position, rank) in group.ranks.iter().enumerate() {
            // The deployment's devices take allocations of the denoising rank's multiples of the allocation granularity.
            let held = held_kinds(&places, (index, position));
            let per_slot = slot_units(&request_units, &held, sizing.granularity);
            let units = buffer_units(per_slot, slots)?;

            let name = products_region(session_engine(launch), firsts[index] + position);
            buffers[index].push(region_index(&regions)?);
            regions.push(Region {
                space: name.clone(),
                name,
                tier: Tier::Device,
                unit_bytes: UNIT_BYTES,
                part_bytes: UNIT_BYTES,
                reserved: 0,
                units,
                limit: units,
                segments: Vec::new(),
                memory: media_memory(groups, &rank.host),
            });
        }

        // A slot's row on each denoising rank holds a trajectory; an accounting figure, since the
        // rows are memory of the ranks' own processes. Every denoising rank of the deployment
        // holds the whole samples of the largest request it serves in a row
        // (`DenoiserRunner::row_bytes`), so the sizing rank's row is each one's.
        let mut holders = 0_u64;
        for position in 0..group.ranks.len() {
            if served_phases(pipeline, group, position)?.contains(&Phase::Denoise) {
                holders += 1;
            }
        }
        let row = if holders > 0 { sizing.row } else { 0 };
        let row = row.next_multiple_of(UNIT_BYTES).max(1);
        let name = format!("slots {} {}", session_engine(launch), id.0);
        slot_regions.push(region_index(&regions)?);
        regions.push(Region {
            space: name.clone(),
            name,
            tier: Tier::Device,
            unit_bytes: row * holders.max(1),
            part_bytes: row,
            reserved: 1,
            units: slots,
            limit: slots + 1,
            segments: Vec::new(),
            memory: String::new(),
        });
    }

    // The product classes and the class of stored trajectories.
    let mut classes: Vec<Class> = Vec::with_capacity(pipeline.products.len() + 1);
    for kind in 0..pipeline.products.len() {
        let stated = (kind == conditioning)
            .then_some(conditioning_digests)
            .zip(encoders_region);
        classes.push(Class {
            units: 0,
            host: stated.map(|(_, region)| (region, 0)),
            tensors: stated.map_or([0; 32], |((tensors, _), _)| tensors),
            encoding: stated.map_or([0; 32], |((_, encoding), _)| encoding),
        });
    }
    classes.push(Class {
        units: 0,
        host: latents_region.map(|region| (region, 0)),
        tensors,
        encoding,
    });
    let trajectory =
        u8::try_from(classes.len() - 1).context("more classes than a session numbers")?;

    // Each group with its memory, its slot rows, and per class the regions its blocks lie in,
    // those it receives them in and the host parts it copies with.
    let region_of = |(index, position): MediaRank| buffers[index][position];
    let mut stated: Vec<Group> = Vec::with_capacity(listed.len());
    for (&(id, index), slot_region) in listed.iter().zip(&slot_regions) {
        let group = &groups[index];
        let host = |position: usize| group.ranks[position].host.clone();
        let mut encoder = None;
        for at in 0..group.ranks.len() {
            if served_phases(pipeline, group, at)?.contains(&Phase::TextEncode) {
                encoder = Some(at);
                break;
            }
        }

        // A group's memory is where its cached blocks lie, which its loads and clones fill: the
        // process of its first text encoder rank, which holds its conditioning, or of its first
        // rank for a group that encodes none.
        let first = encoder.unwrap_or(0);
        if first >= group.ranks.len() {
            bail!("worker group {} holds no rank", group.id);
        }

        let mut per_class: Vec<Vec<u8>> = Vec::with_capacity(classes.len());
        let mut receives: Vec<Vec<u8>> = Vec::with_capacity(classes.len());
        for (lies, received) in &places[index] {
            per_class.push(lies.iter().copied().map(region_of).collect());
            receives.push(received.iter().copied().map(region_of).collect());
        }
        per_class.push(Vec::new());
        receives.push(Vec::new());

        // The conditioning's host copies are its first text encoder rank's, which holds it
        // whole; a saved trajectory's are written on every host of the group's denoising ranks.
        let mut parts: Vec<Vec<(String, u32)>> = vec![Vec::new(); classes.len()];
        if encoders_region.is_some() {
            parts[conditioning].extend(encoder.map(|at| (host(at), 0)));
        }
        if latents_region.is_some() {
            for position in 0..group.ranks.len() {
                let part = (host(position), 0);
                let denoises = served_phases(pipeline, group, position)?.contains(&Phase::Denoise);
                if denoises && !parts[usize::from(trajectory)].contains(&part) {
                    parts[usize::from(trajectory)].push(part);
                }
            }
        }

        stated.push(Group {
            id,
            memory: media_memory(groups, &host(first)),
            slots: *slot_region,
            regions: per_class,
            receives,
            parts,
        });
    }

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

/// The graph and scratch pools of every rank of `ranks` on `device`: what a measurement of the
/// process there takes out of NVML's figure (`binding::measure`).
///
/// # Errors
///
/// A rank with a pool that serves no device.
fn pools_on(ranks: &[LoadedRank], device: DeviceId) -> Result<Vec<Arc<Mutex<GraphPool>>>> {
    let mut pools = Vec::new();
    for rank in ranks {
        if let Some(pool) = &rank.pool
            && rank.device()? == device
        {
            pools.push(Arc::clone(pool));
        }
    }
    Ok(pools)
}

/// Keeps, once the media ranks of `ranks`, this process's, are warm, the request slots of each
/// of their groups whose storages fit beside its ranks' warm processes, and gives the storages of
/// the rest back (`specs/engine-worker-port.md` §1, "The process a division counts"): a rank warms
/// up with the slots its division bounds ([`fit_media_slots`]), measured before the warm-up, and
/// the warm-up adds instantiated graphs and library state to its process.
///
/// Each rank of a group measures the process on its device beside the pools of every rank there
/// and the Storage Server's storages (`division::process_bytes`), as the process's reservation in
/// the GPU's quota will state it, and finds by
/// how much the quota's reservations with it would pass the limit (`division::excess`); it keeps
/// its slots less as many as that takes, a slot's storages being its part of the product buffer
/// and its trajectory row (`BufferMemory::slot_bytes`). The group keeps the fewest any of its
/// ranks keeps, and each of its ranks gives the parts of the slots past them back to its device
/// (`BufferMemory::give_back`) and holds that many slots ([`reslot`]), which its capacity states.
/// The groups are taken in turn, each measuring the quota as the groups before it left it: a
/// group with ranks on the devices of another covers what it finds short there itself. The
/// session's regions follow the slots each group states ([`kept_regions`]). A rank backed by
/// nothing outside the process keeps its slots.
///
/// # Errors
///
/// A rank whose warm process leaves its GPU's quota no request slot, naming its process's bytes,
/// what the quota is short and what one slot takes; NVML's, the Storage Server's or the driver's
/// refusal.
pub(crate) fn keep_warm_slots(ranks: &mut [LoadedRank]) -> Result<()> {
    // The media groups whose ranks hold devices, in the order of their first rank.
    let mut groups: Vec<String> = Vec::new();
    for rank in ranks.iter() {
        let group = rank.model_runner.group();
        if rank.video().is_ok() && rank.pool.is_some() && !groups.iter().any(|held| held == group) {
            groups.push(group.to_owned());
        }
    }
    if groups.is_empty() {
        return Ok(());
    }
    let nvml = platform::Nvml::init().context("opening NVML")?;

    for group in groups {
        let members: Vec<usize> = ranks
            .iter()
            .enumerate()
            .filter(|(_, rank)| rank.model_runner.group() == group)
            .map(|(index, _)| index)
            .collect();

        // The slots each rank's quota holds beside its warm process; the group keeps the fewest.
        let mut kept = u32::MAX;
        let mut slots = 0;
        for &index in &members {
            let rank = &ranks[index];
            let (Some(client), Some(_)) = (&rank.client, &rank.pool) else {
                continue;
            };
            let device = rank.device()?;
            let memory = rank
                .video()?
                .media
                .as_ref()
                .context("a warm media rank holds its media memory")?;
            // The process's whole on the device, beside the pools of all its ranks there.
            let process = binding::measure(&nvml, device, &pools_on(ranks, device)?, 0)?;
            let (quota, _) = client.usage(device)?;
            let over = division::excess(&quota, client.epoch(), process)?;

            slots = memory.held_slots();
            let slot = memory.slot_bytes();
            let given = match (over, slot) {
                (0, _) => 0,
                (_, 0) => u64::from(slots),
                (over, slot) => over.div_ceil(slot),
            };
            let fits = u64::from(slots).saturating_sub(given);
            if fits == 0 {
                bail!(
                    "rank {}'s warm process of {process} bytes leaves its GPU's quota no request \
                     slot: the quota's reservations with it pass its limit by {over} bytes, and \
                     one slot's storages take {slot}",
                    rank.model_runner.rank()
                );
            }
            tracing::info!(
                rank = rank.model_runner.rank(),
                group = %group,
                process,
                over,
                slot,
                slots,
                fits,
                "the warm media rank's quota holds its request slots beside its process"
            );
            kept = kept.min(u32::try_from(fits).unwrap_or(u32::MAX));
        }
        if kept >= slots {
            continue;
        }

        // Every rank of the group gives the storages of the slots past those back.
        for &index in &members {
            let rank = &mut ranks[index];
            if let (Some(pool), Some(memory)) = (&rank.pool, &rank.video()?.media) {
                let client = rank.client.as_deref();
                let released = memory.give_back(&mut *service::lock(pool), client, kept)?;
                tracing::info!(
                    rank = rank.model_runner.rank(),
                    kept,
                    released,
                    "the warm media rank gave back the storages of the slots it does not keep"
                );
            }
            reslot(rank, kept)?;
        }
    }
    Ok(())
}

/// The regions of the session `layout` of a media deployment, by their index there, that its
/// schedulers resize to the request slots a group keeps once warm ([`keep_warm_slots`]), with the
/// units each keeps: for each group of `stated` (every group's statement, this process's ranks'
/// and the peers', [`capacities`]) whose slots are fewer than its slot region holds, the slot
/// region to those slots and the product buffer of each of its ranks to the units of that many
/// slots' parts ([`slot_units`]). None for a text deployment, whose slots its division decided
/// before its session opened.
///
/// # Errors
///
/// A media deployment with no denoising rank among `ranks`, or a group or product buffer the
/// session does not state.
pub(crate) fn kept_regions(
    launch: &EngineArgs,
    ranks: &[LoadedRank],
    layout: &Open,
    stated: &[(GroupId, Capacity)],
) -> Result<Vec<(usize, u32)>> {
    if !ranks.iter().any(|rank| rank.video().is_ok()) {
        return Ok(Vec::new());
    }
    let config = &launch.engine_config;
    let groups = &config.parallel.worker_groups;
    let (numbers, _) = group_numbers(groups, config.parallel.data_parallel_size.get())?;
    let firsts = WorkerGroupConfig::first_ranks(groups);
    let (sizer, sizing) = sizing(ranks)?;
    let pipeline = sizer.pipeline()?;
    let request_units = request_units(pipeline, sizing);
    let places = product_ranks(pipeline, groups, config.parallel.data_parallel_size.get())?;
    let region_of = |name: &str| -> Result<usize> {
        layout
            .regions
            .iter()
            .position(|region| region.name == name)
            .with_context(|| format!("the session states no region {name}"))
    };

    let mut kept = Vec::new();
    for (id, capacity) in stated {
        let Some(session) = layout.groups.iter().find(|group| group.id == *id) else {
            continue;
        };
        let slot_region = usize::from(session.slots);
        let held = layout
            .regions
            .get(slot_region)
            .map_or(0, |region| region.units);
        if capacity.slots >= held {
            continue;
        }
        let index = numbers
            .iter()
            .position(|number| number == id)
            .with_context(|| format!("the deployment numbers no group {}", id.0))?;
        let group = &groups[index];

        kept.push((slot_region, capacity.slots));
        for position in 0..group.ranks.len() {
            let name = products_region(session_engine(launch), firsts[index] + position);
            let held = held_kinds(&places, (index, position));
            let per_slot = slot_units(&request_units, &held, sizing.granularity);
            kept.push((region_of(&name)?, buffer_units(per_slot, capacity.slots)?));
        }
    }
    Ok(kept)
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
        tier: Tier::Host,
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

/// The name of the product buffer of the deployment's rank `rank` in the engine of launch
/// `generation` ([`session_engine`]): memory of the rank's own process, which each engine has its
/// own of (`specs/buffer-pool.md` §14.1), the serving engine and its standby of one epoch
/// included.
pub(super) fn products_region(generation: u64, rank: usize) -> String {
    format!("products {generation} {rank}")
}

/// The index in the session `layout` of the product buffer of `rank`, a media rank.
pub(super) fn product_buffer(layout: &Open, rank: &LoadedRank) -> Result<u8> {
    let runner = &rank.model_runner;
    let name = products_region(runner.session_engine(), runner.rank() as usize);
    let index = layout
        .regions
        .iter()
        .position(|region| region.name == name)
        .with_context(|| format!("the session states no region {name}"))?;
    u8::try_from(index).context("more regions than a session numbers")
}
