//! Opening ranks over an opened session, binding, worker spawning, and capacities.

use std::sync::{Arc, Mutex};

use anyhow::{Context as _, Result, bail};
use platform::Stream;
use proto::config::WorkerGroupConfig;
use storage::QueuePair;
use storage::runtime::{Group, GroupId, Open, Opened, Segments};
use uniserve::video::Phase;

use super::layout::{group_numbers, product_buffer};
use super::load::{Loaded, LoadedRank, encoder_bytes, join_hook, runner_peaks};
use super::memory::{fewest_units, plane_segments};
use super::text::{encoder_class, vision_runner};
use super::video::{Classes, boxed, latent_pages};
use crate::batch::Capacity;
use crate::executor::Route;
use crate::executor::peers::Remote;
use crate::memory::buffers::{BufferMemory, UNIT_BYTES};
use crate::memory::client::{StorageClient, unit_runs};
use crate::memory::division;
use crate::memory::encoders;
use crate::memory::graph_pool::GraphPool;
use crate::memory::pool::{CacheRegions, KvCacheMemory};
use crate::memory::tables::BlockTables;
use crate::process::binding::{self, Served};
use crate::runner::graphs::{Graphs, LaunchBarrier};
use crate::runner::step::{StepRunner, vision};
use crate::runner::thread_pool::ThreadPool;
use crate::runner::{Runner, RunnerId};
use crate::worker::{Sequences, Worker};

/// Opens every rank of `ranks` over the session `layout` opened and `opened` responded, whose
/// response states each region's segment table (`Opened::segments`), each rank on a thread of its
/// own (steps 16-22):
///
/// - the segments of the rank's KV region: the table's, which the rank maps where their epoch
///   created them, then those its epoch creates before the warm-up, the whole segments of the
///   region's units the quota held free at the division ([`plane_segments`],
///   `ModelRunner::divide`), none on a standby, which commits nothing at its start; the rest stay
///   given back until a grow creates them;
/// - the graph pool with the scratch and resident pools, the cache over those segments (a
///   recurrent state's blocks among its units), the scratch pages of paired forwards, and the serving runner in its region
///   of the graph pool with its shadow region beside it, which takes the launch tables of the
///   rank's one profile pass (`TextRank::profiles`) and profiles nothing again;
/// - on a rank that encodes images, its media memory over its group's region of encoder outputs
///   ([`encoder_memory`]), which its causal runner is lent with a feature buffer, and its vision
///   runner in its own region of the graph pool, which takes its profile pass's tables too.
///
/// A rank of a dedicated expert group maps no region: its group serves no request, so the
/// session states it nowhere, and each forward of its runner is the expert layers of a step of
/// the union, which reads no cache. Its cache is the fewest units a runner is built over, its
/// planes whole and its own (no segment), and it creates nothing the head grants.
///
/// On the meta device the owners hold no device and the segments no memory, so the cache and the
/// runner are made over the region's units again, as the profile run's were.
///
/// Returns, per device region by name, the segments its ranks created, as
/// `(segment, first unit, units)`: the head grants each once every rank that maps the region
/// holds it. The ranks of a media deployment are opened by [`open_video_ranks`] and create none.
///
/// # Errors
///
/// A rank of a serving group the session does not state, ranks of one region that created
/// different segments, or the first rank's failure.
pub(crate) fn open_ranks(
    ranks: &mut [LoadedRank],
    layout: &Open,
    opened: &Opened,
) -> Result<Vec<(String, Segments)>> {
    if ranks
        .iter()
        .any(|rank| matches!(rank.loaded, Loaded::Video(_)))
    {
        open_video_ranks(ranks, layout, opened)?;
        return Ok(Vec::new());
    }
    let tables = &opened.segments;
    // A region's name, its numbering and its table.
    let region_of = |index: u8| -> Result<(String, (u32, &Segments))> {
        let table = tables
            .get(usize::from(index))
            .with_context(|| format!("the response states no segment table of region {index}"))?;
        let region = &layout.regions[usize::from(index)];
        Ok((region.name.clone(), (region.limit, table)))
    };

    // Each rank's KV region, its numbering and its table, read before the ranks go to their
    // threads; none for a rank of a group the session does not state.
    let mut regions = Vec::with_capacity(ranks.len());
    for rank in ranks.iter() {
        let Some((_, kv, _)) = stated_regions(rank, layout)? else {
            regions.push(None);
            continue;
        };
        regions.push(Some(region_of(kv)?));
    }

    // The client of the process's first rank that encodes images, through which every rank that
    // does maps the one part of the host region of encoder outputs the process copies with.
    let holder = ranks
        .iter()
        .find(|rank| matches!(&rank.loaded, Loaded::Text(text) if text.vision.is_some()))
        .and_then(|rank| rank.client.clone());
    let session = (layout, opened);

    let opened: Vec<Segments> = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(ranks.len());
        for (index, (rank, region)) in ranks.iter_mut().zip(&regions).enumerate() {
            let region = region.as_ref().map(|(_, kv)| *kv);
            let holder = holder.as_ref();
            let handle = std::thread::Builder::new()
                .name(format!("rank-open-{index}"))
                .spawn_scoped(scope, move || open_rank(rank, region, session, holder))
                .context("starting a rank's opening")?;
            handles.push(handle);
        }
        handles
            .into_iter()
            .map(|handle| {
                handle
                    .join()
                    .map_err(|_| anyhow::anyhow!("a rank's opening panicked"))?
            })
            .collect::<Result<Vec<_>>>()
    })?;

    // Every rank that maps a region creates the same segments of it, which the head grants once.
    let mut created: Vec<(String, Segments)> = Vec::new();
    for (region, segments) in regions.into_iter().zip(opened) {
        let Some((name, _)) = region else {
            continue;
        };
        match created.iter().find(|(region, _)| *region == name) {
            Some((_, first)) if *first != segments => bail!(
                "the ranks of region {name} created different segments: {first:?} and \
                 {segments:?}"
            ),
            Some(_) => {}
            None => created.push((name, segments)),
        }
    }
    Ok(created)
}

/// Opens one rank over `region`, its KV region of `units` units, the padding unit included, as
/// the session numbers it, and the region's segment table `table` (steps 16-22, [`open_ranks`]),
/// in the session whose layout is `session` and whose response is `opened`. The rank's cache takes
/// the region's numbering, which is its own division's count unless an earlier epoch of the
/// layout numbered the region otherwise. A rank that maps no region (`None`, a dedicated expert
/// rank's) holds a cache of the fewest units a runner is built over, whose planes are not split.
/// A rank that encodes images maps the part of the host region of encoder outputs through
/// `holder` ([`encoder_memory`]). Returns the segments it created of its KV region, as
/// `(segment, first unit, units)`.
fn open_rank(
    rank: &mut LoadedRank,
    region: Option<(u32, &Segments)>,
    (session, opened): (&Open, &Opened),
    holder: Option<&Arc<StorageClient>>,
) -> Result<Segments> {
    let device = rank.device()?;
    let began = std::time::Instant::now();
    // The session's statement of the rank's group: none for a rank that maps no region, whose
    // group the session states nowhere and which encodes no image.
    let group = match region {
        Some(_) => Some(stated_group(rank, session)?),
        None => None,
    };
    let LoadedRank {
        model_runner,
        client,
        pool: rank_pool,
        streams,
        kernels,
        loaded,
        ..
    } = rank;
    let Loaded::Text(rank) = loaded else {
        bail!("a media rank opens no cache");
    };
    let layout = Arc::clone(service::lock(&rank.cache).layout());
    let units = match region {
        Some((units, _)) => units,
        None => fewest_units(&layout),
    };
    if region.is_some() && units != rank.units {
        tracing::info!(
            rank = model_runner.rank(),
            divided = rank.units,
            numbered = units,
            "the rank takes the numbering an earlier epoch gave its region"
        );
    }
    rank.units = units;
    let config = model_runner.causal_config(rank.model.as_ref(), &layout, units)?;
    let inputs = StepRunner::input_bytes(&config, rank.model.as_ref())?;
    let member = match &rank.union {
        Some((group, targets, place, multiprocessors)) => model_runner.union_member(
            (device, *multiprocessors),
            rank.model.as_ref(),
            Arc::clone(group),
            join_hook(Arc::clone(targets), *place),
        )?,
        None => None,
    };
    // The class of a rank's encoder outputs, the request slots its media memory's slot rows
    // number, and the most rows of an image it encodes.
    let class = encoder_class(&layout)?;
    let slots = model_runner.slots();
    let images = model_runner.image_rows(rank.model.as_ref());

    // Step 16: the segments of the region the table states, mapped, and the rest, created as
    // far as the quota held them at the division. A segment's every part is multiples of the allocation granularity of
    // the device's allocations; the meta device allocates nothing, and each unit is a whole
    // granularity of it. A standby maps its epoch's table and commits nothing until it is promoted.
    // A rank that replaces a process of its scope and epoch (a relaunch) maps the segments its
    // predecessor left, which the table states, and creates none past them: its start needs no
    // storage its epoch does not hold already, and it creates what its quota holds past them once
    // warm (`epoch::create_fitting`), when its warm process has taken over its predecessor's
    // reservation. One whose table states no segment creates as a first start does.
    let epoch = model_runner.epoch();
    let standing_by = model_runner.is_standby();
    let creates_past = |table: &Segments| !standing_by && (!rank.replaces || table.is_empty());
    let (segments, created) = match region {
        Some((_, table)) => {
            let granularity = match client {
                Some(_) => model_runner.segment_granularity(device)?,
                None => layout.plane_bytes,
            };
            let held = if creates_past(table) { rank.first } else { 0 };
            let (segments, created) =
                plane_segments(epoch, (units, held), layout.plane_bytes, granularity, table)?;
            (Some(segments), created)
        }
        None => (None, Segments::new()),
    };
    let cache_config = model_runner.cache_config(Arc::clone(&layout), units, segments);
    let meta_cache = KvCacheMemory::meta(cache_config.clone())?;

    let Some(client) = client.clone() else {
        // Steps 18 and 21-22 over owners that hold no device.
        let cache = Arc::new(Mutex::new(meta_cache));
        let media = match (&rank.vision, group) {
            (Some(_), Some(group)) => Some(Arc::new(encoder_memory(
                model_runner.rank(),
                (session, opened),
                group,
                (class, slots),
                None,
            )?)),
            (Some(_), None) => bail!("a rank that encodes images maps no region of its group"),
            (None, _) => None,
        };
        let mut runner = model_runner.runner(
            Arc::clone(&rank.model),
            config.clone(),
            Graphs::meta(Arc::clone(kernels), inputs),
            None,
            &cache,
            None,
            member,
            kernels,
        )?;
        if let Some(memory) = &media {
            runner.set_features(Arc::clone(memory), class)?;
        }
        crate::runner::Forward::graphs(&runner).adopt_profiles(&rank.profiles);
        let vision = match (media, &rank.vision_profiles) {
            (Some(memory), Some(profiles)) => {
                let inputs = vision::input_bytes(rank.model.as_ref(), images)?;
                let graphs = Graphs::meta(Arc::clone(kernels), inputs);
                let model = Arc::clone(&rank.model);
                let threads = model_runner.host_threads()?;
                let runner = vision_runner(model, graphs, None, memory, (class, images), threads)?;
                crate::runner::Forward::graphs(&runner).adopt_profiles(profiles);
                Some(runner)
            }
            (Some(_), None) => {
                bail!("a rank that encodes images holds no profile of its vision runner")
            }
            (None, _) => None,
        };

        rank.config = config;
        rank.cache = cache;
        rank.runner = Some(runner);
        rank.vision_runner = vision;
        return Ok(created);
    };

    // Step 17: the graph pool, with a region for each runner and the scratch and resident pools
    // it reserves; the resident pool holds, on a rank that encodes images, its region of encoder
    // outputs.
    let peaks = runner_peaks(rank.peaks, rank.vision);
    let (_, scratch) = model_runner.pools(
        device,
        (&config, &cache_config.layout, cache_config.width),
        &peaks,
    )?;
    let outputs = match rank.vision {
        Some(_) => encoder_bytes(rank.model.as_ref(), images)?,
        None => 0,
    };
    let resident = outputs;
    let regions: Vec<(RunnerId, u64)> = (0..)
        .zip(&peaks)
        .map(|(id, peaks)| (RunnerId(id), peaks.graph))
        .collect();
    let (_, fraction) = model_runner.fractions()?;
    let peers = model_runner.peers(device)?;
    let mut pool = GraphPool::open(
        Arc::clone(&client),
        (device, &peers),
        fraction,
        &regions,
        scratch,
        resident,
    )?;

    // Step 18: the cache, whose segments the rank maps or creates at the Storage Server.
    let stream =
        Stream::new(device).with_context(|| format!("creating device {}'s stream", device.0))?;
    let mut cache = KvCacheMemory::open(cache_config, (device, &peers), &*client, &stream)
        .context("opening the rank's KV cache")?;
    tracing::info!(
        rank = model_runner.rank(),
        elapsed_ms = began.elapsed().as_millis() as u64,
        "the rank mapped its KV cache's segments"
    );

    // Step 20: the scratch page set of paired forwards, the pages the rows of a batch share,
    // from the scratch pool.
    if config.scratch_pages > 0 {
        cache.open_scratch(config.scratch_pages, Some((&mut pool, &stream)))?;
    }
    let cache = Arc::new(Mutex::new(cache));

    // On a rank that encodes images, its media memory over its group's region of encoder
    // outputs, from the resident pool.
    let media = match (&rank.vision, group) {
        (Some(_), Some(group)) => {
            let holder = holder.unwrap_or(&client);
            let memory = encoder_memory(
                model_runner.rank(),
                (session, opened),
                group,
                (class, slots),
                Some((&mut pool, holder.as_ref())),
            )?;
            Some(Arc::new(memory))
        }
        (Some(_), None) => bail!("a rank that encodes images maps no region of its group"),
        (None, _) => None,
    };

    // Steps 21-22: the serving runner in its region of the graph pool, its shadow region beside
    // it (the profile run's shadow figure less the scratch pages, which the scratch pool holds),
    // with the launch tables of the rank's one profile pass, which its captures are checked
    // against.
    let graphs = Graphs::new(
        stream.clone(),
        Arc::clone(kernels),
        pool.region(RunnerId(0))?,
        inputs,
        rank.peaks.inputs,
        2,
    )?;
    let mut runner = model_runner.runner(
        Arc::clone(&rank.model),
        config.clone(),
        graphs,
        Some(stream.clone()),
        &cache,
        rank.group.clone(),
        member,
        kernels,
    )?;
    if let Some(memory) = &media {
        runner.set_features(Arc::clone(memory), class)?;
    }
    let graphs = crate::runner::Forward::graphs(&runner);
    graphs.set_shadow(pool.shadow(rank.peaks.shadow)?)?;
    graphs.adopt_profiles(&rank.profiles);
    streams.push(("device", stream));

    // The vision runner in its region of the graph pool, on a stream of its own, with its
    // launch tables from the profile pass; it computes no paired forward and keeps no shadow
    // region.
    let vision = match (media, rank.vision, &rank.vision_profiles) {
        (Some(memory), Some(peaks), Some(profiles)) => {
            let encoding = Stream::new(device)
                .with_context(|| format!("creating device {}'s stream", device.0))?;
            let graphs = Graphs::new(
                encoding.clone(),
                Arc::clone(kernels),
                pool.region(RunnerId(1))?,
                vision::input_bytes(rank.model.as_ref(), images)?,
                peaks.inputs,
                2,
            )?;
            let model = Arc::clone(&rank.model);
            let issued = Some(encoding.clone());
            let threads = model_runner.host_threads()?;
            let runner = vision_runner(model, graphs, issued, memory, (class, images), threads)?;
            crate::runner::Forward::graphs(&runner).adopt_profiles(profiles);
            streams.push(("device", encoding));
            Some(runner)
        }
        _ => None,
    };

    tracing::info!(
        rank = model_runner.rank(),
        elapsed_ms = began.elapsed().as_millis() as u64,
        group = model_runner.group(),
        units,
        created = created.len(),
        "the rank opened its memory over the session's regions"
    );
    rank.config = config;
    rank.cache = cache;
    *rank_pool = Some(Arc::new(Mutex::new(pool)));
    rank.runner = Some(runner);
    rank.vision_runner = vision;
    Ok(created)
}

/// The media memory of rank index `rank` that encodes images, in its group `group` of the
/// session `session` opened and `opened` responded, whose encoder outputs are of class `class`:
/// over the group's region of encoder outputs, the same units on every rank of the group, and
/// the group's slot rows of `slots` slots, which hold no trajectory, by the response's numbers;
/// with the one part of the host region of encoder outputs its process copies with. On a device
/// (`Some` allocator) it is taken from the allocator's resident pool and maps that part through
/// the client given beside it, the client of the process's first rank that encodes images, so
/// every rank of the process maps the one part that rank's index names, and an output one group
/// stored is where every group of the process loads it; otherwise it holds no device and states
/// the part.
///
/// # Errors
///
/// A group the session states no region of encoder outputs for, a region the response does not
/// number, or the resident pool's or the server's refusal.
fn encoder_memory(
    rank: u32,
    (session, opened): (&Open, &Opened),
    group: &Group,
    (class, slots): (u8, u32),
    device: Option<(
        &mut dyn crate::memory::allocation::PoolAllocator,
        &StorageClient,
    )>,
) -> Result<BufferMemory> {
    let number = |index: u8| -> Result<u8> {
        opened
            .regions
            .get(usize::from(index))
            .map(|(number, _)| *number)
            .with_context(|| format!("the response numbers no region {index}"))
    };
    let outputs = group
        .regions
        .get(usize::from(class))
        .and_then(|regions| regions.first())
        .copied()
        .with_context(|| {
            format!(
                "the session states no region of encoder outputs of group {}",
                group.id.0
            )
        })?;
    let products = (
        number(outputs)?,
        session.regions[usize::from(outputs)].units,
    );
    let slot_rows = (number(group.slots)?, slots);
    let host = session
        .classes
        .get(usize::from(class))
        .and_then(|class| class.host)
        .map(|(region, _)| region);

    let Some((allocator, holder)) = device else {
        let part = match host {
            Some(region) => {
                let units = session.regions[usize::from(region)].units;
                Some((number(region)?, encoders::PAGE_BYTES, units))
            }
            None => None,
        };
        return Ok(BufferMemory::meta(
            rank,
            products,
            slot_rows,
            0,
            part.as_slice(),
        )?);
    };

    // The region of encoder outputs is the group's whole, not a part per slot.
    let mut memory = BufferMemory::open(allocator, rank, (products, None), slot_rows, 0, 1)
        .context("opening the rank's memory of encoder outputs")?;
    if let Some(region) = host {
        let name = &session.regions[usize::from(region)].name;
        memory.map_encoder_part(holder, (number(region)?, name))?;
    }
    Ok(memory)
}

/// Opens the ranks of a media deployment over the session `layout` opened and `opened` responded.
fn open_video_ranks(ranks: &mut [LoadedRank], layout: &Open, opened: &Opened) -> Result<()> {
    let first = ranks.first().context("this process loaded no rank")?;
    let pool = Arc::new(first.model_runner.media_pool()?);
    let media = Arc::new(media::MediaRunner::new());
    let numbers: Vec<u8> = opened.regions.iter().map(|(number, _)| *number).collect();
    let holder = first.model_runner.rank();

    let buffers = ranks
        .iter()
        .map(|rank| {
            let index = product_buffer(layout, rank)?;
            numbers
                .get(usize::from(index))
                .copied()
                .with_context(|| format!("the response numbers no region {index}"))
        })
        .collect::<Result<Vec<u8>>>()?;
    each_rank(ranks, "media-memory", |rank| {
        open_media_memory(rank, layout, (&numbers, &buffers), holder)
    })?;

    let mut memories = Vec::with_capacity(ranks.len());
    for rank in ranks.iter_mut() {
        let Loaded::Video(video) = &mut rank.loaded else {
            bail!("a text rank holds no media memory");
        };
        memories.push(
            video
                .memory
                .take()
                .context("a media rank's memory was not opened")?,
        );
    }
    BufferMemory::connect(&mut memories)?;

    let opened: Vec<_> = ranks.iter_mut().zip(memories).collect();
    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(opened.len());
        for (index, (rank, memory)) in opened.into_iter().enumerate() {
            let (pool, media) = (&pool, &media);
            let handle = std::thread::Builder::new()
                .name(format!("rank-runners-{index}"))
                .spawn_scoped(scope, move || {
                    let memory = Arc::new(memory);
                    if let Loaded::Video(video) = &mut rank.loaded {
                        video.media = Some(Arc::clone(&memory));
                    }
                    open_media_runners(rank, memory, (pool, media))
                })
                .context("starting a rank's runners")?;
            handles.push(handle);
        }
        handles
            .into_iter()
            .map(|handle| {
                handle
                    .join()
                    .map_err(|_| anyhow::anyhow!("a rank's runners panicked"))?
            })
            .collect::<Result<Vec<()>>>()
    })?;
    Ok(())
}

/// Runs `open` on every rank of `ranks`, each on a thread of its own.
fn each_rank(
    ranks: &mut [LoadedRank],
    what: &str,
    open: impl Fn(&mut LoadedRank) -> Result<()> + Sync,
) -> Result<()> {
    std::thread::scope(|scope| {
        let open = &open;
        let mut handles = Vec::with_capacity(ranks.len());
        for (index, rank) in ranks.iter_mut().enumerate() {
            let handle = std::thread::Builder::new()
                .name(format!("rank-{what}-{index}"))
                .spawn_scoped(scope, move || open(rank))
                .with_context(|| format!("starting a rank's {what}"))?;
            handles.push(handle);
        }
        handles
            .into_iter()
            .map(|handle| {
                handle
                    .join()
                    .map_err(|_| anyhow::anyhow!("a rank's {what} panicked"))?
            })
            .collect::<Result<Vec<()>>>()
            .map(drop)
    })
}

/// Opens a media rank's memory over the session `layout` states.
fn open_media_memory(
    rank: &mut LoadedRank,
    layout: &Open,
    (numbers, buffers): (&[u8], &[u8]),
    holder: u32,
) -> Result<()> {
    let device = rank.device()?;
    let group = stated_group(rank, layout)?;
    let products = product_buffer(layout, rank)?;
    let LoadedRank {
        model_runner,
        client,
        store,
        pool,
        loaded,
        ..
    } = rank;
    let Loaded::Video(video) = loaded else {
        bail!("a text rank opens no media memory");
    };
    let number = |index: u8| -> Result<u8> {
        numbers
            .get(usize::from(index))
            .copied()
            .with_context(|| format!("the response numbers no region {index}"))
    };

    let units = layout.regions[usize::from(products)].units;
    let name = layout.regions[usize::from(products)].name.clone();
    let slots = model_runner.slots();

    let classes = Classes::new(model_runner.pipeline()?, 0);
    let conditioning = usize::from(classes.of(uniserve::video::Product::Conditioning)?);
    let holds_conditioning = group.regions.get(conditioning) == Some(&vec![products]);
    let encoders = layout.classes[conditioning].host.map(|(region, _)| region);
    let latents = layout.classes[usize::from(layout.trajectory)]
        .host
        .map(|(region, _)| region);
    let pages = latent_pages(&model_runner.engine_config().video, 0, 0)?;

    let holds_parts = model_runner.rank() == holder;
    let mut parts: Vec<(u8, u64, u32)> = Vec::new();
    if let Some(region) = encoders.filter(|_| holds_parts) {
        let units = layout.regions[usize::from(region)].units;
        parts.push((region, encoders::PAGE_BYTES, units));
    }
    if let Some(region) = latents.filter(|_| holds_parts) {
        let units = layout.regions[usize::from(region)].units;
        parts.push((region, pages.page_bytes()?, units));
    }

    let mut mapped = vec![number(group.slots)?, number(products)?];
    let copied = [
        encoders.filter(|_| holds_conditioning),
        latents.filter(|_| video.row > 0),
    ];
    for region in copied.into_iter().flatten() {
        mapped.push(number(region)?);
    }
    let own = number(products)?;
    let peers = buffers
        .iter()
        .copied()
        .filter(|buffer| *buffer != own)
        .collect();
    video.regions = (mapped, peers);

    let rank_index = model_runner.rank();
    let products = (number(products)?, units);
    let slot_rows = (number(group.slots)?, slots);
    let Some(client) = client else {
        let parts = parts
            .iter()
            .map(|(region, bytes, units)| Ok((number(*region)?, *bytes, *units)))
            .collect::<Result<Vec<_>>>()?;
        video.memory = Some(BufferMemory::meta(
            rank_index, products, slot_rows, video.row, &parts,
        )?);
        return Ok(());
    };

    let granularity = super::memory::granularity(device)?;
    let graphs: Vec<u64> = video.peaks.iter().map(|(_, peaks)| peaks.graph).collect();
    let shadows: Vec<u64> = video.peaks.iter().map(|(_, peaks)| peaks.shadow).collect();
    let pools = division::pool_bytes(granularity, &graphs, &shadows);
    let media = BufferMemory::device_bytes(units, slots, video.row, video.granularity);
    let tables = store
        .as_deref()
        .map_or(0, crate::memory::weights::WeightStore::table_bytes);
    model_runner.media_division(client, device, pools, media, video.buffers, tables)?;
    let resident = BufferMemory::device_bytes(0, slots, video.row, video.granularity);
    let regions: Vec<(RunnerId, u64)> = video
        .peaks
        .iter()
        .map(|(id, peaks)| (*id, peaks.graph))
        .collect();
    let (_, fraction) = model_runner.fractions()?;
    let peers = model_runner.peers(device)?;
    let mut graph_pool = GraphPool::open(
        Arc::clone(client),
        (device, &peers),
        fraction,
        &regions,
        pools.1,
        resident,
    )?;

    let parts = video.product_parts(slots);
    let part_units = products.1 / parts.max(1);
    let length = (u64::from(part_units) * UNIT_BYTES).next_multiple_of(granularity.max(1));
    let length =
        usize::try_from(length).context("a product buffer's part past the address space")?;
    let retained = client
        .region_storage(
            &name,
            device,
            (parts, part_units, UNIT_BYTES, length),
            &peers,
        )
        .context("taking the rank's product buffer")?;

    let mut memory = BufferMemory::open(
        &mut graph_pool,
        rank_index,
        (products, Some(retained)),
        slot_rows,
        video.row,
        parts,
    )
    .context("opening the rank's media memory")?;
    if let Some(region) = encoders.filter(|_| holds_parts) {
        let name = &layout.regions[usize::from(region)].name;
        memory.map_encoder_part(client, (number(region)?, name))?;
    }
    if let Some(region) = latents.filter(|_| holds_parts) {
        let name = &layout.regions[usize::from(region)].name;
        memory.map_latent_part(client, (number(region)?, name), &pages)?;
    }

    tracing::info!(
        rank = rank_index,
        group = model_runner.group(),
        units,
        "the media rank opened its memory"
    );
    *pool = Some(Arc::new(Mutex::new(graph_pool)));
    video.memory = Some(memory);
    Ok(())
}

/// Builds a media rank's serving runners over `memory`.
fn open_media_runners(
    rank: &mut LoadedRank,
    memory: Arc<BufferMemory>,
    host: (&Arc<ThreadPool>, &Arc<media::MediaRunner>),
) -> Result<()> {
    let device = rank.device()?;
    let LoadedRank {
        model_runner,
        pool,
        streams,
        kernels,
        loaded,
        ..
    } = rank;
    let Loaded::Video(video) = loaded else {
        bail!("a text rank builds no media runner");
    };
    let classes = Classes::new(model_runner.pipeline()?, 0);
    let model = Arc::clone(&video.model);
    let stream =
        || Stream::new(device).with_context(|| format!("creating device {}'s stream", device.0));

    let runners = match pool {
        None => boxed(model_runner.device_runners(
            &model,
            &memory,
            |_, inputs| Ok((Graphs::meta(Arc::clone(kernels), inputs), None)),
            (None, Default::default(), None),
            (&video.laid, classes),
        )?),
        Some(pool) => {
            let mut pool = service::lock(pool);
            let peaks = video.peaks.clone();
            let peak = |id: RunnerId| {
                peaks
                    .iter()
                    .find(|(held, _)| *held == id)
                    .map(|(_, peaks)| *peaks)
                    .with_context(|| format!("runner {} was not profiled", id.0))
            };
            let typed = {
                let pool = &*pool;
                model_runner.device_runners(
                    &model,
                    &memory,
                    |id, inputs| {
                        let stream = stream()?;
                        let graphs = Graphs::new(
                            stream.clone(),
                            Arc::clone(kernels),
                            pool.region(id)?,
                            inputs,
                            peak(id)?.inputs,
                            2,
                        )?;
                        streams.push(("device", stream.clone()));
                        Ok((graphs, Some(stream)))
                    },
                    (
                        video.tensor.clone(),
                        video.denoiser.clone(),
                        video.decoder.take(),
                    ),
                    (&video.laid, classes),
                )?
            };
            let runners = boxed(typed);
            for (id, runner) in &runners {
                let shadow = peak(*id)?.shadow;
                if shadow > 0 {
                    runner.graphs().set_shadow(pool.shadow(shadow)?)?;
                }
            }
            runners
        }
    };

    let mut serving: Vec<Box<dyn Runner>> = Vec::with_capacity(runners.len() + 1);
    for (id, runner) in runners {
        runner
            .graphs()
            .profile_run(runner.as_ref())
            .with_context(|| format!("profiling the rank's runner {}", id.0))?;
        serving.push(runner);
    }
    let copies = pool.as_ref().map(|_| stream()).transpose()?;
    if let Some(media) =
        model_runner.media_host(model.as_ref(), (&memory, copies), host, kernels, classes)?
    {
        serving.push(Box::new(media));
    }
    video.runners = serving;
    Ok(())
}

pub(crate) use crate::executor::messages::Place;

/// Binds each rank of `ranks` to the session `layout` opened and `opened` responded.
pub(crate) fn bind(
    ranks: &mut [LoadedRank],
    layout: &Open,
    opened: &Opened,
    place: bool,
) -> Result<Vec<Place>> {
    let mut places = Vec::new();
    let holder = ranks.iter().position(|rank| match &rank.loaded {
        Loaded::Video(_) => true,
        Loaded::Text(text) => text.vision.is_some(),
    });
    // Register each rank's host KV parts in parallel across GPUs (each rank calls
    // `cuMemHostRegister_v2` on its own device context, avoiding N× serial host-pinning latency).
    let mut host_tasks = Vec::with_capacity(ranks.len());
    for rank in ranks.iter() {
        let task = (|| -> Result<Option<_>> {
            let Some(client) = rank.client.clone() else {
                return Ok(None);
            };
            let Loaded::Text(text) = &rank.loaded else {
                return Ok(None);
            };
            let Some((_, _, host_regions)) = stated_regions(rank, layout)? else {
                return Ok(None);
            };
            if !host_regions.iter().any(Option::is_some) {
                return Ok(None);
            }
            let host = rank_host(rank)?;
            let part = rank.model_runner.part();
            let names: Vec<Option<String>> = host_regions
                .iter()
                .map(|region| region.map(|index| layout.regions[usize::from(index)].name.clone()))
                .collect();
            let device = rank.device()?;
            Ok(Some((
                client,
                Arc::clone(&text.cache),
                device,
                host,
                part,
                names,
            )))
        })()?;
        host_tasks.push(task);
    }
    let host_registrations: Vec<Result<Vec<Place>>> = std::thread::scope(|scope| {
        let handles: Vec<_> = host_tasks
            .into_iter()
            .map(|task| {
                scope.spawn(move || -> Result<Vec<Place>> {
                    let Some((client, cache, device, host, part, names)) = task else {
                        return Ok(Vec::new());
                    };
                    let name_refs: Vec<Option<&str>> = names.iter().map(Option::as_deref).collect();
                    let stream = Stream::new(device).with_context(|| {
                        format!("creating device {}'s copy stream", device.0)
                    })?;
                    service::lock(&cache)
                        .map_host_parts(&client, (&name_refs, part), stream)
                        .context("mapping the rank's parts of the host KV regions")?;
                    let mut mapped = Vec::new();
                    for name in names.into_iter().flatten() {
                        mapped.push((name, host.clone(), part, Vec::new(), None));
                    }
                    Ok(mapped)
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|handle| {
                handle
                    .join()
                    .map_err(|_| anyhow::anyhow!("host KV registration thread panicked"))?
            })
            .collect()
    });
    let mut host_places: Vec<Vec<Place>> = Vec::with_capacity(host_registrations.len());
    for mapped in host_registrations {
        host_places.push(mapped?);
    }

    for ((index, rank), mapped_host) in ranks.iter_mut().enumerate().zip(host_places) {
        let Some(client) = rank.client.clone() else {
            if let Loaded::Text(_) = &rank.loaded
                && let Some((_, devices, host)) = stated_regions(rank, layout)?
            {
                set_regions(rank, (devices, host), opened)?;
            }
            continue;
        };
        let host = rank_host(rank)?;
        let mut stated = |stated: Place| -> Result<()> {
            if place {
                let (region, memory, part, runs, layout) = &stated;
                client
                    .place(region, memory, *part, runs, layout.clone())
                    .with_context(|| format!("placing the rank's units of region {region}"))?;
            }
            places.push(stated);
            Ok(())
        };

        // The parts of the host regions of whole blocks, which the holder took for its process.
        if Some(index) == holder {
            for region in whole_host_regions(rank, layout)? {
                stated((region, host.clone(), 0, Vec::new(), None))?;
            }
        }

        let Loaded::Text(text) = &rank.loaded else {
            let products = product_buffer(layout, rank)?;
            let region = &layout.regions[usize::from(products)];
            let memory = rank.video()?.media.as_ref();
            let runs = memory.map(|memory| memory.placed()).unwrap_or_default();
            if !runs.is_empty() {
                stated((region.name.clone(), region.memory.clone(), 0, runs, None))?;
            }
            continue;
        };
        let Some((group, kv, host_regions)) = stated_regions(rank, layout)? else {
            continue;
        };

        // The rank's part of its scheduler's KV units in its group's memory.
        let part = rank.model_runner.part();
        let region = layout.regions[usize::from(kv)].name.clone();
        let (runs, unit) = {
            let cache = service::lock(&text.cache);
            (
                unit_runs(&cache.info().plane_runs),
                cache.layout().unit_layout(),
            )
        };
        stated((region, group.memory.clone(), part, runs, Some(unit)))?;

        for entry in mapped_host {
            stated(entry)?;
        }
        set_regions(rank, (kv, host_regions), opened)?;
    }
    Ok(places)
}

/// Tells the cache of text rank `rank` the numbers of the regions its copies name, its KV region
/// `kv` and per cache group its host region, by the session's response `opened`.
///
/// # Errors
///
/// A region the response does not number, or a text rank's cache's refusal.
fn set_regions(
    rank: &mut LoadedRank,
    (kv, host): (u8, HostRegions),
    opened: &Opened,
) -> Result<()> {
    let number = |index: u8| -> Result<u8> {
        opened
            .regions
            .get(usize::from(index))
            .map(|(number, _)| *number)
            .with_context(|| format!("the response numbers no region {index}"))
    };
    let numbered = |regions: Vec<Option<u8>>| {
        regions
            .into_iter()
            .map(|region| region.map(number).transpose())
            .collect::<Result<Vec<_>>>()
    };
    let mut cache = service::lock(&rank.text()?.cache);
    cache.set_regions(CacheRegions {
        units: number(kv)?,
        host: numbered(host)?,
    })?;
    drop(cache);
    Ok(())
}

/// The host regions of blocks one rank holds whole that the session `layout` states and the
/// process of `rank` copies with, by name: one part of each, part 0, which the process's first
/// media rank, or its first text rank that encodes images, takes ([`open_media_memory`],
/// [`encoder_memory`]). A text deployment's host regions of KV pages are each rank's own.
///
/// # Errors
///
/// A text rank whose cache states no layout.
fn whole_host_regions(rank: &LoadedRank, layout: &Open) -> Result<Vec<String>> {
    let first = match &rank.loaded {
        Loaded::Video(_) => 0,
        Loaded::Text(text) => service::lock(&text.cache).layout().group_count(),
    };
    let mut names: Vec<String> = Vec::new();
    for class in layout.classes.iter().skip(first) {
        if let Some((region, _)) = class.host {
            let name = &layout.regions[usize::from(region)].name;
            if !names.contains(name) {
                names.push(name.clone());
            }
        }
    }
    Ok(names)
}

/// The host the deployment places `rank` on, as its worker groups name it: the name the layout's
/// host parts (`storage::runtime::Group::parts`) and media memories give it.
///
/// # Errors
///
/// A rank the deployment's worker groups do not place.
fn rank_host(rank: &LoadedRank) -> Result<String> {
    let groups = &rank.model_runner.engine_config().parallel.worker_groups;
    let number = rank.model_runner.rank() as usize;
    let (index, position) = WorkerGroupConfig::place_rank(groups, number)
        .with_context(|| format!("the deployment's worker groups place no rank {number}"))?;
    Ok(groups[index].ranks[position].host.clone())
}

/// The session's statement of `rank`'s group, the index of its KV region, and per cache group
/// the index of its host region; `None` for a rank of a group the session does not state, a
/// dedicated expert group's, which serves no request and maps no region ([`session_group`]).
fn stated_regions<'a>(
    rank: &LoadedRank,
    layout: &'a Open,
) -> Result<Option<(&'a Group, u8, HostRegions)>> {
    let id = session_group(rank, layout)?;
    let Some(group) = layout.groups.iter().find(|group| group.id == id) else {
        return Ok(None);
    };
    let kv = group
        .regions
        .first()
        .and_then(|regions| regions.first())
        .copied()
        .context("the session states no KV region of the rank's group")?;
    let groups = service::lock(&rank.text()?.cache).layout().group_count();
    let classes = layout.classes.iter().take(groups);
    let host = classes
        .map(|class| class.host.map(|(region, _)| region))
        .collect();
    Ok(Some((group, kv, host)))
}

/// Per cache group, the index of its host region in a session's layout, `None` where it has
/// none.
type HostRegions = Vec<Option<u8>>;

/// The session's statement of `rank`'s group.
fn stated_group<'a>(rank: &LoadedRank, layout: &'a Open) -> Result<&'a Group> {
    let id = session_group(rank, layout)?;
    layout
        .groups
        .iter()
        .find(|group| group.id == id)
        .with_context(|| format!("the session states no group {}", id.0))
}

/// The session's number of `rank`'s worker group.
/// Restricts each group's buckets in `capacities` to the shapes its ranks' runners serve, the
/// shapes the deployment's runner returned from its warm-up (`uniserve::runner::Runner::warm_up`):
/// a batch is formed against those alone, and a schedule reads them in its budget. `workers` are
/// the workers of `ranks`, in their order, warmed up.
///
/// # Errors
///
/// A rank whose group the session does not state, or a worker whose queue closed.
pub(crate) fn served(
    capacities: &mut [(GroupId, Capacity)],
    (ranks, workers): (&[LoadedRank], &[Arc<Worker>]),
    layout: &Open,
) -> Result<()> {
    for (rank, worker) in ranks.iter().zip(workers) {
        let id = session_group(rank, layout)?;
        let Some((_, capacity)) = capacities.iter_mut().find(|(group, _)| *group == id) else {
            continue;
        };

        capacity.buckets = worker.served(std::mem::take(&mut capacity.buckets))?;
    }
    Ok(())
}

fn session_group(rank: &LoadedRank, layout: &Open) -> Result<GroupId> {
    let config = &rank.model_runner.engine_config().parallel;
    let (numbers, _) = group_numbers(&config.worker_groups, config.data_parallel_size.get())?;
    let index = config
        .worker_groups
        .iter()
        .position(|group| group.id.0 == rank.model_runner.group())
        .with_context(|| {
            format!(
                "the deployment places no group {}",
                rank.model_runner.group()
            )
        })?;
    let id = numbers[index];
    if !layout.groups.iter().any(|group| group.id == id)
        && config.worker_groups[index].role.serves_requests()
    {
        bail!("the session states no group {}", id.0);
    }
    Ok(id)
}

/// Spawns one worker per rank of `ranks` over its runners (step 23), each a rank of its worker
/// group with the group's device block tables over the regions of the session `layout` opened
/// and `opened` responded, and the copy budget, stating its ended sequence to the group's
/// `completed` word where `registers` puts it; sets the expert union's join targets (step 24);
/// and routes the node's workers and `remotes`, the peer links with the groups each holds ranks
/// of, by worker group (step 27).
///
/// `registers` gives, for a group the session's schedulers list, where its `completed` word lies
/// in their queue pairs (`StorageClient::completed_registers`): the session's head maps them, and
/// a peer, which holds no queue pair, states its ended sequences to the head over its link
/// instead and maps none.
///
/// A group's ranks report to its sequences in the order `Route` states: this process's
/// workers of the group, then its peer links. The unit sizes the tables count a copy by are
/// every region's of the session, so every rank of a group starts the same copies with a batch.
///
/// # Errors
///
/// A rank whose runner was taken, registers that cannot be mapped, or a worker that cannot
/// start.
pub(crate) fn spawn(
    ranks: &mut [LoadedRank],
    (layout, opened): (&Open, &Opened),
    registers: &dyn Fn(GroupId) -> Result<Vec<(QueuePair, usize)>>,
    remotes: Vec<(Vec<GroupId>, Arc<Remote>)>,
) -> Result<(Arc<Route>, Vec<Arc<Worker>>)> {
    let unit_bytes: Vec<(u8, u64)> = opened
        .regions
        .iter()
        .zip(&layout.regions)
        .map(|((number, _), region)| (*number, region.unit_bytes))
        .collect();

    // Each rank's group, and its place among the group's ranks of this process.
    let mut placed: Vec<(GroupId, usize)> = Vec::with_capacity(ranks.len());
    for rank in ranks.iter() {
        let id = session_group(rank, layout)?;
        let place = placed.iter().filter(|(group, _)| *group == id).count();
        placed.push((id, place));
    }

    // One sequences per group: this process's ranks of it and the peer links that hold others,
    // writing the group's word in the registers of the scheduler that lists it. A group whose
    // ranks all lie on peers, such as a replica on another host, is routed over its links alone.
    let held_by_peers = remotes.iter().flat_map(|(held, _)| held.iter());
    let mut sequences: Vec<Arc<Sequences>> = Vec::new();
    for id in placed.iter().map(|(id, _)| id).chain(held_by_peers) {
        if sequences.iter().any(|group| group.group() == *id) {
            continue;
        }
        let local = placed.iter().filter(|(group, _)| group == id).count();
        let links = remotes.iter().filter(|(held, _)| held.contains(id)).count();
        let registers = if layout.groups.iter().any(|group| group.id == *id) {
            registers(*id)?
        } else {
            Vec::new()
        };
        sequences.push(Sequences::new(*id, local + links, registers));
    }

    // One launch barrier per local group with multiple ranks so TP workers enter `cuGraphLaunch`
    // together without Layer-0 collective stagger.
    let mut barriers: std::collections::HashMap<GroupId, Arc<LaunchBarrier>> =
        std::collections::HashMap::new();
    for &(id, _) in &placed {
        if barriers.contains_key(&id) {
            continue;
        }
        let local = placed.iter().filter(|(group, _)| *group == id).count();
        if local > 1 {
            barriers.insert(id, Arc::new(LaunchBarrier::new(local as u32)));
        }
    }

    let mut workers = Vec::with_capacity(ranks.len());
    for (rank, (id, place)) in ranks.iter_mut().zip(&placed) {
        let device = rank.pool.as_ref().and_then(|_| rank.model_runner.device());
        let group = layout.groups.iter().find(|group| group.id == *id);
        let parts = match group {
            Some(group) => host_part_bits(rank, (layout, opened), group)?,
            None => Vec::new(),
        };
        let (tables, runners) = match &mut rank.loaded {
            Loaded::Text(text) => {
                let mapped = text_regions(layout, opened, group);
                let runner = text.runner.take().context(
                    "the rank's runner was spawned already, or the rank was never opened",
                )?;
                if let Some(barrier) = barriers.get(id) {
                    crate::runner::Forward::graphs(&runner).set_launch_barrier(Arc::clone(barrier));
                }
                // The vision step runner of a rank that encodes images is `RunnerId(1)`.
                let mut runners: Vec<Box<dyn Runner>> = vec![Box::new(runner)];
                if let Some(vision) = text.vision_runner.take() {
                    runners.push(Box::new(vision));
                }
                let tables = BlockTables::new(*id, &mapped, &unit_bytes).with_parts(&parts);
                (tables, runners)
            }
            Loaded::Video(video) => {
                let (mapped, peers) = &video.regions;
                let tables = BlockTables::new(*id, mapped, &unit_bytes)
                    .with_peers(peers)
                    .with_parts(&parts);
                let runners = std::mem::take(&mut video.runners);
                if runners.is_empty() && !video.capacity.functions.is_empty() {
                    bail!("the rank's runners were spawned already, or the rank was never opened");
                }
                (tables, runners)
            }
        };
        let group_sequences = sequences
            .iter()
            .find(|group| group.group() == *id)
            .context("every placed group has sequences")?;
        let worker = Worker::spawn(
            device,
            runners,
            Arc::clone(&rank.kernels),
            tables,
            Arc::clone(group_sequences),
            *place,
        )?;
        workers.push(Arc::new(worker));
    }

    // The union's members ask each other to join through their workers.
    let union = ranks.first().and_then(|rank| match &rank.loaded {
        Loaded::Text(text) => text.union.as_ref(),
        Loaded::Video(_) => None,
    });
    if let Some((_, targets, ..)) = union {
        targets
            .set(workers.iter().map(Arc::downgrade).collect())
            .map_err(|_| anyhow::anyhow!("the expert union's workers were set already"))?;
    }

    let route = Route::new(sequences, workers.clone(), remotes)?;
    Ok((Arc::new(route), workers))
}

/// The place of each host part `rank` copies with among the host parts its session's group
/// `group` states for the class its region holds copies of (`storage::runtime::Group::parts`), in
/// the order of their hosts' names and then their part indices, by
/// the number the response gave the host region: what a copy's response names the parts it writes by
/// (`storage::runtime::Completion::Copy::parts`), `None` where they do not include it. A rank
/// copies a region whose units it holds a share of with the part of its position in its group's
/// parallel order, and a region of blocks one rank holds whole with part 0, each on its own host.
/// A class whose group states no host part is not named.
///
/// # Errors
///
/// A rank the deployment does not place, or a region the response does not number.
fn host_part_bits(
    rank: &LoadedRank,
    (layout, opened): (&Open, &Opened),
    group: &Group,
) -> Result<Vec<(u8, Option<u32>)>> {
    let host = rank_host(rank)?;
    let share = match &rank.loaded {
        Loaded::Text(_) => rank.model_runner.part(),
        Loaded::Video(_) => 0,
    };

    let mut bits = Vec::new();
    for (class, stated) in layout.classes.iter().enumerate() {
        let (Some((region, _)), Some(parts)) = (stated.host, group.parts.get(class)) else {
            continue;
        };
        if parts.is_empty() {
            continue;
        }
        let held = &layout.regions[usize::from(region)];
        let part = if held.unit_bytes > held.part_bytes {
            share
        } else {
            0
        };
        // A copy's response names the parts in the order of their hosts' names and indices.
        let mut ordered: Vec<(&str, u32)> =
            parts.iter().map(|(on, at)| (on.as_str(), *at)).collect();
        ordered.sort_unstable();
        ordered.dedup();
        let bit = ordered
            .iter()
            .position(|stated| *stated == (host.as_str(), part))
            .map(u32::try_from)
            .transpose()
            .context("more host parts than a copy names")?;
        let number = opened
            .regions
            .get(usize::from(region))
            .map(|(number, _)| *number)
            .with_context(|| format!("the response numbers no region {region}"))?;
        bits.push((number, bit));
    }
    Ok(bits)
}

/// The regions a text rank of the session's group `group` maps, by the response's numbers: the
/// group's slot rows, its regions of every class, and every host region a class copies to.
fn text_regions(layout: &Open, opened: &Opened, group: Option<&Group>) -> Vec<u8> {
    let Some(group) = group else {
        return Vec::new();
    };
    std::iter::once(group.slots)
        .chain(group.regions.iter().flatten().copied())
        .chain(
            layout
                .classes
                .iter()
                .filter_map(|class| class.host.map(|(region, _)| region)),
        )
        .filter_map(|index| {
            opened
                .regions
                .get(usize::from(index))
                .map(|(number, _)| *number)
        })
        .collect()
}

/// What each worker group of `ranks`, this process's, and of the epoch's peers serves
/// (`Capacity`), by the session's number of the group: the statements of its ranks, joined
/// ([`join`]), with `stated_by_peers`, what each peer's ranks state per group, and `peers`, what
/// every peer's rank serves, in rank order. The ranks of a text group state alike; a media
/// group's ranks each state the phases of the blocks that hold them.
///
/// A cache group's page seed is `storage::key::page_seed` of its page identity
/// (`KvCacheMemory::page_identities`) for the identity of the weights every rank of the deployment
/// serves, in rank order (`crate::process::binding::page_identity`): what the weight binding keys
/// the ranks' pages by, so a block computed by other weights or in another layout is another
/// block.
///
/// A group's encoder identity is, in the same way, the identity of the weights of its ranks that
/// compute encoder outputs (a text encoding's conditioning, a chat image's features), in rank
/// order (`crate::process::binding::encoder_identities`): the encoder's and its vision tower's,
/// with whatever else those ranks hold, which keys the outputs (`storage::key::encoder_output`)
/// so that an output other weights computed is another block. A group none of whose ranks
/// encodes states none.
///
/// A group that denoises states the latent seed of the identities of the weights of every rank
/// of the deployment (`storage::key::latent_seed`), which keys the trajectories it stores
/// (`storage::key::latent_content`): a trajectory follows from the denoiser's weights and from
/// the encoders' that compute its conditioning.
///
/// # Errors
///
/// A rank whose group the session does not state, or a capacity its config cannot state.
pub(crate) fn capacities(
    ranks: &[LoadedRank],
    layout: &Open,
    (peers, stated_by_peers): (&[Served], Vec<(GroupId, Capacity)>),
) -> Result<Vec<(GroupId, Capacity)>> {
    let mut served: Vec<Served> = Vec::with_capacity(ranks.len() + peers.len());
    for rank in ranks {
        let group = session_group(rank, layout)?;
        served.push(binding::served(group, rank.encodes(), &rank.weights));
    }
    served.extend_from_slice(peers);

    let identity = binding::page_identity(&served);
    let identities: Vec<String> = served
        .iter()
        .map(|(_, _, names)| binding::identity_of(names))
        .collect();
    let latent = storage::key::latent_seed(identities.iter().map(String::as_str))
        .ok_or_else(|| anyhow::anyhow!("no rank of the deployment states its weights' identity"))?;

    let mut stated: Vec<(GroupId, Capacity)> = Vec::new();
    for rank in ranks {
        let id = session_group(rank, layout)?;
        let capacity = match &rank.loaded {
            Loaded::Text(text) => {
                let cache = service::lock(&text.cache);
                let seeds = cache
                    .page_identities(&identity)
                    .iter()
                    .map(storage::key::page_seed)
                    .collect();
                let model = text.model.as_ref();
                let images = text.vision.map(|_| rank.model_runner.image_rows(model));
                rank.model_runner
                    .capacity(&text.config, model, cache.layout(), seeds, images)?
            }
            Loaded::Video(video) => video.capacity.clone(),
        };

        match stated.iter_mut().find(|(group, _)| *group == id) {
            Some((_, group)) => join(group, &capacity),
            None => stated.push((id, capacity)),
        }
    }

    // What the peers' ranks state, joined over every rank of each group. A peer keyed its ranks'
    // pages by its own weights alone: every text rank lays its cache out alike, so a group's page
    // seeds are those this process's ranks computed for the weights of every rank.
    let seeds = stated
        .iter()
        .map(|(_, capacity)| &capacity.seeds)
        .find(|seeds| !seeds.is_empty())
        .cloned();
    for (id, capacity) in stated_by_peers {
        match stated.iter_mut().find(|(group, _)| *group == id) {
            Some((_, group)) => join(group, &capacity),
            None => stated.push((id, capacity)),
        }
    }

    let encoders = binding::encoder_identities(&served);
    for (id, capacity) in &mut stated {
        if let Some(seeds) = &seeds
            && !capacity.seeds.is_empty()
        {
            capacity.seeds.clone_from(seeds);
        }
        if let Some((_, identity)) = encoders.iter().find(|(group, _)| group == id) {
            capacity.encoder_identity.clone_from(identity);
        }
        if capacity.serves_phase(Phase::Denoise) {
            capacity.latent_seed = latent;
        }
    }
    Ok(stated)
}

/// Joins what another rank of a group states into `group`, the group's statement: the group
/// serves every function a rank serves, its stage of a function holds the most requests a rank's
/// does, and a batch may take every shape a rank captured.
fn join(group: &mut Capacity, rank: &Capacity) {
    for (function, &rows) in &rank.functions {
        group
            .functions
            .entry(function.clone())
            .and_modify(|held| *held = (*held).max(rows))
            .or_insert(rows);
    }
    for shape in &rank.buckets {
        if !group.buckets.contains(shape) {
            group.buckets.push(shape.clone());
        }
    }
    if group.media_bytes.is_empty() {
        group.media_bytes.clone_from(&rank.media_bytes);
    }
    group.denoise_steps = group.denoise_steps.max(rank.denoise_steps);
    group.call_window = group.call_window.max(rank.call_window);
}
