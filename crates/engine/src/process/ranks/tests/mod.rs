//! A text rank and a media rank started on the meta device against a Storage Server in the
//! test's process, in the order a session opens before its ranks map memory
//! (`specs/buffer-pool.md` §14.1).
//!
//! The text rank: its load to its division, the session the engine opens over the layout its
//! units state, the segments the rank creates once the response shows the region new and the head
//! grants, the worker spawned over the rank's runner, which maps the session's completions into
//! its block tables, and successor epochs of the same layout, whose ranks map those segments at
//! the region's numbering whatever their own division counted.
//! Its model is the Qwen3-MoE fixture of the `qwen3` crate, loaded from its shard headers alone.
//!
//! The media rank: its load and its runners' profile run, the session's media regions and
//! classes, its opening over the response's numbers, the worker spawned over its media runners,
//! whose tables map a product the session allocates, and what its group states. Its model is a
//! released FastH3 checkpoint served by the MiniMax-H3 package (`tests/deployments/minimax-h3`),
//! loaded from its shard headers alone; the checkpoint is not part of the repository, so the test
//! is ignored by default and fails when the checkpoint is missing.
//!
//! No GPU is touched. The server runs on a thread of the test process with a socket of its own.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use crate::batch::cache::CacheGroupKind;
use crate::batch::{Phase, Variant};
use crate::memory::buffers::UNIT_BYTES;
use crate::memory::encoders;
use crate::worker::completion::{Status, Submission};
use proto::config::{
    BlockConfig, BlockDistribution, EngineArgs, WorkerGroupConfig, WorkerGroupId, WorkerRank,
};
use storage::runtime::{Completion, GroupId, OwnerId, Request, RequestId, Tier};
use storage::{Interest, QueuePair};

use super::ModelRunner;
use super::load::{Loaded, TextRank, encoder_bytes, fit_media_slots, runner_peaks};
use super::memory::fewest_units;
use super::model::Collective;
use super::video::MediaCollective;
use super::{
    Backing, LoadedRank, Meeting, bind, capacities, kept_regions, layout, load_ranks, open_ranks,
    spawn, text_layout,
};
use crate::memory::client::StorageClient;
use testkit::LONG;
use testkit::serving::{DEPLOYMENT, SLOTS, StorageServer, launch};
use uniserve::video::{Pipeline, Product};

/// The multiprocessors of the device each rank of the tests' starts stands in for, which a member
/// of an expert union states in its exchange's key: the count the exchange's own tests state.
const MULTIPROCESSORS: u32 = 148;

/// What the tests' starts load onto: nothing outside the process, each rank's device stating
/// [`MULTIPROCESSORS`], since the host need not hold the devices the launches name.
const META: Backing<'static> = Backing::Meta {
    multiprocessors: |_| Ok(MULTIPROCESSORS),
};

/// The pipeline of the media cases.
fn pipeline() -> Pipeline {
    testkit::layouts::pipeline()
}

/// The collective groups of `block` along `axis` (`None`: its carry communicator) among the kinds
/// a media rank forms.
fn formed<'a>(
    collectives: &'a [MediaCollective],
    block: &str,
    axis: Option<usize>,
) -> &'a Collective {
    &collectives
        .iter()
        .find(|kind| kind.block == block && kind.axis == axis)
        .unwrap_or_else(|| panic!("no collective of block {block} along {axis:?}"))
        .collective
}

/// Submits `request` under `number` on the scheduler's end `pair` and returns its completion, the
/// next to arrive, waiting on the end's doorbell for the buffer pool's records.
fn ask(pair: &mut QueuePair, number: u64, request: &Request) -> Completion {
    let mut record = Vec::new();
    request.encode(RequestId(number), &mut record);
    assert!(
        pair.submit(&record).unwrap(),
        "the submission queue is full"
    );

    let mut record = Vec::new();
    loop {
        // The counts are taken before the look, so a record written after it rings.
        let seen = pair.signals();
        if pair.next_completion(&mut record).unwrap() {
            let (responded, completion) = Completion::decode(&record).unwrap();
            assert_eq!(
                responded,
                RequestId(number),
                "{completion:?} responds to another request"
            );
            return completion;
        }
        assert!(
            pair.wait(Interest::RECORDS, seen, Some(LONG)).unwrap(),
            "no completion arrived"
        );
    }
}

/// Waits for a job of the group's workers, which must succeed.
fn succeeded(submission: crate::worker::Result<Submission>) {
    match submission.unwrap().wait() {
        Status::Success(_) => {}
        Status::Failed(fault) => panic!("the workers refused the job: {fault:?}"),
        Status::Cancelled => panic!("the workers cancelled the job"),
    }
}

/// The ranks of `launch`'s process loaded onto the meta device to their division.
pub(crate) fn loaded(launch: &EngineArgs) -> Vec<LoadedRank> {
    loaded_of(launch, models::qwen3::family::FAMILY)
}

/// [`loaded`] for a checkpoint of `family`.
fn loaded_of(launch: &EngineArgs, family: nn::family::Family) -> Vec<LoadedRank> {
    let registry = nn::family::Registry::new([family]).unwrap();
    let family =
        crate::process::family::resolve(&registry, Path::new(&launch.engine_config.model.model))
            .unwrap();
    let model_runner = ModelRunner::of(launch, family).unwrap();

    load_ranks(model_runner.ranks().unwrap(), META, launch, Meeting::Local).unwrap()
}

/// The layout of the session of `ranks`, `launch`'s ranks of one group of one rank.
fn stated(launch: &EngineArgs, ranks: &[LoadedRank]) -> storage::runtime::Open {
    layout(launch, ranks).unwrap()
}

#[test]
fn a_meta_rank_creates_its_region_s_segments_once_the_session_is_open_and_a_successor_maps_them() {
    let server = StorageServer::start();
    let launch = launch();

    // The rank's load to its division. A meta rank's cache holds the fewest units it serves
    // with: the padding unit, which the region reserves, and one page of its one cache group.
    let mut ranks = loaded(&launch);
    assert_eq!(ranks.len(), 1);
    let units = ranks[0].text().unwrap().units;
    assert_eq!(units, 2);

    // The session over the rank's layout: one scheduler of one group, whose KV region states its
    // numbering and no segment, and asks for no unit, since none of its memory exists yet.
    let open = stated(&launch, &ranks);
    assert_eq!(open.schedulers, vec![vec![GroupId(0)]]);
    let group = &open.groups[0];
    let kv = usize::from(group.regions[0][0]);
    assert!(open.regions.iter().all(|region| region.segments.is_empty()));
    assert_eq!((open.regions[kv].units, open.regions[kv].limit), (0, units));

    let mut client =
        StorageClient::connect_head(&server.socket, DEPLOYMENT, launch.epoch, launch.engine)
            .unwrap();
    let mut pairs = client.open(open.clone()).unwrap();
    let opened = client.session().unwrap().1.clone();
    assert_eq!(pairs.len(), 1);
    assert!(
        opened.segments[kv].is_empty(),
        "no session named the region before"
    );
    assert_eq!(opened.regions[kv].1, 0);
    assert_eq!(opened.regions[usize::from(group.slots)].1, SLOTS);

    // The rank creates the segments that cover its region's units, back to back from unit 0 and
    // keyed by its epoch, and the head grants them.
    let created = open_ranks(&mut ranks, &open, &opened).unwrap();
    assert_eq!(created.len(), 1);
    let (region, segments) = &created[0];
    assert_eq!(*region, open.regions[kv].name);
    let mut next = 0;
    for &(segment, first, count) in segments {
        assert_eq!(segment.epoch, launch.epoch);
        assert_eq!(first, next);
        next += count;
    }
    assert_eq!(next, units);
    for &(segment, first, count) in segments {
        client.grant(region, segment, first, count).unwrap();
    }

    bind(&mut ranks, &open, &opened, true).unwrap();
    let (workers, spawned) = spawn(
        &mut ranks,
        (&open, &opened),
        &|group| client.completed_registers(group, &pairs),
        Vec::new(),
    )
    .unwrap();
    assert_eq!(spawned.len(), 1);

    // The region grows into the granted segments: every unit past the padding unit.
    let pair = &mut pairs[0];
    let number = opened.regions[kv].0;
    let resize = Request::Resize {
        region: number,
        units: units - 1,
    };
    let resized = ask(pair, 1, &resize);
    assert_eq!(
        resized,
        Completion::Resized {
            units: units - 1,
            evicted: Vec::new(),
        }
    );

    // An owner attached to the group and a block of class 0 allocated to it, both mapped into
    // the group's block tables, whose regions are the ones the session numbered: unit 1, the one
    // unit past the padding unit.
    let attach = Request::Attach {
        owner: OwnerId(1),
        group: GroupId(0),
    };
    let attached = ask(pair, 2, &attach);
    let Completion::Attached { slot } = attached else {
        panic!("the owner is attached: {attached:?}");
    };
    succeeded(workers.map(GroupId(0), slot, RequestId(2), attach, attached));

    let allocate = Request::Allocate {
        owner: OwnerId(1),
        class: 0,
        at: 0,
        count: 1,
        units: 0,
    };
    let allocated = ask(pair, 3, &allocate);
    let Completion::Allocated { runs, .. } = &allocated else {
        panic!("a block is allocated: {allocated:?}");
    };
    assert_eq!(*runs, vec![(number, 1, 1)]);
    succeeded(workers.map(GroupId(0), slot, RequestId(3), allocate, allocated));

    // What the group's ranks state of it: prefill, refill and decode on every slot, over its one
    // full-attention cache group of 64-token pages.
    let stated_capacities = capacities(&ranks, &open, (&[], Vec::new())).unwrap();
    assert_eq!(stated_capacities.len(), 1);
    let (id, capacity) = &stated_capacities[0];
    assert_eq!(*id, GroupId(0));
    for phase in Phase::ALL {
        let served = matches!(phase, Phase::Prefill | Phase::Decode | Phase::Refill);
        assert_eq!(capacity.serves(phase), served, "{phase:?}");
        assert_eq!(capacity.rows[phase.index()], if served { SLOTS } else { 0 });
    }
    assert_eq!(capacity.slots, SLOTS);
    assert_eq!(capacity.cache_groups, vec![(CacheGroupKind::Full, 64)]);

    // The group's one key chain roots at the seed of the page identity its cache states for the
    // weights the process serves, which a meta start loads none of.
    let identities = service::lock(&ranks[0].text().unwrap().cache)
        .page_identities(&crate::process::binding::page_identity(&[]));
    let seeds: Vec<storage::Key> = identities.iter().map(storage::key::page_seed).collect();
    assert_eq!(capacity.seeds, seeds);
    assert_eq!(capacity.seeds.len(), 1);
    assert_ne!(capacity.seeds[0], storage::Key([0; 32]));
    assert_eq!(capacity.call_window, 2);
    assert_eq!(capacity.eos_token_ids, vec![2]);

    // A successor epoch of the same layout names the same region, whose response states the
    // segments the first epoch's rank created: its rank lays its planes out over them and
    // creates none.
    let mut successor = launch.clone();
    successor.epoch = 2;
    let mut successors = loaded(&successor);
    let next_open = stated(&successor, &successors);
    assert_eq!(next_open.regions[kv].name, open.regions[kv].name);

    let mut next_client = StorageClient::connect_head(&server.socket, DEPLOYMENT, 2, 2).unwrap();
    let _next_pairs = next_client.open(next_open.clone()).unwrap();
    let next_opened = next_client.session().unwrap().1.clone();
    assert_eq!(next_opened.regions[kv], (number, units - 1));
    assert_eq!(next_opened.segments[kv], *segments);

    let none = open_ranks(&mut successors, &next_open, &next_opened).unwrap();
    assert_eq!(none, vec![(open.regions[kv].name.clone(), Vec::new())]);
    let mapped: Vec<(u64, u32, u32)> = service::lock(&successors[0].text().unwrap().cache)
        .plane_segments()
        .into_iter()
        .flatten()
        .map(|part| (part.segment.epoch, part.segment.ordinal, part.segment.units))
        .collect();
    let table: Vec<(u64, u32, u32)> = segments
        .iter()
        .map(|(segment, _, count)| (segment.epoch, segment.ordinal, *count))
        .collect();
    assert_eq!(mapped, table);
    next_client.close().unwrap();

    // A successor of the same layout whose own division numbers its cache otherwise, as one
    // whose figure of its GPU's quota rounds to another count of segments does, still names the
    // region, and takes the numbering the buffer pool holds for it: its rank maps the segments the
    // first epoch's rank created, creates none, and lays its cache out over the region's units.
    let mut measured = launch.clone();
    measured.epoch = 3;
    let mut others = loaded(&measured);
    {
        let Loaded::Text(text) = &mut others[0].loaded else {
            panic!("a text rank");
        };
        text.units = 2 * units;
        text.first = 2 * units;
    }
    let other_open = stated(&measured, &others);
    assert_eq!(other_open.regions[kv].name, open.regions[kv].name);
    assert_eq!(other_open.regions[kv].limit, 2 * units);

    let mut other_client = StorageClient::connect_head(&server.socket, DEPLOYMENT, 3, 3).unwrap();
    let _other_pairs = other_client.open(other_open).unwrap();
    let (held, other_opened) = {
        let (held, responded) = other_client.session().unwrap();
        (held.clone(), responded.clone())
    };
    assert_eq!(other_opened.limits[kv], units);
    assert_eq!(held.regions[kv].limit, units);
    assert_eq!(other_opened.regions[kv], (number, units - 1));
    assert_eq!(other_opened.segments[kv], *segments);

    let none = open_ranks(&mut others, &held, &other_opened).unwrap();
    assert_eq!(none, vec![(open.regions[kv].name.clone(), Vec::new())]);
    let cache = service::lock(&others[0].text().unwrap().cache);
    assert_eq!(cache.units(), units);
    let mapped: Vec<(u64, u32, u32)> = cache
        .plane_segments()
        .into_iter()
        .flatten()
        .map(|part| (part.segment.epoch, part.segment.ordinal, part.segment.units))
        .collect();
    assert_eq!(mapped, table);
    drop(cache);
    other_client.close().unwrap();

    // The workers stop before the session closes.
    drop(workers);
    drop(spawned);
    client.close().unwrap();
}

/// The text rank of `ranks`, the one rank of a text start, to set what its division decided.
fn text_rank(ranks: &mut [LoadedRank]) -> &mut TextRank {
    let Loaded::Text(text) = &mut ranks[0].loaded else {
        panic!("a text rank");
    };
    text
}

/// The segments of the KV planes of the cache of `ranks`'s text rank, each with whether it is
/// created when its storage does not exist (one that is not is left given back), in unit order.
fn plane_segments_of(ranks: &[LoadedRank]) -> Vec<(u64, u32, bool)> {
    service::lock(&ranks[0].text().unwrap().cache)
        .plane_segments()
        .into_iter()
        .flatten()
        .map(|part| (part.segment.epoch, part.segment.ordinal, part.create))
        .collect()
}

/// A lost rank's relaunch takes the memory of its region as its predecessor left it: its rank,
/// which replaces that process of its scope and epoch, maps the segments the region's table
/// states and creates none past them, even when its division finds the whole numbering free (the
/// quota counts what the lost process reserved as the relaunch's own), so its start needs no
/// storage its epoch does not hold already; the rest stays given back until the warm relaunch
/// creates what its quota then holds. A successor epoch of the same layout replaces no process
/// and creates past the table what its quota holds.
#[test]
fn a_relaunch_maps_the_segments_its_lost_predecessor_left_and_creates_none_past_them() {
    // A numbering of eight units, each a segment on the meta device, of which the lost
    // process's quota held three when it started.
    const NUMBERING: u32 = 8;
    const HELD: u32 = 3;

    let server = StorageServer::start();
    let launch = launch();

    // The lost process's start: its rank creates the three segments, and its head grants them.
    let mut ranks = loaded(&launch);
    text_rank(&mut ranks).units = NUMBERING;
    text_rank(&mut ranks).first = HELD;
    let open = stated(&launch, &ranks);
    let kv = usize::from(open.groups[0].regions[0][0]);
    let mut lost =
        StorageClient::connect_head(&server.socket, DEPLOYMENT, launch.epoch, launch.engine)
            .unwrap();
    let _lost_pairs = lost.open(open.clone()).unwrap();
    let opened = lost.session().unwrap().1.clone();
    let created = open_ranks(&mut ranks, &open, &opened).unwrap();
    let (region, segments) = created[0].clone();
    assert_eq!(segments.len(), HELD as usize);
    for &(segment, first, count) in &segments {
        lost.grant(&region, segment, first, count).unwrap();
    }

    // The process is lost: its head's connection ends without closing the session.
    drop(ranks);
    drop(lost);

    // The relaunch, the next launch generation of the same epoch, divides the whole numbering as
    // free and replaces the lost process. The region's table states what that process created.
    let mut relaunch = launch.clone();
    relaunch.engine = launch.engine + 1;
    let mut relaunched = loaded(&relaunch);
    text_rank(&mut relaunched).units = NUMBERING;
    text_rank(&mut relaunched).first = NUMBERING;
    text_rank(&mut relaunched).replaces = true;
    let relaunch_open = stated(&relaunch, &relaunched);
    let mut head =
        StorageClient::connect_head(&server.socket, DEPLOYMENT, relaunch.epoch, relaunch.engine)
            .unwrap();
    let _pairs = head.open(relaunch_open.clone()).unwrap();
    let relaunch_opened = head.session().unwrap().1.clone();
    assert_eq!(relaunch_opened.segments[kv], segments);

    // It creates nothing for the head to grant: its planes are the three segments its
    // predecessor created, mapped, and the five past them, left given back.
    let none = open_ranks(&mut relaunched, &relaunch_open, &relaunch_opened).unwrap();
    assert_eq!(none, vec![(region.clone(), Vec::new())]);
    let given_back: Vec<(u64, u32, bool)> = (0..NUMBERING)
        .map(|ordinal| (launch.epoch, ordinal, ordinal < HELD))
        .collect();
    assert_eq!(plane_segments_of(&relaunched), given_back);
    head.close().unwrap();

    // A successor epoch of the same layout maps the same three segments and creates the five
    // past them that its quota holds, as segments of its own epoch.
    let mut successor = launch.clone();
    successor.epoch = launch.epoch + 1;
    let mut successors = loaded(&successor);
    text_rank(&mut successors).units = NUMBERING;
    text_rank(&mut successors).first = NUMBERING;
    let successor_open = stated(&successor, &successors);
    let mut next = StorageClient::connect_head(
        &server.socket,
        DEPLOYMENT,
        successor.epoch,
        successor.engine,
    )
    .unwrap();
    let _next_pairs = next.open(successor_open.clone()).unwrap();
    let successor_opened = next.session().unwrap().1.clone();
    assert_eq!(successor_opened.segments[kv], segments);

    let created = open_ranks(&mut successors, &successor_open, &successor_opened).unwrap();
    let past: Vec<(u64, u32)> = created[0]
        .1
        .iter()
        .map(|(segment, ..)| (segment.epoch, segment.ordinal))
        .collect();
    let own: Vec<(u64, u32)> = (HELD..NUMBERING)
        .map(|ordinal| (successor.epoch, ordinal))
        .collect();
    assert_eq!(past, own);
    next.close().unwrap();
}

/// The released FastH3 checkpoint the media rank loads the headers of: four denoising steps.
pub(crate) fn fast_h3() -> PathBuf {
    testkit::assets::FAST_H3_4_STEP.snapshot()
}

/// The launch of epoch 1's one main process serving [`fast_h3`] on one rank of one group that
/// places every block at its smallest: square videos of the shortest timeline, prompts of up to 256 tokens and [`SLOTS`] request slots.
pub(crate) fn video_launch() -> EngineArgs {
    let mut launch = launch();
    let every = || BlockConfig::parallel(vec![0]);
    let dealt = || BlockConfig {
        distribution: Some(BlockDistribution::TemporalUnits),
        ..every()
    };
    let blocks = BTreeMap::from([
        ("transformer".to_owned(), every()),
        ("text_encoder".to_owned(), every()),
        ("video_decoder".to_owned(), dealt()),
        ("audio_decoder".to_owned(), dealt()),
        ("latent_encoder".to_owned(), dealt()),
        ("video_codec".to_owned(), dealt()),
        ("muxer".to_owned(), every()),
        ("media_reader".to_owned(), every()),
    ]);
    let group = WorkerGroupConfig::placed(
        &["localhost".to_owned()],
        proto::config::DeviceKind::Cuda,
        1,
        2,
        blocks,
    );

    let config = &mut launch.engine_config;
    config.model.model = fast_h3().to_string_lossy().into_owned();
    config.package = Some(testkit::layouts::package());
    config.model.max_model_len = 256;
    config.parallel.worker_groups = vec![group.clone()];
    config.video = proto::config::VideoConfig {
        max_seconds: Some(4.0),
        sizes: Some(vec!["768x768".to_owned()]),
        ..proto::config::VideoConfig::default()
    };
    launch.group = group.id.0;
    launch
}

#[test]
#[ignore = "reads the headers of a released FastH3 checkpoint, which the repository does not hold"]
fn a_meta_media_rank_opens_its_media_memory_and_spawns_its_runners() {
    let server = StorageServer::start();
    let launch = video_launch();

    // The rank's load and its runners' profile run: every phase of a video request on its one
    // rank, a slot's row holding the largest trajectory, and its group's product sizes.
    let family = crate::fixtures::video_family(&crate::fixtures::checkpoint(&launch));
    let model_runner = ModelRunner::of(&launch, family).unwrap();
    let mut ranks =
        load_ranks(model_runner.ranks().unwrap(), META, &launch, Meeting::Local).unwrap();
    assert_eq!(ranks.len(), 1);
    let video = ranks[0].video().unwrap();
    let (tensors, encoding, pages) = video.trajectory.unwrap();
    assert!(video.row > 0);
    // No media runner is shadowed, so the rank's scratch pool maps nothing beside its graph
    // pool's regions, whatever its forwards allocate.
    let shadows: Vec<u64> = video.peaks.iter().map(|(_, peaks)| peaks.shadow).collect();
    assert_eq!(video.peaks.len(), 4);
    assert_eq!(
        crate::memory::division::pool_bytes(UNIT_BYTES, &[], &shadows).1,
        0
    );
    let media_bytes = video.capacity.media_bytes.clone();
    assert!(!media_bytes.is_empty());
    assert!(
        media_bytes.iter().all(
            |(_, trajectory, bytes)| bytes.len() == pipeline().products.len() && *trajectory > 0
        )
    );

    // The session: the host regions of encoder outputs and stored trajectories, the rank's
    // product buffer and the group's slot rows; one class per product kind, the conditioning's
    // host copies in the encoder region, and the class of stored trajectories in the latent one.
    let open = layout(&launch, &ranks).unwrap();
    assert_eq!(open.schedulers, vec![vec![GroupId(0)]]);
    let named = |prefix: &str| {
        let index = open
            .regions
            .iter()
            .position(|region| region.name.starts_with(prefix))
            .unwrap_or_else(|| panic!("the session states no region {prefix}"));
        (u8::try_from(index).unwrap(), &open.regions[index])
    };
    // A host region's unit is one part, the one host copy of a block one rank holds whole.
    let (encoders_index, encoders_region) = named("host encoders");
    assert_eq!(encoders_region.tier, Tier::Host);
    assert_eq!(encoders_region.part_bytes, encoders::PAGE_BYTES);
    assert_eq!(encoders_region.unit_bytes, encoders::PAGE_BYTES);
    let (latents_index, latents_region) = named("host latents");
    assert_eq!(latents_region.tier, Tier::Host);
    assert_eq!(latents_region.part_bytes, pages.page_bytes().unwrap());
    assert_eq!(latents_region.unit_bytes, latents_region.part_bytes);
    assert_eq!(
        u64::from(latents_region.units),
        crate::memory::latent::host::pool_pages(pages)
    );
    let (products_index, products) = named("products 1 0");
    assert_eq!(
        (products.tier, products.part_bytes),
        (Tier::Device, UNIT_BYTES)
    );
    assert_eq!(products.units, products.limit);
    let (slots_index, slot_rows) = named("slots 1 0");
    assert_eq!((slot_rows.reserved, slot_rows.units), (1, SLOTS));
    assert_eq!(slot_rows.part_bytes, video.row.next_multiple_of(UNIT_BYTES));
    assert_eq!(open.regions.len(), 4);

    assert_eq!(open.classes.len(), pipeline().products.len() + 1);
    assert_eq!(usize::from(open.trajectory), pipeline().products.len());
    for (kind, class) in open.classes[..pipeline().products.len()].iter().enumerate() {
        let name = pipeline().products[kind].product.name();
        assert_eq!(class.units, 0, "{name}");
        let conditioning = name == Product::Conditioning.name();
        assert_eq!(
            class.host,
            conditioning.then_some((encoders_index, 0)),
            "{name}"
        );
    }
    let trajectory = &open.classes[pipeline().products.len()];
    assert_eq!(trajectory.host, Some((latents_index, 0)));
    assert_eq!(
        (trajectory.tensors, trajectory.encoding),
        (tensors, encoding)
    );

    // Every product lies in the rank's product buffer, which backs them all: a block of every
    // request slot of each kind fits it.
    let group = &open.groups[0];
    assert_eq!(group.slots, slots_index);
    assert_eq!(group.regions.len(), open.classes.len());
    for regions in &group.regions[..pipeline().products.len()] {
        assert_eq!(*regions, vec![products_index]);
    }
    assert!(group.regions[pipeline().products.len()].is_empty());
    let request_units: u64 = (0..pipeline().products.len())
        .map(|kind| {
            let largest = media_bytes.iter().map(|(_, _, bytes)| bytes[kind]).max();
            largest.unwrap().div_ceil(UNIT_BYTES).max(1)
        })
        .sum();
    assert!(u64::from(products.units) >= request_units * u64::from(SLOTS));

    // The session opens, the rank opens its memory over the response's numbers and creates no
    // segment, and its worker is spawned over its media runners.
    let mut client =
        StorageClient::connect_head(&server.socket, DEPLOYMENT, launch.epoch, launch.engine)
            .unwrap();
    let mut pairs = client.open(open.clone()).unwrap();
    let opened = client.session().unwrap().1.clone();
    assert!(opened.segments.iter().all(Vec::is_empty));
    let created = open_ranks(&mut ranks, &open, &opened).unwrap();
    assert!(created.is_empty());
    bind(&mut ranks, &open, &opened, true).unwrap();
    let (workers, spawned) = spawn(
        &mut ranks,
        (&open, &opened),
        &|group| client.completed_registers(group, &pairs),
        Vec::new(),
    )
    .unwrap();
    assert_eq!(spawned.len(), 1);

    // An owner attached to the group and the video latents allocated to it: one run in the rank's
    // product buffer, mapped into the group's block tables.
    let pair = &mut pairs[0];
    let attach = Request::Attach {
        owner: OwnerId(1),
        group: GroupId(0),
    };
    let attached = ask(pair, 1, &attach);
    let Completion::Attached { slot } = attached else {
        panic!("the owner is attached: {attached:?}");
    };
    succeeded(workers.map(GroupId(0), slot, RequestId(1), attach, attached));
    let latents = u8::try_from(pipeline().kind(Product::VideoLatents).unwrap()).unwrap();
    let allocate = Request::Allocate {
        owner: OwnerId(1),
        class: latents,
        at: 4,
        count: 1,
        units: 3,
    };
    let allocated = ask(pair, 2, &allocate);
    let Completion::Allocated { runs, .. } = &allocated else {
        panic!("a block is allocated: {allocated:?}");
    };
    assert_eq!(
        *runs,
        vec![(opened.regions[usize::from(products_index)].0, 0, 3)]
    );
    succeeded(workers.map(GroupId(0), slot, RequestId(2), allocate, allocated));

    // What the group states: every phase of a video request, one request a stage of the
    // denoiser and the decoders, the encode's slots, the model's steps, and its product sizes.
    let stated = capacities(&ranks, &open, (&[], Vec::new())).unwrap();
    assert_eq!(stated.len(), 1);
    let (id, capacity) = &stated[0];
    assert_eq!(*id, GroupId(0));
    let served = [
        Phase::MediaRead,
        Phase::TextEncode,
        Phase::LatentPrepare,
        Phase::Denoise,
        Phase::VideoDecode,
        Phase::AudioDecode,
        Phase::VideoEncode,
        Phase::AudioEncode,
        Phase::Mux,
    ];
    for phase in Phase::ALL {
        assert_eq!(capacity.serves(phase), served.contains(&phase), "{phase:?}");
    }
    for phase in [
        Phase::LatentPrepare,
        Phase::Denoise,
        Phase::VideoDecode,
        Phase::AudioDecode,
    ] {
        assert_eq!(capacity.rows[phase.index()], 1, "{phase:?}");
    }
    assert_eq!(capacity.rows[Phase::TextEncode.index()], SLOTS);
    assert_eq!(capacity.denoise_steps, 4);
    assert_eq!(capacity.media_bytes, media_bytes);
    assert!(capacity.kv_cache.is_none() && capacity.cache_groups.is_empty());
    for variant in [
        Variant::MediaRead,
        Variant::VideoEncode,
        Variant::AudioEncode,
        Variant::Mux,
    ] {
        assert!(
            capacity
                .buckets
                .iter()
                .any(|shape| shape.variant == variant),
            "{variant:?}"
        );
    }

    // The workers stop before the session closes.
    drop(workers);
    drop(spawned);
    client.close().unwrap();
}

/// A media group's request slots are the deployment's running requests, or as many as its
/// ranks' shares of their GPUs hold when fewer fit (`specs/engine-worker-port.md` §1,
/// `request_slots`), a slot taking the trajectory row and the product blocks one request holds
/// on a rank: the session's slot rows, product buffer and host latent pages and what the group
/// states follow them, and its captured buckets, which the scheduling policy's limits are stated
/// against, stay the deployment's. A share that holds no slot refuses the start, naming what one
/// slot needs.
#[test]
#[ignore = "reads the headers of a released FastH3 checkpoint, which the repository does not hold"]
fn a_media_group_holds_as_many_request_slots_as_its_ranks_shares_hold() {
    let launch = video_launch();
    let family = crate::fixtures::video_family(&crate::fixtures::checkpoint(&launch));
    let model_runner = ModelRunner::of(&launch, family).unwrap();
    let load = || load_ranks(model_runner.ranks().unwrap(), META, &launch, Meeting::Local).unwrap();
    let region = |open: &storage::runtime::Open, name: &str| {
        open.regions
            .iter()
            .find(|region| region.name == name)
            .unwrap_or_else(|| panic!("the session states no region {name}"))
            .clone()
    };

    // A start backed by nothing holds the deployment's slots. What one slot takes of the rank's
    // share: its trajectory row and the product units one request's blocks take.
    let mut ranks = load();
    let open = layout(&launch, &ranks).unwrap();
    let (products, rows) = (region(&open, "products 1 0"), region(&open, "slots 1 0"));
    assert_eq!(rows.units, SLOTS);
    assert_eq!(products.units % SLOTS, 0);
    let request = products.units / SLOTS;
    let slot = u64::from(request) * UNIT_BYTES + rows.part_bytes;

    // A share that holds two slots and half a third holds two. The process holds every rank of
    // the group, whose fewest are those its ranks decide.
    let alone = |fewest: &[u32]| -> anyhow::Result<Vec<u32>> { Ok(fewest.to_vec()) };
    fit_media_slots(&mut ranks, |_| Ok(Some(2 * slot + slot / 2)), alone).unwrap();
    let open = layout(&launch, &ranks).unwrap();
    assert_eq!(region(&open, "slots 1 0").units, 2);
    assert_eq!(region(&open, "products 1 0").units, 2 * request);
    let video = ranks[0].video().unwrap();
    let pages = video.trajectory.unwrap().2;
    assert_eq!(pages.pages, 2 * u64::from(pages.trajectory_pages));

    // The group serves as many requests as its slots hold and encodes at most that many prompts
    // in a batch, over the buckets of the deployment's running requests.
    let stated = capacities(&ranks, &open, (&[], Vec::new())).unwrap();
    let capacity = &stated[0].1;
    assert_eq!(capacity.slots, 2);
    assert_eq!(capacity.rows[Phase::TextEncode.index()], 2);
    let encodes = capacity
        .buckets
        .iter()
        .filter(|shape| shape.variant == Variant::Encode)
        .map(|shape| shape.rows);
    assert_eq!(encodes.max(), Some(SLOTS));

    // A share one byte short of a slot refuses the start.
    let mut ranks = load();
    let refusal = fit_media_slots(&mut ranks, |_| Ok(Some(slot - 1)), alone).unwrap_err();
    let message = format!("{refusal:#}");
    assert!(
        message.contains(&format!("one slot needs {slot} bytes")),
        "{message}"
    );
}

/// A block's ranks are any positions of its worker group, in the order the block states them:
/// the denoiser's sequence group of a group whose transformer block holds ranks `[3, 1, 2, 0]`
/// has the group's fourth rank as its rank 0, and each rank joins it at its place in the block;
/// the video decoder's ranks `[2, 0]` form the decoder ranks' communicator the same way, which
/// the ranks outside the block do not join.
#[test]
#[ignore = "reads the headers of a released FastH3 checkpoint, which the repository does not hold"]
fn a_parallel_group_takes_its_block_s_ranks_in_their_stated_order() {
    let mut launch = video_launch();
    let mut group = launch.engine_config.parallel.worker_groups[0].clone();
    group.ranks = (0..4)
        .map(|device| WorkerRank {
            host: "localhost".to_owned(),
            device: proto::config::RankDevice::cuda(device as u32),
        })
        .collect();
    let transformer = group.blocks.get_mut("transformer").unwrap();
    transformer.ranks = vec![3, 1, 2, 0];
    transformer.sequence_parallel = proto::config::SequenceParallel::Ulysses {
        ulysses_degree: 4,
        projection: Default::default(),
        projection_rows: None,
    };
    group.blocks.get_mut("video_decoder").unwrap().ranks = vec![2, 0];
    launch.engine_config.parallel.worker_groups = vec![group];
    launch.devices = vec![0, 1, 2, 3];
    launch.world_size = 4;

    let family = crate::fixtures::video_family(&crate::fixtures::checkpoint(&launch));
    let runners = ModelRunner::of(&launch, family).unwrap().ranks().unwrap();
    assert_eq!(runners.len(), 4);
    for runner in &runners {
        let collectives = runner.media_collectives().unwrap();
        let sequence = formed(&collectives, "transformer", Some(nn::family::ULYSSES_AXIS));
        let decoder = formed(&collectives, "video_decoder", None);
        assert_eq!(sequence.groups, [vec![3, 1, 2, 0]]);
        let place = [3, 1, 2, 0]
            .iter()
            .position(|rank| *rank == runner.rank() as usize);
        assert_eq!(sequence.member, Some((0, place.unwrap())));

        assert_eq!(decoder.groups, [vec![2, 0]]);
        let place = [2, 0]
            .iter()
            .position(|rank| *rank == runner.rank() as usize);
        assert_eq!(decoder.member, place.map(|place| (0, place)));
    }
}

/// A denoiser block of a tensor split two by Ulysses two over the group's ranks `[3, 1, 2, 0]`
/// forms its Ulysses groups of its consecutive places and its tensor groups of the places a
/// Ulysses degree apart, each listing its members in the order of their coordinate; a hybrid
/// of Ulysses two by all-gather two forms its all-gather groups the same way, and neither forms
/// a group of an axis of one rank.
#[test]
#[ignore = "reads the headers of a released FastH3 checkpoint, which the repository does not hold"]
fn a_denoiser_block_forms_a_group_along_each_axis_of_its_partition() {
    let groups_of = |tensor: usize, sequence: proto::config::SequenceParallel| {
        let mut launch = video_launch();
        let mut group = launch.engine_config.parallel.worker_groups[0].clone();
        group.ranks = (0..4)
            .map(|device| WorkerRank {
                host: "localhost".to_owned(),
                device: proto::config::RankDevice::cuda(device as u32),
            })
            .collect();
        let transformer = group.blocks.get_mut("transformer").unwrap();
        transformer.ranks = vec![3, 1, 2, 0];
        transformer.tensor_parallel_size = tensor;
        transformer.sequence_parallel = sequence;
        launch.engine_config.parallel.worker_groups = vec![group];
        launch.devices = vec![0, 1, 2, 3];
        launch.world_size = 4;

        let family = crate::fixtures::video_family(&crate::fixtures::checkpoint(&launch));
        let runners = ModelRunner::of(&launch, family).unwrap().ranks().unwrap();
        runners
            .iter()
            .map(|runner| (runner.rank(), runner.media_collectives().unwrap()))
            .collect::<Vec<_>>()
    };

    let mixed = groups_of(
        2,
        proto::config::SequenceParallel::Ulysses {
            ulysses_degree: 2,
            projection: Default::default(),
            projection_rows: None,
        },
    );
    for (rank, collectives) in &mixed {
        let [ulysses, gather, tensor, layers] =
            [0, 1, 2, 3].map(|axis| formed(collectives, "transformer", Some(axis)));
        assert_eq!(ulysses.groups, [vec![3, 1], vec![2, 0]]);
        assert_eq!(tensor.groups, [vec![3, 2], vec![1, 0]]);
        assert!(gather.groups.is_empty() && layers.groups.is_empty());

        // Group rank 0 is the block's place 3: the second of its Ulysses pair and of its tensor
        // pair.
        if *rank == 0 {
            assert_eq!(
                (ulysses.member, tensor.member),
                (Some((1, 1)), Some((1, 1)))
            );
        }
    }

    let hybrid = groups_of(
        1,
        proto::config::SequenceParallel::Hybrid {
            ulysses_degree: 2,
            allgather_degree: 2,
        },
    );
    for (_, collectives) in &hybrid {
        let [ulysses, gather, tensor] =
            [0, 1, 2].map(|axis| formed(collectives, "transformer", Some(axis)));
        assert_eq!(ulysses.groups, [vec![3, 1], vec![2, 0]]);
        assert_eq!(gather.groups, [vec![3, 2], vec![1, 0]]);
        assert!(tensor.groups.is_empty());
    }
}

/// A denoising rank holds the condition encoders whenever the deployment places them, whichever
/// ranks their block names: in a group whose Ulysses-2 denoiser spans both ranks and whose latent
/// encoder names rank 1 alone, both denoising ranks profile the keyframe openings their latent
/// preparation encodes, and size the condition products a keyframe request reads.
#[test]
#[ignore = "reads the headers of a released FastH3 checkpoint, which the repository does not hold"]
fn every_denoising_rank_encodes_the_conditions_of_its_requests() {
    let mut launch = video_launch();
    let mut group = launch.engine_config.parallel.worker_groups[0].clone();
    group.ranks = (0..2)
        .map(|device| WorkerRank {
            host: "localhost".to_owned(),
            device: proto::config::RankDevice::cuda(device as u32),
        })
        .collect();
    let transformer = group.blocks.get_mut("transformer").unwrap();
    transformer.ranks = vec![1, 0];
    transformer.sequence_parallel = proto::config::SequenceParallel::Ulysses {
        ulysses_degree: 2,
        projection: Default::default(),
        projection_rows: None,
    };
    group.blocks.get_mut("latent_encoder").unwrap().ranks = vec![1];
    launch.engine_config.parallel.worker_groups = vec![group];
    launch.devices = vec![0, 1];
    launch.world_size = 2;

    let family = crate::fixtures::video_family(&crate::fixtures::checkpoint(&launch));
    let model_runner = ModelRunner::of(&launch, family).unwrap();
    let ranks = load_ranks(model_runner.ranks().unwrap(), META, &launch, Meeting::Local).unwrap();

    let pixels = pipeline().kind(Product::ConditionPixels).unwrap();
    for rank in &ranks {
        let video = rank.video().unwrap();
        let largest = video
            .capacity
            .media_bytes
            .iter()
            .map(|(_, _, bytes)| bytes[pixels])
            .max();
        assert!(
            largest > Some(0),
            "rank {} sizes no condition pixels",
            rank.model_runner.rank()
        );
    }
}

/// The launch of [`fast_h3`] over two devices of one process, each the one rank of a group: the
/// `text` group encodes prompts on device 0, and the `flow` group serves every other phase on
/// device 1.
fn split_launch() -> EngineArgs {
    let mut launch = video_launch();
    let one = || BlockConfig::parallel(vec![0]);
    let dealt = || BlockConfig {
        distribution: Some(BlockDistribution::TemporalUnits),
        ..one()
    };
    let group = |id: &str, device: &str, blocks: BTreeMap<String, BlockConfig>| WorkerGroupConfig {
        id: WorkerGroupId(id.to_owned()),
        role: Default::default(),
        copies: 1,
        ranks: vec![WorkerRank {
            host: "localhost".to_owned(),
            device: device.parse().unwrap(),
        }],
        blocks,
        queue_depth: 2,
        mem_fraction_static: None,
    };
    let text = group(
        "text",
        "cuda:0",
        BTreeMap::from([("text_encoder".to_owned(), one())]),
    );
    let flow = group(
        "flow",
        "cuda:1",
        BTreeMap::from([
            ("transformer".to_owned(), one()),
            ("video_decoder".to_owned(), dealt()),
            ("audio_decoder".to_owned(), dealt()),
            ("latent_encoder".to_owned(), dealt()),
            ("video_codec".to_owned(), dealt()),
            ("muxer".to_owned(), one()),
            ("media_reader".to_owned(), one()),
        ]),
    );
    launch.engine_config.parallel.worker_groups = vec![text, flow];
    launch.devices = vec![0, 1];
    launch.world_size = 2;
    launch
}

/// A group that places the latent encoder alone names no phase, since the denoising ranks'
/// latent preparation computes its work: its rank opens and its worker serves nothing, beside
/// the groups that serve every phase.
#[test]
#[ignore = "reads the headers of a released FastH3 checkpoint, which the repository does not hold"]
fn a_group_of_no_phase_spawns_a_worker_that_serves_nothing() {
    let server = StorageServer::start();
    let mut launch = split_launch();
    let mut encoder = launch.engine_config.parallel.worker_groups[0].clone();
    encoder.id = WorkerGroupId("latent_encoder".to_owned());
    encoder.ranks[0].device = proto::config::RankDevice::cuda(2);
    encoder.blocks =
        BTreeMap::from([("latent_encoder".to_owned(), BlockConfig::parallel(vec![0]))]);
    launch.engine_config.parallel.worker_groups.push(encoder);
    launch.devices = vec![0, 1, 2];
    launch.world_size = 3;

    let family = crate::fixtures::video_family(&crate::fixtures::checkpoint(&launch));
    let model_runner = ModelRunner::of(&launch, family).unwrap();
    let mut ranks =
        load_ranks(model_runner.ranks().unwrap(), META, &launch, Meeting::Local).unwrap();
    assert_eq!(ranks[2].video().unwrap().capacity.phases, 0);

    let open = layout(&launch, &ranks).unwrap();
    let mut client =
        StorageClient::connect_head(&server.socket, DEPLOYMENT, launch.epoch, launch.engine)
            .unwrap();
    let pairs = client.open(open.clone()).unwrap();
    let opened = client.session().unwrap().1.clone();
    open_ranks(&mut ranks, &open, &opened).unwrap();
    let (_, spawned) = spawn(
        &mut ranks,
        (&open, &opened),
        &|group| client.completed_registers(group, &pairs),
        Vec::new(),
    )
    .unwrap();
    assert_eq!(spawned.len(), 3);
    drop(spawned);
    client.close().unwrap();
}

#[test]
#[ignore = "reads the headers of a released FastH3 checkpoint, which the repository does not hold"]
fn the_conditioning_lies_with_the_text_encoder_and_the_denoising_group_reads_it() {
    let server = StorageServer::start();
    let launch = split_launch();

    let family = crate::fixtures::video_family(&crate::fixtures::checkpoint(&launch));
    let model_runner = ModelRunner::of(&launch, family).unwrap();
    let mut ranks =
        load_ranks(model_runner.ranks().unwrap(), META, &launch, Meeting::Local).unwrap();
    assert_eq!(ranks.len(), 2);
    assert_eq!(
        ranks[0].video().unwrap().row,
        0,
        "the text group denoises nothing"
    );
    assert!(ranks[1].video().unwrap().row > 0);

    // One scheduler of both groups. The text group writes the conditioning into its rank's
    // product buffer alone and reads the vision pixels the flow group's media read writes; the
    // flow group writes every other product into its rank's buffer and reads the conditioning
    // where the text group wrote it.
    let open = layout(&launch, &ranks).unwrap();
    assert_eq!(open.schedulers, vec![vec![GroupId(0), GroupId(1)]]);
    let region = |name: &str| {
        let index = open.regions.iter().position(|region| region.name == name);
        u8::try_from(index.unwrap_or_else(|| panic!("no region {name}"))).unwrap()
    };
    let (text_buffer, flow_buffer) = (region("products 1 0"), region("products 1 1"));
    let (text, flow) = (&open.groups[0], &open.groups[1]);
    for (kind, spec) in pipeline().products.iter().enumerate() {
        let name = spec.product.name();
        let (texts, flows) = match spec.product {
            Product::Conditioning => (vec![text_buffer], vec![text_buffer]),
            Product::VisionPixels => (vec![flow_buffer], vec![flow_buffer]),
            _ => (Vec::new(), vec![flow_buffer]),
        };
        assert_eq!(text.regions[kind], texts, "{name} on the text group");
        assert_eq!(flow.regions[kind], flows, "{name} on the flow group");
    }

    // Both ranks open, each reaching the other's buffer, and a worker serves each group.
    let mut client =
        StorageClient::connect_head(&server.socket, DEPLOYMENT, launch.epoch, launch.engine)
            .unwrap();
    let mut pairs = client.open(open.clone()).unwrap();
    let opened = client.session().unwrap().1.clone();
    assert!(open_ranks(&mut ranks, &open, &opened).unwrap().is_empty());
    let (workers, spawned) = spawn(
        &mut ranks,
        (&open, &opened),
        &|group| client.completed_registers(group, &pairs),
        Vec::new(),
    )
    .unwrap();
    assert_eq!(spawned.len(), 2);

    // A request's conditioning, allocated for its owner on the text group in the text rank's
    // buffer, is mapped into the flow group's tables under the request's slot there.
    let pair = &mut pairs[0];
    let mut slots = Vec::new();
    for (number, (owner, group)) in [(1, (OwnerId(1), GroupId(0))), (2, (OwnerId(2), GroupId(1)))] {
        let attach = Request::Attach { owner, group };
        let attached = ask(pair, number, &attach);
        let Completion::Attached { slot } = attached else {
            panic!("the owner is attached: {attached:?}");
        };
        succeeded(workers.map(group, slot, RequestId(number), attach, attached));
        slots.push(slot);
    }
    let conditioning = pipeline().kind(Product::Conditioning).unwrap();
    let allocate = Request::Allocate {
        owner: OwnerId(1),
        class: u8::try_from(conditioning).unwrap(),
        at: 3,
        count: 1,
        units: 2,
    };
    let allocated = ask(pair, 3, &allocate);
    let Completion::Allocated { runs, .. } = &allocated else {
        panic!("a block is allocated: {allocated:?}");
    };
    assert_eq!(
        *runs,
        vec![(opened.regions[usize::from(text_buffer)].0, 0, 2)]
    );
    for (group, slot) in [(GroupId(0), slots[0]), (GroupId(1), slots[1])] {
        let mapped = workers.map(
            group,
            slot,
            RequestId(3),
            allocate.clone(),
            allocated.clone(),
        );
        succeeded(mapped);
    }

    drop(workers);
    drop(spawned);
    client.close().unwrap();
}

/// The launch of [`fast_h3`] as `testkit::layouts::fasth3_dp8_text_tp8` places it on one host of
/// eight devices: the `text` group's eight ranks encode prompts eight-way tensor
/// parallel, and eight one-rank `flow` replicas serve every other phase, replica `i` on the
/// device of text rank `i`.
fn dp8_launch() -> EngineArgs {
    let mut launch = video_launch();
    launch.engine_config.parallel.worker_groups =
        testkit::layouts::fasth3_dp8_text_tp8("localhost");
    launch.devices = (0..8).collect();
    launch.world_size = 8;
    launch
}

#[test]
#[ignore = "reads the headers of a released FastH3 checkpoint, which the repository does not hold"]
fn a_device_holds_a_rank_of_the_text_group_and_one_of_a_flow_replica() {
    let server = StorageServer::start();
    let launch = dp8_launch();
    assert_eq!(launch.engine_config.parallel.worker_groups.len(), 9);

    // Sixteen ranks, two on each device: text rank `i` and the rank of flow replica `i`.
    let family = crate::fixtures::video_family(&crate::fixtures::checkpoint(&launch));
    let model_runner = ModelRunner::of(&launch, family).unwrap();
    let placed = model_runner.ranks().unwrap();
    assert_eq!(placed.len(), 16);
    for device in 0..8 {
        let on: Vec<u32> = placed
            .iter()
            .filter(|rank| rank.has_single_device(platform::DeviceId(device)))
            .map(ModelRunner::rank)
            .collect();
        assert_eq!(on, [device as u32, 8 + device as u32], "device {device}");
    }
    let mut ranks = load_ranks(placed, META, &launch, Meeting::Local).unwrap();
    for (index, rank) in ranks.iter().enumerate() {
        let denoises = rank.video().unwrap().row > 0;
        assert_eq!(denoises, index >= 8, "rank {index}");
    }

    // One scheduler of the nine groups; a product buffer per rank; a host region's unit is one
    // part, the one host copy of a block one rank holds whole.
    let open = layout(&launch, &ranks).unwrap();
    assert_eq!(
        open.schedulers,
        vec![(0..9).map(GroupId).collect::<Vec<_>>()]
    );
    let region = |name: &str| {
        let index = open.regions.iter().position(|region| region.name == name);
        u8::try_from(index.unwrap_or_else(|| panic!("no region {name}"))).unwrap()
    };
    for rank in 0..16 {
        region(&format!("products 1 {rank}"));
    }
    for host in ["host encoders", "host latents"] {
        let stated = open
            .regions
            .iter()
            .find(|region| region.name.starts_with(host));
        let stated = stated.unwrap_or_else(|| panic!("no region {host}"));
        assert_eq!(stated.unit_bytes, stated.part_bytes, "{host}");
    }

    // The conditioning lies with text rank 0 alone, where every flow replica reads it.
    let conditioning = pipeline().kind(Product::Conditioning).unwrap();
    let text_buffer = region("products 1 0");
    for group in &open.groups {
        assert_eq!(group.regions[conditioning], vec![text_buffer]);
    }

    // The session opens, every rank opens its own memory, two of them on each device, and an
    // worker serves each rank.
    let mut client =
        StorageClient::connect_head(&server.socket, DEPLOYMENT, launch.epoch, launch.engine)
            .unwrap();
    let mut pairs = client.open(open.clone()).unwrap();
    let opened = client.session().unwrap().1.clone();
    assert!(open_ranks(&mut ranks, &open, &opened).unwrap().is_empty());
    let (workers, spawned) = spawn(
        &mut ranks,
        (&open, &opened),
        &|group| client.completed_registers(group, &pairs),
        Vec::new(),
    )
    .unwrap();
    assert_eq!(spawned.len(), 16);

    // A request's conditioning, allocated for its owner on the text group in text rank 0's
    // buffer, is mapped into the tables of the flow replica that serves the request, whose ranks
    // share text rank 0's device or not.
    let pair = &mut pairs[0];
    let mut slots = Vec::new();
    for (number, (owner, group)) in [(1, (OwnerId(1), GroupId(0))), (2, (OwnerId(2), GroupId(4)))] {
        let attach = Request::Attach { owner, group };
        let attached = ask(pair, number, &attach);
        let Completion::Attached { slot } = attached else {
            panic!("the owner is attached: {attached:?}");
        };
        succeeded(workers.map(group, slot, RequestId(number), attach, attached));
        slots.push(slot);
    }
    let allocate = Request::Allocate {
        owner: OwnerId(1),
        class: u8::try_from(conditioning).unwrap(),
        at: 3,
        count: 1,
        units: 2,
    };
    let allocated = ask(pair, 3, &allocate);
    let Completion::Allocated { runs, .. } = &allocated else {
        panic!("a block is allocated: {allocated:?}");
    };
    assert_eq!(
        *runs,
        vec![(opened.regions[usize::from(text_buffer)].0, 0, 2)]
    );
    for (group, slot) in [(GroupId(0), slots[0]), (GroupId(4), slots[1])] {
        let mapped = workers.map(
            group,
            slot,
            RequestId(3),
            allocate.clone(),
            allocated.clone(),
        );
        succeeded(mapped);
    }

    // What the groups state: the text group encodes prompts, and each replica every other phase.
    let stated = capacities(&ranks, &open, (&[], Vec::new())).unwrap();
    assert_eq!(stated.len(), 9);
    for (id, capacity) in &stated {
        let text = *id == GroupId(0);
        assert_eq!(capacity.serves(Phase::TextEncode), text, "group {}", id.0);
        assert_eq!(capacity.serves(Phase::Denoise), !text, "group {}", id.0);
    }

    drop(workers);
    drop(spawned);
    client.close().unwrap();
}

/// A two-host layout of `testkit::layouts`, whose leader is the host it is given.
type Layout = fn(&str) -> Vec<WorkerGroupConfig>;

mod media;
mod unit;
