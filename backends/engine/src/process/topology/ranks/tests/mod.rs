//! A rank started on the meta device against a Storage Server in the test's process, in the
//! order a session opens before its ranks map memory.

use crate::worker::completion::{Status, Submission};
use hlse_core::contexts::Kind;
use proto::config::EngineArgs;
use storage::runtime::{Completion, GroupId, OwnerId, Request, RequestId};
use storage::{Interest, QueuePair};

use super::ModelRunner;
use super::load::{Loaded, TextRank};
use super::{
    Backing, LoadedRank, Meeting, bind, capacities, layout, load_ranks, open_ranks, spawn,
};
use crate::runner::graphs::Graphs;
use crate::runner::model::Model;
use crate::runner::step;
use crate::storage::client::StorageClient;
use crate::storage::pool::KvStorage;
use platform::Background;
use std::sync::Arc;
use testkit::LONG;
use testkit::serving::{DEPLOYMENT, SLOTS, StorageServer, launch};

/// The multiprocessors of the device each rank of the tests' starts stands in for, which a member
/// of an expert union states in its exchange's key: the count the exchange's own tests state.
const MULTIPROCESSORS: u32 = 148;

/// What the tests' starts load onto: nothing outside the process, each rank's device stating
/// [`MULTIPROCESSORS`], since the host need not hold the devices the launches name.
const META: Backing<'static> = Backing::Meta {
    multiprocessors: |_| Ok(MULTIPROCESSORS),
};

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
pub(crate) fn loaded(background: &Background, launch: &EngineArgs) -> Vec<LoadedRank> {
    // This fixture calls the rank loader directly. Its child threads inherit the launch's
    // kernel sources through the same epoch context as a full engine start.
    let sources = ops::SourceScope::new();
    let _guard = sources.enter();
    crate::modules::kernels::serve_in(&sources, launch).unwrap();
    let model_runner = ModelRunner::of(launch, None).unwrap();

    load_ranks(
        background,
        model_runner.ranks().unwrap(),
        META,
        launch,
        Meeting::Local,
    )
    .unwrap()
}

/// The layout of the session of `ranks`, `launch`'s ranks of one group of one rank.
fn stated(launch: &EngineArgs, ranks: &[LoadedRank]) -> storage::runtime::Open {
    layout(launch, ranks, None).unwrap()
}

/// The head of the engine of launch `generation` of `epoch` at `server`, under the deployment's
/// claim of the epoch, which the test makes as the engine's daemon would.
fn engine_head(server: &StorageServer, epoch: u64, generation: u64) -> StorageClient {
    StorageClient::connect_head(
        &server.socket,
        DEPLOYMENT,
        epoch,
        generation,
        server.claim(epoch),
        crate::storage::client::StorageContext::default(),
    )
    .unwrap()
}

#[test]
fn a_meta_rank_creates_its_region_s_segments_once_the_session_is_open_and_a_successor_maps_them() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let server = StorageServer::start();
        let launch = launch();

        // The rank's load to its division. A meta rank's arena holds the fewest units it serves
        // with: one unit holds a block of every page of its one appended context, and the arena
        // reserves none.
        let mut ranks = loaded(background, &launch);
        assert_eq!(ranks.len(), 1);
        let units = ranks[0].text().unwrap().units;
        assert_eq!(units, 1);

        // The session over the rank's layout: one scheduler of one group, whose dual KV regions
        // (`kv_rw` and `kv_ro` under default `write_protection = "always"`) state their numbering
        // and no segment, and ask for no unit, since none of their memory exists yet.
        let open = stated(&launch, &ranks);
        assert_eq!(open.schedulers, vec![vec![GroupId(0)]]);
        let group = &open.groups[0];
        assert_eq!(group.regions[0].len(), 2);
        let kv = usize::from(group.regions[0][0]);
        let kv_ro = usize::from(group.regions[0][1]);
        assert!(open.regions.iter().all(|region| region.segments.is_empty()));
        assert_eq!((open.regions[kv].units, open.regions[kv].limit), (0, units));
        assert_eq!(
            (open.regions[kv_ro].units, open.regions[kv_ro].limit),
            (0, units)
        );

        let client = engine_head(&server, launch.epoch, launch.engine);
        let mut pairs = client.open(open.clone()).unwrap();
        let opened = client.session().unwrap().1.clone();
        assert_eq!(pairs.len(), 1);
        assert!(
            opened.segments[kv].is_empty() && opened.segments[kv_ro].is_empty(),
            "no session named the regions before"
        );
        assert_eq!(opened.regions[kv].1, 0);
        assert_eq!(opened.regions[kv_ro].1, 0);
        assert_eq!(opened.regions[usize::from(group.slots)].1, SLOTS);

        // In dual-arena mode (`[kv_rw, kv_ro]`), `kv_rw` is epoch-private and unsegmented (0
        // segments granted to `BufferPool::segments`); only shared `kv_ro` segments are granted
        // (`units == 1` reserves all physical segments for `MutableArena`, so `ro_segments` is
        // empty here too).
        let created = open_ranks(background, &mut ranks, &open, &opened).unwrap();
        assert_eq!(created.len(), 2);
        let (region, segments) = &created[0];
        let (ro_region, ro_segments) = &created[1];
        assert_eq!(*region, open.regions[kv].name);
        assert_eq!(*ro_region, open.regions[kv_ro].name);
        assert!(segments.is_empty(), "dual kv_rw must stay unsegmented");
        let mut ro_next = 0;
        for &(segment, first, count) in ro_segments {
            assert_eq!(segment.epoch, launch.epoch);
            assert_eq!(first, ro_next);
            ro_next += count;
        }
        assert!(ro_next <= units);
        client.grant(region, segments).unwrap();
        client.grant(ro_region, ro_segments).unwrap();

        let host_parts = crate::storage::pool::host_pages::HostParts::default();
        bind(
            background,
            &mut ranks,
            &open,
            &opened,
            super::Placing::Here,
            &host_parts,
        )
        .unwrap();
        let (workers, spawned) = spawn(
            background,
            &mut ranks,
            (&open, &opened),
            &|group| client.completed_registers(group, &pairs),
            Vec::new(),
        )
        .unwrap();
        assert_eq!(spawned.len(), 1);

        // The arena grows into the granted segments: every unit's bytes of a rank's part.
        let pair = &mut pairs[0];
        let number = opened.regions[kv].0;
        let bytes = u64::from(units) * open.regions[kv].part_bytes;
        let resize = Request::SetTarget {
            arena: u32::from(number),
            bytes,
        };
        let resized = ask(pair, 1, &resize);
        assert_eq!(resized, Completion::Resized { bytes });

        // An owner attached to the group, mapped into the group's tables.
        let attach = Request::Attach {
            owner: OwnerId(1),
            group: GroupId(0),
        };
        let attached = ask(pair, 2, &attach);
        let Completion::Attached { slot } = attached else {
            panic!("the owner is attached: {attached:?}");
        };
        succeeded(workers.map(
            GroupId(0),
            vec![crate::scheduler::Mapping {
                slot,
                id: RequestId(2),
                request: Some(attach),
                completion: attached,
            }],
        ));

        // What the group's ranks state of it: prefill and decode on every slot, over its one
        // full-attention cache group of 64-token pages.
        let stated_capacities = capacities(&ranks, &open, (&[], Vec::new())).unwrap();
        assert_eq!(stated_capacities.len(), 1);
        let (id, capacity) = &stated_capacities[0];
        assert_eq!(*id, GroupId(0));
        for function in ["prefill", "decode"] {
            assert!(capacity.serves(function), "{function}");
            assert_eq!(capacity.rows(function), SLOTS);
        }
        for function in ["verify", "encode_image", "encode_latent"] {
            assert!(!capacity.serves(function), "{function}");
            assert_eq!(capacity.rows(function), 0);
        }
        assert_eq!(capacity.slots, SLOTS);
        assert_eq!(capacity.cache_groups.len(), 1);
        let (decl, block) = &capacity.cache_groups[0];
        assert_eq!(decl.kind, Kind::Append);
        assert_eq!(
            (decl.window, decl.by_content, decl.after, *block),
            (0, false, 0, 64)
        );

        // The group's one key chain roots at the seed of the page identity its cache states for the
        // weights the process serves, which a meta start loads none of.
        let identities = service::lock(&ranks[0].text().unwrap().cache)
            .page_identities(&crate::process::topology::binding::page_identity(&[]));
        let seeds: Vec<storage::Key> = identities.iter().map(storage::key::page_seed).collect();
        assert_eq!(capacity.seeds, seeds);
        assert_eq!(capacity.seeds.len(), 1);
        assert_ne!(capacity.seeds[0], storage::Key([0; 32]));
        assert_eq!(capacity.call_window, 2);
        assert_eq!(capacity.eos_token_ids, vec![2]);

        // A successor epoch of the same layout shares the `kv_ro` region and its segments, while
        // receiving its own epoch-private `kv_rw` region so live mutable offsets never leak across
        // epochs.
        let ro_number = opened.regions[kv_ro].0;
        let mut successor = launch.clone();
        successor.epoch = 2;
        successor.engine = 2;
        let mut successors = loaded(background, &successor);
        let next_open = stated(&successor, &successors);
        assert_ne!(next_open.regions[kv].name, open.regions[kv].name);
        assert_eq!(next_open.regions[kv_ro].name, open.regions[kv_ro].name);

        let next_client = engine_head(&server, 2, 2);
        let _next_pairs = next_client.open(next_open.clone()).unwrap();
        let next_opened = next_client.session().unwrap().1.clone();
        assert_ne!(next_opened.regions[kv].0, number);
        assert_eq!(next_opened.regions[kv].1, 0);
        assert_eq!(next_opened.regions[kv_ro].0, ro_number);
        assert_eq!(next_opened.segments[kv], *segments);

        let none = open_ranks(background, &mut successors, &next_open, &next_opened).unwrap();
        assert_eq!(
            none,
            vec![
                (next_open.regions[kv].name.clone(), Vec::new()),
                (open.regions[kv_ro].name.clone(), Vec::new()),
            ]
        );
        assert_eq!(next_opened.segments[kv_ro], *ro_segments);
        next_client.close().unwrap();

        // A successor of the same layout whose own division numbers its cache otherwise, as one
        // whose figure of its GPU's quota rounds to another count of segments does, still shares
        // `kv_ro` and aligns its private `kv_rw` limit to the buffer pool's authoritative `kv_ro`
        // numbering: its rank creates none, and lays its cache out over the regions' units.
        let mut measured = launch.clone();
        measured.epoch = 3;
        measured.engine = 3;
        let mut others = loaded(background, &measured);
        {
            let Loaded::Text(text) = &mut others[0].loaded;
            text.units = 2 * units;
            text.first = 2 * units;
        }
        let other_open = stated(&measured, &others);
        assert_ne!(other_open.regions[kv].name, open.regions[kv].name);
        assert_eq!(other_open.regions[kv_ro].name, open.regions[kv_ro].name);
        assert_eq!(other_open.regions[kv].limit, 2 * units);

        let other_client = engine_head(&server, 3, 3);
        let _other_pairs = other_client.open(other_open).unwrap();
        let (held, other_opened) = {
            let (held, responded) = other_client.session().unwrap();
            (held.clone(), responded.clone())
        };
        assert_eq!(other_opened.limits[kv], units);
        assert_eq!(other_opened.limits[kv_ro], units);
        assert_eq!(held.regions[kv].limit, units);
        assert_ne!(other_opened.regions[kv].0, number);
        assert_eq!(other_opened.regions[kv].1, 0);
        assert_eq!(other_opened.regions[kv_ro].0, ro_number);
        assert_eq!(other_opened.segments[kv], *segments);

        let none = open_ranks(background, &mut others, &held, &other_opened).unwrap();
        assert_eq!(
            none,
            vec![
                (held.regions[kv].name.clone(), Vec::new()),
                (open.regions[kv_ro].name.clone(), Vec::new()),
            ]
        );
        let cache = service::lock(&others[0].text().unwrap().cache);
        assert_eq!(cache.units(), units);
        drop(cache);
        other_client.close().unwrap();

        // The workers stop before the session closes.
        drop(workers);
        drop(spawned);
        client.close().unwrap();
    });
}

/// The text rank of `ranks`, the one rank of a text start, to set what its division decided.
fn text_rank(ranks: &mut [LoadedRank]) -> &mut TextRank {
    let Loaded::Text(text) = &mut ranks[0].loaded;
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
    platform::background::run(platform::Admission::Immediate, |background| {
        // A numbering of eight units, each a segment on the meta device, of which the lost
        // process's quota held three when it started.
        const NUMBERING: u32 = 8;
        const HELD: u32 = 3;

        let server = StorageServer::start();
        let launch = launch();

        // The lost process's start: `kv_rw` stays unsegmented (`segments == []`, epoch-private),
        // while `kv_ro` receives the shared `ImmutableArena` segments (`ro = 2` out of `HELD = 3`),
        // and its head grants `ro_segments`.
        let mut ranks = loaded(background, &launch);
        let (cache_layout, unit_bytes, slots, queue_depth) = {
            let text = ranks[0].text().unwrap();
            (
                Arc::clone(service::lock(&text.cache).layout()),
                text.unit,
                ranks[0].model_runner.slots(),
                ranks[0].model_runner.queue_depth().unwrap_or(2),
            )
        };
        let least = super::memory::fewest_units(&cache_layout, unit_bytes);
        let warm_rw = crate::storage::pool::dual_rw_working_segments(
            &cache_layout,
            slots,
            queue_depth,
            unit_bytes,
            NUMBERING,
        );
        text_rank(&mut ranks).units = NUMBERING;
        text_rank(&mut ranks).first = HELD;
        let open = stated(&launch, &ranks);
        let kv = usize::from(open.groups[0].regions[0][0]);
        let kv_ro = usize::from(open.groups[0].regions[0][1]);
        let lost = engine_head(&server, launch.epoch, launch.engine);
        let _lost_pairs = lost.open(open.clone()).unwrap();
        let opened = lost.session().unwrap().1.clone();
        let created = open_ranks(background, &mut ranks, &open, &opened).unwrap();
        assert_eq!(created.len(), 2);
        let (region, segments) = created[0].clone();
        let (ro_region, ro_segments) = created[1].clone();
        assert!(segments.is_empty(), "dual kv_rw must stay unsegmented");
        let initial_rw = warm_rw
            .min(crate::storage::pool::max_dual_rw_segments(HELD))
            .max(least.min(HELD))
            .min(HELD);
        let expected_ro = HELD.saturating_sub(initial_rw);
        assert_eq!(ro_segments.len(), expected_ro as usize);
        let ro_held = ro_segments.len() as u32;
        lost.grant(&region, &segments).unwrap();
        lost.grant(&ro_region, &ro_segments).unwrap();

        // The process is lost: its head's connection ends without closing the session.
        drop(ranks);
        drop(lost);

        // The relaunch, the next launch generation of the same epoch, divides the whole numbering
        // as free and replaces the lost process. The regions' tables state what that process
        // created.
        let mut relaunch = launch.clone();
        relaunch.engine = launch.engine + 1;
        let mut relaunched = loaded(background, &relaunch);
        text_rank(&mut relaunched).units = NUMBERING;
        text_rank(&mut relaunched).first = NUMBERING;
        text_rank(&mut relaunched).replaces = true;
        let relaunch_open = stated(&relaunch, &relaunched);
        let head = engine_head(&server, relaunch.epoch, relaunch.engine);
        let _pairs = head.open(relaunch_open.clone()).unwrap();
        let relaunch_opened = head.session().unwrap().1.clone();
        assert_eq!(relaunch_opened.segments[kv], segments);
        assert_eq!(relaunch_opened.segments[kv_ro], ro_segments);

        // It creates nothing for the head to grant: its ImmutableArena planes are the retained
        // segments its predecessor created, mapped, and the rest left given back.
        let none = open_ranks(
            background,
            &mut relaunched,
            &relaunch_open,
            &relaunch_opened,
        )
        .unwrap();
        assert_eq!(
            none,
            vec![
                (relaunch_open.regions[kv].name.clone(), Vec::new()),
                (ro_region.clone(), Vec::new())
            ]
        );
        let given_back: Vec<(u64, u32, bool)> = (0..NUMBERING)
            .map(|ordinal| (launch.epoch, ordinal, ordinal < ro_held))
            .collect();
        assert_eq!(plane_segments_of(&relaunched), given_back);
        head.close().unwrap();

        // A successor epoch of the same layout maps the same shared `ImmutableArena` segments and
        // creates the remaining `ro` segments past them that its quota holds as segments of its own
        // epoch, while keeping `kv_rw` unsegmented (epoch-private).
        let mut successor = launch.clone();
        successor.epoch = launch.epoch + 1;
        let mut successors = loaded(background, &successor);
        text_rank(&mut successors).units = NUMBERING;
        text_rank(&mut successors).first = NUMBERING;
        let successor_open = stated(&successor, &successors);
        let next = engine_head(&server, successor.epoch, successor.engine);
        let _next_pairs = next.open(successor_open.clone()).unwrap();
        let successor_opened = next.session().unwrap().1.clone();
        assert!(successor_opened.segments[kv].is_empty());
        assert_eq!(successor_opened.segments[kv_ro], ro_segments);

        let created = open_ranks(
            background,
            &mut successors,
            &successor_open,
            &successor_opened,
        )
        .unwrap();
        assert_eq!(created.len(), 2);
        let seed_rw = warm_rw.max(least.max(1)).min(NUMBERING.saturating_sub(1));
        let target_ro = NUMBERING
            .saturating_sub(seed_rw)
            .max(ro_held)
            .min(NUMBERING.saturating_sub(seed_rw));
        assert!(created[0].1.is_empty(), "dual kv_rw must stay unsegmented");
        let past_ro: Vec<(u64, u32)> = created[1]
            .1
            .iter()
            .map(|(segment, ..)| (segment.epoch, segment.ordinal))
            .collect();
        let own_ro: Vec<(u64, u32)> = (ro_held..target_ro)
            .map(|ordinal| (successor.epoch, ordinal))
            .collect();
        assert_eq!(past_ro, own_ro);
        assert_eq!(past_ro.len(), (target_ro - ro_held) as usize);
        next.close().unwrap();
    });
}

/// The fixture's launch over the released Qwen3.6 checkpoint, whose headers its ranks load,
/// proposing `drafts` draft tokens a verification: a model that keeps a recurrent state (its
/// gated delta networks) and declares a drafter (`mtp_num_hidden_layers`).
fn drafting(drafts: u32) -> EngineArgs {
    let mut launch = launch();
    launch.engine_config.model.model = testkit::assets::QWEN3_6_35B_A3B
        .snapshot()
        .to_string_lossy()
        .into_owned();
    launch.engine_config.speculative.num_speculative_tokens = Some(drafts);
    launch
}

/// The digest of `cache`'s layout: what names its device region, which an epoch's generations
/// keep.
fn layout_digest(cache: &std::sync::Mutex<KvStorage>) -> [u8; 32] {
    let mut digest = storage::key::Digest::new(b"layout");
    service::lock(cache).layout().digest(&mut digest);
    digest.finish()
}

/// A rank's arena lays out the draft cache of the drafter its checkpoint carries whether or not
/// its epoch speculates, in the same layout, and the spare pages of the request slots' state
/// rings for the strided steps of the drafts its epoch starts with, none without. A kernel generation that starts speculating on a
/// rank of no drafts makes the shape of its drafts, computing with the model of its drafts,
/// beside the serving one over the rank's own arena: the shape takes spare pages of its own, its
/// profile run steps through every verification bucket over them and the draft cache, and it
/// counts at least the bytes an arena of its drafts lays out in the storage its room is made
/// for. The serving arena is left as it was laid out.
#[test]
#[ignore = "[hw:checkpoint] reads the headers of a released Qwen3.6 checkpoint, which the repository does not hold"]
fn a_shape_that_starts_speculating_steps_through_spare_pages_of_its_own() {
    platform::background::run(platform::Admission::Immediate, |background| {
        use crate::runner::Runner as _;

        let speculating = loaded(background, &drafting(3));
        let serving = loaded(background, &drafting(0));
        let drafted = speculating[0].text().unwrap();
        let (rank, text) = (&serving[0], serving[0].text().unwrap());

        // One layout, the draft cache's class among its appended ones, whatever the drafts.
        assert_eq!(layout_digest(&text.cache), layout_digest(&drafted.cache));
        let appended = service::lock(&text.cache).layout().appended().count();
        assert_eq!(appended, 2, "keys and values, and the draft cache");

        // The spare pages each arena laid out at its open, and the bytes one page takes of every
        // layer field.
        let laid = |cache: &std::sync::Mutex<KvStorage>| {
            let cache = service::lock(cache);
            let per_token: u64 = cache.layout().fields.iter().map(|page| page.bytes).sum();
            (cache.step_counts().pages, per_token)
        };
        let (tokens, per_token) = laid(&drafted.cache);
        assert!(tokens > 0 && per_token > 0);
        // A verification step of three drafts continues each row from four tokens: each request
        // slot's ring is its live block and three spares.
        assert_eq!(tokens % 3, 0, "{tokens}");
        assert_eq!(laid(&text.cache).0, 0);

        // The serving rank's runner over its own arena, and the shape of three drafts measured
        // beside it with the model those drafts load.
        let inputs = step::ModelRunner::input_bytes(&text.config, text.model.as_ref()).unwrap();
        let graphs = Graphs::meta(Arc::clone(&rank.kernels), inputs);
        let runner = step::ModelRunner::over_cache(
            background,
            Arc::clone(&text.model),
            text.config.clone(),
            graphs,
            None,
            &text.cache,
        )
        .unwrap();
        let config = drafting(3).engine_config;
        let options =
            crate::process::topology::shapes::runner_options(&config, &config.graph_options())
                .unwrap();
        let model = Model::from_text(Arc::clone(&drafted.model));
        let measure = runner
            .measure(background, &options, Some(&model), &rank.kernels)
            .unwrap()
            .unwrap();
        let instance = &*measure.instance;
        instance.graphs().profile_run(instance).unwrap();

        assert!(
            measure.storage >= u64::from(tokens) * per_token,
            "the shape's storage of {} bytes holds no {tokens} spare pages of {per_token} bytes",
            measure.storage
        );
        assert_eq!(laid(&text.cache).0, 0);
    });
}

mod host;
mod unit;
