//! The host KV regions a session's layout states for the parallel layouts a deployment takes, and
//! what a Storage Server makes of the layouts of two epochs of one deployment.

use std::collections::BTreeMap;
use std::num::NonZeroUsize;

use proto::config::{DEFAULT_BLOCK, DeviceKind, EngineArgs, WorkerGroupConfig};
use storage::runtime::{Medium, Open, Region};
use tensor::DType;
use testkit::serving::{DEPLOYMENT, StorageServer, launch};

use crate::process::topology::ranks::text_layout;
use crate::storage::client::StorageClient;
use crate::storage::context::{ContextLayout, StateField};
use crate::storage::pool::CacheLayout;

/// The key-value heads of the fixture's model, which a group of `tensor` ranks splits evenly.
const HEADS: usize = 4;

/// The arena units each rank of the fixture's layouts holds, of [`UNIT`] bytes.
const UNITS: u32 = 64;

/// The bytes of one arena unit.
const UNIT: u64 = 2 << 20;

/// A launch of the fixture's model on one host in `data_parallel` worker groups of `tensor`
/// ranks each, each group its own scheduler's.
fn layout_launch(tensor: usize, data_parallel: usize) -> EngineArgs {
    let mut launch = launch();
    let parallel = &mut launch.engine_config.parallel;
    parallel.tensor_parallel_size = NonZeroUsize::new(tensor).unwrap();
    parallel.data_parallel_size = NonZeroUsize::new(data_parallel).unwrap();
    parallel.worker_groups = WorkerGroupConfig::data_parallel(
        &["localhost".to_owned()],
        DeviceKind::Cuda,
        data_parallel,
        tensor,
        2,
        WorkerGroupConfig::single_block(DEFAULT_BLOCK, tensor),
    );
    launch
}

/// What one rank of a group of `tensor` ranks lays out: an attention context of [`HEADS`] heads
/// over two layers, of which the rank keeps its share, and a recurrent state of the same share,
/// in 64-position blocks stored in `stored`.
fn rank_cache(tensor: usize, stored: DType) -> CacheLayout {
    rank_cache_of(HEADS, tensor, stored)
}

/// [`rank_cache`] of a model of `kv_heads` key-value heads: a rank keeps `kv_heads / tensor` of
/// them, or one when the group has more ranks than heads (each head then replicated on
/// `tensor / kv_heads` ranks).
fn rank_cache_of(kv_heads: usize, tensor: usize, stored: DType) -> CacheLayout {
    let heads = (kv_heads / tensor).max(1);
    let field = |name: &str, dim: usize| StateField {
        name: name.to_owned(),
        dtype: DType::BF16,
        dims: vec![heads, dim],
    };
    let attention = ContextLayout::appended_planes(
        "kv",
        (0, 0),
        2,
        vec![field("keys", 64), field("values", 64)],
    );
    let state = ContextLayout::overwritten("state", 0, vec![vec![field("conv", 128)]; 2]);
    CacheLayout::new(&[attention, state], 64, stored).unwrap()
}

/// The layout of the session of `launch`'s groups of `tensor` ranks, each rank laying its cache
/// out as `cache`.
fn session(launch: &EngineArgs, cache: &CacheLayout, tensor: u32) -> Open {
    text_layout(launch, (cache, UNITS, UNIT), tensor, (4, 1 << 20), None).unwrap()
}

/// The bytes one block of each class of `cache` takes on one rank: its pages, back to back.
fn block_bytes(cache: &CacheLayout) -> Vec<u64> {
    cache
        .classes
        .iter()
        .map(|class| class.pages().iter().map(|(bytes, _)| bytes).sum())
        .collect()
}

/// The host region of each of the session's first `classes` classes, which every one of them has.
fn host_regions(open: &Open, classes: usize) -> Vec<&Region> {
    open.classes[..classes]
        .iter()
        .map(|class| {
            let (region, units) = class.host.expect("a context class has a host region");
            assert_eq!(units, 1, "a host copy of a block takes one unit");
            &open.regions[usize::from(region)]
        })
        .collect()
}

/// TP1, TP2, TP4 and DEP4 (four one-rank groups, each its own scheduler's): each context class
/// has one host region, which every group and scheduler of the deployment copies with, whose unit
/// is one block split over a group's ranks, one rank's pages a part, and a group's member `i`
/// copies with part `i` on its host.
#[test]
fn each_layout_states_one_host_region_per_class_split_over_a_group_s_ranks() {
    for (tensor, data_parallel) in [(1, 1), (2, 1), (4, 1), (1, 4)] {
        let launch = layout_launch(tensor, data_parallel);
        let cache = rank_cache(tensor, DType::BF16);
        let open = session(&launch, &cache, tensor as u32);
        let layout = format!("TP{tensor} DP{data_parallel}");

        let classes = cache.classes.len();
        let regions = host_regions(&open, classes);
        let stated: Vec<&Region> = open
            .regions
            .iter()
            .filter(|region| region.tier == Medium::Host)
            .collect();
        assert_eq!(stated, regions, "{layout}: the classes' host regions alone");

        for (class, (region, bytes)) in regions.iter().zip(block_bytes(&cache)).enumerate() {
            assert!(
                region.name.starts_with(&format!("host kv {class} ")),
                "{layout}: {}",
                region.name
            );
            assert_eq!(
                region.part_bytes, bytes,
                "{layout}: one rank's pages a part"
            );
            assert_eq!(region.unit_bytes, bytes * tensor as u64, "{layout}");
            assert_eq!(
                (region.reserved, region.units),
                (0, region.limit),
                "{layout}"
            );
            assert!(region.units > 0, "{layout}");
        }

        // Every scheduler's group copies with the regions, each member with the part of its
        // index; a class without a host region names no part.
        assert_eq!(open.schedulers.len(), data_parallel, "{layout}");
        assert_eq!(open.groups.len(), data_parallel, "{layout}");
        let parts: Vec<(String, u32)> = (0..tensor as u32)
            .map(|part| ("localhost".to_owned(), part))
            .collect();
        for group in &open.groups {
            for class in 0..classes {
                assert_eq!(group.parts[class], parts, "{layout}: class {class}");
            }
            assert!(group.parts[classes..].iter().all(Vec::is_empty), "{layout}");
        }
    }
}

/// The layouts of one deployment never state one host region name with two shapes, so a Storage
/// Server opens an epoch of each after an epoch of another: TP2 after TP1 and TP4 after TP2,
/// where a region named alike would hold blocks split over another number of ranks. Layouts
/// whose ranks lay a block's part out alike, TP1 and DEP4, state the same regions.
#[test]
fn no_two_layouts_state_one_host_region_with_two_shapes_and_an_epoch_of_each_opens() {
    // Each layout an epoch of its own, launched by an engine of its own, in turn.
    let layouts = [(1, 1), (2, 1), (4, 1), (1, 4)];
    let opens: Vec<Open> = (1..)
        .zip(layouts)
        .map(|(epoch, (tensor, data_parallel))| {
            let mut launch = layout_launch(tensor, data_parallel);
            launch.epoch = epoch;
            launch.engine = epoch;
            session(&launch, &rank_cache(tensor, DType::BF16), tensor as u32)
        })
        .collect();

    // Every host region by name, with its shape as the buffer pool compares a restatement.
    let mut shapes: BTreeMap<&str, (u64, u64, u32)> = BTreeMap::new();
    for open in &opens {
        for region in open
            .regions
            .iter()
            .filter(|region| region.tier == Medium::Host)
        {
            let shape = (region.unit_bytes, region.part_bytes, region.reserved);
            let held = shapes.entry(&region.name).or_insert(shape);
            assert_eq!(*held, shape, "{} is stated with two shapes", region.name);
        }
    }
    let names = |open: &Open| -> Vec<String> {
        open.regions
            .iter()
            .filter(|region| region.tier == Medium::Host)
            .map(|region| region.name.clone())
            .collect()
    };
    assert_eq!(names(&opens[0]), names(&opens[3]), "TP1 and DEP4");
    assert_ne!(names(&opens[0]), names(&opens[1]), "TP1 and TP2");
    assert_ne!(names(&opens[1]), names(&opens[2]), "TP2 and TP4");

    // Epochs of TP1, TP2, TP4 and DEP4 in turn, each opened beside the one before it, as a
    // target epoch of another layout opens beside the serving one.
    let server = StorageServer::start();
    let mut previous: Option<StorageClient> = None;
    for (index, open) in opens.into_iter().enumerate() {
        let epoch = open.epoch;
        let head = StorageClient::connect_head(
            &server.socket,
            DEPLOYMENT,
            epoch,
            epoch,
            server.claim(epoch),
            crate::storage::client::StorageContext::default(),
        )
        .unwrap();
        if let Err(error) = head.open(open) {
            panic!(
                "the epoch of layout {:?} is refused: {error:#}",
                layouts[index]
            );
        }
        if let Some(serving) = previous.replace(head) {
            serving.close().unwrap();
        }
    }
    previous.unwrap().close().unwrap();
}

/// A model of fewer key-value heads than a group's ranks replicates its heads, so a rank of TP4
/// lays a block's part out as a rank of TP2 does while the block is split over twice the ranks:
/// the two layouts still state host regions of their own, and a Storage Server opens a TP4
/// epoch beside a TP2 one rather than refusing a region named alike with another unit size.
#[test]
fn a_layout_that_replicates_heads_states_host_regions_of_its_own_and_opens_beside() {
    let opens: Vec<Open> = (1..)
        .zip([2, 4])
        .map(|(epoch, tensor)| {
            let mut launch = layout_launch(tensor, 1);
            launch.epoch = epoch;
            launch.engine = epoch;
            let cache = rank_cache_of(2, tensor, DType::BF16);
            session(&launch, &cache, tensor as u32)
        })
        .collect();
    let host = |open: &Open| -> Vec<Region> {
        open.regions
            .iter()
            .filter(|region| region.tier == Medium::Host)
            .cloned()
            .collect()
    };
    let (tp2, tp4) = (host(&opens[0]), host(&opens[1]));
    assert!(!tp2.is_empty());
    // A rank's part is alike, the unit (the whole block over the ranks) is not.
    assert_eq!(tp2[0].part_bytes, tp4[0].part_bytes);
    assert_ne!(tp2[0].unit_bytes, tp4[0].unit_bytes);
    for region in &tp4 {
        assert!(
            tp2.iter().all(|other| other.name != region.name),
            "{} is stated by TP2 and TP4",
            region.name
        );
    }

    let server = StorageServer::start();
    let mut previous: Option<StorageClient> = None;
    for open in opens {
        let epoch = open.epoch;
        let head = StorageClient::connect_head(
            &server.socket,
            DEPLOYMENT,
            epoch,
            epoch,
            server.claim(epoch),
            crate::storage::client::StorageContext::default(),
        )
        .unwrap();
        if let Err(error) = head.open(open) {
            panic!("the epoch {epoch} is refused: {error:#}");
        }
        if let Some(serving) = previous.replace(head) {
            serving.close().unwrap();
        }
    }
    previous.unwrap().close().unwrap();
}

/// A class with fields stored in E4M3 keeps a scale per page and field beside the arena's pages:
/// its host region's unit holds a block whole on a rank, the block's pages and then the scales of
/// its two layers' keys and values, four F32s padded to 256 bytes, which every rank of a group
/// copies with. The recurrent state, kept in its declared type, takes its block's bytes.
#[test]
fn a_class_stored_in_e4m3_has_a_host_region_of_its_pages_and_scales() {
    let launch = layout_launch(2, 1);
    let cache = rank_cache(2, DType::F8E4M3);
    let open = session(&launch, &cache, 2);
    let regions = host_regions(&open, 2);
    let blocks = block_bytes(&cache);

    // Two layers' pages of 64 positions of two E4M3 heads of 64 keys and as many values.
    assert_eq!(blocks[0], 2 * 2 * 64 * 2 * 64);
    assert_eq!(regions[0].part_bytes, blocks[0] + 256);
    assert_eq!(regions[0].unit_bytes, 2 * (blocks[0] + 256));
    assert!(regions[0].name.starts_with("host kv 0 "));
    assert_eq!(regions[1].part_bytes, blocks[1]);
    assert_eq!(open.groups[0].parts[0].len(), 2);
    assert_eq!(open.groups[0].parts[1].len(), 2);
}

/// The host tier's size: `host_ratio` times the deployment's device cache, every scheduler's
/// arena counted, or `host_gib` over a block's bytes on every rank. Either is split over the
/// classes by what a cached prefix stores of each: with the default checkpoint interval of one
/// block, a block of the attention context and a checkpoint of the recurrent state per block, so
/// both classes hold as many blocks; with an interval of two blocks, two attention blocks per
/// checkpoint. Either size is stated as the options give it: the layout never lowers it to a share
/// of the host's memory, whose Storage Server admits or refuses the region's parts whole.
#[test]
fn host_ratio_and_host_gib_size_the_host_regions_by_what_a_prefix_stores() {
    let units = |open: &Open| -> Vec<u32> {
        host_regions(open, 2)
            .iter()
            .map(|region| region.units)
            .collect()
    };
    let cache = rank_cache(2, DType::BF16);
    let (attention, state) = match block_bytes(&cache)[..] {
        [attention, state] => (attention, state),
        ref other => panic!("two classes, got {other:?}"),
    };
    let arena = u64::from(UNITS) * UNIT;
    let gib = 1u64 << 30;

    // Two schedulers of TP2 groups, at the default ratio of 2: twice the blocks of a prefix both
    // arenas hold, a block of each class per block of positions.
    let mut launch = layout_launch(2, 2);
    let ratio = launch.engine_config.kv_cache.host_ratio;
    let open = session(&launch, &cache, 2);
    let blocks = (arena as f64 * 2.0 / (attention + state) as f64 * ratio) as u32;
    assert_eq!(units(&open), vec![blocks, blocks]);

    // One GiB: the blocks of a prefix it holds, each block of both classes on both ranks.
    launch.engine_config.kv_cache.host_gib = Some(std::num::NonZeroU64::MIN);
    let stated = session(&launch, &cache, 2);
    let blocks = (gib / ((attention + state) * 2)) as u32;
    assert_eq!(units(&stated), vec![blocks, blocks]);
    assert_eq!(
        host_regions(&stated, 2)
            .iter()
            .map(|region| &region.name)
            .collect::<Vec<_>>(),
        host_regions(&open, 2)
            .iter()
            .map(|region| &region.name)
            .collect::<Vec<_>>(),
        "a region's name is no part of its size"
    );

    // A checkpoint every two blocks: a prefix stores two attention blocks per checkpoint.
    launch.engine_config.kv_cache.checkpoint_interval = std::num::NonZeroU32::new(128).unwrap();
    let periods = gib / ((2 * attention + state) * 2);
    assert_eq!(
        units(&session(&launch, &cache, 2)),
        vec![(2 * periods) as u32, periods as u32]
    );
}

/// A deployment without a host tier, or without prefix caching, states no host KV region.
#[test]
fn no_host_tier_states_no_host_region() {
    let cache = rank_cache(1, DType::BF16);
    for (host_tier, prefix_caching) in [(false, true), (true, false)] {
        let mut launch = layout_launch(1, 1);
        launch.engine_config.kv_cache.host_tier = host_tier;
        launch.engine_config.kv_cache.prefix_caching = prefix_caching;
        let open = session(&launch, &cache, 1);
        assert!(open.classes.iter().all(|class| class.host.is_none()));
        assert!(
            open.regions
                .iter()
                .all(|region| region.tier != Medium::Host)
        );
    }
}

#[test]
fn overwritten_only_media_layout_omits_dual_ro_region_under_write_protection_always() {
    let mut launch = layout_launch(2, 1);
    launch.engine_config.kv_cache.write_protection = proto::config::WriteProtection::Always;
    launch.engine_config.kv_cache.host_tier = false;

    let video = ContextLayout::overwritten(
        "video",
        0,
        vec![vec![StateField {
            name: "latents".to_owned(),
            dtype: DType::F32,
            dims: vec![24, 1024],
        }]],
    );
    let audio = ContextLayout::overwritten(
        "audio",
        0,
        vec![vec![StateField {
            name: "latents".to_owned(),
            dtype: DType::F32,
            dims: vec![64, 603],
        }]],
    );
    let media_cache = CacheLayout::new(&[video, audio], 1, DType::F32).unwrap();
    let media_open = text_layout(&launch, (&media_cache, 20, UNIT), 2, (1, 0), None).unwrap();

    // Every overwritten class maps to a single writable KV region (no unused `ro` region).
    assert!(
        media_open
            .regions
            .iter()
            .all(|region| !region.name.ends_with(" ro")),
        "overwritten-only media layout must not create a read-only KV region: {:?}",
        media_open.regions
    );
    assert_eq!(media_open.groups[0].regions[0].len(), 1);
    assert_eq!(media_open.groups[0].regions[1].len(), 1);

    // Hybrid (appended + overwritten) layouts still retain `[kv_rw, kv_ro]` under Always.
    let hybrid_cache = rank_cache(2, DType::BF16);
    let hybrid_open =
        text_layout(&launch, (&hybrid_cache, UNITS, UNIT), 2, (4, 1 << 20), None).unwrap();
    assert_eq!(hybrid_open.groups[0].regions[0].len(), 2);
    assert_eq!(hybrid_open.groups[0].regions[1].len(), 2);
    let kv_ro = usize::from(hybrid_open.groups[0].regions[0][1]);
    assert!(hybrid_open.regions[kv_ro].name.ends_with(" ro"));
}

/// When `host_gib` is omitted (`host_ratio` auto-sizing), `text_layout` caps the host tier to
/// `host_room / 2` across `parts_per_host` (two-epoch coexistence invariant) so default
/// `host_ratio = 2.0` never requests more host RAM than the node can hold; an explicit `host_gib`
/// is kept verbatim and left to Storage Server admission.
#[test]
fn auto_host_ratio_clamps_to_half_of_live_host_room_while_explicit_host_gib_stays_exact() {
    let cache = rank_cache(2, DType::BF16);
    let [attention, state] = block_bytes(&cache)[..] else {
        panic!("expected two classes");
    };
    let period_bytes = attention + state;
    // TP2 single-host layout: 2 parts on this host.
    let mut launch = layout_launch(2, 2);
    launch.engine_config.kv_cache.host_gib = None;
    launch.engine_config.kv_cache.host_ratio = 2.0;

    // Supply a tight `host_room` equal to `2 * 10 * (period_bytes * 2)` so `host_room / 2` holds
    // exactly 10 periods across both local parts (far below the uncapped ratio count).
    let room = 2 * 10 * period_bytes * 2;
    let clamped = text_layout(&launch, (&cache, UNITS, UNIT), 2, (4, 1 << 20), Some(room)).unwrap();
    let clamped_units: Vec<u32> = host_regions(&clamped, 2)
        .iter()
        .map(|region| region.units)
        .collect();
    assert_eq!(clamped_units, vec![10, 10]);

    // Explicit `host_gib = 1` ignores `room` and keeps the operator's exact size (left to
    // Storage Server admission to accept or refuse cleanly).
    launch.engine_config.kv_cache.host_gib = Some(std::num::NonZeroU64::MIN);
    let explicit =
        text_layout(&launch, (&cache, UNITS, UNIT), 2, (4, 1 << 20), Some(room)).unwrap();
    let explicit_units: Vec<u32> = host_regions(&explicit, 2)
        .iter()
        .map(|region| region.units)
        .collect();
    let expected_explicit = ((1u64 << 30) / (period_bytes * 2)) as u32;
    assert_eq!(explicit_units, vec![expected_explicit, expected_explicit]);
}
