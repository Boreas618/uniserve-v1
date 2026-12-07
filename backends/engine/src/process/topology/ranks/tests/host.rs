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
/// out as `cache`, on a host whose host tier may take every byte it asks for.
fn session(launch: &EngineArgs, cache: &CacheLayout, tensor: u32) -> Open {
    text_layout(launch, (cache, UNITS, UNIT), tensor, (4, 1 << 20), u64::MAX).unwrap()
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
        let mut head = StorageClient::connect_head(
            &server.socket,
            DEPLOYMENT,
            epoch,
            epoch,
            server.claim(epoch),
        )
        .unwrap();
        if let Err(error) = head.open(open) {
            panic!(
                "the epoch of layout {:?} is refused: {error:#}",
                layouts[index]
            );
        }
        if let Some(mut serving) = previous.replace(head) {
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
        let mut head = StorageClient::connect_head(
            &server.socket,
            DEPLOYMENT,
            epoch,
            epoch,
            server.claim(epoch),
        )
        .unwrap();
        if let Err(error) = head.open(open) {
            panic!("the epoch {epoch} is refused: {error:#}");
        }
        if let Some(mut serving) = previous.replace(head) {
            serving.close().unwrap();
        }
    }
    previous.unwrap().close().unwrap();
}

/// A class with a field stored in E4M3 keeps its per-page scales beside the arena's pages, which
/// a host copy of the pages would not carry: it has no host region, while the recurrent state,
/// kept in its declared type, has one.
#[test]
fn a_class_stored_in_e4m3_has_no_host_region() {
    let launch = layout_launch(2, 1);
    let cache = rank_cache(2, DType::F8E4M3);
    let open = session(&launch, &cache, 2);

    assert_eq!(
        open.classes[0].host, None,
        "the attention context's pages carry no scales"
    );
    let (region, _) = open.classes[1].host.expect("the state has a host region");
    assert!(
        open.regions[usize::from(region)]
            .name
            .starts_with("host kv 1 ")
    );
    assert!(open.groups[0].parts[0].is_empty());
    assert_eq!(open.groups[0].parts[1].len(), 2);
}

/// The host tier's size: `host_ratio` times the deployment's device cache, every scheduler's
/// arena counted, shared evenly by the classes; bounded together by the host memory the layout is
/// given, every class keeping the same share; `host_gib` the tier's bytes over a block's on every
/// rank, which the host memory does not bound.
#[test]
fn host_ratio_and_host_gib_size_the_host_regions() {
    let units = |open: &Open| -> Vec<u32> {
        host_regions(open, 2)
            .iter()
            .map(|region| region.units)
            .collect()
    };
    let cache = rank_cache(2, DType::BF16);
    let bytes = block_bytes(&cache);
    let arena = u64::from(UNITS) * UNIT;

    // Two schedulers of TP2 groups, at the default ratio of 2: each class takes half of twice the
    // blocks both arenas would hold of it.
    let mut launch = layout_launch(2, 2);
    let ratio = launch.engine_config.kv_cache.host_ratio;
    let open = session(&launch, &cache, 2);
    let expected: Vec<u32> = bytes
        .iter()
        .map(|bytes| ((arena / bytes * 2) as f64 * ratio / 2.0) as u32)
        .collect();
    assert_eq!(units(&open), expected);

    // Bounded to a quarter of what the classes ask for, each keeps a quarter of its blocks.
    let asked: u64 = expected
        .iter()
        .zip(&bytes)
        .map(|(units, bytes)| u64::from(*units) * bytes * 2)
        .sum();
    let bounded = text_layout(&launch, (&cache, UNITS, UNIT), 2, (4, 1 << 20), asked / 4).unwrap();
    let quarter: Vec<u32> = expected
        .iter()
        .map(|units| (u128::from(*units) * u128::from(asked / 4) / u128::from(asked)) as u32)
        .collect();
    assert_eq!(units(&bounded), quarter);
    assert_eq!(
        host_regions(&bounded, 2)
            .iter()
            .map(|region| &region.name)
            .collect::<Vec<_>>(),
        host_regions(&open, 2)
            .iter()
            .map(|region| &region.name)
            .collect::<Vec<_>>(),
        "a region's name is no part of its size"
    );

    // One GiB over the classes: each class takes its half over a block's bytes on both ranks,
    // however little host memory the layout is given.
    launch.engine_config.kv_cache.host_gib = Some(std::num::NonZeroU64::MIN);
    let stated = text_layout(&launch, (&cache, UNITS, UNIT), 2, (4, 1 << 20), 0).unwrap();
    let expected: Vec<u32> = bytes
        .iter()
        .map(|bytes| ((1u64 << 30) / (bytes * 2 * 2)) as u32)
        .collect();
    assert_eq!(units(&stated), expected);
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

/// Temporary switch-time host regions set sparse `limit` from observed resident blocks (clamped
/// within `host_budget`), pin only page-aligned `needed` tail blocks upfront, and grow `units`
/// incrementally in place when later reclaims in the same switch need more slots.
#[test]
fn switch_host_attachments_size_from_tail_and_grow_incrementally() {
    const PAGE_SIZE: u64 = 65_536;
    let mut launch = layout_launch(2, 1);
    launch.engine_config.kv_cache.host_tier = false;
    let cache = rank_cache(2, DType::BF16);
    let bytes = block_bytes(&cache);
    let open = session(&launch, &cache, 2);

    // 6,785 resident blocks in class 0, but only 12 tail blocks past the reclaim bound -> sparse
    // limit = 6,785 while active pinned units = page_aligned(12), NOT 6,785! Class 1 has 0 tail
    // blocks so it is not attached at all.
    let none = std::collections::BTreeMap::new();
    let first = super::super::layout::switch_host_attachments(
        &launch.engine_config,
        &cache,
        &open,
        &[12, 0],
        &[6_785, 500],
        &none,
        1 << 40,
        PAGE_SIZE,
    )
    .unwrap();
    assert_eq!(first.len(), 1);
    assert_eq!(first[0].class, 0);
    assert!(!first[0].is_growth);
    assert_eq!(first[0].attachment.region.limit, 6_785);
    let expected_first_active =
        crate::storage::pool::host_pages::page_aligned_units(12, 6_785, bytes[0], PAGE_SIZE);
    assert_eq!(first[0].attachment.region.units, expected_first_active);
    assert!(first[0].attachment.region.units < 6_785);
    assert_eq!(first[0].limit_bytes, 6_785 * bytes[0] * 2);

    // A follow-up reclaim still covered by already-pinned units emits no growth for class 0, while
    // newly needed class 1 attaches at its exact tail count.
    let attached = std::collections::BTreeMap::from([(0u8, (expected_first_active, 6_785u32))]);
    let second = super::super::layout::switch_host_attachments(
        &launch.engine_config,
        &cache,
        &open,
        &[expected_first_active, 5],
        &[6_785, 500],
        &attached,
        1 << 40,
        PAGE_SIZE,
    )
    .unwrap();
    assert_eq!(second.len(), 1);
    assert_eq!(second[0].class, 1);
    assert!(!second[0].is_growth);
    assert_eq!(second[0].attachment.region.limit, 500);
    let expected_class1_active =
        crate::storage::pool::host_pages::page_aligned_units(5, 500, bytes[1], PAGE_SIZE);
    assert_eq!(second[0].attachment.region.units, expected_class1_active);

    // Growing class 0 past `expected_first_active` emits an in-place growth plan with `limit_bytes = 0`.
    let grown = super::super::layout::switch_host_attachments(
        &launch.engine_config,
        &cache,
        &open,
        &[expected_first_active + 40, 0],
        &[6_785, 500],
        &attached,
        1 << 40,
        PAGE_SIZE,
    )
    .unwrap();
    assert_eq!(grown.len(), 1);
    assert_eq!(grown[0].class, 0);
    assert!(grown[0].is_growth);
    assert_eq!(grown[0].limit_bytes, 0);
    assert_eq!(grown[0].attachment.region.limit, 6_785);
    assert!(grown[0].attachment.region.units >= expected_first_active + 40);

    // Tight host budget proportionally clamps both classes so combined limit bytes stay within budget.
    let full = 20 * bytes[0] * 2 + 10 * bytes[1] * 2;
    let budget = full / 4;
    let clamped = super::super::layout::switch_host_attachments(
        &launch.engine_config,
        &cache,
        &open,
        &[4, 2],
        &[20, 10],
        &none,
        budget,
        PAGE_SIZE,
    )
    .unwrap();
    assert_eq!(clamped.len(), 2);
    let total: u64 = clamped.iter().map(|plan| plan.limit_bytes).sum();
    assert!(total <= budget, "total {total} exceeded budget {budget}");
}

#[test]
fn page_aligned_units_matches_gdn_and_kv_arm64_page_boundaries() {
    use crate::storage::pool::host_pages::page_aligned_units;

    const ARM64_PAGE: u64 = 65_536;
    // Attention KV (`655,360 B` = 10 × 64 KiB): stride = 1 unit (exact).
    assert_eq!(page_aligned_units(17, 11_276, 655_360, ARM64_PAGE), 17);
    // GDN (`16,097,280 B`, gcd with 65,536 is 8,192): stride = 8 units (122.8 MiB), so every block
    // lies strictly inside one `cuMemHostRegister_v2` slice without crossing a boundary.
    assert_eq!(page_aligned_units(1, 6_785, 16_097_280, ARM64_PAGE), 8);
    assert_eq!(page_aligned_units(20, 6_785, 16_097_280, ARM64_PAGE), 24);
    assert_eq!(page_aligned_units(88, 6_785, 16_097_280, ARM64_PAGE), 88);
    assert_eq!(
        (u64::from(page_aligned_units(20, 6_785, 16_097_280, ARM64_PAGE)) * 16_097_280)
            % ARM64_PAGE,
        0
    );
    // Final cap clamps cleanly at `limit` when the next page-aligned multiple exceeds `limit`.
    assert_eq!(
        page_aligned_units(6_784, 6_785, 16_097_280, ARM64_PAGE),
        6_784
    );
    assert_eq!(
        page_aligned_units(6_785, 6_785, 16_097_280, ARM64_PAGE),
        6_785
    );
    assert_eq!(
        page_aligned_units(6_781, 6_782, 16_097_280, ARM64_PAGE),
        6_782
    );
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
    let media_open = text_layout(&launch, (&media_cache, 20, UNIT), 2, (1, 0), 0).unwrap();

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
        text_layout(&launch, (&hybrid_cache, UNITS, UNIT), 2, (4, 1 << 20), 0).unwrap();
    assert_eq!(hybrid_open.groups[0].regions[0].len(), 2);
    assert_eq!(hybrid_open.groups[0].regions[1].len(), 2);
    let kv_ro = usize::from(hybrid_open.groups[0].regions[0][1]);
    assert!(hybrid_open.regions[kv_ro].name.ends_with(" ro"));
}
