use super::*;

/// The launch of `checkpoint` for the main process of host `host` of the two-host deployment
/// `layout`, whose hosts are `rank-0`, the scheduler node's, and `rank-1`, four devices each: the
/// process serves from the first rank its host holds, in a world of every rank of the
/// deployment.
fn two_host_launch(layout: Layout, host: &str, checkpoint: &Path) -> EngineArgs {
    let mut launch = video_launch();
    let groups = layout("rank-0");
    let ranks: Vec<&WorkerRank> = groups.iter().flat_map(|group| &group.ranks).collect();
    launch.world_size = u32::try_from(ranks.len()).unwrap();
    launch.rank = u32::try_from(ranks.iter().position(|rank| rank.host == host).unwrap()).unwrap();

    launch.engine_config.model.model = checkpoint.to_string_lossy().into_owned();
    launch.engine_config.parallel.engine_host = "rank-0".to_owned();
    launch.engine_config.parallel.worker_groups = groups;
    launch.host = host.to_owned();
    launch.devices = vec![0, 1, 2, 3];
    launch
}

/// The launch and the ranks of the scheduler node's process (host `rank-0`) of the two-host
/// deployment `file` of `checkpoint`, loaded onto the meta device while the process of host
/// `rank-1` loads its own: the two meet at one rendezvous as the deployment's host group, and
/// agree their groups' request slots over it.
fn two_host_ranks(layout: Layout, checkpoint: &Path) -> (EngineArgs, Vec<LoadedRank>) {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap().to_string();
    let load = |host: &str, listener: Option<std::net::TcpListener>| {
        let launch = two_host_launch(layout, host, checkpoint);
        let family = crate::fixtures::video_family(checkpoint);
        let model_runner = ModelRunner::of(&launch, family).unwrap();
        let meeting = Meeting::World(crate::parallel::Rendezvous {
            listener,
            endpoint: address.clone(),
            epoch: launch.epoch,
            timeout: launch.engine_config.worker.join_timeout,
        });
        let ranks = load_ranks(model_runner.ranks().unwrap(), META, &launch, meeting);
        (launch, ranks.unwrap())
    };

    std::thread::scope(|scope| {
        let peer = scope.spawn(|| load("rank-1", None));
        let head = load("rank-0", Some(listener));
        peer.join().unwrap();
        head
    })
}

/// `testkit::layouts::fasth3_ulysses4x2_two_host` places each replica's text encoder and denoiser
/// on one host. The scheduler node's process holds the ranks of its own host alone, and
/// its session states every group of both hosts: every rank's product buffer and every group's
/// slot rows, each denoising replica reading the conditioning of the text encoder on its own
/// host and each text encoder the vision pixels of the media reader on its own, and the groups
/// of each host that host's memory. No product passes between the two processes.
#[test]
#[ignore = "reads the headers of a released FastH3 checkpoint, which the repository does not hold"]
fn a_two_host_media_session_states_both_hosts_replicas_when_none_passes_a_product_across() {
    let (launch, ranks) = two_host_ranks(testkit::layouts::fasth3_ulysses4x2_two_host, &fast_h3());

    // Text replica 0 is ranks 0-3 and flow replica 0 ranks 8-11, on `rank-0`; replicas 1 are
    // ranks 4-7 and 12-15, on `rank-1`.
    let held: Vec<u32> = ranks.iter().map(|rank| rank.model_runner.rank()).collect();
    assert_eq!(held, [0, 1, 2, 3, 8, 9, 10, 11]);
    for rank in &ranks {
        assert_eq!(rank.video().unwrap().group_slots, vec![SLOTS; 4]);
    }

    let open = layout(&launch, &ranks).unwrap();
    assert_eq!(
        open.schedulers,
        vec![(0..4).map(GroupId).collect::<Vec<_>>()]
    );
    let region = |name: &str| {
        let index = open.regions.iter().position(|region| region.name == name);
        u8::try_from(index.unwrap_or_else(|| panic!("no region {name}"))).unwrap()
    };
    let buffers = |ranks: std::ops::Range<usize>| -> Vec<u8> {
        ranks
            .map(|rank| region(&format!("products 1 {rank}")))
            .collect()
    };
    for group in 0..4 {
        let slots = &open.regions[usize::from(region(&format!("slots 1 {group}")))];
        assert_eq!(slots.units, SLOTS, "group {group}");
    }

    // Groups text-0, text-1, flow-0 and flow-1, in that order.
    let conditioning = pipeline().kind(Product::Conditioning).unwrap();
    let vision = pipeline().kind(Product::VisionPixels).unwrap();
    let groups = &open.groups;
    assert_eq!(groups[2].regions[conditioning], buffers(0..1));
    assert_eq!(groups[3].regions[conditioning], buffers(4..5));
    assert_eq!(groups[0].regions[vision], buffers(8..12));
    assert_eq!(groups[1].regions[vision], buffers(12..16));
    assert_eq!(groups[0].memory, groups[2].memory);
    assert_eq!(groups[1].memory, groups[3].memory);
    assert_ne!(groups[0].memory, groups[1].memory);
    for group in groups {
        assert!(group.receives.iter().all(Vec::is_empty), "{}", group.id.0);
    }
}

/// The base MiniMax-H3 release, whose dense denoiser any Ulysses degree splits: the sparse
/// attention of the FastH3 exports composes rows in blocks that an eight-way split of the test's
/// one timeline does not leave whole, and refuses it in the profile run.
fn minimax_h3() -> PathBuf {
    testkit::assets::MINIMAX_H3.snapshot()
}

/// The layout the scheduler node states for a Ulysses8 two-host layout `placed`, which places the
/// `model` group's ranks 0-3 on `rank-0` and 4-7 on `rank-1`, beside a muxer (rank 8) and a media
/// reader (rank 9) on `rank-0`, each its own group of one scheduler. `wide` states whether the
/// text encoder holds all eight ranks (`testkit::layouts::ulysses8_two_host`) or the first four
/// (`testkit::layouts::ulysses8_reference_two_host`).
///
/// Nothing is refused, and every product a group reads in the other host's process is received
/// there (`p4-design.md` §1.1): the conditioning rank 0 wrote, the condition media the reader
/// wrote and, where the text encoder spans both hosts, the vision pixels, each in the product
/// buffer of rank 4, the group's first rank on `rank-1`, which holds a slot's blocks of them too;
/// the products every rank of the group backs need no crossing, nor does what the muxer reads on
/// its own host. Each product buffer lies in its host's memory. The conditioning's host copies
/// lie in part 0 on rank 0's host, and a saved trajectory's in part 0 on each host.
fn a_ulysses8_two_host_layout_receives_what_crosses(placed: Layout, wide: bool) {
    let (launch, ranks) = two_host_ranks(placed, &minimax_h3());
    let held: Vec<u32> = ranks.iter().map(|rank| rank.model_runner.rank()).collect();
    assert_eq!(held, [0, 1, 2, 3, 8, 9]);

    let open = layout(&launch, &ranks).unwrap();
    assert_eq!(
        open.schedulers,
        vec![(0..3).map(GroupId).collect::<Vec<_>>()]
    );
    let region = |rank: usize| {
        let name = format!("products 1 {rank}");
        let index = open.regions.iter().position(|region| region.name == name);
        u8::try_from(index.unwrap_or_else(|| panic!("no region {name}"))).unwrap()
    };
    let buffers = |ranks: std::ops::Range<usize>| -> Vec<u8> { ranks.map(region).collect() };

    // Each product buffer in the memory of its host's process.
    let devices = |host: &str| -> String {
        (0..4)
            .map(|device| format!("{host}/cuda:{device}"))
            .collect::<Vec<_>>()
            .join(",")
    };
    let (first, second) = (devices("rank-0"), devices("rank-1"));
    for rank in 0..10 {
        let memory = if (4..8).contains(&rank) {
            &second
        } else {
            &first
        };
        assert_eq!(
            &open.regions[usize::from(region(rank))].memory,
            memory,
            "rank {rank}"
        );
    }
    let (model, muxer, reader) = (&open.groups[0], &open.groups[1], &open.groups[2]);
    for group in [model, muxer, reader] {
        assert_eq!(group.memory, first, "group {}", group.id.0);
    }

    // Where the model group finds each product, and what rank 4 receives.
    let at = |product: Product| pipeline().kind(product).unwrap();
    let crossing = vec![region(4)];
    let vision = if wide { crossing.clone() } else { Vec::new() };
    for (name, lies, received) in [
        (Product::ConditionPixels, vec![region(9)], crossing.clone()),
        (Product::ConditionSamples, vec![region(9)], crossing.clone()),
        (Product::VisionPixels, vec![region(9)], vision),
        (Product::Conditioning, vec![region(0)], crossing.clone()),
        (Product::VideoLatents, buffers(0..8), Vec::new()),
        (Product::AudioLatents, buffers(0..8), Vec::new()),
        (Product::VideoUnits, buffers(0..8), Vec::new()),
        (Product::VideoTail, buffers(0..8), Vec::new()),
        (Product::EncodedUnits, buffers(0..8), Vec::new()),
        (Product::AudioSamples, buffers(0..8), Vec::new()),
    ] {
        let label = name.name();
        assert_eq!(model.regions[at(name)], lies, "{label} on the model group");
        assert_eq!(
            model.receives[at(name)],
            received,
            "{label} on the model group"
        );
    }

    // The muxer reads the encoded units and the track on its own host; the reader writes the
    // condition media in its rank's buffer.
    for (index, spec) in pipeline().products.iter().enumerate() {
        let name = spec.product.name();
        let muxed = [Product::EncodedUnits, Product::AudioSamples].contains(&spec.product);
        let read = [
            Product::ConditionPixels,
            Product::ConditionSamples,
            Product::VisionPixels,
        ]
        .contains(&spec.product);
        let muxes = if muxed { buffers(0..4) } else { Vec::new() };
        let reads = if read { vec![region(9)] } else { Vec::new() };
        assert_eq!(muxer.regions[index], muxes, "{name} on the muxer");
        assert_eq!(reader.regions[index], reads, "{name} on the reader");
        assert!(muxer.receives[index].is_empty() && reader.receives[index].is_empty());
    }

    // Rank 4 holds a slot's blocks of what it receives beside what it backs.
    let units = |rank: usize| open.regions[usize::from(region(rank))].units;
    assert!(units(4) > units(5), "{} and {}", units(4), units(5));

    // Host parts: the conditioning's where rank 0 stores it, a trajectory's on both hosts.
    let trajectory = usize::from(open.trajectory);
    let part = |host: &str| (host.to_owned(), 0);
    assert_eq!(model.parts[at(Product::Conditioning)], vec![part("rank-0")]);
    assert_eq!(
        model.parts[trajectory],
        vec![part("rank-0"), part("rank-1")]
    );
    for group in [muxer, reader] {
        assert!(
            group.parts.iter().all(Vec::is_empty),
            "group {}",
            group.id.0
        );
    }
}

/// `testkit::layouts::ulysses8_two_host`: the text encoder over all eight ranks.
#[test]
#[ignore = "reads the headers of the released MiniMax-H3 checkpoint, which the repository does not hold"]
fn the_ulysses8_two_host_layout_receives_what_crosses_the_hosts() {
    a_ulysses8_two_host_layout_receives_what_crosses(testkit::layouts::ulysses8_two_host, true);
}

/// `testkit::layouts::ulysses8_reference_two_host`: the text encoder over ranks 0-3, on
/// `rank-0`, whose `rank-1` ranks load no part of it.
#[test]
#[ignore = "reads the headers of the released MiniMax-H3 checkpoint, which the repository does not hold"]
fn the_ulysses8_reference_two_host_layout_receives_what_crosses_the_hosts() {
    a_ulysses8_two_host_layout_receives_what_crosses(
        testkit::layouts::ulysses8_reference_two_host,
        false,
    );
}

/// The released checkpoint deliverable E1 serves (`artifacts/buffer-pool/e1/protocol.md`).
fn qwen3_30b() -> PathBuf {
    testkit::assets::QWEN3_30B_A3B.snapshot()
}

/// The bytes of one GB200, whose quota at a fraction of 0.70 is the 138528423936 bytes E1's
/// deployment is refused or admitted against, and the allocation granularity its exportable allocations take.
const GB200_BYTES: u64 = 197_897_748_480;
const GB200_GRANULARITY: u64 = 2 << 20;

/// What the Storage Server measured of E1's deployment on that GPU as it admitted the rank
/// (`artifacts/buffer-pool/pf1/measure/failed/branch-416dd3b7d-serve.log`, its reservations): the
/// checkpoint's weights as the server retains them, packed to the allocation granularity, and the warm process beside
/// its pools and the server's storages, measured after its warm-up, its request slots' storages
/// and its cache's tables included.
const RETAINED_WEIGHTS: u64 = 61_066_969_088;
const WARM_PROCESS: u64 = 8_604_614_656;

/// E1's launch: one rank of one GPU serving [`qwen3_30b`] as the protocol's command states it
/// (`--max-running-requests 128 --mem-fraction-static 0.70 --set
/// kv_cache_config.max_tokens=131072`), with the checkpoint's 40960-token context and the
/// daemon's defaults otherwise: 20 log-probability candidates and the default graph tiers.
fn e1_launch() -> EngineArgs {
    let mut launch = launch();
    let config = &mut launch.engine_config;

    config.model.model = qwen3_30b().to_string_lossy().into_owned();
    config.model.max_model_len = 40_960;
    config.max_running_requests = std::num::NonZeroUsize::new(128).unwrap();
    config.mem_fraction_static = 0.70;
    config.max_logprobs = 20;
    config.kv_cache.max_tokens = std::num::NonZeroU64::new(131_072);
    config.cuda_graph = Default::default();
    launch
}

/// The bytes of the tensors of the checkpoint at `directory`, as its shards' headers state them.
fn checkpoint_bytes(directory: &Path) -> u64 {
    let checkpoint = nn::Checkpoint::open(directory).unwrap();
    checkpoint
        .names()
        .map(|name| {
            let (first, end) = checkpoint.locate(name).unwrap().bytes;
            end - first
        })
        .sum()
}

/// E1's text rank started on the meta device from the released checkpoint's headers: its profile
/// run sizes its pools, and its division of a GB200's quota at 0.70 holds every reservation the
/// Storage Server admits it with: the weights, the cache's 131072 tokens in whole segments, the
/// graph pool, the scratch pool of the shadow region and the scratch page set, and the warm
/// process with its 128 request slots. Its start creates the stated capacity whole before its
/// warm-up.
#[test]
#[ignore = "reads the headers of the released Qwen3-30B-A3B checkpoint, which the repository does not hold"]
fn the_e1_deployment_starts_within_its_gpu_s_quota_at_a_fraction_of_0_70() {
    let launch = e1_launch();
    let ranks = loaded(&launch);
    assert_eq!(ranks.len(), 1);
    let rank = &ranks[0];
    let text = rank.text().unwrap();
    let layout = std::sync::Arc::clone(service::lock(&text.cache).layout());

    // The server retains the checkpoint's tensors, packed into multiples of the allocation granularity.
    let checkpoint = checkpoint_bytes(&qwen3_30b());
    assert!(
        checkpoint <= RETAINED_WEIGHTS && RETAINED_WEIGHTS - checkpoint < 64 * GB200_GRANULARITY,
        "the checkpoint's {checkpoint} bytes against the {RETAINED_WEIGHTS} retained"
    );

    // The largest bucket is 128 rows of 16384 tokens, and the scratch page set of the
    // rank's paired forwards is that bucket's pages, `ceil(16384 / 64) + 128`.
    assert_eq!(rank.model_runner.bucket_bounds(), (128, 16_384));
    assert_eq!(text.config.scratch_pages, 256 + 128);

    // The pools as the device maps them: the graph pool the runner's region, and the scratch pool
    // the shadow region beside the scratch page set, each in multiples of the allocation granularity.
    let peaks = text.peaks;
    let scratch_set = {
        let cache = service::lock(&text.cache);
        crate::memory::cache::scratch_bytes(
            cache.layout(),
            text.config.scratch_pages,
            cache.width(),
            GB200_GRANULARITY,
        )
    };
    let shadow = peaks.shadow;
    let (graph, scratch) = crate::memory::division::pool_bytes(
        GB200_GRANULARITY,
        &[peaks.graph],
        &[peaks.shadow + scratch_set],
    );

    // The shadow region holds one paired call: the most one launch of a profiled forward carves,
    // beside the scratch page set's planes one layer's cache write writes in place, the key and
    // value planes of 384 pages of 64 tokens of four heads of 128 BF16 elements and their flags.
    let cache_writes =
        crate::runner::causal_lm::CausalLmRunner::cache_writes(&text.config, &layout);
    assert_eq!(cache_writes, 2 * 384 * 65_536 + 2 * 512);
    assert!(shadow > cache_writes);

    // The division of what the quota leaves once the weights and the warm process are held: the
    // deployment's 128 request slots, and the 2048 units of 131072 tokens in whole segments.
    let limit = crate::memory::client::quota_limit(GB200_BYTES, 0.70);
    assert_eq!(limit, 138_528_423_936);
    let unreserved = limit - RETAINED_WEIGHTS - WARM_PROCESS;
    let host = crate::parallel::HostGroup::local(1).unwrap().remove(0);
    let (slots, (units, first)) = rank
        .model_runner
        .divide_unreserved(
            (unreserved, unreserved),
            GB200_GRANULARITY,
            &host,
            text.model.as_ref(),
            &layout,
            &[("graph pool", graph), ("scratch pool", scratch)],
        )
        .unwrap();
    assert_eq!(slots, 128);
    assert!(units >= 2048, "the cache holds {units} units");

    // The start creates the stated capacity whole before its warm-up: the quota holds it beside
    // the warm process the reservations below count.
    let (_, segment) = crate::memory::cache::segments::segment_layout(
        units,
        layout.plane_bytes,
        GB200_GRANULARITY,
    )
    .unwrap();
    assert_eq!(first, units);

    // A segment is one allocation granularity of each column's allocation: 32 units of the 64 KiB pages of four
    // heads of 128 BF16 elements, so a region holds what the quota holds to within 32 units.
    assert_eq!(u64::from(segment) * layout.plane_bytes, GB200_GRANULARITY);

    // Every reservation the Storage Server admits the rank with, and what the quota leaves. The
    // warm process holds the request slots' storages, which are counted a second time here, as
    // the division counts them beside the process it measures before its warm-up.
    let slot_storage = rank
        .model_runner
        .slot_storage(text.model.as_ref(), &layout, slots)
        .unwrap();
    let planes = u64::from(units) * layout.unit_bytes;
    let reserved = RETAINED_WEIGHTS + planes + graph + scratch + WARM_PROCESS;
    eprintln!(
        "E1 at 0.70 of a GB200: limit {limit}; weights {RETAINED_WEIGHTS}; cache {units} units, \
         {planes} bytes; graph pool {graph}; scratch pool {scratch} (shadow region {shadow}, \
         scratch page set {scratch_set}); request slots {slots}, {slot_storage} bytes (in the warm \
         process); warm process {WARM_PROCESS}; reserved {reserved}; left {}",
        limit - reserved
    );
    assert!(reserved + slot_storage <= limit);
}

/// The host tier's regions take at most the host bytes the session's layout is given: given a
/// quarter of what `host_ratio` sizes, every stored cache group keeps its share of that quarter,
/// and a host that holds them whole keeps them whole.
#[test]
fn the_host_tier_takes_at_most_the_host_bytes_it_is_given() {
    let launch = launch();
    let cache = crate::memory::cache::layout::CacheLayout::dense(
        64,
        4,
        2,
        128,
        proto::request::PrefixCacheDtype::BFloat16,
    );
    let host_bytes = |open: &storage::runtime::Open| -> u64 {
        open.regions
            .iter()
            .filter(|region| region.tier == Tier::Host)
            .map(|region| u64::from(region.units) * region.unit_bytes)
            .sum()
    };
    let opened = |host: u64| text_layout(&launch, &cache, 1025, 1, (SLOTS, 1), None, host).unwrap();

    let whole = host_bytes(&opened(u64::MAX));
    assert!(whole > 0, "the launch keeps a host tier");
    assert_eq!(host_bytes(&opened(whole)), whole);

    let quarter = host_bytes(&opened(whole / 4));
    assert!(quarter <= whole / 4 && quarter > 0, "{quarter} of {whole}");

    // An explicit `host_gib` is not clamped to `host`, so the Storage Server refuses a size the
    // host cannot hold.
    let mut explicit = launch.clone();
    explicit.engine_config.kv_cache.host_gib = std::num::NonZeroU64::new(64);
    let stated = text_layout(&explicit, &cache, 1025, 1, (SLOTS, 1), None, 1 << 30).unwrap();
    assert!(
        host_bytes(&stated) > (1 << 30),
        "explicit host_gib should pass through un-clamped to the Storage Server"
    );
}

/// What the Storage Server and the device stated of case 4(a)'s Qwen3.6-35B-A3B rank on one GB200
/// as it divided the GPU's quota (`artifacts/cases/bespoke/dev/failed/uniserve-qwen-mtp-quota/`,
/// the division's line): the checkpoint's weights as the server retains them, and the process
/// measured before its warm-up beside its pools and the server's storages.
const QWEN36_RETAINED_WEIGHTS: u64 = 71_991_033_856;
const QWEN36_PROCESS: u64 = 731_906_048;

/// Case 4(a)'s deployment `qwen-mtp` (`artifacts/cases/bespoke/protocol.md`): one rank of one
/// GB200 serving Qwen3.6-35B-A3B with its MTP layer drafting three tokens, at a context of 16384
/// tokens and `mem_fraction_static` 0.85, with the daemon's defaults otherwise: 128 request
/// slots, 20 log-probability candidates and the default graph buckets.
fn qwen36_mtp_launch() -> EngineArgs {
    let mut launch = launch();
    let config = &mut launch.engine_config;

    config.model.model = testkit::assets::QWEN3_6_35B_A3B
        .snapshot()
        .to_string_lossy()
        .into_owned();
    config.model.max_model_len = 16_384;
    config.max_running_requests =
        std::num::NonZeroUsize::new(proto::config::DEFAULT_MAX_RUNNING_REQUESTS).unwrap();
    config.mem_fraction_static = 0.85;
    config.max_logprobs = 20;
    config.speculative.num_draft_tokens = 3;
    config.cuda_graph = Default::default();
    launch
}

/// The runner's regions hold what its buckets' forwards need: a prefill that scores its prompt
/// projects every token's hidden state 64 rows at a time, so neither the region nor the shadow
/// region holds the logits of every token of the top bucket (128 rows of 16384 tokens over a
/// vocabulary of 248320, 16.3 GB in FP32). Case 4(a)'s drafting deployment of Qwen3.6-35B-A3B
/// started on the meta device from the released checkpoint's headers therefore divides what a
/// GB200's quota at 0.85 leaves beside its weights and its process: the fewest bytes its division
/// takes fit, and it keeps every one of its 128 request slots.
#[test]
#[ignore = "reads the headers of the released Qwen3.6-35B-A3B checkpoint, which the repository does not hold"]
fn the_drafting_qwen36_deployment_divides_a_gb200_s_quota_at_a_fraction_of_0_85() {
    let launch = qwen36_mtp_launch();
    let ranks = loaded_of(&launch, models::qwen3::family::HYBRID_FAMILY);
    assert_eq!(ranks.len(), 1);
    let rank = &ranks[0];
    let text = rank.text().unwrap();
    let model = text.model.as_ref();
    let layout = std::sync::Arc::clone(service::lock(&text.cache).layout());

    // The top bucket, and what its every token's logits would take.
    assert_eq!(rank.model_runner.bucket_bounds(), (128, 16_384));
    assert_eq!(model.vocabulary(), 248_320);
    let every_token = 16_384 * 248_320 * 4;

    let peaks = text.peaks;
    eprintln!(
        "qwen-mtp: region {}, shadow region {}, vision region {:?}",
        peaks.graph,
        peaks.shadow,
        text.vision.map(|vision| vision.graph)
    );
    assert!(peaks.graph < every_token, "region {}", peaks.graph);
    assert!(peaks.shadow < every_token, "shadow region {}", peaks.shadow);

    // The fixed regions the start divides beside the request slots and the cache, as the start
    // assembles them on a device of the GB200's allocation granularity.
    let scratch_set = {
        let cache = service::lock(&text.cache);
        crate::memory::cache::scratch_bytes(
            cache.layout(),
            text.config.scratch_pages,
            cache.width(),
            GB200_GRANULARITY,
        )
    };
    let shadows: Vec<u64> = std::iter::once(peaks.shadow + scratch_set)
        .chain(text.vision.map(|vision| vision.shadow))
        .collect();
    let graphs: Vec<u64> = runner_peaks(peaks, text.vision)
        .iter()
        .map(|peaks| peaks.graph)
        .collect();
    let (graph, scratch) =
        crate::memory::division::pool_bytes(GB200_GRANULARITY, &graphs, &shadows);
    let mut regions = vec![("graph pool", graph), ("scratch pool", scratch)];
    if text.vision.is_some() {
        let images = rank.model_runner.image_rows(model);
        regions.push(("buffer pool", encoder_bytes(model, images).unwrap()));
        let features =
            crate::runner::causal_lm::CausalLmRunner::image_bytes(&text.config, model).unwrap();
        regions.push(("image features", features));
    }
    regions.push(("expert transport", 0));

    // What the quota leaves the rank: its limit less the retained weights and the process.
    let limit = crate::memory::client::quota_limit(GB200_BYTES, 0.85);
    let unreserved = limit - QWEN36_RETAINED_WEIGHTS - QWEN36_PROCESS;
    assert_eq!(unreserved, 95_490_146_304);

    let fewest = rank
        .model_runner
        .fewest_bytes(unreserved, GB200_GRANULARITY, model, &layout, &regions)
        .unwrap();
    eprintln!("qwen-mtp: regions {regions:?}; fewest {fewest} of {unreserved}");
    assert!(fewest <= unreserved, "fewest {fewest} of {unreserved}");

    let host = crate::parallel::HostGroup::local(1).unwrap().remove(0);
    let (slots, (units, _)) = rank
        .model_runner
        .divide_unreserved(
            (unreserved, unreserved),
            GB200_GRANULARITY,
            &host,
            model,
            &layout,
            &regions,
        )
        .unwrap();
    eprintln!("qwen-mtp: request slots {slots}, cache units {units}");
    assert_eq!(slots, 128);

    // At the default `mem_fraction_static` (0.70) with four drafts (`state_blocks(4) == 6`),
    // all 128 slots' state blocks exceed the GB200's quota alone; `fewest_bytes` must clamp the
    // slots to what fits `alone` just as `divide_unreserved` does, so a sole starting rank does
    // not ask a nonexistent serving epoch for room past its own quota.
    let mut tight = qwen36_mtp_launch();
    tight.engine_config.mem_fraction_static = 0.70;
    tight.engine_config.speculative.num_draft_tokens = 4;
    let tight_ranks = loaded_of(&tight, models::qwen3::family::HYBRID_FAMILY);
    let tight_rank = &tight_ranks[0];
    let tight_text = tight_rank.text().unwrap();
    let tight_model = tight_text.model.as_ref();
    let tight_layout = std::sync::Arc::clone(service::lock(&tight_text.cache).layout());
    let tight_limit = crate::memory::client::quota_limit(GB200_BYTES, 0.70);
    let tight_unreserved = tight_limit - QWEN36_RETAINED_WEIGHTS - QWEN36_PROCESS;

    let tight_fewest = tight_rank
        .model_runner
        .fewest_bytes(
            tight_unreserved,
            GB200_GRANULARITY,
            tight_model,
            &tight_layout,
            &regions,
        )
        .unwrap();
    assert!(
        tight_fewest <= tight_unreserved,
        "fewest {tight_fewest} exceeds alone quota {tight_unreserved}"
    );
    let (tight_slots, (tight_units, _)) = tight_rank
        .model_runner
        .divide_unreserved(
            (tight_unreserved, tight_unreserved),
            GB200_GRANULARITY,
            &host,
            tight_model,
            &tight_layout,
            &regions,
        )
        .unwrap();
    assert!(tight_slots > 0 && tight_slots < 128, "slots={tight_slots}");
    assert!(tight_units > 0, "units={tight_units}");
}

/// The head of `launch`'s epoch on `server`, its session open over the layout of `ranks`, and
/// that layout with the session's response.
fn opened_session(
    server: &StorageServer,
    launch: &EngineArgs,
    ranks: &[LoadedRank],
) -> (
    StorageClient,
    Vec<QueuePair>,
    storage::runtime::Open,
    storage::runtime::Opened,
) {
    let open = stated(launch, ranks);
    let mut head =
        StorageClient::connect_head(&server.socket, DEPLOYMENT, launch.epoch, launch.engine)
            .unwrap();
    let pairs = head.open(open).unwrap();
    let (held, opened) = {
        let (held, opened) = head.session().unwrap();
        (held.clone(), opened.clone())
    };
    (head, pairs, held, opened)
}

/// The name of the one KV region of the session `open` states.
fn kv_region(open: &storage::runtime::Open) -> &str {
    let kv = usize::from(open.groups[0].regions[0][0]);
    &open.regions[kv].name
}

/// Data-parallel replicas that each run an engine of their own (`daemon::leader::replica_configs`,
/// each replica's configuration placing its own worker group on its own device) share no device
/// memory: each names a KV region of its own, though each numbers its one scheduler 0, so two
/// replicas starting at once each create and grant their own segments.
#[test]
fn replicas_in_engines_of_their_own_name_regions_of_their_own() {
    let server = StorageServer::start();
    let groups = WorkerGroupConfig::data_parallel(
        &["localhost".to_owned()],
        proto::config::DeviceKind::Cuda,
        2,
        1,
        2,
        WorkerGroupConfig::single_block(proto::config::DEFAULT_BLOCK, 1),
    );
    let replica = |index: usize| {
        let mut launch = launch();
        launch.engine_config.parallel.worker_groups = vec![groups[index].clone()];
        launch.group = groups[index].id.0.clone();
        launch.devices = vec![index as u32];
        // The daemon numbers each replica's engine, and its epoch, apart.
        launch.engine = 1 + index as u64;
        launch.epoch = 1 + index as u64;
        launch
    };
    let launches = [replica(0), replica(1)];

    // Both replicas open their sessions before either grants, as two engines started together
    // do: neither finds the other's segments, and each creates its own.
    let mut ranks: Vec<Vec<LoadedRank>> = launches.iter().map(loaded).collect();
    let mut sessions = Vec::new();
    for (launch, ranks) in launches.iter().zip(&ranks) {
        sessions.push(opened_session(&server, launch, ranks));
    }
    let names: Vec<String> = sessions
        .iter()
        .map(|(_, _, open, _)| kv_region(open).to_owned())
        .collect();
    assert_ne!(names[0], names[1], "the replicas share a KV region");

    for (ranks, (head, _, open, opened)) in ranks.iter_mut().zip(&mut sessions) {
        let kv = usize::from(open.groups[0].regions[0][0]);
        assert!(
            opened.segments[kv].is_empty(),
            "a replica maps another's segments"
        );
        let created = open_ranks(ranks, open, opened).unwrap();
        assert_eq!(created.len(), 1);
        let (region, segments) = &created[0];
        assert!(!segments.is_empty());
        for &(segment, first, count) in segments {
            head.grant(region, segment, first, count).unwrap();
        }
    }
    for (mut head, ..) in sessions {
        head.close().unwrap();
    }
}

/// A target of another layout, here KV pages of another block size, which the daemon drains to with
/// `shrink` (`specs/buffer-pool.md` §14, "A change of layout"), names a KV region of its own and
/// maps none of the serving epoch's segments, while a successor of the same layout names the
/// serving epoch's region and maps them.
#[test]
fn a_target_of_another_layout_maps_none_of_the_serving_epochs_segments() {
    let server = StorageServer::start();
    let serving = launch();
    let mut ranks = loaded(&serving);
    let (mut head, _pairs, open, opened) = opened_session(&server, &serving, &ranks);
    let created = open_ranks(&mut ranks, &open, &opened).unwrap();
    let (region, segments) = &created[0];
    for &(segment, first, count) in segments {
        head.grant(region, segment, first, count).unwrap();
    }

    let mut same = serving.clone();
    same.epoch = 2;
    let mut other = serving.clone();
    other.epoch = 3;
    other.engine_config.kv_cache.block_size = std::num::NonZeroU32::new(32);
    assert_eq!(serving.engine_config.layout(), same.engine_config.layout());
    assert_ne!(serving.engine_config.layout(), other.engine_config.layout());

    let same_ranks = loaded(&same);
    let (mut same_head, _, same_open, same_opened) = opened_session(&server, &same, &same_ranks);
    assert_eq!(kv_region(&same_open), kv_region(&open));
    let kv = usize::from(same_open.groups[0].regions[0][0]);
    assert_eq!(same_opened.segments[kv], *segments);
    same_head.close().unwrap();

    let mut other_ranks = loaded(&other);
    let (mut other_head, _, other_open, other_opened) =
        opened_session(&server, &other, &other_ranks);
    assert_ne!(kv_region(&other_open), kv_region(&open));
    let kv = usize::from(other_open.groups[0].regions[0][0]);
    assert!(other_opened.segments[kv].is_empty());
    let other_created = open_ranks(&mut other_ranks, &other_open, &other_opened).unwrap();
    let (other_region, other_segments) = &other_created[0];
    for &(segment, first, count) in other_segments {
        other_head
            .grant(other_region, segment, first, count)
            .unwrap();
    }
    other_head.close().unwrap();
    head.close().unwrap();
}

/// A deployment whose experts live on a dedicated expert group (`role = "experts"`, as
/// `tests/python/e2e/http_helpers.py` places one) opens one KV region, its attention group's:
/// the expert group serves no request, the session states it nowhere, and its rank opens a cache
/// of the fewest units of its own, maps no region and creates nothing the head grants, beside
/// the attention rank's region, whose segments the head grants. Both ranks are members of the
/// expert union, whose exchange keys state the multiprocessors the start states of their devices.
#[test]
fn a_dedicated_expert_rank_maps_no_kv_region() {
    let server = StorageServer::start();
    let mut launch = launch();
    let rank = |device: &str| WorkerRank {
        host: "localhost".to_owned(),
        device: device.parse().unwrap(),
    };
    let attention = WorkerGroupConfig {
        id: WorkerGroupId("attention".to_owned()),
        role: Default::default(),
        copies: 1,
        ranks: vec![rank("cuda:0")],
        blocks: WorkerGroupConfig::single_block(proto::config::DEFAULT_BLOCK, 1),
        queue_depth: 2,
        mem_fraction_static: None,
    };
    let experts = WorkerGroupConfig {
        id: WorkerGroupId("experts".to_owned()),
        role: proto::config::WorkerGroupRole::Experts,
        copies: 1,
        ranks: vec![rank("cuda:1")],
        blocks: BTreeMap::new(),
        queue_depth: 2,
        mem_fraction_static: None,
    };
    launch.engine_config.parallel.worker_groups = vec![attention, experts];
    launch.engine_config.moe.expert_parallel = true;
    launch.group = "attention".to_owned();
    launch.devices = vec![0, 1];
    launch.world_size = 2;

    let mut ranks = loaded(&launch);
    assert_eq!(ranks.len(), 2);

    // Both members' profile runs exchange, and every exchange module they reach is compiled for
    // the multiprocessors the start states of their devices.
    let stated = (
        "multiprocessors",
        compile::Value::Integer(i64::from(MULTIPROCESSORS)),
    );
    for rank in &ranks {
        let exchanges: Vec<&String> = rank
            .keys
            .iter()
            .filter(|(operator, _)| *operator == proto::module::operator::EXPERT_EXCHANGE)
            .map(|(_, key)| key)
            .collect();
        assert!(
            !exchanges.is_empty(),
            "rank {} records no exchange",
            rank.model_runner.rank()
        );
        for entry in &exchanges {
            // A launch entry is the path its call resolved to, its kernel's identity and the
            // key of every module its launch reached (`ops::call`).
            for word in entry.split(' ').skip(2) {
                let module = compile::Key::parse(word).unwrap();
                let request = ops::compute::request(&module).unwrap();
                assert!(
                    request
                        .constants
                        .iter()
                        .any(|(name, value)| name == stated.0 && *value == stated.1),
                    "{entry}"
                );
            }
        }
    }

    let (mut head, pairs, open, opened) = opened_session(&server, &launch, &ranks);
    assert_eq!(
        open.groups.len(),
        1,
        "the session states the attention group alone"
    );

    let created = open_ranks(&mut ranks, &open, &opened).unwrap();
    assert_eq!(created.len(), 1);
    let (region, segments) = &created[0];
    assert_eq!(region, kv_region(&open));
    for &(segment, first, count) in segments {
        head.grant(region, segment, first, count).unwrap();
    }
    {
        let expert_cache = service::lock(&ranks[1].text().unwrap().cache);
        assert!(expert_cache.plane_segments().is_none());
        assert_eq!(expert_cache.units(), fewest_units(expert_cache.layout()));
    }

    bind(&mut ranks, &open, &opened, true).unwrap();
    let (workers, spawned) = spawn(
        &mut ranks,
        (&open, &opened),
        &|group| head.completed_registers(group, &pairs),
        Vec::new(),
    )
    .unwrap();
    assert_eq!(spawned.len(), 2);
    drop(workers);
    drop(spawned);
    head.close().unwrap();
}

/// A text deployment whose hosts hold its ranks interleaved, as the daemon launches one whose two
/// tensor-parallel groups each span both hosts (hosts ordered by their first rank, each host's
/// process launched from it): each host's process numbers its ranks by their places in the
/// deployment, each on the device that places it and at its place in its group's tensor group,
/// so the two hosts hold every rank of the deployment once.
#[test]
fn a_host_numbers_its_text_ranks_by_their_places_in_the_deployment() {
    let placed = |host: &str, device: &str| WorkerRank {
        host: host.to_owned(),
        device: device.parse().unwrap(),
    };
    let group = |id: &str, ranks: Vec<WorkerRank>| WorkerGroupConfig {
        id: WorkerGroupId(id.to_owned()),
        role: Default::default(),
        copies: 1,
        blocks: WorkerGroupConfig::single_block(proto::config::DEFAULT_BLOCK, ranks.len()),
        ranks,
        queue_depth: 2,
        mem_fraction_static: None,
    };
    // Ranks 0 and 1 are group `a`'s, on each host's device 0; ranks 2 and 3 group `b`'s, on each
    // host's device 1.
    let groups = vec![
        group("a", vec![placed("h0", "cuda:0"), placed("h1", "cuda:0")]),
        group("b", vec![placed("h0", "cuda:1"), placed("h1", "cuda:1")]),
    ];

    let mut numbered = Vec::new();
    for (host, first) in [("h0", 0), ("h1", 1)] {
        let mut launch = launch();
        launch.engine_config.parallel.worker_groups = groups.clone();
        launch.engine_config.parallel.tensor_parallel_size =
            std::num::NonZeroUsize::new(2).unwrap();
        launch.engine_config.parallel.data_parallel_size = std::num::NonZeroUsize::new(2).unwrap();
        launch.host = host.to_owned();
        launch.rank = first;
        launch.devices = vec![0, 1];
        launch.world_size = 4;

        let registry = nn::family::Registry::new([models::qwen3::family::FAMILY]).unwrap();
        let family = crate::process::family::resolve(
            &registry,
            Path::new(&launch.engine_config.model.model),
        )
        .unwrap();
        let ranks = ModelRunner::of(&launch, family).unwrap().ranks().unwrap();

        let stated: Vec<(u32, String, u32, i32)> = ranks
            .iter()
            .map(|rank| {
                (
                    rank.rank(),
                    rank.group().to_owned(),
                    rank.part(),
                    rank.device().unwrap().0,
                )
            })
            .collect();
        let position = u32::from(host == "h1");
        assert_eq!(
            stated,
            vec![
                (first, "a".to_owned(), position, 0),
                (first + 2, "b".to_owned(), position, 1),
            ],
            "the ranks host {host} holds"
        );
        numbered.extend(stated.into_iter().map(|(rank, ..)| rank));
    }
    numbered.sort_unstable();
    assert_eq!(numbered, vec![0, 1, 2, 3]);
}

/// A media group whose warm ranks keep fewer request slots than they warmed up with states them,
/// and the session's regions of the group serve them: its slot rows the slots kept, and the
/// product buffer of each of its ranks the parts of those slots, a slot's part being the buffer's
/// units over the slots it was opened with.
#[test]
#[ignore = "reads the headers of a released FastH3 checkpoint, which the repository does not hold"]
fn the_regions_of_a_media_group_serve_the_slots_it_kept() {
    let launch = video_launch();
    let family = crate::fixtures::video_family(&crate::fixtures::checkpoint(&launch));
    let model_runner = ModelRunner::of(&launch, family).unwrap();
    let ranks = load_ranks(model_runner.ranks().unwrap(), META, &launch, Meeting::Local).unwrap();
    let open = layout(&launch, &ranks).unwrap();
    let group = &open.groups[0];
    let slot_region = usize::from(group.slots);
    let products = open
        .regions
        .iter()
        .position(|region| region.name.starts_with("products "))
        .unwrap();
    assert_eq!(open.regions[slot_region].units, SLOTS);
    let per_slot = open.regions[products].units / SLOTS;

    // Every slot the group warmed up with is kept: no region changes.
    let mut stated = capacities(&ranks, &open, (&[], Vec::new())).unwrap();
    assert!(
        kept_regions(&launch, &ranks, &open, &stated)
            .unwrap()
            .is_empty()
    );

    // One slot kept.
    stated[0].1.slots = 1;
    let mut kept = kept_regions(&launch, &ranks, &open, &stated).unwrap();
    kept.sort_unstable();
    let mut expected = vec![(slot_region, 1), (products, per_slot)];
    expected.sort_unstable();
    assert_eq!(kept, expected);
}

/// The launch of one main process serving the Qwen3-MoE fixture (two decoder layers of four
/// query heads over two key/value heads) on one group of `devices` ranks listed in descending
/// device order, whose `model` block lists them in descending order too and states its degrees
/// as `degrees` sets them, as `tests/python/e2e/test_parallel_ranks_http.py` places its group.
fn parallel_launch(devices: u32, degrees: impl FnOnce(&mut BlockConfig)) -> EngineArgs {
    let mut launch = launch();
    let ranks: Vec<WorkerRank> = (0..devices)
        .rev()
        .map(|device| WorkerRank {
            host: "localhost".to_owned(),
            device: proto::config::RankDevice::cuda(device),
        })
        .collect();
    let mut block = BlockConfig::parallel((0..devices as usize).rev().collect());
    degrees(&mut block);
    let group = WorkerGroupConfig {
        id: WorkerGroupId("model".to_owned()),
        role: Default::default(),
        copies: 1,
        blocks: BTreeMap::from([(proto::config::DEFAULT_BLOCK.to_owned(), block)]),
        ranks,
        queue_depth: 2,
        mem_fraction_static: None,
    };

    launch.engine_config.parallel.worker_groups = vec![group.clone()];
    launch.group = group.id.0;
    launch.devices = (0..devices).collect();
    launch.world_size = devices;
    launch
}

/// A group of two pipeline stages and a group of two Ulysses members start on the meta device as
/// one group of the session (`specs/engine-worker-port.md` §7): each rank takes the position its
/// `model` block lists it at, so the group's second rank, on `cuda:0`, is position 0; a stage
/// holds one of the fixture's two layers with every key/value head, a member every layer with
/// one of the two heads; both ranks lay their part of a unit out alike, and the session states
/// one KV region whose unit is both parts, with a host part per position. The ranks' profile
/// runs, over the group's split, pass their rows over the group, and the group states what one
/// rank of it serves.
#[test]
fn a_pipeline_and_a_sequence_group_start_as_one_group_of_the_session() {
    let ulysses = |projection| proto::config::SequenceParallel::Ulysses {
        ulysses_degree: 2,
        projection,
        projection_rows: None,
    };
    let local = proto::config::SequenceParallel::Local;
    let layouts = [
        ("pipeline", 2, local, (1, 2)),
        (
            "gathered sequence",
            1,
            ulysses(proto::config::HeadProjection::Gather),
            (2, 1),
        ),
        (
            "exchanged sequence",
            1,
            ulysses(proto::config::HeadProjection::Exchange),
            (2, 1),
        ),
    ];

    for (axis, stages, sequence, held) in layouts {
        let server = StorageServer::start();
        let launch = parallel_launch(2, |block| {
            block.pipeline_parallel_size = stages;
            block.sequence_parallel = sequence;
        });
        let mut ranks = loaded(&launch);

        let placed: Vec<(u32, u32, i32)> = ranks
            .iter()
            .map(|rank| {
                let runner = &rank.model_runner;
                (runner.rank(), runner.part(), runner.device().unwrap().0)
            })
            .collect();
        assert_eq!(placed, [(0, 1, 1), (1, 0, 0)], "{axis}");

        let shapes: Vec<(u32, u32)> = ranks
            .iter()
            .map(|rank| {
                let contexts = rank.text().unwrap().model.contexts();
                let (layers, kv_heads, ..) =
                    crate::memory::context::pages(&contexts).expect("the model's keys and values");
                (layers, kv_heads)
            })
            .collect();
        assert_eq!(shapes, [held, held], "{axis}");

        let units: Vec<u64> = ranks
            .iter()
            .map(|rank| {
                service::lock(&rank.text().unwrap().cache)
                    .layout()
                    .unit_bytes
            })
            .collect();
        assert_eq!(units[0], units[1], "{axis}");

        // One KV region of the group's units, each the two ranks' parts; a host part per
        // position, each on the host of the rank at that position.
        let open = stated(&launch, &ranks);
        assert_eq!(open.schedulers, vec![vec![GroupId(0)]], "{axis}");
        let group = &open.groups[0];
        let kv = usize::from(group.regions[0][0]);
        assert_eq!(
            (open.regions[kv].part_bytes, open.regions[kv].unit_bytes),
            (units[0], 2 * units[0]),
            "{axis}"
        );
        let localhost = |part| ("localhost".to_owned(), part);
        assert_eq!(group.parts[0], [localhost(0), localhost(1)], "{axis}");

        let mut head =
            StorageClient::connect_head(&server.socket, DEPLOYMENT, launch.epoch, launch.engine)
                .unwrap();
        let pairs = head.open(open.clone()).unwrap();
        let opened = head.session().unwrap().1.clone();
        let created = open_ranks(&mut ranks, &open, &opened).unwrap();
        for (region, segments) in &created {
            for &(segment, first, count) in segments {
                head.grant(region, segment, first, count).unwrap();
            }
        }
        bind(&mut ranks, &open, &opened, true).unwrap();
        let (workers, spawned) = spawn(
            &mut ranks,
            (&open, &opened),
            &|group| head.completed_registers(group, &pairs),
            Vec::new(),
        )
        .unwrap();
        assert_eq!(spawned.len(), 2, "{axis}");

        // The group serves a text group's phases on every slot, over its one cache group.
        let stated_capacities = capacities(&ranks, &open, (&[], Vec::new())).unwrap();
        assert_eq!(stated_capacities.len(), 1, "{axis}");
        let (id, capacity) = &stated_capacities[0];
        assert_eq!(*id, GroupId(0));
        for phase in [Phase::Prefill, Phase::Decode] {
            assert!(capacity.serves(phase), "{axis} {phase:?}");
            assert_eq!(capacity.rows[phase.index()], SLOTS, "{axis} {phase:?}");
        }
        assert_eq!(capacity.cache_groups, vec![(CacheGroupKind::Full, 64)]);
        assert_eq!(capacity.seeds.len(), 1);

        drop(workers);
        drop(spawned);
        head.close().unwrap();
    }
}

/// A text group splits its model along one axis, a Ulysses sequence's every row of a projection at
/// once, a pipeline's stages on one host, and every serving group of a deployment alike: a block
/// of two degrees above one, a sequence split of another kind, an overlapped projection step, a
/// pipeline across hosts and two groups split otherwise are refused at start, each naming what it
/// states.
#[test]
fn a_text_group_splits_its_model_along_one_axis_and_every_group_alike() {
    let registry = nn::family::Registry::new([models::qwen3::family::FAMILY]).unwrap();
    let refused = |launch: &EngineArgs| -> String {
        let family = crate::process::family::resolve(
            &registry,
            Path::new(&launch.engine_config.model.model),
        )
        .unwrap();
        let ranks = ModelRunner::of(launch, family).unwrap().ranks();
        format!("{:#}", ranks.err().expect("the deployment is refused"))
    };

    let two_axes = parallel_launch(4, |block| {
        block.tensor_parallel_size = 2;
        block.pipeline_parallel_size = 2;
    });
    assert!(refused(&two_axes).contains("one axis"));

    let gathered = parallel_launch(2, |block| {
        block.sequence_parallel = proto::config::SequenceParallel::Allgather {
            allgather_degree: 2,
        };
    });
    assert!(refused(&gathered).contains("Ulysses"));

    let stepped = parallel_launch(2, |block| {
        block.sequence_parallel = proto::config::SequenceParallel::Ulysses {
            ulysses_degree: 2,
            projection: proto::config::HeadProjection::Exchange,
            projection_rows: Some(64),
        };
    });
    assert!(refused(&stepped).contains("projection_rows"));

    // The stages of a pipeline meet at a barrier of one process.
    let mut spread = parallel_launch(2, |block| block.pipeline_parallel_size = 2);
    spread.engine_config.parallel.worker_groups[0].ranks[0].host = "elsewhere".to_owned();
    assert!(refused(&spread).contains("more than one host"));

    // A prefill group of two pipeline stages beside a decode group of two tensor ranks.
    let mut split = parallel_launch(4, |_| {});
    let group = |id: &str, role, devices: [&str; 2], block: BlockConfig| WorkerGroupConfig {
        id: WorkerGroupId(id.to_owned()),
        role,
        copies: 1,
        blocks: BTreeMap::from([(proto::config::DEFAULT_BLOCK.to_owned(), block)]),
        ranks: devices
            .iter()
            .map(|device| WorkerRank {
                host: "localhost".to_owned(),
                device: device.parse().unwrap(),
            })
            .collect(),
        queue_depth: 2,
        mem_fraction_static: None,
    };
    split.engine_config.parallel.worker_groups = vec![
        group(
            "prefill",
            proto::config::WorkerGroupRole::Model,
            ["cuda:0", "cuda:1"],
            BlockConfig {
                pipeline_parallel_size: 2,
                ..BlockConfig::parallel(vec![0, 1])
            },
        ),
        group(
            "decode",
            proto::config::WorkerGroupRole::Model,
            ["cuda:2", "cuda:3"],
            BlockConfig {
                tensor_parallel_size: 2,
                ..BlockConfig::parallel(vec![0, 1])
            },
        ),
    ];
    split.group = "prefill".to_owned();
    let refusal = refused(&split);
    assert!(
        refusal.contains("prefill") && refusal.contains("decode"),
        "{refusal}"
    );
}

/// A deployment of one scheduler's group of two tensor-parallel ranks over the fixture, with
/// expert parallelism (`moe_config.expert_parallel`) when `expert_parallel` holds.
fn tensor_group(expert_parallel: bool) -> EngineArgs {
    let mut launch = parallel_launch(2, |block| block.tensor_parallel_size = 2);
    launch.engine_config.moe.expert_parallel = expert_parallel;
    launch
}

/// A scheduler's group of two tensor-parallel ranks runs no exchange, with expert parallelism
/// (`docs/expert_parallelism.md`) or without: every rank holds every token. Where its experts lie
/// is the placement's ([`expert_parallelism_places_whole_experts_on_a_tensor_group_and_shares_them_in_a_union`]).
#[test]
fn a_tensor_group_runs_no_exchange_with_or_without_expert_parallelism() {
    for expert_parallel in [true, false] {
        let ranks = loaded(&tensor_group(expert_parallel));
        assert_eq!(ranks.len(), 2);

        assert!(
            ranks.iter().all(|rank| rank
                .keys
                .iter()
                .all(|(operator, _)| *operator != "expert_exchange")),
            "expert parallelism {expert_parallel}"
        );
    }
}

/// The placement each rank hands its model under expert parallelism: a group of two
/// tensor-parallel ranks holds whole experts of the group's slots, each rank at its tensor
/// position, and no expert union; two schedulers of one rank each form an expert union, each
/// keeping its scheduler's half of the experts, which their exchange reaches.
#[test]
fn expert_parallelism_places_whole_experts_on_a_tensor_group_and_shares_them_in_a_union() {
    let registry = nn::family::Registry::new([models::qwen3::family::FAMILY]).unwrap();
    let placements = |launch: &EngineArgs| -> Vec<nn::family::TextPlacement> {
        let family = crate::process::family::resolve(
            &registry,
            Path::new(&launch.engine_config.model.model),
        )
        .unwrap();
        let ranks = ModelRunner::of(launch, family).unwrap().ranks().unwrap();
        ranks
            .iter()
            .map(|rank| rank.text_placement().unwrap())
            .collect()
    };
    let half = |rank| nn::Split::new(2, rank).unwrap();

    for expert_parallel in [true, false] {
        let tensor: Vec<(nn::Split, nn::Split, bool)> = placements(&tensor_group(expert_parallel))
            .iter()
            .map(|placement| {
                (
                    placement.tensor,
                    placement.experts,
                    placement.tensor_experts,
                )
            })
            .collect();
        // The group's ranks are listed in descending device order, so its first rank is
        // position one.
        assert_eq!(
            tensor,
            [
                (half(1), nn::Split::WHOLE, expert_parallel),
                (half(0), nn::Split::WHOLE, expert_parallel)
            ],
            "expert parallelism {expert_parallel}"
        );
    }

    let mut union = launch();
    let scheduler = |index: usize| WorkerGroupConfig {
        id: WorkerGroupId(format!("model-{index}")),
        role: Default::default(),
        copies: 1,
        ranks: vec![WorkerRank {
            host: "localhost".to_owned(),
            device: proto::config::RankDevice::cuda(index as u32),
        }],
        blocks: WorkerGroupConfig::single_block(proto::config::DEFAULT_BLOCK, 1),
        queue_depth: 2,
        mem_fraction_static: None,
    };
    union.engine_config.parallel.worker_groups = vec![scheduler(0), scheduler(1)];
    union.engine_config.parallel.data_parallel_size = std::num::NonZeroUsize::new(2).unwrap();
    union.engine_config.moe.expert_parallel = true;
    union.group = "model-0".to_owned();
    union.devices = vec![0, 1];
    union.world_size = 2;
    let shared: Vec<(nn::Split, nn::Split, bool)> = placements(&union)
        .iter()
        .map(|placement| {
            (
                placement.tensor,
                placement.experts,
                placement.tensor_experts,
            )
        })
        .collect();
    assert_eq!(
        shared,
        [
            (nn::Split::WHOLE, half(0), false),
            (nn::Split::WHOLE, half(1), false)
        ]
    );
}

/// Expert parallelism outside an expert union shards a group's experts over its tensor-parallel
/// ranks, so a group split over pipeline stages or sequence members with the flag is refused at
/// start rather than served with every expert on every rank.
#[test]
fn a_pipeline_or_sequence_group_with_expert_parallelism_is_refused() {
    let registry = nn::family::Registry::new([models::qwen3::family::FAMILY]).unwrap();
    let stages = |block: &mut BlockConfig| block.pipeline_parallel_size = 2;
    let members = |block: &mut BlockConfig| {
        block.sequence_parallel = proto::config::SequenceParallel::Ulysses {
            ulysses_degree: 2,
            projection: proto::config::HeadProjection::Gather,
            projection_rows: None,
        };
    };
    for mut launch in [parallel_launch(2, stages), parallel_launch(2, members)] {
        launch.engine_config.moe.expert_parallel = true;
        let family = crate::process::family::resolve(
            &registry,
            Path::new(&launch.engine_config.model.model),
        )
        .unwrap();
        let ranks = ModelRunner::of(&launch, family).unwrap().ranks();
        let refusal = format!("{:#}", ranks.err().expect("the deployment is refused"));
        assert!(refusal.contains("expert_parallel"), "{refusal}");
    }
}
