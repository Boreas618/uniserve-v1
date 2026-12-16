//! Host-tier and switch-host detach unit tests.

use std::collections::BTreeMap;
use std::num::NonZeroU32;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use hlse_core::Machine as _;
use hlse_core::contexts::KeyForm;
use proto::config::{DeviceKind, KvCacheConfig, SchedulerConfig, WorkerGroupConfig};
use proto::request::{
    CachePolicy, GenerationFeatures, GenerationLimits, GenerationRequest, MultimodalInputs,
    Request, RequestId as ProtoRequestId, SamplingParams,
};
use storage::runtime::{
    Class, Completion, Context, Group, GroupId, Medium, Open, Opened, Page, Region, Registers,
    Request as PoolRequest, RequestId as PoolRequestId, Segments,
};
use storage::{Key, QueuePair};

use crate::batch::capacity::CapturedShapes;
use crate::batch::{
    BatchOutput, CallOutput, CallStatus, Generations, ScheduleOutput, Shape, StepMode,
    TimingCounters,
};
use crate::scheduler::types::tests::{built_in, capacity, tuned};
use crate::scheduler::{Executor, KeepFailure, Message, Reservations, Scheduler, StoreLoss};
use hlse_core::contexts::ContextDecl;

const PAGE: u64 = 4096;

fn cached(
    group: u8,
    class: u8,
    keys: impl IntoIterator<Item = Key>,
) -> Arc<[storage::protocol::CachedBlock]> {
    keys.into_iter()
        .map(|key| storage::protocol::CachedBlock {
            key,
            class,
            group: GroupId(group),
            hosted: false,
            offset: 0,
        })
        .collect()
}

#[derive(Default)]
struct TestExecutor {
    submitted: Arc<Mutex<Vec<ScheduleOutput>>>,
    stamped: Arc<Mutex<Vec<PoolRequest>>>,
}

impl Executor for TestExecutor {
    fn submit(&self, batch: ScheduleOutput) {
        self.submitted.lock().unwrap().push(batch);
    }

    fn map(&self, _: GroupId, _: Vec<crate::scheduler::Mapping>) {}

    fn stamp(&self, _: GroupId, requests: Vec<PoolRequest>) {
        self.stamped.lock().unwrap().extend(requests);
    }
}

type TestHarness = (
    Scheduler,
    QueuePair,
    Arc<Mutex<Vec<ScheduleOutput>>>,
    Arc<Mutex<Vec<PoolRequest>>>,
);

/// Hybrid scheduler with class 0 (`Appended`, arena 0) + class 1 (`Overwritten`, arena 1),
/// matching hybrid attention + GDN state-checkpoint deployments with `host_tier = false`.
fn make_hybrid_scheduler() -> TestHarness {
    make_hybrid_scheduler_of(GroupId(0))
}

/// [`make_hybrid_scheduler`] as the scheduler of the session's group `group_id`: the session
/// numbers one group per scheduler from 0 up to `group_id`, as the replicas of one engine are
/// numbered, and the scheduler built is the last one's.
fn make_hybrid_scheduler_of(group_id: GroupId) -> TestHarness {
    let mut pool = QueuePair::create(1 << 20, 1).unwrap();
    let engine = QueuePair::open(pool.duplicate().unwrap(), true).unwrap();
    let mut scratch = Vec::new();
    while pool.next_request(&mut scratch).unwrap() {}

    let session_groups: Vec<GroupId> = (0..=group_id.0).map(GroupId).collect();
    let layout = Open {
        oldest: storage::runtime::VERSIONS.oldest(),
        newest: Some(storage::runtime::VERSIONS.newest()),
        epoch: 1,
        trial: false,
        regions: vec![
            Region {
                name: "kv-appended".to_owned(),
                tier: Medium::Device,
                space: "kv-appended".to_owned(),
                unit_bytes: PAGE,
                part_bytes: PAGE,
                reserved: 0,
                units: 8,
                limit: 8,
                segments: Vec::new(),
                memory: String::new(),
            },
            Region {
                name: "kv-state".to_owned(),
                tier: Medium::Device,
                space: "kv-state".to_owned(),
                unit_bytes: PAGE,
                part_bytes: PAGE,
                reserved: 0,
                units: 8,
                limit: 8,
                segments: Vec::new(),
                memory: String::new(),
            },
            Region {
                name: "slots".to_owned(),
                tier: Medium::Device,
                space: "slots".to_owned(),
                unit_bytes: 256,
                part_bytes: 256,
                reserved: 0,
                units: 4,
                limit: 4,
                segments: Vec::new(),
                memory: String::new(),
            },
        ],
        classes: vec![
            Class {
                units: 1,
                host: None,
                tensors: [0; 32],
                encoding: [0; 32],
                context: Some(Context::Appended { positions: 16 }),
                pages: vec![(PAGE, 64)],
            },
            Class {
                units: 1,
                host: None,
                tensors: [0; 32],
                encoding: [0; 32],
                context: Some(Context::Overwritten),
                pages: vec![(PAGE, 64)],
            },
            Class {
                units: 0,
                host: None,
                tensors: [0; 32],
                encoding: [0; 32],
                context: None,
                pages: Vec::new(),
            },
        ],
        trajectory: 1,
        groups: session_groups
            .iter()
            .map(|&id| Group {
                id,
                memory: "memory".to_owned(),
                slots: 16,
                regions: vec![vec![0], vec![1], Vec::new()],
                receives: Vec::new(),
                parts: Vec::new(),
            })
            .collect(),
        schedulers: session_groups.iter().map(|&id| vec![id]).collect(),
    };
    let opened = Opened {
        regions: vec![(0, 8), (1, 8), (2, 4)],
        segments: vec![
            Segments::default(),
            Segments::default(),
            Segments::default(),
        ],
        limits: vec![8, 8, 4],
        registers: session_groups
            .iter()
            .map(|_| Registers { completed: vec![0] })
            .collect(),
        session: 1,
        version: Some(storage::runtime::VERSIONS.newest()),
        transports: Vec::new(),
    };

    let mut cap = capacity();
    cap.kv_cache = Some(KvCacheConfig {
        block_size: NonZeroU32::new(16),
        host_tier: false,
        ..KvCacheConfig::default()
    });
    cap.cache_groups = vec![(ContextDecl::append(), 16), (ContextDecl::overwrite(), 16)];
    cap.functions.insert("prefill".to_owned(), 16);
    cap.functions.insert("decode".to_owned(), 16);
    cap.buckets = CapturedShapes::from(vec![
        Shape::prefill(16, 64, StepMode::PREFILL_GREEDY),
        Shape::prefill(16, 64, StepMode::PREFILL_WRITE),
        Shape::prefill(16, 64, StepMode::PREFILL_OUTPUT),
        Shape::decode(16, true),
        Shape::decode(16, false),
    ]);
    let group_cfg = WorkerGroupConfig::data_parallel(
        &["localhost".to_owned()],
        DeviceKind::Cpu,
        1,
        1,
        2,
        BTreeMap::new(),
    )
    .remove(0);

    let executor = TestExecutor::default();
    let submitted = Arc::clone(&executor.submitted);
    let stamped = Arc::clone(&executor.stamped);
    let (out_tx, _out_rx) = crossbeam_channel::unbounded();
    let sched = Scheduler::new(
        SchedulerConfig::default(),
        GenerationLimits {
            features: GenerationFeatures::UNDERSTANDING,
            ..GenerationLimits::default()
        },
        &layout,
        &opened,
        usize::from(group_id.0),
        engine,
        vec![(group_cfg, cap)],
        built_in(),
        Box::new(executor),
        out_tx,
        Arc::new(Generations::new(1, 1)),
        tuned(),
    )
    .expect("hybrid scheduler builds on CPU");
    (sched, pool, submitted, stamped)
}

fn flush_stamped(sched: &mut Scheduler, stamped: &Arc<Mutex<Vec<PoolRequest>>>) {
    let reqs: Vec<PoolRequest> = std::mem::take(&mut *stamped.lock().unwrap());
    if !reqs.is_empty() {
        sched.apply(Message::Submit(reqs));
        sched.step();
    }
}

fn drain_requests(pool: &mut QueuePair) -> Vec<(PoolRequestId, PoolRequest)> {
    let mut out = Vec::new();
    let mut record = Vec::new();
    while pool.next_request(&mut record).unwrap() {
        out.push(PoolRequest::decode(&record).unwrap());
    }
    out
}

fn push_completion(pool: &mut QueuePair, id: PoolRequestId, completion: Completion) {
    let mut record = Vec::new();
    completion.encode(id, &mut record);
    assert!(pool.complete(&record).unwrap());
}

fn finish_listing(
    sched: &mut Scheduler,
    pool: &mut QueuePair,
    keys: Vec<(Key, u8, u16, u8, u64, u64)>,
) {
    // Answer every `Request::List` the scheduler queued (for example, `AttachHost`'s catalogue
    // listing followed by an explicit `Message::Relist`): each `List` occupies the cold lane's
    // whole completion ring budget while unanswered, so dropping a subsequent `List` without
    // completing it would block every later cold-lane request (`Evict`, `EvictHost`).
    loop {
        sched.step();
        let mut listed = false;
        for (id, req) in drain_requests(pool) {
            if matches!(req, PoolRequest::List) {
                push_completion(pool, id, Completion::Listing { keys: keys.clone() });
                listed = true;
            }
        }
        if !listed {
            break;
        }
    }
}

fn gen_request(id: u64, prompt: Vec<u32>) -> Request {
    Request::Generation(Box::new(GenerationRequest {
        request_id: ProtoRequestId(id),
        trace: 0,
        prompt_token_ids: prompt,
        multimodal_inputs: MultimodalInputs::default(),
        sampling: SamplingParams::default(),
        max_und_tokens: 8,
        priority: 0,
        cache: CachePolicy::default(),
        generated_token_ids: Vec::new(),
        adapter: 0,
        transfer: false,
        lend: None,
        extras: Default::default(),
    }))
}

/// Discovers the exact prefix (class 0) and overwritten snapshot (class 1) block keys that
/// `Serving` derives for `prompt` (24 tokens -> block 0 of 16 tokens) by running one prefill
/// step on a scratch hybrid scheduler.
fn derive_hybrid_block_keys(prompt: &[u32]) -> (Key, Key) {
    let (mut sched, mut pool, submitted, stamped) = make_hybrid_scheduler();
    finish_listing(&mut sched, &mut pool, Vec::new());

    sched.apply(Message::AddRequest(
        gen_request(1, prompt.to_vec()),
        NonZeroU32::new(16).unwrap(),
        Vec::new(),
    ));
    let mut seen = Vec::new();
    let batch = loop {
        sched.step();
        if let Some(batch) = submitted.lock().unwrap().pop() {
            break batch;
        }
        let reqs = drain_requests(&mut pool);
        let mut progressed = false;
        for (id, req) in reqs {
            seen.push(req.clone());
            match req {
                PoolRequest::Attach { .. } => {
                    push_completion(&mut pool, id, Completion::Attached { slot: 0 });
                    progressed = true;
                }
                PoolRequest::Grow { items, .. } => {
                    for (owner, reaches) in items {
                        let through = reaches.iter().map(|&(_, t)| t).max().unwrap_or(0);
                        let blocks: Vec<(u8, u32, Vec<Page>)> = reaches
                            .iter()
                            .flat_map(|&(class, through)| {
                                (0..through).map(move |at| {
                                    (
                                        class,
                                        at,
                                        vec![Page {
                                            arena: u32::from(class),
                                            offset: u64::from(at) * PAGE,
                                            bytes: PAGE,
                                        }],
                                    )
                                })
                            })
                            .collect();
                        push_completion(
                            &mut pool,
                            id,
                            Completion::Place {
                                owner,
                                through,
                                blocks,
                            },
                        );
                    }
                    progressed = true;
                }
                _ => {}
            }
        }
        assert!(
            progressed,
            "prefill batch submitted; saw pool requests {seen:?}"
        );
    };
    sched.apply(Message::Output(
        batch,
        Ok(BatchOutput {
            calls: vec![CallOutput {
                status: CallStatus::Ok,
                error_code: None,
                error_message: None,
                tokens: vec![77],
                committed: 24,
                token_logprobs: Vec::new(),
                prompt_logprobs: Vec::new(),
                media_output: None,
            }],
            timing: TimingCounters::default(),
            forward_stats: None,
        }),
    ));
    sched.step();
    flush_stamped(&mut sched, &stamped);
    let reqs = drain_requests(&mut pool);
    let key_prefix = reqs
        .iter()
        .find_map(|(_, req)| match *req {
            PoolRequest::Commit { class: 0, key, .. } => Some(key),
            _ => None,
        })
        .expect("class 0 prefix commit");
    let key_snapshot = reqs
        .iter()
        .find_map(|(_, req)| match *req {
            PoolRequest::Commit { class: 1, key, .. } => Some(key),
            _ => None,
        })
        .expect("class 1 overwritten snapshot commit");
    (key_prefix, key_snapshot)
}

/// Admits a request with `prompt` and returns the cached blocks the scheduler asks the pool to
/// pin for it, `(class, key)` each: the blocks the arrival hit instead of computing.
fn pinned_by_arrival(
    sched: &mut Scheduler,
    pool: &mut QueuePair,
    id: u64,
    prompt: &[u32],
) -> Vec<(u8, Key)> {
    sched.apply(Message::AddRequest(
        gen_request(id, prompt.to_vec()),
        NonZeroU32::new(16).unwrap(),
        Vec::new(),
    ));

    let mut pinned = Vec::new();
    for _ in 0..8 {
        sched.step();
        let mut progressed = false;
        for (id, req) in drain_requests(pool) {
            match req {
                PoolRequest::Attach { .. } => {
                    push_completion(pool, id, Completion::Attached { slot: 0 });
                    progressed = true;
                }
                PoolRequest::Pin { class, keys, .. } => {
                    let count = keys.len();
                    pinned.extend(keys.into_iter().map(|key| (class, key)));
                    push_completion(
                        pool,
                        id,
                        Completion::Pinned {
                            blocks: vec![Vec::new(); count],
                            host: 0,
                        },
                    );
                    progressed = true;
                }
                _ => {}
            }
        }
        if !progressed {
            break;
        }
    }
    pinned
}

/// One session numbers the groups of all its schedulers, and the pool's listing states each
/// block's groups by those numbers. Every scheduler of the session, not only its first, learns
/// from a listing the blocks its own group's device holds, keeps them across a listing that
/// has it forget what vanished, and neither learns nor hits a block another group holds.
#[test]
fn each_scheduler_of_a_session_reads_its_own_group_in_the_pool_listing() {
    let prompts: [Vec<u32>; 2] = [(100..124).collect(), (300..324).collect()];
    let keys = [
        derive_hybrid_block_keys(&prompts[0]),
        derive_hybrid_block_keys(&prompts[1]),
    ];

    // The session's listing: the device of group `g` holds the blocks of `prompts[g]`.
    let listing: Vec<(Key, u8, u16, u8, u64, u64)> = [GroupId(0), GroupId(1)]
        .into_iter()
        .zip(keys)
        .flat_map(|(group, (prefix, snapshot))| {
            [
                (prefix, 0u8, 16u16, 0u8, group.bit(), 0u64),
                (snapshot, 1, 16, 0, group.bit(), 0),
            ]
        })
        .collect();

    for own in 0..2usize {
        let other = 1 - own;
        let group = GroupId(u8::try_from(own).unwrap());
        let (mut sched, mut pool, _, _) = make_hybrid_scheduler_of(group);
        finish_listing(&mut sched, &mut pool, Vec::new());

        // The scheduler learns the catalogue, then two listings have it forget the blocks that
        // are no longer listed for its group: a relist and a shrink's listing.
        for _ in 0..2 {
            sched.apply(Message::Relist);
            finish_listing(&mut sched, &mut pool, listing.clone());
        }
        sched.relist_shrunk();
        finish_listing(&mut sched, &mut pool, listing.clone());

        let hit = pinned_by_arrival(&mut sched, &mut pool, 2, &prompts[own]);
        assert!(
            hit.contains(&(0, keys[own].0)),
            "the scheduler of group {own} must hit its own group's block: {hit:?}"
        );

        let missed = pinned_by_arrival(&mut sched, &mut pool, 3, &prompts[other]);
        assert!(
            !missed
                .iter()
                .any(|&(_, key)| key == keys[other].0 || key == keys[other].1),
            "the scheduler of group {own} must not take group {other}'s blocks for its own: \
             {missed:?}"
        );
    }
}

#[test]
fn catalogue_learns_overwritten_host_tier_blocks_as_snapshot_and_matches_arrival() {
    let prompt: Vec<u32> = (100..124).collect();
    let (key_prefix, key_snapshot) = derive_hybrid_block_keys(&prompt);

    let (mut sched, mut pool, _, _) = make_hybrid_scheduler();
    finish_listing(&mut sched, &mut pool, Vec::new());

    // Attach temporary switch host tier for both appended (0) and overwritten (1) classes.
    let (tx, rx) = crossbeam_channel::bounded(1);
    sched.apply(Message::AttachHost(vec![0, 1], None, tx));
    sched.step();
    assert_eq!(rx.try_recv(), Ok(()));

    // Relist catalogue where BOTH blocks exist ONLY on the host tier (`held = 0, hosts = 1`).
    sched.apply(Message::Relist);
    finish_listing(
        &mut sched,
        &mut pool,
        vec![(key_prefix, 0, 16, 0, 0, 1), (key_snapshot, 1, 16, 0, 0, 1)],
    );

    let snapshot_entry = sched
        .serving
        .contexts()
        .tier_blocks()
        .find(|(digest, _)| digest.0 == key_snapshot.0)
        .expect("overwritten host block learned in tier_blocks");
    assert_eq!(
        snapshot_entry.1.form,
        KeyForm::Snapshot,
        "overwritten host-tier block must be tagged KeyForm::Snapshot, not KeyForm::Prefix"
    );

    // Admit an arrival with the matching prompt: answer `Attach` and each `Request::Load`
    // (`Pair::post` serializes `Request::Load` one at a time against the completion ring
    // budget) and verify BOTH class 0 and overwritten class 1 are loaded from the host tier.
    sched.apply(Message::AddRequest(
        gen_request(2, prompt),
        NonZeroU32::new(16).unwrap(),
        Vec::new(),
    ));
    let mut loaded_classes: Vec<(u8, Key)> = Vec::new();
    for _ in 0..4 {
        sched.step();
        let batch = drain_requests(&mut pool);
        let mut progressed = false;
        for (id, req) in batch {
            match req {
                PoolRequest::Attach { .. } => {
                    push_completion(&mut pool, id, Completion::Attached { slot: 0 });
                    progressed = true;
                }
                PoolRequest::Load { class, keys, .. } => {
                    loaded_classes.push((class, keys[0]));
                    push_completion(&mut pool, id, Completion::Loaded);
                    progressed = true;
                }
                _ => {}
            }
        }
        if !progressed {
            break;
        }
    }
    assert!(
        loaded_classes.contains(&(0, key_prefix)),
        "arrival must load appended prefix block from host tier: {loaded_classes:?}"
    );
    assert!(
        loaded_classes.contains(&(1, key_snapshot)),
        "arrival must match and load overwritten snapshot from host tier: {loaded_classes:?}"
    );
}

/// Admits a request with `prompt` and answers each `Load` the scheduler asks of the pool as
/// loaded; returns the blocks loaded from the host tier, `(class, key)` each.
fn loaded_by_arrival(
    sched: &mut Scheduler,
    pool: &mut QueuePair,
    id: u64,
    prompt: &[u32],
) -> Vec<(u8, Key)> {
    sched.apply(Message::AddRequest(
        gen_request(id, prompt.to_vec()),
        NonZeroU32::new(16).unwrap(),
        Vec::new(),
    ));

    let mut loaded = Vec::new();
    for _ in 0..8 {
        sched.step();
        let mut progressed = false;
        for (id, req) in drain_requests(pool) {
            match req {
                PoolRequest::Attach { .. } => {
                    push_completion(pool, id, Completion::Attached { slot: 0 });
                    progressed = true;
                }
                PoolRequest::Load { class, keys, .. } => {
                    loaded.extend(keys.into_iter().map(|key| (class, key)));
                    push_completion(pool, id, Completion::Loaded);
                    progressed = true;
                }
                _ => {}
            }
        }
        if !progressed {
            break;
        }
    }
    loaded
}

/// A switch-time host region that still holds blocks when its switch ends (a rollback as much
/// as a commit) is closed, not detached: a request that hits a block the switch offloaded
/// loads it from the host instead of computing it again, nothing more is stored to the
/// region, and the close is answered once the last block left it, which is when the caller
/// detaches the region.
#[test]
fn a_closed_switch_host_serves_its_blocks_until_none_is_left() {
    let prompt: Vec<u32> = (100..124).collect();
    let (key_prefix, key_snapshot) = derive_hybrid_block_keys(&prompt);
    let (key_cached, _) = derive_hybrid_block_keys(&(300..324).collect::<Vec<u32>>());

    let (mut sched, mut pool, _, _) = make_hybrid_scheduler();
    finish_listing(&mut sched, &mut pool, Vec::new());

    // The switch attached a host region and offloaded two blocks to it: only the host holds
    // them (`held = 0, hosts = 1`). A third block is cached on the device and held by no
    // request.
    let (tx, rx) = crossbeam_channel::bounded(1);
    sched.apply(Message::AttachHost(vec![0, 1], None, tx));
    sched.step();
    assert_eq!(rx.try_recv(), Ok(()));
    sched.apply(Message::Relist);
    finish_listing(
        &mut sched,
        &mut pool,
        vec![
            (key_prefix, 0, 16, 0, 0, 1),
            (key_snapshot, 1, 16, 0, 0, 1),
            (key_cached, 0, 16, 0, 1, 0),
        ],
    );

    // The switch ends. The region still holds blocks, so the close stays unanswered.
    let (closed_tx, closed_rx) = crossbeam_channel::bounded(1);
    sched.apply(Message::CloseHost(closed_tx));
    sched.step();
    assert!(
        closed_rx.try_recv().is_err(),
        "a region that holds blocks must not be reported empty"
    );

    // A closed region takes no store: offloading the unheld device block stores nothing.
    let (demoted_tx, demoted_rx) = crossbeam_channel::bounded(1);
    sched.apply(Message::DemoteUnheld(
        0,
        cached(0, 0, [key_cached]),
        Reservations::default(),
        demoted_tx,
    ));
    sched.step();
    let stores = drain_requests(&mut pool);
    assert!(
        stores
            .iter()
            .all(|(_, req)| !matches!(req, PoolRequest::Store { .. })),
        "a closed host region must take no store: {stores:?}"
    );
    assert_eq!(demoted_rx.try_recv().map(|demoted| demoted.blocks), Ok(0));

    // A request with the offloaded prefix hits: both blocks are loaded from the host.
    let loaded = loaded_by_arrival(&mut sched, &mut pool, 2, &prompt);
    assert!(
        loaded.contains(&(0, key_prefix)) && loaded.contains(&(1, key_snapshot)),
        "the arrival must load the blocks the switch offloaded: {loaded:?}"
    );

    // The last block left the region: the close is answered, and the host tier holds nothing.
    assert_eq!(closed_rx.try_recv(), Ok(true));
    assert_eq!(sched.serving.contexts().tier_blocks().count(), 0);
}

/// A switch reclaim that begins while a host region is closed stores to the region again: the
/// close waiting for the region to empty ends unfulfilled, so its caller detaches nothing.
#[test]
fn a_closed_switch_host_opens_again_for_the_next_switch() {
    let prompt: Vec<u32> = (100..124).collect();
    let (key_prefix, key_snapshot) = derive_hybrid_block_keys(&prompt);

    let (mut sched, mut pool, _, _) = make_hybrid_scheduler();
    finish_listing(&mut sched, &mut pool, Vec::new());

    let (tx, rx) = crossbeam_channel::bounded(1);
    sched.apply(Message::AttachHost(vec![0, 1], None, tx));
    sched.step();
    assert_eq!(rx.try_recv(), Ok(()));
    sched.apply(Message::Relist);
    finish_listing(
        &mut sched,
        &mut pool,
        vec![(key_prefix, 0, 16, 0, 0, 1), (key_snapshot, 1, 16, 0, 0, 1)],
    );

    let (closed_tx, closed_rx) = crossbeam_channel::bounded(1);
    sched.apply(Message::CloseHost(closed_tx));
    sched.step();
    assert!(closed_rx.try_recv().is_err());

    let (tx, rx) = crossbeam_channel::bounded(1);
    sched.apply(Message::AttachHost(vec![0, 1], None, tx));
    sched.step();
    assert_eq!(rx.try_recv(), Ok(()));
    assert_eq!(closed_rx.try_recv(), Ok(false));

    // The blocks are still the host's, and still loaded on a hit.
    let loaded = loaded_by_arrival(&mut sched, &mut pool, 2, &prompt);
    assert!(
        loaded.contains(&(0, key_prefix)),
        "the reopened region must still serve its blocks: {loaded:?}"
    );
}

/// `Message::DetachHost` directly drops detached classes from `switch_hosted`, aborts queued
/// host-tier stores for detached classes (their blocks stay on the device), forgets detached host
/// tier blocks via `Input::ForgetTier`, and replies immediately without speculative reloads.
#[test]
fn detach_host_drops_switch_classes_aborts_queued_stores_and_forgets_tier() {
    let (mut sched, mut pool, _, _) = make_hybrid_scheduler();
    finish_listing(&mut sched, &mut pool, Vec::new());

    // Cap `copy_budget` to 1 block so a 2-block `DemoteUnheld` submits 1 store and leaves the
    // second queued in `pending_stores`.
    let mut custom_tuning = (*sched.policy.tuning.load_full()).clone();
    custom_tuning.copy_budget = Some(PAGE);
    sched.policy.tuning.store(Arc::new(custom_tuning));
    sched.policy.budget.copy_budget = PAGE;

    let (tx, rx) = crossbeam_channel::bounded(1);
    sched.apply(Message::AttachHost(vec![0, 1], None, tx));
    sched.step();
    assert_eq!(rx.try_recv(), Ok(()));

    let gpu_a = Key([0x11; 32]);
    let gpu_b = Key([0x12; 32]);
    let tier_prefix = Key([0x21; 32]);
    let tier_snapshot = Key([0x22; 32]);
    sched.apply(Message::Relist);
    finish_listing(
        &mut sched,
        &mut pool,
        vec![
            (gpu_a, 0, 16, 0, 1, 0),
            (gpu_b, 0, 16, 0, 1, 0),
            (tier_prefix, 0, 16, 0, 0, 1),
            (tier_snapshot, 1, 16, 0, 0, 1),
        ],
    );

    // Queue 2 class-0 stores: `gpu_a` submits immediately, `gpu_b` stays queued behind
    // `copy_budget`.
    let (demote_tx, _demote_rx) = crossbeam_channel::bounded(1);
    sched.apply(Message::DemoteUnheld(
        0,
        cached(0, 0, [gpu_a, gpu_b]),
        Reservations::default(),
        demote_tx,
    ));
    sched.pair.post().unwrap();
    let reqs_before_detach = drain_requests(&mut pool);
    assert!(
        !reqs_before_detach
            .iter()
            .any(|(_, r)| matches!(r, PoolRequest::Store { keys, .. } if keys.contains(&gpu_b))),
        "second class-0 store should remain queued behind copy_budget: {reqs_before_detach:?}"
    );

    // Detach only class 0 while `gpu_a`'s `Request::Store` is still in flight:
    // - queued class-0 store (`gpu_b`) aborts immediately into `Evict`
    // - class-0 tier block (`tier_prefix`) is forgotten immediately, while class-1 (`tier_snapshot`) stays
    // - `detach_rx` MUST wait until in-flight `gpu_a` finishes so the caller never unregisters the
    //   host region underneath an active store/copy!
    let store_a_id = reqs_before_detach
        .into_iter()
        .find_map(|(id, r)| match r {
            PoolRequest::Store { keys, .. } if keys == vec![gpu_a] => Some(id),
            _ => None,
        })
        .expect("first class-0 store submitted");
    let (detach_tx, detach_rx) = crossbeam_channel::bounded(1);
    sched.apply(Message::DetachHost(vec![0], detach_tx));
    sched.pair.post().unwrap();
    assert!(
        matches!(
            detach_rx.try_recv(),
            Err(crossbeam_channel::TryRecvError::Empty)
        ),
        "DetachHost must wait for in-flight class-0 Store before replying"
    );
    let reqs = drain_requests(&mut pool);
    assert!(
        !reqs.iter().any(|(_, r)| matches!(
            r,
            PoolRequest::Attach { .. } | PoolRequest::Load { .. } | PoolRequest::List
        )),
        "DetachHost must not emit speculative Attach/Load/List requests: {reqs:?}"
    );
    let evicted: Vec<Key> = reqs
        .into_iter()
        .filter_map(|(_, r)| match r {
            PoolRequest::Evict { keys } => Some(keys),
            _ => None,
        })
        .flatten()
        .collect();
    // A block the host did not keep stays cached on the device: the demotion reports the
    // failure and the reclaim states the host shortfall instead of dropping the block.
    assert!(
        !evicted.contains(&gpu_b),
        "aborted queued store for detached class 0 must keep the block on the device: {evicted:?}"
    );
    assert!(sched.blocks.catalogue.id_of(&gpu_b).is_some());
    assert_eq!(sched.tier.switch_hosted, vec![1]);
    let remaining_tier: Vec<Key> = sched
        .serving
        .contexts()
        .tier_blocks()
        .map(|(d, _)| Key(d.0))
        .collect();
    assert_eq!(remaining_tier, vec![tier_snapshot]);

    // Now the in-flight `gpu_a` store completes with `Completion::Stored` (racing `StoreEnd::Held`
    // after detach): `stored()` MUST NOT resurrect `gpu_a` in `Contexts::tier_blocks`, MUST keep
    // the demote-unheld block on the device, and MUST now deliver `detach_rx`.
    push_completion(
        &mut pool,
        store_a_id,
        Completion::Stored { keys: vec![gpu_a] },
    );
    sched.step();
    assert_eq!(detach_rx.try_recv(), Ok(()));
    let post_reqs = drain_requests(&mut pool);
    let post_evicted: Vec<Key> = post_reqs
        .into_iter()
        .filter_map(|(_, r)| match r {
            PoolRequest::Evict { keys } => Some(keys),
            _ => None,
        })
        .flatten()
        .collect();
    assert!(
        !post_evicted.contains(&gpu_a),
        "detached in-flight store must keep the block on the device: {post_evicted:?}"
    );
    assert!(sched.blocks.catalogue.id_of(&gpu_a).is_some());
    let remaining_after: Vec<Key> = sched
        .serving
        .contexts()
        .tier_blocks()
        .map(|(d, _)| Key(d.0))
        .collect();
    assert_eq!(
        remaining_after,
        vec![tier_snapshot],
        "detached StoreEnd::Held must never resurrect stale tier_blocks"
    );

    // Detach all remaining classes (`empty` filter) with nothing in flight: replies immediately,
    // clearing `switch_hosted`, tier blocks, and offer tracking.
    let (detach_all_tx, detach_all_rx) = crossbeam_channel::bounded(1);
    sched.apply(Message::DetachHost(Vec::new(), detach_all_tx));
    assert_eq!(detach_all_rx.try_recv(), Ok(()));
    assert!(sched.tier.switch_hosted.is_empty());
    assert_eq!(sched.serving.contexts().tier_blocks().len(), 0);
    assert!(sched.tier.offered.is_empty());
    assert!(sched.tier.unfilled_loaded.is_empty());
}

/// While online GPU traffic is active (`online_step_time().is_some()`), detaching a switch-time
/// host region replies immediately without stalling `apply()` on tens of thousands of synchronous
/// `ForgetTier` / `EvictHost` mutations, and drains all detached digests incrementally through
/// `advance_background` (`AdaptivePacer`).
#[test]
fn detach_host_defers_forget_tier_into_incremental_background_slices_while_online() {
    let keys: Vec<Key> = (1u8..=16).map(|b| Key([b; 32])).collect();
    let (mut sched, mut pool) = switch_host_with_cached(&keys);
    // `switch_host_with_cached` already attached class 0; learn every key as a host-tier block via
    // a catalogue listing reply.
    sched.list_catalogue(false);
    sched.step();
    let list_id = drain_requests(&mut pool)
        .into_iter()
        .find_map(|(id, req)| matches!(req, PoolRequest::List).then_some(id))
        .expect("list_catalogue submits Request::List");
    push_completion(
        &mut pool,
        list_id,
        Completion::Listing {
            keys: keys.iter().map(|&k| (k, 0, 16, 0b010, 0, 1)).collect(),
        },
    );
    sched.step();
    assert_eq!(sched.serving.contexts().tier_blocks().len(), keys.len());

    // Simulate active online serving (`online_step_time().is_some()`).
    sched.apply(Message::AddRequest(
        gen_request(1, vec![10, 11, 12, 13]),
        NonZeroU32::new(16).unwrap(),
        Vec::new(),
    ));
    sched
        .exec
        .step_times
        .insert(("decode".to_owned(), 1, 1), 5_000);
    assert!(sched.online_step_time().is_some());

    let (detach_tx, detach_rx) = crossbeam_channel::bounded(1);
    sched.apply(Message::DetachHost(vec![0], detach_tx));
    assert_eq!(
        detach_rx.try_recv(),
        Ok(()),
        "DetachHost with zero in-flight copies must reply immediately"
    );
    assert!(
        sched.has_ready_background(),
        "detached tier forgets must defer into incremental background maintenance while online"
    );
    assert_eq!(sched.tier.pending_forget_tier.len(), keys.len());
    assert_eq!(sched.serving.contexts().tier_blocks().len(), keys.len());

    // Advance background maintenance incrementally: yielding after the first adaptive chunk leaves
    // remaining digests queued for subsequent turns instead of stalling one step.
    let mut checks = 0usize;
    let first_posted = sched.advance_background(Instant::now(), &mut || {
        checks += 1;
        // `advance_background` polls `should_yield()` on entry (#1), before entering
        // `advance_pending_forget_tier` (#2), and before each chunk (#3 = chunk 1, #4 = chunk 2).
        checks > 3
    });
    assert!(
        first_posted,
        "first background slice must emit EvictHost for its chunk"
    );
    assert!(
        !sched.tier.pending_forget_tier.is_empty(),
        "yielding mid-drain must preserve remaining digests for later turns"
    );
    assert!(
        sched.tier.pending_forget_tier.len() < keys.len(),
        "first background slice must make forward progress"
    );

    // Drain the rest without yielding and post queued host evicts to the pool ring.
    while !sched.tier.pending_forget_tier.is_empty() {
        let _ = sched.advance_background(Instant::now(), &mut || false);
    }
    sched.pair.post().unwrap();
    assert!(sched.tier.pending_forget_tier.is_empty());
    assert_eq!(sched.serving.contexts().tier_blocks().len(), 0);

    let evicted: Vec<Key> = drain_requests(&mut pool)
        .into_iter()
        .filter_map(|(_, req)| match req {
            PoolRequest::EvictHost { keys } => Some(keys),
            _ => None,
        })
        .flatten()
        .collect();
    assert_eq!(evicted.len(), keys.len());
}

#[test]
fn eviction_demotes_unheld_blocks_to_switch_host_and_falls_back_on_shortage() {
    use super::super::reserve::EvictOutcome;
    let prompt_a: Vec<u32> = (100..124).collect();
    let prompt_b: Vec<u32> = (200..224).collect();
    let prompt_c: Vec<u32> = (300..324).collect();
    let (prefix_a, snap_a) = derive_hybrid_block_keys(&prompt_a);
    let (_prefix_b, snap_b) = derive_hybrid_block_keys(&prompt_b);
    let (_prefix_c, snap_c) = derive_hybrid_block_keys(&prompt_c);

    let (mut sched, mut pool, _, _) = make_hybrid_scheduler();
    finish_listing(&mut sched, &mut pool, Vec::new());

    // Attach temporary switch host tier for classes 0 and 1.
    let (tx, rx) = crossbeam_channel::bounded(1);
    sched.apply(Message::AttachHost(vec![0, 1], None, tx));
    sched.step();
    assert_eq!(rx.try_recv(), Ok(()));

    // Seed all blocks as device-only (`held = 1, hosts = 0`).
    sched.apply(Message::Relist);
    finish_listing(
        &mut sched,
        &mut pool,
        vec![
            (prefix_a, 0, 16, 0, 1, 0),
            (snap_a, 1, 16, 0, 1, 0),
            (snap_b, 1, 16, 0, 1, 0),
            (snap_c, 1, 16, 0, 1, 0),
        ],
    );

    let id_snap_a = sched
        .blocks
        .catalogue
        .id_of(&snap_a)
        .expect("snap_a tracked");
    let id_snap_b = sched
        .blocks
        .catalogue
        .id_of(&snap_b)
        .expect("snap_b tracked");
    let id_snap_c = sched
        .blocks
        .catalogue
        .id_of(&snap_c)
        .expect("snap_c tracked");

    // (1) Non-superseded full snapshot demotes to temporary switch host instead of direct
    // `Request::Evict`: `Request::Store` is emitted and `returning()` stays true while in
    // flight.
    assert_eq!(
        sched.evict_or_demote_block(id_snap_a),
        EvictOutcome::Demoting
    );
    // Repeating on the same in-flight key stays `Demoting` without submitting a duplicate store.
    assert_eq!(
        sched.evict_or_demote_block(id_snap_a),
        EvictOutcome::Demoting
    );
    sched.flush_stores();
    sched.flush_evicts();
    sched.step();
    assert!(sched.returning());
    let reqs = drain_requests(&mut pool);
    let store_a = reqs
        .iter()
        .find_map(|(id, req)| match req {
            PoolRequest::Store { keys, tier, .. }
                if *tier == Medium::Host && keys.contains(&snap_a) =>
            {
                Some(*id)
            }
            _ => None,
        })
        .expect("eviction must offload unheld snapshot via Request::Store");
    assert!(
        !reqs
            .iter()
            .any(|(_, req)| matches!(req, PoolRequest::Evict { keys } if keys.contains(&snap_a))),
        "must not evict from device before host store completes: {reqs:?}"
    );

    // Once the pool reports `Stored`, the block stays in the host tier and evicts from GPU.
    push_completion(
        &mut pool,
        store_a,
        Completion::Stored { keys: vec![snap_a] },
    );
    sched.step();
    let evict_reqs = drain_requests(&mut pool);
    assert!(
        evict_reqs
            .iter()
            .any(|(_, req)| matches!(req, PoolRequest::Evict { keys } if keys.contains(&snap_a))),
        "device copy must evict after host store lands: {evict_reqs:?}"
    );
    assert!(
        sched
            .serving
            .contexts()
            .tier_blocks()
            .any(|(digest, _)| digest.0 == snap_a.0),
        "host tier must preserve demoted snapshot"
    );
    assert!(sched.blocks.catalogue.id_of(&snap_a).is_none());

    // (2) When the host tier is full (`Completion::Shortage`), eviction-demotion falls back to
    // direct `Request::Evict` so GPU eviction always makes forward progress without livelock.
    assert_eq!(
        sched.evict_or_demote_block(id_snap_b),
        EvictOutcome::Demoting
    );
    sched.flush_stores();
    sched.step();
    let reqs_b = drain_requests(&mut pool);
    let store_b = reqs_b
        .iter()
        .find_map(|(id, req)| match req {
            PoolRequest::Store { keys, .. } if keys.contains(&snap_b) => Some(*id),
            _ => None,
        })
        .expect("snap_b store submitted");
    push_completion(
        &mut pool,
        store_b,
        Completion::Shortage {
            owner: None,
            rollback_pages: Vec::new(),
        },
    );
    sched.step();
    let fallback_reqs = drain_requests(&mut pool);
    assert!(
        fallback_reqs
            .iter()
            .any(|(_, req)| matches!(req, PoolRequest::Evict { keys } if keys.contains(&snap_b))),
        "host-full Shortage must fall back to direct device Evict: {fallback_reqs:?}"
    );
    assert!(sched.blocks.catalogue.id_of(&snap_b).is_none());

    // (3) Superseded decode checkpoints bypass host offload and reclaim directly via Evict.
    sched.blocks.catalogue.supersede(id_snap_c);
    assert_eq!(
        sched.evict_or_demote_block(id_snap_c),
        EvictOutcome::Evicted
    );
    sched.flush_stores();
    sched.flush_evicts();
    sched.step();
    let reqs_c = drain_requests(&mut pool);
    assert!(
        !reqs_c.iter().any(
            |(_, req)| matches!(req, PoolRequest::Store { keys, .. } if keys.contains(&snap_c))
        ),
        "superseded decode checkpoint must not waste host tier bandwidth: {reqs_c:?}"
    );
    assert!(
        reqs_c
            .iter()
            .any(|(_, req)| matches!(req, PoolRequest::Evict { keys } if keys.contains(&snap_c))),
        "superseded decode checkpoint must evict directly: {reqs_c:?}"
    );
}

/// Background D2H `Request::Store` copies (`Completion::Copy`) must piggyback on active decode
/// batches while `in_flight > 0` (avoiding synchronous empty-carrier waits that block
/// `Job::Stamp` on the worker thread), and must emit an empty carrier immediately once the
/// group becomes idle (`in_flight == 0`) so offload/drain never deadlocks.
#[test]
fn background_store_copy_piggybacks_on_active_decode_and_carries_when_idle() {
    let (mut sched, mut pool, submitted, _stamped) = make_hybrid_scheduler();
    sched.groups[0].config.queue_depth = 2;
    finish_listing(&mut sched, &mut pool, Vec::new());

    let (host_tx, host_rx) = crossbeam_channel::bounded(1);
    sched.apply(Message::AttachHost(vec![0], None, host_tx));
    sched.step();
    assert_eq!(host_rx.try_recv(), Ok(()));

    // Learn one cached block in class 0 and trigger a host-tier `DemoteUnheld` store.
    let key = Key([0x42; 32]);
    sched.apply(Message::Relist);
    sched.step();
    let list_id = drain_requests(&mut pool)
        .into_iter()
        .find_map(|(id, req)| matches!(req, PoolRequest::List).then_some(id))
        .expect("Relist submits Request::List");
    push_completion(
        &mut pool,
        list_id,
        Completion::Listing {
            keys: vec![(key, 0, 16, 0, 1, 0)],
        },
    );
    sched.step();
    let _ = drain_requests(&mut pool);

    let (demote_tx, _demote_rx) = crossbeam_channel::bounded(1);
    sched.apply(Message::DemoteUnheld(
        0,
        cached(0, 0, [key]),
        Reservations::default(),
        demote_tx,
    ));
    sched.step();
    let store_id = drain_requests(&mut pool)
        .into_iter()
        .find_map(|(id, req)| {
            matches!(
                req,
                PoolRequest::Store {
                    ref keys,
                    tier: Medium::Host,
                    ..
                } if keys.contains(&key)
            )
            .then_some(id)
        })
        .expect("DemoteUnheld submits Request::Store");

    // (1) While a real decode batch is in flight (`in_flight == 1 < depth == 2`), answering
    //     `Request::Store` with `Completion::Copy` must NOT launch an empty carrier batch.
    sched.groups[0].in_flight = 1;
    submitted.lock().unwrap().clear();
    push_completion(
        &mut pool,
        store_id,
        Completion::Copy {
            group: GroupId(0),
            keys: vec![key],
            from: Vec::new(),
            to: Vec::new(),
            encodings: None,
            parts: Vec::new(),
        },
    );
    sched.step();
    assert!(
        submitted.lock().unwrap().is_empty(),
        "background Store copy must piggyback while in_flight > 0 instead of launching an empty carrier"
    );
    assert_eq!(
        sched.control.pending_carrier(0),
        Some(false),
        "pending_carriers must stay non-urgent while waiting for next real batch or idle"
    );

    // (2) Once the group becomes idle (`in_flight == 0`), the very next step launches one
    //     empty carrier batch so background host stores drain with zero deadlock.
    sched.groups[0].in_flight = 0;
    sched.step();
    let batches = submitted.lock().unwrap();
    assert_eq!(
        batches.len(),
        1,
        "idle group must immediately launch one empty carrier batch for pending Store copy"
    );
    assert_eq!(batches[0].shape.rows, 0);
    assert!(sched.control.pending_carrier(0).is_none());
}

fn chain_for_prompt(sched: &Scheduler, prompt: &[u32]) -> hlse_core::contexts::Chained {
    let contexts = sched.serving.contexts();
    hlse_core::contexts::Chained::new(
        Vec::new(),
        prompt.to_vec(),
        Vec::new(),
        sched.arenas.block_size,
        contexts.computation(),
        contexts.decls(),
    )
    .expect("chained digests for hybrid prompt")
}

/// Drives active in-place adopted continuations through `Attach`, `Request::Take` of
/// `take_blocks` full appended blocks (`class 0`), tail `Request::Import`, and `Request::Commit`
/// with `cache.read = false` so the blocks land purely via `Contexts::Commit(adopted)` (without
/// arrival-time `Pin` anchoring or follow-up decode dispatches) before any new arrival arrives.
fn register_adopted_continuations(
    sched: &mut Scheduler,
    pool: &mut QueuePair,
    stamped: &Arc<Mutex<Vec<PoolRequest>>>,
    continuations: &[(u64, Vec<u32>, u32, u64)],
) {
    if sched.handoff.transports.is_empty() {
        sched
            .handoff
            .transports
            .push(storage::runtime::TransportCode(1));
    }
    let root = sched.lend_root_for_test(0);
    for (id, prompt, lent_tokens, _) in continuations {
        let Request::Generation(mut req) = gen_request(*id, prompt.clone()) else {
            unreachable!();
        };
        req.cache = CachePolicy {
            read: false,
            write: true,
            ..CachePolicy::default()
        };
        req.lend = Some(proto::request::Lend {
            endpoint: None,
            session: 2,
            owner: *id,
            tokens: *lent_tokens,
            root: Some(root),
        });
        sched.apply(Message::AddRequest(
            Request::Generation(req),
            NonZeroU32::new(16).unwrap(),
            Vec::new(),
        ));
    }
    let take_blocks = continuations[0].3;
    let mut took = 0usize;
    let mut imported = 0usize;
    let mut next_tail_page = take_blocks;
    let mut next_slot = 0u32;
    let mut commits_answered = 0usize;
    for _ in 0..20 {
        if imported == continuations.len() {
            let (tx, _rx) = crossbeam_channel::bounded(1);
            sched.apply(Message::Pause(tx));
        }
        sched.step();
        flush_stamped(sched, stamped);
        let batch = drain_requests(pool);
        if batch.is_empty()
            && stamped.lock().unwrap().is_empty()
            && imported == continuations.len()
            && commits_answered >= continuations.len()
        {
            break;
        }
        for (req_id, req) in batch {
            match req {
                PoolRequest::Attach { .. } => {
                    let slot = next_slot;
                    next_slot += 1;
                    push_completion(pool, req_id, Completion::Attached { slot });
                }
                PoolRequest::Take { class, count, .. } => {
                    if class == 0 {
                        assert_eq!(u64::from(count), take_blocks);
                        took += 1;
                        let blocks = (0..take_blocks)
                            .map(|idx| {
                                vec![Page {
                                    arena: 0,
                                    offset: idx * PAGE,
                                    bytes: PAGE,
                                }]
                            })
                            .collect();
                        push_completion(pool, req_id, Completion::Taken { blocks });
                    } else {
                        push_completion(pool, req_id, Completion::Taken { blocks: Vec::new() });
                    }
                }
                PoolRequest::Import { .. } => {
                    imported += 1;
                    let page_idx = next_tail_page;
                    next_tail_page += 1;
                    push_completion(
                        pool,
                        req_id,
                        Completion::Imported {
                            pages: vec![Page {
                                arena: 0,
                                offset: page_idx * PAGE,
                                bytes: PAGE,
                            }],
                        },
                    );
                }
                PoolRequest::Commit { .. } => {
                    commits_answered += 1;
                    push_completion(pool, req_id, Completion::Committed);
                }
                _ => {}
            }
        }
    }
    assert_eq!(
        took,
        continuations.len(),
        "every continuation must run in-place Request::Take"
    );
    assert_eq!(
        imported,
        continuations.len(),
        "every continuation must finish Import"
    );
    assert!(
        stamped.lock().unwrap().is_empty(),
        "all stamped commits from adopted continuations must settle"
    );
}

/// A resident overwritten snapshot shallower than the exact shared-prefix branch boundary
/// (e.g. `k = 2` inside a 4-block shared prefix) must be anchored on both lazy post-import
/// eviction (in-place adopted `Contexts` holders, before any new arrival) and host-tier arrival
/// anchoring, so LRU eviction recycles ordinary cold snapshots first and subsequent arrivals
/// still hit the shared prefix instead of dropping to `0`.
#[test]
fn non_boundary_shared_prefix_snapshot_anchored_and_preserved_across_eviction() {
    use super::super::reserve::{ClassRoom, Places};

    let (mut sched, mut pool, _, stamped) = make_hybrid_scheduler();
    finish_listing(&mut sched, &mut pool, Vec::new());

    let shared_prefix: Vec<u32> = (100..164).collect();
    let mut prompt_a = shared_prefix.clone();
    prompt_a.extend(1000..1024);
    let mut prompt_b = shared_prefix.clone();
    prompt_b.extend(2000..2024);
    let mut prompt_c = shared_prefix.clone();
    prompt_c.extend(3000..3024);
    let cold_1: Vec<u32> = (5000..5024).collect();
    let cold_2: Vec<u32> = (6000..6024).collect();

    let chain_a = chain_for_prompt(&sched, &prompt_a);
    let chain_c = chain_for_prompt(&sched, &prompt_c);
    let chain_cold_1 = chain_for_prompt(&sched, &cold_1);
    let chain_cold_2 = chain_for_prompt(&sched, &cold_2);
    let computation = sched.serving.contexts().computation();

    let app_shared: Vec<Key> = chain_a.block_digests()[0][..4]
        .iter()
        .map(|d| Key(d.0))
        .collect();
    // Only the shallower snapshot `k = 2` (32 tokens) is resident; exact branch `k = 4` (64
    // tokens) and `k = 3` (48 tokens) do not exist.
    let snap_shared_k2 = Key(chain_a
        .snapshot_digest(computation, 1, 2)
        .expect("k = 2 shared snapshot digest")
        .0);
    let snap_cold_1 = Key(chain_cold_1
        .snapshot_digest(computation, 1, 1)
        .expect("cold_1 snapshot digest")
        .0);
    let snap_cold_2 = Key(chain_cold_2
        .snapshot_digest(computation, 1, 1)
        .expect("cold_2 snapshot digest")
        .0);

    // Catalogue `snap_shared_k2` FIRST (oldest in `Blocks::unheld[class=1]`), ahead of cold
    // snapshots, reproducing `BufferPool::list`'s `DenseMap` slot-0 warmup ordering.
    let mut listed = vec![(snap_shared_k2, 1, 16, 0, 1, 0)];
    for &app_key in &app_shared {
        listed.push((app_key, 0, 16, 0, 1, 0));
    }
    listed.push((snap_cold_1, 1, 16, 0, 1, 0));
    listed.push((snap_cold_2, 1, 16, 0, 1, 0));
    sched.apply(Message::Relist);
    finish_listing(&mut sched, &mut pool, listed);

    // (1) Post-import window BEFORE any brand-new arrival arrives: two continuations that
    //     diverged into block 5 (`lent_tokens = 84`, unique `k = 5` checkpoints) adopt
    //     `app_shared[0..4]` in place through `Contexts::Commit`. Evicting 2 overwritten blocks
    //     must lazily anchor `snap_shared_k2` to `app_shared[1]` and recycle `snap_cold_1` +
    //     `snap_cold_2` while preserving `snap_shared_k2`.
    register_adopted_continuations(
        &mut sched,
        &mut pool,
        &stamped,
        &[(10, prompt_a.clone(), 84, 5), (11, prompt_b.clone(), 84, 5)],
    );
    assert!(sched.blocks.shared_snapshot_anchors_dirty);

    let mut class1_page = Places::default();
    class1_page.add((1, PAGE, 64), 1);
    let wanted = class1_page.times(2);
    let rooms = vec![ClassRoom {
        class: 1,
        places: class1_page,
        demand: 2,
    }];
    let evicted = sched.evict_in(0, &wanted, &rooms);
    assert_eq!(evicted.offered, 2);
    sched.flush_evicts();
    sched.step();
    let reqs = drain_requests(&mut pool);
    let mut evicted_keys: Vec<Key> = Vec::new();
    for (id, req) in reqs {
        if let PoolRequest::Evict { keys } = req {
            evicted_keys.extend(keys.iter().copied());
            push_completion(&mut pool, id, Completion::Evicted { keys });
        }
    }
    sched.step();
    let _ = drain_requests(&mut pool);
    assert!(
        evicted_keys.contains(&snap_cold_1) && evicted_keys.contains(&snap_cold_2),
        "eviction must recycle ordinary cold snapshots first: {evicted_keys:?}"
    );
    assert!(
        !evicted_keys.contains(&snap_shared_k2),
        "eviction must preserve non-boundary shared snapshot k = 2: {evicted_keys:?}"
    );
    assert!(sched.blocks.catalogue.id_of(&snap_shared_k2).is_some());
    assert!(sched.blocks.catalogue.id_of(&snap_cold_1).is_none());
    assert!(sched.blocks.catalogue.id_of(&snap_cold_2).is_none());

    // (2) Observable hit check: a brand-new arrival sharing `shared_prefix` matches and loads
    //     the surviving `snap_shared_k2` and `app_shared[0..2]` (32 tokens hit instead of 0).
    sched.apply(Message::Resume);
    sched.apply(Message::AddRequest(
        gen_request(12, prompt_c.clone()),
        NonZeroU32::new(16).unwrap(),
        Vec::new(),
    ));
    let mut pinned: Vec<(u8, Key)> = Vec::new();
    for _ in 0..8 {
        sched.step();
        let batch = drain_requests(&mut pool);
        let mut progressed = false;
        for (id, req) in batch {
            match req {
                PoolRequest::Attach { .. } => {
                    push_completion(&mut pool, id, Completion::Attached { slot: 0 });
                    progressed = true;
                }
                PoolRequest::Pin { class, keys, .. } => {
                    let count = keys.len();
                    for key in keys {
                        pinned.push((class, key));
                    }
                    push_completion(
                        &mut pool,
                        id,
                        Completion::Pinned {
                            blocks: vec![Vec::new(); count],
                            host: 0,
                        },
                    );
                    progressed = true;
                }
                PoolRequest::Load { class, keys, .. } => {
                    for key in keys {
                        pinned.push((class, key));
                    }
                    push_completion(&mut pool, id, Completion::Loaded);
                    progressed = true;
                }
                _ => {}
            }
        }
        if !progressed {
            break;
        }
    }
    assert!(
        pinned.contains(&(1, snap_shared_k2)),
        "new arrival must hit preserved non-boundary shared snapshot k = 2: {pinned:?}"
    );
    assert!(
        pinned.contains(&(0, app_shared[0])) && pinned.contains(&(0, app_shared[1])),
        "new arrival must hit shared appended prefix blocks 0..2: {pinned:?}"
    );

    // (3) Host-tier non-boundary snapshot anchoring: when `snap_shared_k2` resides ONLY on the
    //     host tier (`held = 0, hosts = 1`), `anchor_shared_prefix_snapshots` still discovers
    //     and anchors it to `app_shared[1]`.
    let (mut sched_host, mut pool_host, _, stamped_host) = make_hybrid_scheduler();
    finish_listing(&mut sched_host, &mut pool_host, Vec::new());
    let (htx, hrx) = crossbeam_channel::bounded(1);
    sched_host.apply(Message::AttachHost(vec![0, 1], None, htx));
    sched_host.step();
    assert_eq!(hrx.try_recv(), Ok(()));

    let mut host_listed = vec![(snap_shared_k2, 1, 16, 0, 0, 1)];
    for &app_key in &app_shared {
        host_listed.push((app_key, 0, 16, 0, 1, 0));
    }
    sched_host.apply(Message::Relist);
    finish_listing(&mut sched_host, &mut pool_host, host_listed);
    register_adopted_continuations(
        &mut sched_host,
        &mut pool_host,
        &stamped_host,
        &[(20, prompt_a, 84, 5), (21, prompt_b, 84, 5)],
    );
    sched_host.anchor_shared_prefix_snapshots(0, &chain_c);
    assert!(
        sched_host
            .blocks
            .catalogue
            .is_anchored_shared_key(&snap_shared_k2, |anchor| {
                sched_host
                    .serving
                    .contexts()
                    .holder_count(0, &hlse_core::key::Key(anchor.0))
            }),
        "host-tier non-boundary shared snapshot k = 2 must be anchored to shared prefix"
    );
}

/// Only live full blocks require host capacity. A superseded checkpoint
/// and a partial tail can be dropped even without a host attachment.
#[test]
fn demote_unheld_and_tail_demand_filter_superseded_and_partial_blocks() {
    let (mut sched, mut pool, _, _) = make_hybrid_scheduler();
    finish_listing(&mut sched, &mut pool, Vec::new());

    let (tx, rx) = crossbeam_channel::bounded(1);
    sched.apply(Message::AttachHost(vec![0, 1], None, tx));
    sched.step();
    assert_eq!(rx.try_recv(), Ok(()));

    let snap_live = Key([0x51; 32]);
    let snap_superseded = Key([0x52; 32]);
    let kv_tail = Key([0x53; 32]);

    sched.apply(Message::Relist);
    finish_listing(
        &mut sched,
        &mut pool,
        vec![
            (snap_live, 1, 16, 0, 1, 0),
            (snap_superseded, 1, 16, 0, 1, 0),
            // `tokens = 8 < block_size (16)` marks `kv_tail` as a sub-block tail.
            (kv_tail, 0, 8, 0, 1, 0),
        ],
    );
    let id_superseded = sched
        .blocks
        .catalogue
        .id_of(&snap_superseded)
        .expect("snap_superseded tracked");
    let id_tail = sched
        .blocks
        .catalogue
        .id_of(&kv_tail)
        .expect("kv_tail tracked");
    sched.blocks.catalogue.supersede(id_superseded);
    assert!(sched.blocks.catalogue.is_superseded(id_superseded));
    assert!(sched.blocks.catalogue.is_tail(id_tail));

    let (tx, rx) = crossbeam_channel::bounded(1);
    let mut blocks = cached(0, 1, [snap_live, snap_superseded]).to_vec();
    blocks.extend_from_slice(&cached(0, 0, [kv_tail]));
    sched.apply(Message::TailDemand(blocks.into(), false, tx));
    let demand = rx
        .try_recv()
        .expect("the scheduler classified the selected blocks");
    assert_eq!(demand[0], 0);
    assert_eq!(demand[1], 1);

    let (demote0_tx, demote0_rx) = crossbeam_channel::bounded(1);
    sched.apply(Message::DemoteUnheld(
        0,
        cached(0, 0, [kv_tail]),
        Reservations::default(),
        demote0_tx,
    ));
    let (demote_tx, demote_rx) = crossbeam_channel::bounded(1);
    sched.apply(Message::DemoteUnheld(
        1,
        cached(0, 1, [snap_live, snap_superseded]),
        Reservations::default(),
        demote_tx,
    ));
    sched.step();
    let demoted0 = demote0_rx
        .try_recv()
        .expect("DemoteUnheld(region 0) replies immediately after reclaiming sub-block tail");
    assert_eq!(demoted0.blocks, 0);
    let reqs = drain_requests(&mut pool);
    let mut stored_keys = Vec::new();
    let mut evicted_keys = Vec::new();
    let mut store_id = None;
    for (id, req) in reqs {
        match req {
            PoolRequest::Store {
                keys,
                tier: Medium::Host,
                ..
            } => {
                stored_keys.extend(keys);
                store_id = Some(id);
            }
            PoolRequest::Evict { keys } => {
                evicted_keys.extend(keys);
            }
            _ => {}
        }
    }
    assert_eq!(
        stored_keys,
        vec![snap_live],
        "DemoteUnheld must offload only live full blocks to host tier"
    );
    assert!(
        evicted_keys.contains(&snap_superseded) && evicted_keys.contains(&kv_tail),
        "DemoteUnheld must immediately Evict superseded and tail blocks: {evicted_keys:?}"
    );
    assert!(
        !evicted_keys.contains(&snap_live),
        "live full block must not evict before host Store completes"
    );

    push_completion(
        &mut pool,
        store_id.expect("Store submitted for snap_live"),
        Completion::Stored {
            keys: vec![snap_live],
        },
    );
    sched.step();
    let demoted = demote_rx
        .try_recv()
        .expect("DemoteUnheld replies once live host store finishes");
    assert_eq!(demoted.blocks, 1);
    assert_eq!(demoted.bytes, PAGE);
    assert!(
        sched
            .serving
            .contexts()
            .tier_blocks()
            .any(|(digest, _)| digest.0 == snap_live.0),
        "live snapshot must reside on host tier after DemoteUnheld"
    );
    assert!(
        !sched
            .serving
            .contexts()
            .tier_blocks()
            .any(|(digest, _)| digest.0 == snap_superseded.0 || digest.0 == kv_tail.0),
        "superseded checkpoint and sub-block tail must never enter host tier"
    );

    // (b) Without any attached host tier (`hosted` and `switch_hosted` empty): `DemoteUnheld`
    //     still directly reclaims superseded/tail blocks via `Request::Evict` and leaves live
    //     full blocks untouched, replying with `blocks == 0`.
    let (mut sched_nohost, mut pool_nohost, _, _) = make_hybrid_scheduler();
    finish_listing(&mut sched_nohost, &mut pool_nohost, Vec::new());

    let snap_live_2 = Key([0x61; 32]);
    let snap_superseded_2 = Key([0x62; 32]);
    sched_nohost.apply(Message::Relist);
    finish_listing(
        &mut sched_nohost,
        &mut pool_nohost,
        vec![
            (snap_live_2, 1, 16, 0, 1, 0),
            (snap_superseded_2, 1, 16, 0, 1, 0),
        ],
    );
    let id_sup_2 = sched_nohost
        .blocks
        .catalogue
        .id_of(&snap_superseded_2)
        .expect("snap_superseded_2 tracked");
    sched_nohost.blocks.catalogue.supersede(id_sup_2);

    let (demote_tx2, demote_rx2) = crossbeam_channel::bounded(1);
    sched_nohost.apply(Message::DemoteUnheld(
        1,
        cached(0, 1, [snap_live_2, snap_superseded_2]),
        Reservations::default(),
        demote_tx2,
    ));
    sched_nohost.step();
    let nohost_reqs = drain_requests(&mut pool_nohost);
    assert!(
        !nohost_reqs
            .iter()
            .any(|(_, req)| matches!(req, PoolRequest::Store { .. })),
        "unhosted scheduler must never emit Request::Store: {nohost_reqs:?}"
    );
    let nohost_evicts: Vec<Key> = nohost_reqs
        .into_iter()
        .filter_map(|(_, req)| match req {
            PoolRequest::Evict { keys } => Some(keys),
            _ => None,
        })
        .flatten()
        .collect();
    assert_eq!(
        nohost_evicts,
        vec![snap_superseded_2],
        "unhosted DemoteUnheld must reclaim superseded block directly and keep live block"
    );
    let demoted2 = demote_rx2
        .try_recv()
        .expect("unhosted DemoteUnheld replies immediately");
    assert_eq!(demoted2.blocks, 0);
    assert_eq!(demoted2.bytes, 0);
    assert!(sched_nohost.blocks.catalogue.id_of(&snap_live_2).is_some());
    assert!(
        sched_nohost
            .blocks
            .catalogue
            .id_of(&snap_superseded_2)
            .is_none()
    );
}

/// Publishing a newer decode checkpoint for an overwritten class immediately supersedes and
/// reclaims the previous unheld decode checkpoint via `Request::Evict`, while prompt checkpoints
/// are never superseded and checkpoints held by another request remain cached.
#[test]
fn superseded_decode_checkpoint_reclaims_immediately_unless_held() {
    let (mut sched, mut pool, _, _) = make_hybrid_scheduler();
    finish_listing(&mut sched, &mut pool, Vec::new());

    let prompt_snap = Key([0xA1; 32]);
    let decode_snap_1 = Key([0xA2; 32]);
    let decode_snap_2 = Key([0xA3; 32]);
    sched.apply(Message::Relist);
    finish_listing(
        &mut sched,
        &mut pool,
        vec![
            (prompt_snap, 1, 16, 0, 1, 0),
            (decode_snap_1, 1, 16, 0, 1, 0),
            (decode_snap_2, 1, 16, 0, 1, 0),
        ],
    );

    // Admit one active request with a 16-token prompt (`at == 1` is prompt; `at >= 2` is decode).
    sched.apply(Message::AddRequest(
        gen_request(1, vec![7; 16]),
        NonZeroU32::new(16).unwrap(),
        Vec::new(),
    ));
    sched.admit();
    let _ = drain_requests(&mut pool);
    let owner = sched
        .requests
        .get(&ProtoRequestId(1))
        .and_then(|entry| entry.owner)
        .map(|(owner, _)| owner)
        .expect("admitted request has owner");

    // Prompt checkpoint (`at = 1`, `1 * 16 <= prompt.len()`) does not supersede anything.
    sched.committed(
        &PoolRequest::Commit {
            owner,
            class: 1,
            at: 1,
            key: prompt_snap,
            tokens: 16,
            after: Vec::new(),
        },
        &Completion::Committed,
    );
    // First decode checkpoint (`at = 2`): sets `decode_checkpoint`, no predecessor yet.
    sched.committed(
        &PoolRequest::Commit {
            owner,
            class: 1,
            at: 2,
            key: decode_snap_1,
            tokens: 16,
            after: Vec::new(),
        },
        &Completion::Committed,
    );
    sched.pair.post().unwrap();
    let before = drain_requests(&mut pool);
    assert!(
        before
            .iter()
            .all(|(_, r)| !matches!(r, PoolRequest::Evict { .. })),
        "first decode checkpoint has no predecessor to reclaim: {before:?}"
    );

    // Second decode checkpoint (`at = 3`): immediately supersedes and evicts `decode_snap_1`
    // while preserving `prompt_snap` and `decode_snap_2`.
    sched.committed(
        &PoolRequest::Commit {
            owner,
            class: 1,
            at: 3,
            key: decode_snap_2,
            tokens: 16,
            after: Vec::new(),
        },
        &Completion::Committed,
    );
    sched.pair.post().unwrap();
    let evicted: Vec<Key> = drain_requests(&mut pool)
        .into_iter()
        .filter_map(|(_, r)| match r {
            PoolRequest::Evict { keys } => Some(keys),
            _ => None,
        })
        .flatten()
        .collect();
    assert_eq!(
        evicted,
        vec![decode_snap_1],
        "superseded unheld decode checkpoint must reclaim immediately"
    );
    assert!(sched.blocks.catalogue.id_of(&prompt_snap).is_some());
    assert!(sched.blocks.catalogue.id_of(&decode_snap_1).is_none());
    assert!(sched.blocks.catalogue.id_of(&decode_snap_2).is_some());
}

/// `DemoteUnheld` offloads a large batch of unheld blocks paced by live `copy_budget` and
/// queue-pair ring capacity, keeping the reply pending until all host stores finish.
#[test]
fn demote_unheld_offloads_large_batch_within_copy_budget() {
    let (mut sched, mut pool, _, _) = make_hybrid_scheduler();
    finish_listing(&mut sched, &mut pool, Vec::new());

    // Pace stores to 32 blocks at a time via `copy_budget`.
    let mut custom_tuning = (*sched.policy.tuning.load_full()).clone();
    custom_tuning.copy_budget = Some(32 * PAGE);
    sched.policy.tuning.store(Arc::new(custom_tuning));
    sched.policy.budget.copy_budget = 32 * PAGE;

    let (tx, rx) = crossbeam_channel::bounded(1);
    sched.apply(Message::AttachHost(vec![0, 1], None, tx));
    sched.step();
    assert_eq!(rx.try_recv(), Ok(()));

    let keys: Vec<Key> = (0..150u16)
        .map(|i| {
            let mut b = [0u8; 32];
            b[0] = 0xB2;
            b[1] = (i >> 8) as u8;
            b[2] = (i & 0xFF) as u8;
            Key(b)
        })
        .collect();
    sched.apply(Message::Relist);
    finish_listing(
        &mut sched,
        &mut pool,
        keys.iter()
            .map(|&k| (k, 0u8, 16u16, 0u8, 1u64, 0u64))
            .collect(),
    );

    let (demote_tx, demote_rx) = crossbeam_channel::bounded(1);
    sched.apply(Message::DemoteUnheld(
        0,
        cached(0, 0, keys.iter().copied()),
        Reservations::default(),
        demote_tx,
    ));
    assert!(
        demote_rx.try_recv().is_err(),
        "DemoteUnheld must not reply before all stores complete"
    );

    let mut total_stored = 0usize;
    let mut store_batches = Vec::new();
    for _ in 0..32 {
        sched.step();
        let reqs = drain_requests(&mut pool);
        for (id, req) in reqs {
            if let PoolRequest::Store { keys: batch, .. } = req {
                store_batches.push(batch.len());
                total_stored += batch.len();
                push_completion(&mut pool, id, Completion::Stored { keys: batch });
            }
        }
        if let Ok(done) = demote_rx.try_recv() {
            assert_eq!(done.blocks, 150);
            assert_eq!(total_stored, 150);
            assert!(
                store_batches.iter().all(|&n| n <= 32),
                "each Request::Store batch must stay within copy_budget (32 blocks): {store_batches:?}"
            );
            return;
        }
    }
    panic!("DemoteUnheld did not complete within 32 steps (stored={total_stored})");
}

/// Forgetting 300 vanished blocks on a `Listing::Shrunk` catalogue reconciliation forgets every
/// unlisted block cleanly without emitting any `Request::Evict` and leaves zero leaked `vanished`
/// identities.
#[test]
fn forget_unlisted_forgets_shrunk_listing_without_evicts() {
    let (mut sched, mut pool, _, _) = make_hybrid_scheduler();
    finish_listing(&mut sched, &mut pool, Vec::new());

    let keys: Vec<Key> = (0..300u16)
        .map(|i| {
            let mut b = [0u8; 32];
            b[0] = 0xC3;
            b[1] = (i >> 8) as u8;
            b[2] = (i & 0xFF) as u8;
            Key(b)
        })
        .collect();
    sched.apply(Message::Relist);
    finish_listing(
        &mut sched,
        &mut pool,
        keys.iter()
            .map(|&k| (k, 0u8, 16u16, 0u8, 1u64, 0u64))
            .collect(),
    );
    assert_eq!(sched.blocks.catalogue.published().len(), 300);

    // Trigger `Listing::Shrunk` and answer with empty catalogue (all 300 vanished).
    sched.relist_shrunk();
    sched.pair.post().unwrap();
    let reqs = drain_requests(&mut pool);
    let list_id = reqs
        .iter()
        .find_map(|(id, r)| matches!(r, PoolRequest::List).then_some(*id))
        .expect("relist_shrunk submits Request::List");
    push_completion(&mut pool, list_id, Completion::Listing { keys: Vec::new() });

    sched.step();
    assert!(sched.blocks.catalogue.published().is_empty());
    assert!(sched.blocks.evicts.vanished.is_empty());
    let final_reqs = drain_requests(&mut pool);
    assert!(
        final_reqs
            .iter()
            .all(|(_, r)| !matches!(r, PoolRequest::Evict { .. })),
        "vanished blocks must never emit Request::Evict: {final_reqs:?}"
    );
}

/// Live `Message::Relist` learns large catalogues directly, delta-skips already-known
/// `(id, ctx, form)` blocks on repeated relists, and forgets superseded blocks without `Evict`s.
#[test]
fn live_relist_learns_large_catalogue_and_delta_skips_known_blocks() {
    let (mut sched, mut pool, _, _) = make_hybrid_scheduler();
    finish_listing(&mut sched, &mut pool, Vec::new());

    let keys: Vec<(Key, u8, u16, u8, u64, u64)> = (0..5_000u32)
        .map(|i| {
            let mut b = [0u8; 32];
            b[0] = 0xD4;
            b[1..5].copy_from_slice(&i.to_le_bytes());
            (Key(b), 0u8, 16u16, 0u8, 1u64, 0u64)
        })
        .collect();

    sched.apply(Message::Relist);
    sched.pair.post().unwrap();
    let list_id = drain_requests(&mut pool)
        .into_iter()
        .find_map(|(id, r)| matches!(r, PoolRequest::List).then_some(id))
        .expect("Relist submits Request::List");
    push_completion(
        &mut pool,
        list_id,
        Completion::Listing { keys: keys.clone() },
    );
    sched.step();
    assert_eq!(sched.blocks.catalogue.len(), 5_000);

    // Second live `Relist` with the exact same 5,000 resident keys delta-skips every block.
    sched.apply(Message::Relist);
    sched.pair.post().unwrap();
    let list_id_2 = drain_requests(&mut pool)
        .into_iter()
        .find_map(|(id, r)| matches!(r, PoolRequest::List).then_some(id))
        .expect("second Relist submits Request::List");
    push_completion(&mut pool, list_id_2, Completion::Listing { keys });
    sched.step();
    assert_eq!(sched.blocks.catalogue.len(), 5_000);

    // Live 9,000-key `Relist` replaces the 5,000 prior keys directly with zero `Evict`s.
    let big_keys: Vec<(Key, u8, u16, u8, u64, u64)> = (0..9_000u32)
        .map(|i| {
            let mut b = [0u8; 32];
            b[0] = 0xD5;
            b[1..5].copy_from_slice(&i.to_le_bytes());
            (Key(b), 0u8, 16u16, 0u8, 1u64, 0u64)
        })
        .collect();
    sched.apply(Message::Relist);
    sched.pair.post().unwrap();
    let list_id_3 = drain_requests(&mut pool)
        .into_iter()
        .find_map(|(id, r)| matches!(r, PoolRequest::List).then_some(id))
        .expect("third Relist submits Request::List");
    push_completion(&mut pool, list_id_3, Completion::Listing { keys: big_keys });
    sched.step();
    let reqs = drain_requests(&mut pool);
    assert!(
        reqs.iter()
            .all(|(_, r)| !matches!(r, PoolRequest::Evict { .. })),
        "unlisted blocks forgotten by Relist must not emit Request::Evict: {reqs:?}"
    );
    assert_eq!(sched.blocks.catalogue.len(), 9_000);
    assert!(sched.blocks.evicts.vanished.is_empty());
}

/// A switch cannot discard cached blocks when host capacity runs out mid-transfer.
#[test]
fn demote_unheld_reports_host_shortage_and_preserves_the_entire_device_batch() {
    let (mut sched, mut pool, _, _) = make_hybrid_scheduler();
    finish_listing(&mut sched, &mut pool, Vec::new());

    // Pace stores to 32 blocks per in-flight batch via `copy_budget` so 70 blocks split into
    // 32 submitted + 38 queued in `pending_stores`.
    let mut custom_tuning = (*sched.policy.tuning.load_full()).clone();
    custom_tuning.copy_budget = Some(32 * PAGE);
    sched.policy.tuning.store(Arc::new(custom_tuning));
    sched.policy.budget.copy_budget = 32 * PAGE;

    let (tx, rx) = crossbeam_channel::bounded(1);
    sched.apply(Message::AttachHost(vec![0], None, tx));
    sched.step();
    assert_eq!(rx.try_recv(), Ok(()));

    let keys: Vec<Key> = (1..=70u32)
        .map(|i| {
            let mut raw = [0u8; 32];
            raw[..4].copy_from_slice(&i.to_le_bytes());
            Key(raw)
        })
        .collect();
    sched.apply(Message::Relist);
    finish_listing(
        &mut sched,
        &mut pool,
        keys.iter().map(|&k| (k, 0, 16, 0, 1, 0)).collect(),
    );
    assert_eq!(sched.blocks.catalogue.len(), 70);

    let (demote_tx, demote_rx) = crossbeam_channel::bounded(1);
    sched.apply(Message::DemoteUnheld(
        0,
        cached(0, 0, keys.iter().copied()),
        Reservations::default(),
        demote_tx,
    ));
    sched.pair.post().unwrap();

    // First batch submits 32 keys (`copy_budget`); simulate a 100%-full host region (`Shortage`).
    let wave1 = drain_requests(&mut pool);
    let mut wave1_store_ids = Vec::new();
    let mut wave1_stored_keys = 0usize;
    for (id, req) in wave1 {
        if let PoolRequest::Store {
            keys,
            tier: Medium::Host,
            ..
        } = req
        {
            wave1_stored_keys += keys.len();
            wave1_store_ids.push(id);
        }
    }
    assert_eq!(
        wave1_stored_keys, 32,
        "first batch must submit 32 store keys"
    );
    for id in wave1_store_ids {
        push_completion(
            &mut pool,
            id,
            Completion::Shortage {
                owner: None,
                rollback_pages: Vec::new(),
            },
        );
    }

    sched.step();
    let done = demote_rx
        .try_recv()
        .expect("host shortage must end the demotion");
    // The reply states the pool's answer to the first store that kept nothing.
    assert!(
        matches!(
            &done.unkept,
            Some(KeepFailure::Store {
                key,
                loss: StoreLoss::Answered(Completion::Shortage { .. }),
            }) if keys.contains(key)
        ),
        "the demotion must report the host region's shortage: {:?}",
        done.unkept
    );
    assert_eq!((done.blocks, done.bytes), (0, 0));
    assert!(
        drain_requests(&mut pool)
            .into_iter()
            .all(|(_, request)| !matches!(request, PoolRequest::Evict { .. })),
        "a failed offload must leave live blocks on the device"
    );

    // The same tail remains available once the host has room again.
    let (tx, _rx) = crossbeam_channel::bounded(1);
    sched.apply(Message::DemoteUnheld(
        0,
        cached(0, 0, keys.iter().copied()),
        Reservations::default(),
        tx,
    ));
    sched.pair.post().unwrap();
    assert!(
        drain_requests(&mut pool)
            .into_iter()
            .any(|(_, request)| matches!(request, PoolRequest::Store { .. }))
    );
}

/// Regression for `#1441` T4: on a bounded dual-arena `kv_ro` with mixed page sizes (`SMALL = 1/4`
/// cell for Class 0, `CELL = 1` whole cell for Class 1), when a live Class-1 page is stranded past
/// `bound` and Class 1 has zero unheld blocks while Class 0 holds cold unheld cache, `refill()`
/// must evict at least one whole cell (`CELL / SMALL = 4` blocks) from Class 0 so `Slabs` can
/// compact and free a whole cell for Class 1, without double-evicting while that wave returns.
#[test]
fn bounded_immutable_evicts_cross_class_whole_cell_when_tail_class_has_no_unheld() {
    const CELL: u64 = 16 * 1024;
    const SMALL: u64 = 4 * 1024;

    let mut pool = QueuePair::create(1 << 20, 1).unwrap();
    let engine = QueuePair::open(pool.duplicate().unwrap(), true).unwrap();
    let mut scratch = Vec::new();
    while pool.next_request(&mut scratch).unwrap() {}

    let group_id = GroupId(0);
    let layout = Open {
        oldest: storage::runtime::VERSIONS.oldest(),
        newest: Some(storage::runtime::VERSIONS.newest()),
        epoch: 1,
        trial: false,
        regions: vec![
            Region {
                name: "kv-rw".to_owned(),
                tier: Medium::Device,
                space: "kv".to_owned(),
                unit_bytes: CELL,
                part_bytes: CELL,
                reserved: 0,
                units: 8,
                limit: 32,
                segments: Vec::new(),
                memory: String::new(),
            },
            Region {
                name: "kv-ro".to_owned(),
                tier: Medium::Device,
                space: "kv".to_owned(),
                unit_bytes: CELL,
                part_bytes: CELL,
                reserved: 0,
                units: 8,
                limit: 32,
                segments: Vec::new(),
                memory: String::new(),
            },
            Region {
                name: "slots".to_owned(),
                tier: Medium::Device,
                space: "slots".to_owned(),
                unit_bytes: 256,
                part_bytes: 256,
                reserved: 0,
                units: 4,
                limit: 4,
                segments: Vec::new(),
                memory: String::new(),
            },
        ],
        classes: vec![
            Class {
                units: 1,
                host: None,
                tensors: [0; 32],
                encoding: [0; 32],
                context: Some(Context::Appended { positions: 16 }),
                pages: vec![(SMALL, 64)],
            },
            Class {
                units: 1,
                host: None,
                tensors: [1; 32],
                encoding: [1; 32],
                context: Some(Context::Overwritten),
                pages: vec![(CELL, 64)],
            },
            Class {
                units: 0,
                host: None,
                tensors: [0; 32],
                encoding: [0; 32],
                context: None,
                pages: Vec::new(),
            },
        ],
        trajectory: 1,
        groups: vec![Group {
            id: group_id,
            memory: "memory".to_owned(),
            slots: 16,
            regions: vec![vec![0, 1], vec![0, 1], Vec::new()],
            receives: Vec::new(),
            parts: Vec::new(),
        }],
        schedulers: vec![vec![group_id]],
    };
    let opened = Opened {
        regions: vec![(0, 8), (1, 8), (2, 4)],
        segments: vec![
            Segments::default(),
            Segments::default(),
            Segments::default(),
        ],
        limits: vec![32, 32, 4],
        registers: vec![Registers { completed: vec![0] }],
        session: 1,
        version: Some(storage::runtime::VERSIONS.newest()),
        transports: Vec::new(),
    };
    let mut cap = capacity();
    cap.kv_cache = Some(KvCacheConfig {
        block_size: NonZeroU32::new(16),
        host_tier: false,
        ..KvCacheConfig::default()
    });
    cap.cache_groups = vec![(ContextDecl::append(), 16), (ContextDecl::overwrite(), 16)];
    cap.functions.insert("prefill".to_owned(), 16);
    cap.functions.insert("decode".to_owned(), 16);
    cap.buckets = CapturedShapes::from(vec![
        Shape::prefill(16, 64, StepMode::PREFILL_GREEDY),
        Shape::prefill(16, 64, StepMode::PREFILL_WRITE),
        Shape::prefill(16, 64, StepMode::PREFILL_OUTPUT),
        Shape::decode(16, true),
        Shape::decode(16, false),
    ]);
    let group_cfg = WorkerGroupConfig::data_parallel(
        &["localhost".to_owned()],
        DeviceKind::Cpu,
        1,
        1,
        2,
        BTreeMap::new(),
    )
    .remove(0);
    let executor = TestExecutor::default();
    let (out_tx, _out_rx) = crossbeam_channel::unbounded();
    let mut sched = Scheduler::new(
        SchedulerConfig::default(),
        GenerationLimits {
            features: GenerationFeatures::UNDERSTANDING,
            ..GenerationLimits::default()
        },
        &layout,
        &opened,
        0,
        engine,
        vec![(group_cfg, cap)],
        built_in(),
        Box::new(executor),
        out_tx,
        Arc::new(Generations::new(1, 1)),
        tuned(),
    )
    .expect("mixed-size dual hybrid scheduler builds on CPU");

    // Catalogue 10 unheld cold Class-0 blocks and ZERO unheld Class-1 blocks.
    let class0_keys: Vec<Key> = (1..=10u8).map(|i| Key([i; 32])).collect();
    finish_listing(
        &mut sched,
        &mut pool,
        class0_keys.iter().map(|&k| (k, 0, 16, 0, 1, 0)).collect(),
    );
    assert_eq!(sched.unheld_named_for_class(0, 0), 10);
    assert_eq!(sched.unheld_named_for_class(0, 1), 0);

    // Admit one active running request so `refill_group()` runs `refill_immutable()` with live
    // decode demand (Class 0 demand = 1 block, Class 1 demand = 1 block + 1 stranded tail page).
    let active_req = GenerationRequest {
        request_id: ProtoRequestId(1),
        trace: 0,
        prompt_token_ids: vec![7; 32],
        multimodal_inputs: MultimodalInputs::default(),
        sampling: SamplingParams::default(),
        max_und_tokens: 8,
        priority: 0,
        cache: CachePolicy {
            read: false,
            write: false,
            ..CachePolicy::default()
        },
        generated_token_ids: Vec::new(),
        adapter: 0,
        transfer: false,
        lend: None,
        extras: Default::default(),
    };
    sched.apply(Message::AddRequest(
        Request::Generation(Box::new(active_req)),
        NonZeroU32::new(16).unwrap(),
        Vec::new(),
    ));
    sched.admit();
    let _ = drain_requests(&mut pool);

    // Populate `kv_ro` (arena 1, 8 cells): fill cells 0..4 below `bound = 4 * CELL` with 16
    // SMALL pages (Class 0, leaving 1 free SMALL slot if needed? Fill all 16 slots so no free
    // cells remain below `bound`), and place 1 live Class-1 `CELL` page at offset `5 * CELL`
    // strictly past `bound`.
    let mut held_pages: Vec<Page> = (0..16u64)
        .map(|i| Page {
            arena: 1,
            offset: i * SMALL,
            bytes: SMALL,
        })
        .collect();
    held_pages.push(Page {
        arena: 1,
        offset: 5 * CELL,
        bytes: CELL,
    });
    push_completion(
        &mut pool,
        PoolRequestId(0),
        Completion::Upcall {
            question: 1,
            migrate: false,
            arena: Some(1),
            demands: Vec::new(),
            held: Some(held_pages),
        },
    );
    let (pause_tx, _pause_rx) = crossbeam_channel::bounded(1);
    sched.apply(Message::Pause(pause_tx));
    sched.step();
    sched.apply(Message::Resume);
    let _ = drain_requests(&mut pool);

    // Activate shrinking bound on `kv_ro` (`8 -> 4` cells): Class 1 has 1 live page past `bound`
    // and ZERO unheld Class-1 blocks; Class 0 has 10 unheld cold blocks.
    let (bound_tx, _bound_rx) = crossbeam_channel::bounded(1);
    sched.apply(Message::Bound(
        1,
        4,
        Some(Instant::now() + std::time::Duration::from_secs(30)),
        crate::scheduler::BoundMode::Wait,
        bound_tx,
    ));
    let _ = drain_requests(&mut pool);

    // Wave 1: cross-class whole-cell fallback must evict at least 1 whole cell (`CELL / SMALL = 4`
    // blocks) of Class 0 to free room for Class 1's stranded tail page!
    sched.refill();
    sched.flush_evicts();
    sched.pair.post().unwrap();
    let wave1_evicted: usize = drain_requests(&mut pool)
        .into_iter()
        .filter_map(|(_, r)| match r {
            PoolRequest::Evict { keys } => Some(keys.len()),
            _ => None,
        })
        .sum();
    assert!(
        wave1_evicted >= 4,
        "cross-class bounded refill must evict at least 1 whole cell (4 Class-0 blocks) for starved Class-1 tail page, got {wave1_evicted}"
    );

    // Wave 2 immediately after (while Wave 1 evictions are still returning): must NOT
    // double-evict another full cell on top of the returning Class-0 blocks.
    sched.refill();
    sched.flush_evicts();
    sched.pair.post().unwrap();
    let wave2_evicted: usize = drain_requests(&mut pool)
        .into_iter()
        .filter_map(|(_, r)| match r {
            PoolRequest::Evict { keys } => Some(keys.len()),
            _ => None,
        })
        .sum();
    assert_eq!(
        wave2_evicted, 0,
        "second refill must not double-evict while Wave 1's cross-class cell is still returning"
    );
}

/// A large shared-block catalogue (`12,000` blocks) receiving back-to-back empty `Listing::Shrunk`
/// completions forgets every unlisted block cleanly without emitting `Request::Evict` or leaking
/// `vanished` identities.
#[test]
fn forget_unlisted_large_catalogue_deduplicates_relists_without_evicts() {
    let (mut sched, mut pool, _, _) = make_hybrid_scheduler();
    finish_listing(&mut sched, &mut pool, Vec::new());

    const TOTAL: usize = 12_000;
    let keys: Vec<(Key, u8, u16, u8, u64, u64)> = (0..TOTAL as u32)
        .map(|i| {
            let mut b = [0u8; 32];
            b[0] = 0xE7;
            b[1..5].copy_from_slice(&i.to_le_bytes());
            (Key(b), 0u8, 16u16, 0u8, 1u64, 0u64)
        })
        .collect();

    sched.apply(Message::Relist);
    sched.pair.post().unwrap();
    let init_list_id = drain_requests(&mut pool)
        .into_iter()
        .find_map(|(id, r)| matches!(r, PoolRequest::List).then_some(id))
        .expect("Relist submits Request::List");
    push_completion(&mut pool, init_list_id, Completion::Listing { keys });
    sched.step();
    let _ = drain_requests(&mut pool);
    assert_eq!(sched.serving.contexts().shared_blocks(0).len(), TOTAL);
    assert_eq!(sched.blocks.catalogue.len(), TOTAL);

    // Enqueue two empty `Listing::Shrunk` reconciliations back-to-back: post the first so it is
    // in flight and the second sits held behind it (`Pair` posts one full-ring `List` at a time
    // and releases the second once the first answers; two unposted calls would coalesce into one).
    sched.relist_shrunk();
    sched.pair.post().unwrap();
    sched.relist_shrunk();
    sched.pair.post().unwrap();
    for _ in 0..2 {
        let list_id = drain_requests(&mut pool)
            .into_iter()
            .find_map(|(id, r)| matches!(r, PoolRequest::List).then_some(id))
            .expect("relist_shrunk submits Request::List");
        push_completion(&mut pool, list_id, Completion::Listing { keys: Vec::new() });
        sched.step();
    }
    let reqs = drain_requests(&mut pool);
    assert!(
        reqs.iter()
            .all(|(_, r)| !matches!(r, PoolRequest::Evict { .. })),
        "vanished blocks must never emit Request::Evict: {reqs:?}"
    );
    assert!(
        sched.blocks.evicts.vanished.is_empty(),
        "vanished set must drain cleanly with zero leaked IDs"
    );
    assert!(sched.blocks.catalogue.published().is_empty());
    assert_eq!(sched.serving.contexts().shared_blocks(0).len(), 0);
}

/// `Message::DetachHost` must wait for an in-flight `Request::Load` (including `Copy` -> `Finish`)
/// to complete, abort any `loading.short` entries for detached classes without resubmitting
/// `Request::Load`, and prevent `load_room()` from ever emitting `Request::Load` after detach.
#[test]
fn detach_host_waits_for_in_flight_load_and_guards_load_room() {
    let prompt: Vec<u32> = (400..424).collect();
    let (key_prefix, key_snapshot) = derive_hybrid_block_keys(&prompt);
    let (mut sched, mut pool, _, _) = make_hybrid_scheduler();
    finish_listing(&mut sched, &mut pool, Vec::new());

    let (tx, rx) = crossbeam_channel::bounded(1);
    sched.apply(Message::AttachHost(vec![0, 1], None, tx));
    sched.step();
    assert_eq!(rx.try_recv(), Ok(()));

    sched.apply(Message::Relist);
    finish_listing(
        &mut sched,
        &mut pool,
        vec![(key_prefix, 0, 16, 0, 0, 1), (key_snapshot, 1, 16, 0, 0, 1)],
    );

    sched.apply(Message::AddRequest(
        gen_request(10, prompt),
        NonZeroU32::new(16).unwrap(),
        Vec::new(),
    ));
    // `Pair::post` may batch both `Request::Load`s together or dispatch class 1 after class 0
    // completes: capture class 0 (and class 1 if already batched), then answer class 0 with
    // `Shortage` so class 0 parks in `loading.short` while class 1 remains in flight.
    let mut load_0_id = None;
    let mut load_1_id = None;
    for _ in 0..4 {
        sched.step();
        for (id, req) in drain_requests(&mut pool) {
            match req {
                PoolRequest::Attach { .. } => {
                    push_completion(&mut pool, id, Completion::Attached { slot: 0 });
                }
                PoolRequest::Load { class: 0, .. } => {
                    load_0_id = Some(id);
                }
                PoolRequest::Load { class: 1, .. } => {
                    load_1_id = Some(id);
                }
                _ => {}
            }
        }
        if load_0_id.is_some() {
            break;
        }
    }
    let load_0_id = load_0_id.expect("class-0 Request::Load submitted");

    // Put class 0 into `loading.short` via `Completion::Shortage`; if class 1 was still queued,
    // `Pair::post` now releases it in flight.
    push_completion(
        &mut pool,
        load_0_id,
        Completion::Shortage {
            owner: None,
            rollback_pages: Vec::new(),
        },
    );
    sched.step();
    for (id, req) in drain_requests(&mut pool) {
        if matches!(req, PoolRequest::Load { class: 1, .. }) {
            load_1_id = Some(id);
        }
    }
    let load_1_id = load_1_id.expect("class-1 Request::Load submitted");
    assert!(
        !sched.tier.loading.is_empty() && !sched.tier.loading[0].short.is_empty(),
        "class-0 load should wait in loading.short after Shortage"
    );

    // Detach BOTH classes: class 0's `loading.short` is aborted immediately, while class 1 is
    // still in flight so `detach_rx` MUST wait and `load_room()` MUST NOT submit any Load!
    let (detach_tx, detach_rx) = crossbeam_channel::bounded(1);
    sched.apply(Message::DetachHost(Vec::new(), detach_tx));
    sched.load_room();
    sched.pair.post().unwrap();
    let during_detach = drain_requests(&mut pool);
    assert!(
        !during_detach
            .iter()
            .any(|(_, r)| matches!(r, PoolRequest::Load { .. })),
        "load_room after DetachHost must never submit Request::Load for detached classes: {during_detach:?}"
    );
    assert!(
        matches!(
            detach_rx.try_recv(),
            Err(crossbeam_channel::TryRecvError::Empty)
        ),
        "DetachHost must wait until in-flight class-1 Load finishes"
    );

    // Complete class-1's in-flight Load: DetachHost reply now arrives.
    push_completion(&mut pool, load_1_id, Completion::Loaded);
    sched.step();
    assert_eq!(detach_rx.try_recv(), Ok(()));
    assert!(sched.tier.loading.is_empty());
}

/// A host-tier `Shortage` on group 0 for class 0 must fast-circuit ONLY `(GroupId(0), 0)`
/// queued stores and leave `(GroupId(1), 0)` queued stores intact.
#[test]
fn store_shortage_fast_circuits_only_the_failing_group_bucket() {
    let mut pool = QueuePair::create(1 << 20, 2).unwrap();
    let engine = QueuePair::open(pool.duplicate().unwrap(), true).unwrap();
    let mut scratch = Vec::new();
    while pool.next_request(&mut scratch).unwrap() {}

    let g0 = GroupId(0);
    let g1 = GroupId(1);
    let layout = Open {
        oldest: storage::runtime::VERSIONS.oldest(),
        newest: Some(storage::runtime::VERSIONS.newest()),
        epoch: 1,
        trial: false,
        regions: vec![
            Region {
                name: "kv-0".to_owned(),
                tier: Medium::Device,
                space: "kv".to_owned(),
                unit_bytes: PAGE,
                part_bytes: PAGE,
                reserved: 0,
                units: 8,
                limit: 8,
                segments: Vec::new(),
                memory: String::new(),
            },
            Region {
                name: "kv-1".to_owned(),
                tier: Medium::Device,
                space: "kv".to_owned(),
                unit_bytes: PAGE,
                part_bytes: PAGE,
                reserved: 0,
                units: 8,
                limit: 8,
                segments: Vec::new(),
                memory: String::new(),
            },
            Region {
                name: "slots".to_owned(),
                tier: Medium::Device,
                space: "slots".to_owned(),
                unit_bytes: 256,
                part_bytes: 256,
                reserved: 0,
                units: 4,
                limit: 4,
                segments: Vec::new(),
                memory: String::new(),
            },
        ],
        classes: vec![
            Class {
                units: 1,
                host: None,
                tensors: [0; 32],
                encoding: [0; 32],
                context: Some(Context::Appended { positions: 16 }),
                pages: vec![(PAGE, 64)],
            },
            Class {
                units: 0,
                host: None,
                tensors: [0; 32],
                encoding: [0; 32],
                context: None,
                pages: Vec::new(),
            },
        ],
        trajectory: 1,
        groups: vec![
            Group {
                id: g0,
                memory: "m0".to_owned(),
                slots: 16,
                regions: vec![vec![0], Vec::new()],
                receives: Vec::new(),
                parts: Vec::new(),
            },
            Group {
                id: g1,
                memory: "m1".to_owned(),
                slots: 16,
                regions: vec![vec![1], Vec::new()],
                receives: Vec::new(),
                parts: Vec::new(),
            },
        ],
        schedulers: vec![vec![g0, g1]],
    };
    let opened = Opened {
        regions: vec![(0, 8), (1, 8), (2, 4)],
        segments: vec![Segments::default(); 3],
        limits: vec![8, 8, 4],
        registers: vec![Registers { completed: vec![0] }; 2],
        session: 1,
        version: Some(storage::runtime::VERSIONS.newest()),
        transports: Vec::new(),
    };
    let mut cap = capacity();
    cap.kv_cache = Some(KvCacheConfig {
        block_size: NonZeroU32::new(16),
        host_tier: false,
        ..KvCacheConfig::default()
    });
    cap.cache_groups = vec![(ContextDecl::append(), 16)];
    cap.functions.insert("prefill".to_owned(), 16);
    cap.functions.insert("decode".to_owned(), 16);
    cap.buckets = CapturedShapes::from(vec![
        Shape::prefill(16, 64, StepMode::PREFILL_GREEDY),
        Shape::prefill(16, 64, StepMode::PREFILL_WRITE),
        Shape::prefill(16, 64, StepMode::PREFILL_OUTPUT),
        Shape::decode(16, true),
        Shape::decode(16, false),
    ]);
    let group_cfgs: Vec<(WorkerGroupConfig, _)> = WorkerGroupConfig::data_parallel(
        &["localhost".to_owned()],
        DeviceKind::Cpu,
        2,
        1,
        2,
        BTreeMap::new(),
    )
    .into_iter()
    .map(|cfg| (cfg, cap.clone()))
    .collect();
    let (out_tx, _out_rx) = crossbeam_channel::unbounded();
    let executor = TestExecutor::default();
    let mut sched = Scheduler::new(
        SchedulerConfig::default(),
        GenerationLimits {
            features: GenerationFeatures::UNDERSTANDING,
            ..GenerationLimits::default()
        },
        &layout,
        &opened,
        0,
        engine,
        group_cfgs,
        built_in(),
        Box::new(executor),
        out_tx,
        Arc::new(Generations::new(1, 1)),
        tuned(),
    )
    .expect("two-group scheduler initializes");
    finish_listing(&mut sched, &mut pool, Vec::new());

    // Cap `copy_budget` to 1 page per group so each group submits 1 store and queues 1 store.
    let mut custom_tuning = (*sched.policy.tuning.load_full()).clone();
    custom_tuning.copy_budget = Some(PAGE);
    sched.policy.tuning.store(Arc::new(custom_tuning));
    sched.policy.budget.copy_budget = PAGE;

    let (tx, rx) = crossbeam_channel::bounded(1);
    sched.apply(Message::AttachHost(vec![0], None, tx));
    sched.step();
    assert_eq!(rx.try_recv(), Ok(()));

    let g0_a = Key([0xA1; 32]);
    let g0_b = Key([0xA2; 32]);
    let g1_a = Key([0xB1; 32]);
    let g1_b = Key([0xB2; 32]);
    sched.apply(Message::Relist);
    finish_listing(
        &mut sched,
        &mut pool,
        vec![
            (g0_a, 0, 16, 0, 1, 0),
            (g0_b, 0, 16, 0, 1, 0),
            (g1_a, 0, 16, 0, 2, 0),
            (g1_b, 0, 16, 0, 2, 0),
        ],
    );

    let (demote_tx0, demote_rx0) = crossbeam_channel::bounded(1);
    sched.apply(Message::DemoteUnheld(
        0,
        cached(0, 0, [g0_a, g0_b]),
        Reservations::default(),
        demote_tx0,
    ));
    let (demote_tx1, _demote_rx1) = crossbeam_channel::bounded(1);
    sched.apply(Message::DemoteUnheld(
        1,
        cached(1, 0, [g1_a, g1_b]),
        Reservations::default(),
        demote_tx1,
    ));
    sched.pair.post().unwrap();
    let submitted = drain_requests(&mut pool);
    let g0_store_id = submitted
        .iter()
        .find_map(|(id, r)| match r {
            PoolRequest::Store { group, keys, .. } if *group == g0 && keys == &[g0_a] => Some(*id),
            _ => None,
        })
        .expect("group 0 submitted first store");
    let g1_store_id = submitted
        .iter()
        .find_map(|(id, r)| match r {
            PoolRequest::Store { group, keys, .. } if *group == g1 && keys == &[g1_a] => Some(*id),
            _ => None,
        })
        .expect("group 1 submitted first store");
    assert!(
        !submitted.iter().any(|(_, r)| matches!(
            r,
            PoolRequest::Store { keys, .. } if keys.contains(&g0_b) || keys.contains(&g1_b)
        )),
        "second block of each group must remain queued behind copy_budget: {submitted:?}"
    );

    // A shortage on group 0 leaves its blocks on device while group 1 continues.
    push_completion(
        &mut pool,
        g0_store_id,
        Completion::Shortage {
            owner: None,
            rollback_pages: Vec::new(),
        },
    );
    sched.step();
    let reqs = drain_requests(&mut pool);
    let evicted: Vec<Key> = reqs
        .into_iter()
        .filter_map(|(_, r)| match r {
            PoolRequest::Evict { keys } => Some(keys),
            _ => None,
        })
        .flatten()
        .collect();
    assert!(matches!(
        demote_rx0.try_recv().unwrap().unkept,
        Some(KeepFailure::Store {
            loss: StoreLoss::Answered(Completion::Shortage { .. }),
            ..
        })
    ));
    assert!(!evicted.contains(&g0_a) && !evicted.contains(&g0_b));
    assert!(
        !evicted.contains(&g1_b),
        "group 0 shortage must never abort group 1's queued stores: {evicted:?}"
    );

    // Complete group 1's first store and verify `g1_b` advances as a host-tier `Store`.
    push_completion(
        &mut pool,
        g1_store_id,
        Completion::Stored { keys: vec![g1_a] },
    );
    sched.step();
    let g1_wave2 = drain_requests(&mut pool);
    assert!(
        g1_wave2.iter().any(|(_, r)| matches!(
            r,
            PoolRequest::Store { group, keys, .. } if *group == g1 && keys == &[g1_b]
        )),
        "group 1's queued store must advance after group 0 fails and g1_a completes: {g1_wave2:?}"
    );
}

/// On cold start (before any step duration has been recorded in `step_times`), an open answer
/// with one placed row and one withheld row must defer the withheld row and launch the placed row
/// immediately rather than deadlocking forever, while returning `None` from `withheld_due()` when
/// zero rows are placed.
#[test]
fn cold_start_defer_withheld_launches_placed_row_without_step_times() {
    let (mut sched, mut pool, submitted, _) = make_hybrid_scheduler();
    finish_listing(&mut sched, &mut pool, Vec::new());
    assert!(sched.exec.step_times.is_empty());

    // Submit 2 requests and attach both owners so both enter the same open answer.
    sched.apply(Message::AddRequest(
        gen_request(1, (1..=16).collect()),
        NonZeroU32::new(8).unwrap(),
        Vec::new(),
    ));
    sched.apply(Message::AddRequest(
        gen_request(2, (101..=116).collect()),
        NonZeroU32::new(8).unwrap(),
        Vec::new(),
    ));

    let mut grow_info = None;
    let mut slot = 0u32;
    for _ in 0..6 {
        sched.step();
        let reqs = drain_requests(&mut pool);
        for (id, req) in reqs {
            match req {
                PoolRequest::Attach { .. } => {
                    push_completion(&mut pool, id, Completion::Attached { slot });
                    slot += 1;
                }
                PoolRequest::Grow { items, .. } => {
                    grow_info = Some((id, items));
                }
                _ => {}
            }
        }
        if grow_info.is_some() {
            break;
        }
    }
    let (grow_id, items) = grow_info.expect("cold-start decision submitted Request::Grow");
    assert!(sched.serving.deciding());
    // Zero rows placed -> `withheld_due()` MUST return `None` (no busy-spin).
    assert_eq!(sched.withheld_due(), None);
    assert!(
        items.len() >= 2,
        "expected both requests in the same cold-start Grow: {items:?}"
    );

    // Place ONLY the first owner's blocks, withholding the second owner's reservation.
    let (first_owner, reaches) = &items[0];
    let through = reaches.iter().map(|&(_, t)| t).max().unwrap_or(0);
    let blocks: Vec<(u8, u32, Vec<Page>)> = reaches
        .iter()
        .flat_map(|&(class, through)| {
            (0..through).map(move |at| {
                (
                    class,
                    at,
                    vec![Page {
                        arena: u32::from(class),
                        offset: u64::from(at) * PAGE,
                        bytes: PAGE,
                    }],
                )
            })
        })
        .collect();
    push_completion(
        &mut pool,
        grow_id,
        Completion::Place {
            owner: *first_owner,
            through,
            blocks,
        },
    );

    // One step on cold start (`step_times` still empty): `defer_withheld` sets the withheld row
    // aside and launches the placed row immediately instead of deadlocking.
    sched.step();
    assert!(
        !submitted.lock().unwrap().is_empty(),
        "cold-start placed row must launch immediately when sibling row is withheld"
    );
}

/// `learn_catalogue_with_cancel` wakes immediately on `cancel_fd` when the buffer pool never
/// replies to the startup `Request::List`, without busy-looping or blocking until timeout.
#[test]
fn learn_catalogue_with_cancel_wakes_immediately_on_cancel_fd() {
    use std::io::Write as _;
    use std::os::fd::AsFd as _;
    use std::os::unix::net::UnixStream;
    use std::time::Duration;

    let (mut sched, _pool, _, _) = make_hybrid_scheduler();
    let (mut tx, rx) = UnixStream::pair().unwrap();
    let handle = std::thread::spawn(move || {
        tx.write_all(&[1u8]).unwrap();
    });

    let started = Instant::now();
    let err = sched
        .learn_catalogue_with_cancel(Some(rx.as_fd()), Some(Duration::from_secs(30)))
        .expect_err("cancelled catalogue wait must return Err");
    handle.join().unwrap();
    assert!(
        err.to_string().contains("cancelled"),
        "expected cancellation error, got: {err}"
    );
    assert!(
        started.elapsed() < Duration::from_secs(2),
        "learn_catalogue_with_cancel must wake immediately on cancel_fd"
    );
}

/// Builds a two-group scheduler whose groups `g0` (`region 0`) and `g1` (`region 1`) own disjoint
/// KV arenas on class 0, with switch-host attached on class 0.
fn make_two_group_disjoint_region_scheduler() -> (Scheduler, QueuePair) {
    let mut pool = QueuePair::create(1 << 20, 2).unwrap();
    let engine = QueuePair::open(pool.duplicate().unwrap(), true).unwrap();
    let mut scratch = Vec::new();
    while pool.next_request(&mut scratch).unwrap() {}

    let g0 = GroupId(0);
    let g1 = GroupId(1);
    let layout = Open {
        oldest: storage::runtime::VERSIONS.oldest(),
        newest: Some(storage::runtime::VERSIONS.newest()),
        epoch: 1,
        trial: false,
        regions: vec![
            Region {
                name: "kv-0".to_owned(),
                tier: Medium::Device,
                space: "kv".to_owned(),
                unit_bytes: PAGE,
                part_bytes: PAGE,
                reserved: 0,
                units: 8,
                limit: 8,
                segments: Vec::new(),
                memory: String::new(),
            },
            Region {
                name: "kv-1".to_owned(),
                tier: Medium::Device,
                space: "kv".to_owned(),
                unit_bytes: PAGE,
                part_bytes: PAGE,
                reserved: 0,
                units: 8,
                limit: 8,
                segments: Vec::new(),
                memory: String::new(),
            },
            Region {
                name: "slots".to_owned(),
                tier: Medium::Device,
                space: "slots".to_owned(),
                unit_bytes: 256,
                part_bytes: 256,
                reserved: 0,
                units: 4,
                limit: 4,
                segments: Vec::new(),
                memory: String::new(),
            },
        ],
        classes: vec![
            Class {
                units: 1,
                host: None,
                tensors: [0; 32],
                encoding: [0; 32],
                context: Some(Context::Appended { positions: 16 }),
                pages: vec![(PAGE, 64)],
            },
            Class {
                units: 0,
                host: None,
                tensors: [0; 32],
                encoding: [0; 32],
                context: None,
                pages: Vec::new(),
            },
        ],
        trajectory: 1,
        groups: vec![
            Group {
                id: g0,
                memory: "m0".to_owned(),
                slots: 16,
                regions: vec![vec![0], Vec::new()],
                receives: Vec::new(),
                parts: Vec::new(),
            },
            Group {
                id: g1,
                memory: "m1".to_owned(),
                slots: 16,
                regions: vec![vec![1], Vec::new()],
                receives: Vec::new(),
                parts: Vec::new(),
            },
        ],
        schedulers: vec![vec![g0, g1]],
    };
    let opened = Opened {
        regions: vec![(0, 8), (1, 8), (2, 4)],
        segments: vec![Segments::default(); 3],
        limits: vec![8, 8, 4],
        registers: vec![Registers { completed: vec![0] }; 2],
        session: 1,
        version: Some(storage::runtime::VERSIONS.newest()),
        transports: Vec::new(),
    };
    let mut cap = capacity();
    cap.kv_cache = Some(KvCacheConfig {
        block_size: NonZeroU32::new(16),
        host_tier: false,
        ..KvCacheConfig::default()
    });
    cap.cache_groups = vec![(ContextDecl::append(), 16)];
    cap.functions.insert("prefill".to_owned(), 16);
    cap.functions.insert("decode".to_owned(), 16);
    cap.buckets = CapturedShapes::from(vec![
        Shape::prefill(16, 64, StepMode::PREFILL_GREEDY),
        Shape::prefill(16, 64, StepMode::PREFILL_WRITE),
        Shape::prefill(16, 64, StepMode::PREFILL_OUTPUT),
        Shape::decode(16, true),
        Shape::decode(16, false),
    ]);
    let group_cfgs: Vec<(WorkerGroupConfig, _)> = WorkerGroupConfig::data_parallel(
        &["localhost".to_owned()],
        DeviceKind::Cpu,
        2,
        1,
        2,
        BTreeMap::new(),
    )
    .into_iter()
    .map(|cfg| (cfg, cap.clone()))
    .collect();
    let (out_tx, _out_rx) = crossbeam_channel::unbounded();
    let mut sched = Scheduler::new(
        SchedulerConfig::default(),
        GenerationLimits {
            features: GenerationFeatures::UNDERSTANDING,
            ..GenerationLimits::default()
        },
        &layout,
        &opened,
        0,
        engine,
        group_cfgs,
        built_in(),
        Box::new(TestExecutor::default()),
        out_tx,
        Arc::new(Generations::new(1, 1)),
        tuned(),
    )
    .expect("two-group scheduler initializes");
    finish_listing(&mut sched, &mut pool, Vec::new());

    let (tx, rx) = crossbeam_channel::bounded(1);
    sched.apply(Message::AttachHost(vec![0], None, tx));
    sched.step();
    assert_eq!(rx.try_recv(), Ok(()));
    (sched, pool)
}

/// Regression for `#1702` (a): when two disjoint device regions (`region 0` on `g0` and `region 1`
/// on `g1`) cache the exact same prefix `Key` under distinct `Contexts` block identities and
/// invoke `Message::DemoteUnheld` concurrently, `stored()` must notify BOTH waiting regions
/// (preventing permanent deadlock in the second region's reply), release BOTH device copies, and
/// leave `demoting_unheld` completely empty.
#[test]
fn concurrent_multi_region_demote_unheld_shared_key_settles_both_regions() {
    let (mut sched, mut pool) = make_two_group_disjoint_region_scheduler();
    let shared_key = Key([0xD1; 32]);
    let digest = hlse_core::key::Key(shared_key.0);

    // Seed `shared_key` on `g0` (region 0) via listing, then learn a distinct `Contexts` block id
    // for the same prefix `Key` on `g1` (region 1).
    sched.apply(Message::Relist);
    finish_listing(&mut sched, &mut pool, vec![(shared_key, 0, 16, 0, 1, 0)]);
    let block_a = sched
        .serving
        .contexts()
        .shared_entry(0, &digest)
        .and_then(|s| s.id)
        .expect("g0 holds shared_key");
    let block_b = block_a + 100;
    sched.take(hlse_core::serving::Catalogue::learned(
        1,
        vec![(block_b, digest, 0, KeyForm::Prefix)],
        Vec::new(),
    ));
    sched.perform();
    assert_eq!(
        sched
            .serving
            .contexts()
            .shared_entry(1, &digest)
            .and_then(|s| s.id),
        Some(block_b)
    );

    // Concurrently trigger `DemoteUnheld` on region 0 then region 1 while the host `Store` for
    // `shared_key` is still in flight.
    let (tx0, rx0) = crossbeam_channel::bounded(1);
    sched.apply(Message::DemoteUnheld(
        0,
        cached(0, 0, [shared_key]),
        Reservations::default(),
        tx0,
    ));
    let (tx1, rx1) = crossbeam_channel::bounded(1);
    sched.apply(Message::DemoteUnheld(
        1,
        cached(1, 0, [shared_key]),
        Reservations::default(),
        tx1,
    ));
    sched.pair.post().unwrap();

    assert!(rx0.try_recv().is_err(), "region 0 waits for host store");
    assert!(rx1.try_recv().is_err(), "region 1 waits for host store");

    let store_id = drain_requests(&mut pool)
        .into_iter()
        .find_map(|(id, req)| match req {
            PoolRequest::Store { keys, .. } if keys == vec![shared_key] => Some(id),
            _ => None,
        })
        .expect("shared_key submitted once to host tier");

    push_completion(
        &mut pool,
        store_id,
        Completion::Stored {
            keys: vec![shared_key],
        },
    );
    sched.step();

    let done0 = rx0
        .try_recv()
        .expect("region 0 DemoteUnheld must receive reply");
    let done1 = rx1
        .try_recv()
        .expect("region 1 DemoteUnheld must receive reply without deadlocking");
    assert_eq!(done0.blocks, 1);
    assert_eq!(done1.blocks, 1);
    assert!(
        sched.serving.contexts().shared_entry(0, &digest).is_none(),
        "region 0 device block must be demoted"
    );
    assert!(
        sched.serving.contexts().shared_entry(1, &digest).is_none(),
        "region 1 device block must be demoted"
    );
    assert!(
        sched.tier.demoting_unheld.is_empty(),
        "no region may remain pending after shared store settles"
    );
}

/// A region joining another region's host store may demote only its own block,
/// and only if the host actually received it.
#[test]
fn demote_unheld_joining_other_region_write_through_store_preserves_other_region() {
    for succeed in [true, false] {
        let (mut sched, mut pool) = make_two_group_disjoint_region_scheduler();
        let shared_key = Key([0xD2; 32]);
        let digest = hlse_core::key::Key(shared_key.0);

        sched.apply(Message::Relist);
        finish_listing(&mut sched, &mut pool, vec![(shared_key, 0, 16, 0, 1, 0)]);
        let block_a = sched
            .serving
            .contexts()
            .shared_entry(0, &digest)
            .and_then(|s| s.id)
            .expect("g0 holds shared_key");
        let block_b = block_a + 100;
        sched.take(hlse_core::serving::Catalogue::learned(
            1,
            vec![(block_b, digest, 0, KeyForm::Prefix)],
            Vec::new(),
        ));
        sched.perform();

        // Start a non-demoting write-through `Input::Store` on `region 0` (`block_a`).
        sched.take(hlse_core::serving::Input::Store { block: block_a });
        sched.perform();
        sched.flush_stores();
        sched.pair.post().unwrap();
        let store_id = drain_requests(&mut pool)
            .into_iter()
            .find_map(|(id, req)| match req {
                PoolRequest::Store { keys, .. } if keys == vec![shared_key] => Some(id),
                _ => None,
            })
            .expect("write-through Store submitted for g0");
        assert!(
            sched
                .tier
                .storing
                .get(&shared_key)
                .is_some_and(|s| s.store.block() == block_a && !s.store.demotes()),
            "g0 write-through store must be in flight with demotes=false"
        );

        // Concurrently issue `DemoteUnheld` on `region 1` (`block_b`) joining the in-flight store.
        let (tx1, rx1) = crossbeam_channel::bounded(1);
        sched.apply(Message::DemoteUnheld(
            1,
            cached(1, 0, [shared_key]),
            Reservations::default(),
            tx1,
        ));
        sched.pair.post().unwrap();
        assert!(rx1.try_recv().is_err(), "region 1 waits for shared store");

        let completion = if succeed {
            Completion::Stored {
                keys: vec![shared_key],
            }
        } else {
            Completion::Shortage {
                owner: None,
                rollback_pages: Vec::new(),
            }
        };
        push_completion(&mut pool, store_id, completion);
        sched.step();

        let done1 = rx1
            .try_recv()
            .expect("region 1 DemoteUnheld must reply once shared store settles");
        assert_eq!(done1.blocks, u32::from(succeed));
        assert_eq!(done1.unkept.is_some(), !succeed);
        assert_eq!(
            sched.serving.contexts().shared_entry(1, &digest).is_none(),
            succeed
        );
        assert!(
            sched.serving.contexts().shared_entry(0, &digest).is_some(),
            "unrelated region 0 write-through block must remain resident on GPU (succeed={succeed})"
        );
        assert!(
            sched.tier.demoting_unheld.is_empty(),
            "demoting_unheld must drain cleanly (succeed={succeed})"
        );
    }
}

#[test]
fn incremental_demote_unheld_wave_pacing() {
    let (mut sched, mut pool, _, _) = make_hybrid_scheduler();
    finish_listing(&mut sched, &mut pool, Vec::new());

    let mut custom_tuning = (*sched.policy.tuning.load_full()).clone();
    custom_tuning.copy_budget = Some(16 * PAGE);
    sched.policy.tuning.store(Arc::new(custom_tuning));
    sched.policy.budget.copy_budget = 16 * PAGE;

    let (tx, rx) = crossbeam_channel::bounded(1);
    sched.apply(Message::AttachHost(vec![0], None, tx));
    sched.step();
    assert_eq!(rx.try_recv(), Ok(()));

    let keys: Vec<Key> = (1..=64u32)
        .map(|i| {
            let mut raw = [0u8; 32];
            raw[..4].copy_from_slice(&i.to_le_bytes());
            raw[31] = 0xD7;
            Key(raw)
        })
        .collect();
    sched.apply(Message::Relist);
    finish_listing(
        &mut sched,
        &mut pool,
        keys.iter().map(|&k| (k, 0, 16, 0, 1, 0)).collect(),
    );

    let (demote_tx, demote_rx) = crossbeam_channel::bounded(1);
    sched.apply(Message::DemoteUnheld(
        0,
        cached(0, 0, keys.iter().copied()),
        Reservations::default(),
        demote_tx,
    ));
    sched.pair.post().unwrap();

    // Only one `copy_budget` wave (16 blocks) is active after `apply()`, and the scheduler reports
    // no ready busy-spin while that wave fills `copy_budget`.
    assert!(
        !sched.has_ready_demote_unheld(),
        "scheduler must not busy-spin while the active copy_budget wave is in flight"
    );

    let mut waves = Vec::new();
    let mut stored = 0usize;
    for _ in 0..16 {
        let reqs = drain_requests(&mut pool);
        for (id, req) in reqs {
            if let PoolRequest::Store { keys: batch, .. } = req {
                waves.push(batch.len());
                stored += batch.len();
                push_completion(&mut pool, id, Completion::Stored { keys: batch });
            }
        }
        sched.step();
        if let Ok(done) = demote_rx.try_recv() {
            assert_eq!(done.blocks, 64);
            assert_eq!(stored, 64);
            assert_eq!(waves, vec![16, 16, 16, 16]);
            return;
        }
    }
    panic!("incremental DemoteUnheld did not settle across 4 waves (stored={stored})");
}

/// While a waiting request is loading suffix blocks from the host tier (`self.tier.loading`), its
/// already-resident device prefix blocks must be protected from `relieve_immutable_publish` /
/// `evict_in` self-eviction so:
/// 1. When all blocks in `kv_ro` belong to the loading request's resident prefix, `evict_in`
///    evicts zero of them and `relieve_immutable_publish` requests `ExpandArena` (`RwToRo`) for
///    `kv_ro` instead of destroying block 0..N-1.
/// 2. Any unrelated cold unheld block remains evictable while the resident prefix stays intact.
/// 3. Once the host-tier loads finish, the request is admitted with the full resident + loaded
///    prefix cached (`7 * 16 = 112` tokens, not `0`).
#[test]
fn host_load_protects_resident_prefix_from_publish_eviction_and_expands_ro() {
    let mut pool = QueuePair::create(1 << 20, 1).unwrap();
    let engine = QueuePair::open(pool.duplicate().unwrap(), true).unwrap();
    let mut scratch = Vec::new();
    while pool.next_request(&mut scratch).unwrap() {}

    const SEG_UNITS: u32 = 4;
    let group_id = GroupId(0);
    let layout = Open {
        oldest: storage::runtime::VERSIONS.oldest(),
        newest: Some(storage::runtime::VERSIONS.newest()),
        epoch: 1,
        trial: false,
        regions: vec![
            Region {
                name: "kv-rw".to_owned(),
                tier: Medium::Device,
                space: "kv".to_owned(),
                unit_bytes: PAGE,
                part_bytes: u64::from(SEG_UNITS) * PAGE,
                reserved: 0,
                units: 40,
                limit: 44,
                segments: Vec::new(),
                memory: String::new(),
            },
            Region {
                name: "kv-ro".to_owned(),
                tier: Medium::Device,
                space: "kv".to_owned(),
                unit_bytes: PAGE,
                part_bytes: u64::from(SEG_UNITS) * PAGE,
                reserved: 0,
                units: SEG_UNITS,
                limit: 44,
                segments: Vec::new(),
                memory: String::new(),
            },
            Region {
                name: "slots".to_owned(),
                tier: Medium::Device,
                space: "slots".to_owned(),
                unit_bytes: 256,
                part_bytes: 256,
                reserved: 0,
                units: 4,
                limit: 4,
                segments: Vec::new(),
                memory: String::new(),
            },
            Region {
                name: "kv-host".to_owned(),
                tier: Medium::Host,
                space: "kv-host".to_owned(),
                unit_bytes: PAGE,
                part_bytes: PAGE,
                reserved: 0,
                units: 32,
                limit: 32,
                segments: Vec::new(),
                memory: String::new(),
            },
        ],
        classes: vec![
            Class {
                units: 1,
                host: Some((3, 1)),
                tensors: [0; 32],
                encoding: [0; 32],
                context: Some(Context::Appended { positions: 16 }),
                pages: vec![(PAGE, 64)],
            },
            Class {
                units: 0,
                host: None,
                tensors: [0; 32],
                encoding: [0; 32],
                context: None,
                pages: Vec::new(),
            },
        ],
        trajectory: 1,
        groups: vec![Group {
            id: group_id,
            memory: "memory".to_owned(),
            slots: 16,
            regions: vec![vec![0, 1], Vec::new()],
            receives: Vec::new(),
            parts: Vec::new(),
        }],
        schedulers: vec![vec![group_id]],
    };
    let opened = Opened {
        regions: vec![(0, 40), (1, SEG_UNITS), (2, 4), (3, 32)],
        segments: vec![
            Segments::default(),
            Segments::default(),
            Segments::default(),
            Segments::default(),
        ],
        limits: vec![44, 44, 4, 32],
        registers: vec![Registers { completed: vec![0] }],
        session: 1,
        version: Some(storage::runtime::VERSIONS.newest()),
        transports: Vec::new(),
    };
    let mut cap = capacity();
    cap.kv_cache = Some(KvCacheConfig {
        block_size: NonZeroU32::new(16),
        host_tier: true,
        ..KvCacheConfig::default()
    });
    cap.cache_groups = vec![(ContextDecl::append(), 16)];
    cap.functions.insert("prefill".to_owned(), 16);
    cap.functions.insert("decode".to_owned(), 16);
    cap.buckets = CapturedShapes::from(vec![
        Shape::prefill(16, 128, StepMode::PREFILL_GREEDY),
        Shape::prefill(16, 128, StepMode::PREFILL_WRITE),
        Shape::prefill(16, 128, StepMode::PREFILL_OUTPUT),
        Shape::decode(16, true),
        Shape::decode(16, false),
    ]);
    let group_cfg = WorkerGroupConfig::data_parallel(
        &["localhost".to_owned()],
        DeviceKind::Cpu,
        1,
        1,
        2,
        BTreeMap::new(),
    )
    .remove(0);
    let (out_tx, out_rx) = crossbeam_channel::unbounded();
    let mut sched = Scheduler::new(
        SchedulerConfig::default(),
        GenerationLimits {
            features: GenerationFeatures::UNDERSTANDING,
            ..GenerationLimits::default()
        },
        &layout,
        &opened,
        0,
        engine,
        vec![(group_cfg, cap)],
        built_in(),
        Box::new(TestExecutor::default()),
        out_tx,
        Arc::new(Generations::new(1, 1)),
        tuned(),
    )
    .expect("dual host-tier scheduler builds on CPU");

    // 7 full blocks (112 tokens) + 5 tail tokens = 117 tokens:
    // blocks 0..4 sit resident in `kv_ro` (filling all 4 slots of its initial 1 segment) and also
    // exist on the host tier; blocks 4..7 exist only on the host tier.
    let prompt: Vec<u32> = (1..=117).collect();
    let computation = sched.serving.contexts().computation();
    let decls = sched.serving.contexts().decls().to_vec();
    let chained = hlse_core::contexts::Chained::new(
        Vec::new(),
        prompt.clone(),
        Vec::new(),
        16,
        computation,
        &decls,
    )
    .expect("chained digests");
    let block_keys: Vec<Key> = chained.block_digests()[0]
        .iter()
        .map(|d| Key(d.0))
        .collect();
    assert_eq!(block_keys.len(), 7);

    let mut listing = Vec::new();
    for (idx, &key) in block_keys.iter().enumerate() {
        let on_device = u64::from(idx < 4);
        listing.push((key, 0u8, 16u16, 0u8, on_device, 1u64));
    }
    finish_listing(&mut sched, &mut pool, listing);
    assert_eq!(sched.unheld_named_for_class(0, 0), 4);

    // Fill all 4 pages of `kv_ro` (arena 1) so publish pressure hits `kv_ro` full.
    let held_ro: Vec<Page> = (0..4u64)
        .map(|i| Page {
            arena: 1,
            offset: i * PAGE,
            bytes: PAGE,
        })
        .collect();
    push_completion(
        &mut pool,
        PoolRequestId(0),
        Completion::Upcall {
            question: 1,
            migrate: false,
            arena: Some(1),
            demands: Vec::new(),
            held: Some(held_ro),
        },
    );
    let (pause_tx, _pause_rx) = crossbeam_channel::bounded(1);
    sched.apply(Message::Pause(pause_tx));
    sched.step();
    sched.apply(Message::Resume);
    let _ = drain_requests(&mut pool);
    while out_rx.try_recv().is_ok() {}

    // Submit the matching 117-token prompt and answer `Attach` so `begin_load` starts loading
    // blocks 4..7 from the host tier while blocks 0..4 stay resident in `kv_ro`.
    sched.apply(Message::AddRequest(
        gen_request(1, prompt),
        NonZeroU32::new(16).unwrap(),
        Vec::new(),
    ));
    let mut load_ids = Vec::new();
    for _ in 0..4 {
        sched.step();
        for (id, req) in drain_requests(&mut pool) {
            match req {
                PoolRequest::Attach { .. } => {
                    push_completion(&mut pool, id, Completion::Attached { slot: 0 });
                }
                PoolRequest::Load { .. } => load_ids.push(id),
                _ => {}
            }
        }
        if !sched.tier.loading.is_empty() {
            break;
        }
    }
    assert_eq!(sched.tier.loading.len(), 1, "host load must be in flight");
    assert_eq!(
        sched.unheld_named_for_class(0, 0),
        0,
        "all 4 resident prefix blocks must be protected while the suffix load is in flight"
    );

    // Simulate `BufferPool` hitting `kv_ro` full while publishing loaded suffix blocks:
    // `relieve_immutable_publish` must evict ZERO resident prefix blocks and request `ExpandArena`
    // (`target = 1`, `donor = 0`) instead.
    while out_rx.try_recv().is_ok() {}
    let mut unplaced = crate::scheduler::serving::Places::default();
    unplaced.add((1, PAGE, 64), 1);
    sched.relieve_immutable_publish(1, &unplaced);
    sched.pair.post().unwrap();
    let pool_reqs = drain_requests(&mut pool);
    assert!(
        !pool_reqs
            .iter()
            .any(|(_, req)| matches!(req, PoolRequest::Evict { .. })),
        "relieve_immutable_publish must not evict protected resident prefix blocks: {pool_reqs:?}"
    );
    for (idx, key) in block_keys.iter().take(4).enumerate() {
        assert!(
            sched
                .serving
                .contexts()
                .shared_entry(0, &hlse_core::key::Key(key.0))
                .is_some(),
            "resident prefix block {idx} must survive publish relief"
        );
    }
    let mut expanded_ro = false;
    while let Ok(ev) = out_rx.try_recv() {
        if let crate::scheduler::Output::ExpandArena {
            target: 1,
            donor: 0,
            ..
        } = ev
        {
            expanded_ro = true;
        }
    }
    assert!(
        expanded_ro,
        "relieve_immutable_publish must request RwToRo ExpandArena when all kv_ro blocks are \
         protected by an active host load"
    );

    // An unrelated cold block added to `shared[0]` (already backed on host tier so `Input::Demote`
    // reclaims its device copy synchronously) MUST still be evictable without disturbing the 4
    // protected resident prefix blocks.
    let cold_key = Key([0xEE; 32]);
    let cold_id = sched.blocks.catalogue.identity(cold_key, 0);
    sched.take(hlse_core::serving::Catalogue::learned(
        0,
        vec![(cold_id, hlse_core::key::Key(cold_key.0), 0, KeyForm::Prefix)],
        vec![(hlse_core::key::Key(cold_key.0), 0, KeyForm::Prefix)],
    ));
    sched.perform();
    assert_eq!(sched.unheld_named_for_class(0, 0), 1);
    let ro_classes = sched.immutable_class_rooms(0);
    let mut want_two = crate::scheduler::serving::Places::default();
    want_two.add((1, PAGE, 64), 2);
    let evicted = sched.evict_in(0, &want_two, &ro_classes);
    assert_eq!(
        evicted.offered, 1,
        "only the 1 unrelated cold block may be evicted"
    );
    assert!(
        sched
            .serving
            .contexts()
            .shared_entry(0, &hlse_core::key::Key(cold_key.0))
            .is_none(),
        "unrelated cold block should be evicted"
    );
    for (idx, key) in block_keys.iter().take(4).enumerate() {
        assert!(
            sched
                .serving
                .contexts()
                .shared_entry(0, &hlse_core::key::Key(key.0))
                .is_some(),
            "resident prefix block {idx} must still survive targeted cold eviction"
        );
    }

    // Complete all 3 `Request::Load`s (serialized by `Pair::post`) and verify `finish_load`
    // admits request 1 with ALL 7 blocks (`112` tokens) cached.
    let mut completed_loads = 0usize;
    for _ in 0..12 {
        for id in load_ids.drain(..) {
            push_completion(&mut pool, id, Completion::Loaded);
            completed_loads += 1;
        }
        sched.step();
        for (id, req) in drain_requests(&mut pool) {
            if matches!(req, PoolRequest::Load { .. }) {
                load_ids.push(id);
            }
        }
        if sched.tier.loading.is_empty() && load_ids.is_empty() {
            break;
        }
    }
    assert_eq!(completed_loads, 3);
    assert!(sched.tier.loading.is_empty());
    let view = sched
        .serving
        .view(ProtoRequestId(1))
        .expect("request 1 admitted after host load");
    assert_eq!(
        view.computed, 112,
        "request 1 must hit all 4 resident + 3 loaded blocks (112 tokens), not 0"
    );
}

/// A hybrid scheduler with a switch host region attached for class 0 and the class-0 blocks
/// `keys` cached on group 0's device, none of them on the host, held by no request.
fn switch_host_with_cached(keys: &[Key]) -> (Scheduler, QueuePair) {
    let (mut sched, mut pool, _, _) = make_hybrid_scheduler();
    finish_listing(&mut sched, &mut pool, Vec::new());
    let (tx, rx) = crossbeam_channel::bounded(1);
    sched.apply(Message::AttachHost(vec![0], None, tx));
    sched.step();
    assert_eq!(rx.try_recv(), Ok(()));
    sched.apply(Message::Relist);
    finish_listing(
        &mut sched,
        &mut pool,
        keys.iter().map(|&key| (key, 0, 16, 0, 1, 0)).collect(),
    );
    (sched, pool)
}

/// Paces host-tier copies to one class-0 block in flight per group.
fn one_block_copy_budget(sched: &mut Scheduler) {
    let block_bytes = sched.class_block_bytes(0);
    let mut tuning = (*sched.policy.tuning.load_full()).clone();
    tuning.copy_budget = Some(block_bytes);
    sched.policy.tuning.store(Arc::new(tuning));
    sched.policy.budget.copy_budget = block_bytes;
}

/// The host-tier stores among `requests`: `(request, keys, reservation)` each.
fn host_stores(
    requests: &[(PoolRequestId, PoolRequest)],
) -> Vec<(PoolRequestId, Vec<Key>, Option<u64>)> {
    requests
        .iter()
        .filter_map(|(id, request)| match request {
            PoolRequest::Store {
                keys,
                tier: Medium::Host,
                reservation,
                ..
            } => Some((*id, keys.clone(), *reservation)),
            _ => None,
        })
        .collect()
}

/// Has the write policy store `keys` to the host tier, each taking unreserved units.
fn write_through(sched: &mut Scheduler, keys: &[Key]) {
    for key in keys {
        let block = sched.blocks.catalogue.id_of(key).expect("block is cached");
        sched.take(hlse_core::serving::Input::Store { block });
    }
    sched.perform();
    sched.flush_stores();
    sched.pair.post().unwrap();
}

/// A reclaim's demotion stores its blocks under the reservation the engine made for them, in
/// stores apart from those taking unreserved units: a block whose unreserved store still waits
/// unsubmitted moves under the reservation, and the store already submitted keeps its own.
#[test]
fn demote_unheld_stores_under_its_reservation_apart_from_unreserved_stores() {
    let (a, b, c) = (Key([0x61; 32]), Key([0x62; 32]), Key([0x63; 32]));
    let (mut sched, mut pool) = switch_host_with_cached(&[a, b, c]);
    one_block_copy_budget(&mut sched);

    // The write policy stores `a` and `b`: `a`'s copy is submitted, `b`'s waits behind it.
    write_through(&mut sched, &[a, b]);
    let stores = host_stores(&drain_requests(&mut pool));
    assert_eq!(stores.len(), 1, "{stores:?}");
    let (store_a, keys, reservation) = stores[0].clone();
    assert_eq!((keys, reservation), (vec![a], None));

    // The reclaim keeps `b` and `c` under reservation 7 of class 0's region.
    let (demoted_tx, demoted_rx) = crossbeam_channel::bounded(1);
    sched.apply(Message::DemoteUnheld(
        0,
        cached(0, 0, [b, c]),
        Reservations::new(vec![(0, 7, 8)]),
        demoted_tx,
    ));
    sched.step();
    assert!(host_stores(&drain_requests(&mut pool)).is_empty());

    // Each copy that ends makes room for the next, and every copy of the reclaim's blocks names
    // its reservation.
    push_completion(&mut pool, store_a, Completion::Stored { keys: vec![a] });
    sched.step();
    let stores = host_stores(&drain_requests(&mut pool));
    assert_eq!(stores.len(), 1, "{stores:?}");
    let (store_b, keys, reservation) = stores[0].clone();
    assert_eq!((keys, reservation), (vec![b], Some(7)));

    push_completion(&mut pool, store_b, Completion::Stored { keys: vec![b] });
    sched.step();
    let stores = host_stores(&drain_requests(&mut pool));
    assert_eq!(stores.len(), 1, "{stores:?}");
    let (store_c, keys, reservation) = stores[0].clone();
    assert_eq!((keys, reservation), (vec![c], Some(7)));

    push_completion(&mut pool, store_c, Completion::Stored { keys: vec![c] });
    sched.step();
    let demoted = demoted_rx
        .try_recv()
        .expect("the demotion ends with its stores");
    assert_eq!((demoted.blocks, demoted.unkept), (2, None));
}

/// A reclaim that reaches a block whose unreserved store is already submitted waits for that
/// store: a copy the host then holds counts as kept, and a store that ended without one is
/// followed by one store of the block under the reclaim's reservation.
#[test]
fn demote_unheld_waits_on_a_submitted_unreserved_store_and_stores_again_if_it_fails() {
    for succeed in [true, false] {
        let a = Key([0x71; 32]);
        let (mut sched, mut pool) = switch_host_with_cached(&[a]);
        write_through(&mut sched, &[a]);
        let stores = host_stores(&drain_requests(&mut pool));
        assert_eq!(stores.len(), 1, "{stores:?}");
        let (store_a, _, reservation) = stores[0].clone();
        assert_eq!(reservation, None);

        let (demoted_tx, demoted_rx) = crossbeam_channel::bounded(1);
        sched.apply(Message::DemoteUnheld(
            0,
            cached(0, 0, [a]),
            Reservations::new(vec![(0, 7, 8)]),
            demoted_tx,
        ));
        sched.step();
        assert!(
            host_stores(&drain_requests(&mut pool)).is_empty(),
            "the reclaim waits for the store under way"
        );

        let answer = if succeed {
            Completion::Stored { keys: vec![a] }
        } else {
            Completion::Shortage {
                owner: None,
                rollback_pages: Vec::new(),
            }
        };
        push_completion(&mut pool, store_a, answer);
        sched.step();
        let stores = host_stores(&drain_requests(&mut pool));
        if succeed {
            assert!(stores.is_empty(), "{stores:?}");
        } else {
            assert!(demoted_rx.try_recv().is_err());
            assert_eq!(stores.len(), 1, "{stores:?}");
            let (again, keys, reservation) = stores[0].clone();
            assert_eq!((keys, reservation), (vec![a], Some(7)));
            push_completion(&mut pool, again, Completion::Stored { keys: vec![a] });
            sched.step();
        }
        let demoted = demoted_rx
            .try_recv()
            .expect("the demotion ends once the block is kept");
        assert_eq!(
            (demoted.blocks, demoted.unkept),
            (1, None),
            "succeed={succeed}"
        );
    }
}

/// A store that took unreserved units and failed ends alone: eviction pressure's demotion of
/// its block falls back to evicting the device copy, while the next unreserved store of the
/// same group and class and a reclaim's reserved store both still reach the pool.
#[test]
fn a_failed_unreserved_store_drops_no_other_store() {
    use super::super::reserve::EvictOutcome;
    let (a, b, c) = (Key([0x81; 32]), Key([0x82; 32]), Key([0x83; 32]));
    let (mut sched, mut pool) = switch_host_with_cached(&[a, b, c]);
    one_block_copy_budget(&mut sched);

    // Eviction pressure demotes `a` and `b`: `a`'s copy is submitted, `b`'s waits behind it.
    for key in [a, b] {
        let block = sched.blocks.catalogue.id_of(&key).unwrap();
        assert_eq!(sched.evict_or_demote_block(block), EvictOutcome::Demoting);
    }
    sched.flush_stores();
    sched.pair.post().unwrap();
    let stores = host_stores(&drain_requests(&mut pool));
    assert_eq!(stores.len(), 1, "{stores:?}");
    let (store_a, keys, _) = stores[0].clone();
    assert_eq!(keys, vec![a]);

    // A reclaim keeps `c` under reservation 7; its copy waits behind `a`'s.
    let (demoted_tx, demoted_rx) = crossbeam_channel::bounded(1);
    sched.apply(Message::DemoteUnheld(
        0,
        cached(0, 0, [c]),
        Reservations::new(vec![(0, 7, 8)]),
        demoted_tx,
    ));
    sched.step();
    assert!(host_stores(&drain_requests(&mut pool)).is_empty());

    // The host region has no unreserved unit left for `a`.
    push_completion(
        &mut pool,
        store_a,
        Completion::Shortage {
            owner: None,
            rollback_pages: Vec::new(),
        },
    );
    sched.step();
    let requests = drain_requests(&mut pool);
    let evicted: Vec<Key> = requests
        .iter()
        .filter_map(|(_, request)| match request {
            PoolRequest::Evict { keys } => Some(keys.clone()),
            _ => None,
        })
        .flatten()
        .collect();
    assert!(evicted.contains(&a), "{requests:?}");
    assert!(!evicted.contains(&b), "{requests:?}");
    let stores = host_stores(&requests);
    assert_eq!(stores.len(), 1, "{stores:?}");
    let (store_b, keys, reservation) = stores[0].clone();
    assert_eq!((keys, reservation), (vec![b], None));

    push_completion(&mut pool, store_b, Completion::Stored { keys: vec![b] });
    sched.step();
    let stores = host_stores(&drain_requests(&mut pool));
    assert_eq!(stores.len(), 1, "{stores:?}");
    let (store_c, keys, reservation) = stores[0].clone();
    assert_eq!((keys, reservation), (vec![c], Some(7)));
    push_completion(&mut pool, store_c, Completion::Stored { keys: vec![c] });
    sched.step();
    let demoted = demoted_rx.try_recv().expect("the reclaim's store ended");
    assert_eq!((demoted.blocks, demoted.unkept), (1, None));
}

/// When a sibling DP session already stored or is filling a shared cached block in the host tier,
/// `BufferPool::store` skips copying it and answers `Completion::Stored { keys: [] }`. A
/// `DemoteUnheld` pass must reclaim the local device entry cleanly without reporting `unkept`.
#[test]
fn demote_unheld_reclaims_device_copy_without_error_when_pool_skips_already_hosted_block() {
    let shared = Key([0x77; 32]);
    let (mut sched, mut pool) = switch_host_with_cached(&[shared]);
    let (tx, rx) = crossbeam_channel::bounded(1);
    sched.apply(Message::DemoteUnheld(
        0,
        cached(0, 0, [shared]),
        Reservations::new(vec![(0, 11, 8)]),
        tx,
    ));
    sched.step();
    let stores = host_stores(&drain_requests(&mut pool));
    assert_eq!(stores.len(), 1, "{stores:?}");
    let (store_id, keys, reservation) = stores[0].clone();
    assert_eq!((keys, reservation), (vec![shared], Some(11)));

    // Simulate the BufferPool skipping `shared` because another session already holds/fills it.
    push_completion(&mut pool, store_id, Completion::Stored { keys: Vec::new() });
    sched.step();
    let requests = drain_requests(&mut pool);
    let evicted: Vec<Key> = requests
        .iter()
        .filter_map(|(_, request)| match request {
            PoolRequest::Evict { keys } => Some(keys.clone()),
            _ => None,
        })
        .flatten()
        .collect();
    assert!(
        evicted.contains(&shared),
        "skipped already-hosted block must still evict its local device copy: {requests:?}"
    );
    let demoted = rx.try_recv().expect("demote_unheld completes cleanly");
    assert_eq!(demoted.unkept, None);
    assert!(sched.serving.contexts().shared_entry(0, &shared).is_none());
}

/// The blocks the scheduler forgets from the host tier have their host copies dropped: once a
/// switch host region's class is detached, the scheduler no longer serves the copies the region
/// holds, and the pool is asked to evict them.
#[test]
fn forgotten_host_tier_blocks_have_their_host_copies_evicted() {
    let (hosted, cached) = (Key([0xA1; 32]), Key([0xA2; 32]));
    let (mut sched, mut pool, _, _) = make_hybrid_scheduler();
    finish_listing(&mut sched, &mut pool, Vec::new());
    let (tx, rx) = crossbeam_channel::bounded(1);
    sched.apply(Message::AttachHost(vec![0], None, tx));
    assert_eq!(rx.try_recv(), Ok(()));
    finish_listing(
        &mut sched,
        &mut pool,
        vec![(hosted, 0, 16, 0, 0, 1), (cached, 0, 16, 0, 1, 0)],
    );
    assert_eq!(sched.serving.contexts().tier_blocks().count(), 1);

    let (detached_tx, detached_rx) = crossbeam_channel::bounded(1);
    sched.apply(Message::DetachHost(vec![0], detached_tx));
    assert_eq!(detached_rx.try_recv(), Ok(()));
    sched.step();

    let evicted: Vec<Key> = drain_requests(&mut pool)
        .into_iter()
        .filter_map(|(_, request)| match request {
            PoolRequest::EvictHost { keys } => Some(keys),
            _ => None,
        })
        .flatten()
        .collect();
    assert_eq!(sched.serving.contexts().tier_blocks().count(), 0);
    assert_eq!(
        evicted,
        vec![hosted],
        "only the host copy the scheduler forgot is evicted"
    );
}

/// A switch host region attached anew may already hold copies an earlier epoch of the same
/// layout stored under its name: the scheduler asks the pool for its catalogue, and a block the
/// listing states only the host holds becomes a host-tier block a request can load.
#[test]
fn attaching_a_switch_host_learns_the_copies_its_region_already_holds() {
    let key = Key([0x91; 32]);
    let (mut sched, mut pool, _, _) = make_hybrid_scheduler();
    finish_listing(&mut sched, &mut pool, Vec::new());

    let (tx, rx) = crossbeam_channel::bounded(1);
    sched.apply(Message::AttachHost(vec![0], None, tx));
    assert_eq!(rx.try_recv(), Ok(()));
    finish_listing(&mut sched, &mut pool, vec![(key, 0, 16, 0, 0, 1)]);

    assert!(
        sched
            .serving
            .contexts()
            .tier_blocks()
            .any(|(digest, _)| digest.0 == key.0),
        "the copy the region held must be learned as a host-tier block"
    );
}

/// The `EvictHost` requests among `requests`: `(request, keys)` each.
fn host_evictions(requests: &[(PoolRequestId, PoolRequest)]) -> Vec<(PoolRequestId, Vec<Key>)> {
    requests
        .iter()
        .filter_map(|(id, request)| match request {
            PoolRequest::EvictHost { keys } => Some((*id, keys.clone())),
            _ => None,
        })
        .collect()
}

/// A reclaim whose host reservation is short frees the units of host-tier blocks no device
/// holds: the scheduler forgets them, those an earlier switch left before those the switch
/// under way kept, the pool drops their host copies, and the reply counts the copies the pool
/// actually dropped once it answered.
#[test]
fn evict_host_frees_the_units_of_host_blocks_no_device_holds() {
    let (earlier, kept) = (Key([0xB1; 32]), Key([0xB2; 32]));
    let (mut sched, mut pool, _, _) = make_hybrid_scheduler();
    finish_listing(&mut sched, &mut pool, Vec::new());
    let (tx, rx) = crossbeam_channel::bounded(1);
    sched.apply(Message::AttachHost(vec![0], None, tx));
    assert_eq!(rx.try_recv(), Ok(()));
    // `earlier` is a copy an earlier switch left in the region; `kept` is on the device.
    finish_listing(
        &mut sched,
        &mut pool,
        vec![(earlier, 0, 16, 0, 0, 1), (kept, 0, 16, 0, 1, 0)],
    );

    // The switch under way demotes `kept` to the host under its reservation.
    let (demoted_tx, demoted_rx) = crossbeam_channel::bounded(1);
    sched.apply(Message::DemoteUnheld(
        0,
        cached(0, 0, [kept]),
        Reservations::new(vec![(0, 7, 8)]),
        demoted_tx,
    ));
    sched.step();
    let stores = host_stores(&drain_requests(&mut pool));
    assert_eq!(stores.len(), 1, "{stores:?}");
    push_completion(
        &mut pool,
        stores[0].0,
        Completion::Stored { keys: vec![kept] },
    );
    sched.step();
    assert_eq!(demoted_rx.try_recv().map(|demoted| demoted.blocks), Ok(1));
    assert_eq!(sched.serving.contexts().tier_blocks().count(), 2);

    // One unit short: the earlier switch's block goes first, and the reply waits for the pool.
    let (freed_tx, freed_rx) = crossbeam_channel::bounded(1);
    sched.apply(Message::EvictHost(0, 1, freed_tx));
    sched.step();
    let evictions = host_evictions(&drain_requests(&mut pool));
    assert_eq!(evictions.len(), 1, "{evictions:?}");
    assert_eq!(evictions[0].1, vec![earlier]);
    assert!(
        freed_rx.try_recv().is_err(),
        "the reply waits for the pool's answer"
    );
    push_completion(
        &mut pool,
        evictions[0].0,
        Completion::Evicted {
            keys: vec![earlier],
        },
    );
    sched.step();
    assert_eq!(freed_rx.try_recv(), Ok(1));

    // The next shortfall takes the switch's own block; a copy the pool keeps (another session
    // names the region) frees no unit, and the reply says so.
    let (freed_tx, freed_rx) = crossbeam_channel::bounded(1);
    sched.apply(Message::EvictHost(0, 1, freed_tx));
    sched.step();
    let evictions = host_evictions(&drain_requests(&mut pool));
    assert_eq!(evictions.len(), 1, "{evictions:?}");
    assert_eq!(evictions[0].1, vec![kept]);
    push_completion(
        &mut pool,
        evictions[0].0,
        Completion::Evicted { keys: Vec::new() },
    );
    sched.step();
    assert_eq!(freed_rx.try_recv(), Ok(0));

    // Nothing qualifies any more: the reply is immediate.
    assert_eq!(sched.serving.contexts().tier_blocks().count(), 0);
    let (freed_tx, freed_rx) = crossbeam_channel::bounded(1);
    sched.apply(Message::EvictHost(0, 1, freed_tx));
    assert_eq!(freed_rx.try_recv(), Ok(0));
}

/// When a host-tier `Request::Load` hits `Completion::Shortage` and `relieve` emits
/// `Output::ExpandArena { target: rw, donor: ro }` (deferring preemption while expansion is in
/// flight), canceling the expansion via `Message::CancelExpand` (e.g. `donor_pinned: true`) must
/// re-submit the stalled `loading.short` loads via `load_room()` so the next shortage can relieve
/// by yielding instead of deadlocking permanently with `running > 0, formed = false`.
#[test]
fn cancel_expand_after_host_load_shortage_resubmits_stalled_loads() {
    let mut pool = QueuePair::create(1 << 20, 1).unwrap();
    let engine = QueuePair::open(pool.duplicate().unwrap(), true).unwrap();
    let mut scratch = Vec::new();
    while pool.next_request(&mut scratch).unwrap() {}

    const SEG_UNITS: u32 = 4;
    let group_id = GroupId(0);
    let layout = Open {
        oldest: storage::runtime::VERSIONS.oldest(),
        newest: Some(storage::runtime::VERSIONS.newest()),
        epoch: 1,
        trial: false,
        regions: vec![
            Region {
                name: "kv-rw".to_owned(),
                tier: Medium::Device,
                space: "kv".to_owned(),
                unit_bytes: PAGE,
                part_bytes: PAGE,
                reserved: 0,
                units: SEG_UNITS,
                limit: 3 * SEG_UNITS,
                segments: Vec::new(),
                memory: String::new(),
            },
            Region {
                name: "kv-ro".to_owned(),
                tier: Medium::Device,
                space: "kv".to_owned(),
                unit_bytes: PAGE,
                part_bytes: PAGE,
                reserved: 0,
                units: 2 * SEG_UNITS,
                limit: 3 * SEG_UNITS,
                segments: Vec::new(),
                memory: String::new(),
            },
            Region {
                name: "slots".to_owned(),
                tier: Medium::Device,
                space: "slots".to_owned(),
                unit_bytes: 256,
                part_bytes: 256,
                reserved: 0,
                units: 4,
                limit: 4,
                segments: Vec::new(),
                memory: String::new(),
            },
            Region {
                name: "kv-host".to_owned(),
                tier: Medium::Host,
                space: "kv-host".to_owned(),
                unit_bytes: PAGE,
                part_bytes: PAGE,
                reserved: 0,
                units: 32,
                limit: 32,
                segments: Vec::new(),
                memory: String::new(),
            },
        ],
        classes: vec![
            Class {
                units: 1,
                host: Some((3, 1)),
                tensors: [0; 32],
                encoding: [0; 32],
                context: Some(Context::Appended { positions: 16 }),
                pages: vec![(PAGE, 64)],
            },
            Class {
                units: 0,
                host: None,
                tensors: [0; 32],
                encoding: [0; 32],
                context: None,
                pages: Vec::new(),
            },
        ],
        trajectory: 1,
        groups: vec![Group {
            id: group_id,
            memory: "memory".to_owned(),
            slots: 16,
            regions: vec![vec![0, 1], Vec::new()],
            receives: Vec::new(),
            parts: Vec::new(),
        }],
        schedulers: vec![vec![group_id]],
    };
    let opened = Opened {
        regions: vec![(0, SEG_UNITS), (1, 2 * SEG_UNITS), (2, 4), (3, 32)],
        segments: vec![
            Segments::default(),
            Segments::default(),
            Segments::default(),
            Segments::default(),
        ],
        limits: vec![3 * SEG_UNITS, 3 * SEG_UNITS, 4, 32],
        registers: vec![Registers { completed: vec![0] }],
        session: 1,
        version: Some(storage::runtime::VERSIONS.newest()),
        transports: Vec::new(),
    };
    let mut cap = capacity();
    cap.kv_cache = Some(KvCacheConfig {
        block_size: NonZeroU32::new(16),
        host_tier: true,
        ..KvCacheConfig::default()
    });
    cap.cache_groups = vec![(ContextDecl::append(), 16)];
    cap.functions.insert("prefill".to_owned(), 16);
    cap.functions.insert("decode".to_owned(), 16);
    cap.buckets = CapturedShapes::from(vec![
        Shape::prefill(16, 128, StepMode::PREFILL_GREEDY),
        Shape::prefill(16, 128, StepMode::PREFILL_WRITE),
        Shape::prefill(16, 128, StepMode::PREFILL_OUTPUT),
        Shape::decode(16, true),
        Shape::decode(16, false),
    ]);
    let group_cfg = WorkerGroupConfig::data_parallel(
        &["localhost".to_owned()],
        DeviceKind::Cpu,
        1,
        1,
        2,
        BTreeMap::new(),
    )
    .remove(0);
    let (out_tx, out_rx) = crossbeam_channel::unbounded();
    let mut sched = Scheduler::new(
        SchedulerConfig::default(),
        GenerationLimits {
            features: GenerationFeatures::UNDERSTANDING,
            ..GenerationLimits::default()
        },
        &layout,
        &opened,
        0,
        engine,
        vec![(group_cfg, cap)],
        built_in(),
        Box::new(TestExecutor::default()),
        out_tx,
        Arc::new(Generations::new(1, 1)),
        tuned(),
    )
    .expect("dual host-tier scheduler builds on CPU");
    sched.apply(Message::PoolCapacity(0, 3 * SEG_UNITS, 1));

    // Register 2 host-only prompt blocks (32 tokens + 4 tail tokens).
    let prompt: Vec<u32> = (500..536).collect();
    let computation = sched.serving.contexts().computation();
    let decls = sched.serving.contexts().decls().to_vec();
    let chained = hlse_core::contexts::Chained::new(
        Vec::new(),
        prompt.clone(),
        Vec::new(),
        16,
        computation,
        &decls,
    )
    .expect("chained digests");
    let block_keys: Vec<Key> = chained.block_digests()[0]
        .iter()
        .map(|d| Key(d.0))
        .collect();
    assert_eq!(block_keys.len(), 2);
    finish_listing(
        &mut sched,
        &mut pool,
        block_keys
            .iter()
            .map(|&key| (key, 0u8, 16u16, 0u8, 0u64, 1u64))
            .collect(),
    );

    // Fill `kv-rw` (arena 0) so `Request::Load` hits `Shortage` and `relieve` asks `kv-ro` to
    // donate segments (`ExpandArena { target: 0, donor: 1 }`).
    let held_rw: Vec<Page> = (0..u64::from(SEG_UNITS))
        .map(|i| Page {
            arena: 0,
            offset: i * PAGE,
            bytes: PAGE,
        })
        .collect();
    push_completion(
        &mut pool,
        PoolRequestId(0),
        Completion::Upcall {
            question: 1,
            migrate: false,
            arena: Some(0),
            demands: Vec::new(),
            held: Some(held_rw),
        },
    );
    sched.step();
    let _ = drain_requests(&mut pool);

    // Submit the host-hitting request and answer `Attach` so block 0's `Request::Load` issues.
    sched.apply(Message::AddRequest(
        gen_request(1, prompt),
        NonZeroU32::new(16).unwrap(),
        Vec::new(),
    ));
    let mut load_ids = Vec::new();
    for _ in 0..4 {
        sched.step();
        for (id, req) in drain_requests(&mut pool) {
            match req {
                PoolRequest::Attach { .. } => {
                    push_completion(&mut pool, id, Completion::Attached { slot: 0 });
                }
                PoolRequest::Load { class: 0, .. } => {
                    load_ids.push(id);
                }
                _ => {}
            }
        }
        if !load_ids.is_empty() {
            break;
        }
    }
    assert!(!load_ids.is_empty(), "initial host Request::Load submitted");

    // Answer every submitted class-0 `Request::Load` (whether batched together or dispatched
    // sequentially) with `Shortage` so `relieve` emits `ExpandArena` (target 0, donor 1) and all
    // blocks wait in `loading.short` with zero `Request::Load`s left in flight.
    for id in load_ids {
        push_completion(
            &mut pool,
            id,
            Completion::Shortage {
                owner: None,
                rollback_pages: Vec::new(),
            },
        );
    }
    sched.step();
    let more_loads: Vec<_> = drain_requests(&mut pool)
        .into_iter()
        .filter_map(|(id, req)| matches!(req, PoolRequest::Load { class: 0, .. }).then_some(id))
        .collect();
    if !more_loads.is_empty() {
        for id in more_loads {
            push_completion(
                &mut pool,
                id,
                Completion::Shortage {
                    owner: None,
                    rollback_pages: Vec::new(),
                },
            );
        }
        sched.step();
        let _ = drain_requests(&mut pool);
    }
    let flight_id = out_rx
        .try_iter()
        .find_map(|out| match out {
            crate::scheduler::Output::ExpandArena {
                target: 0,
                donor: 1,
                flight_id,
                ..
            } => Some(flight_id),
            _ => None,
        })
        .expect("host load shortage on full kv-rw must request ExpandArena from kv-ro");
    assert!(
        !sched.tier.loading.is_empty() && !sched.tier.loading[0].short.is_empty(),
        "short host load must wait in loading.short while ExpandArena is in flight"
    );

    // Cancel the expansion as `donor_pinned: true`: `cancel_expand` must call `load_room()` so the
    // stalled `loading.short` block is immediately re-submitted as a fresh `Request::Load`.
    sched.apply(Message::CancelExpand {
        target: 0,
        flight_id,
        free_units: None,
        donor_pinned: true,
    });
    sched.step();
    let retried = drain_requests(&mut pool);
    assert!(
        retried.iter().any(|(_, req)| matches!(
            req,
            PoolRequest::Load {
                class: 0,
                at: 0,
                ..
            }
        )),
        "CancelExpand must immediately re-submit stalled host Request::Load via load_room(), got: {retried:?}"
    );
}

/// Regression for the `#462` `scheduler-0` 100% CPU `evict_in` livelock: when thousands of
/// published blocks are held by running requests and every remaining unheld block is already in
/// flight for host-tier demotion, `Blocks::evictable` and `unheld_named_for_class` must both
/// report zero in O(1), `EvictionDemotes` must report per-group/class demoting places in O(1),
/// and `evict_in` must exit immediately without scanning or churning held/demoting blocks.
#[test]
fn evict_in_and_unheld_count_skip_held_and_demoting_blocks_in_o1() {
    let (mut sched, mut pool, _, _) = make_hybrid_scheduler();
    let _ = drain_requests(&mut pool);
    let host_class = 0u8;
    sched.tier.hosted.push(host_class);

    // Populate 4_000 held published blocks and 64 unheld published blocks in `Contexts` +
    // `Blocks::catalogue`.
    let key_of = |n: u64| {
        let mut bytes = [0u8; 32];
        bytes[..8].copy_from_slice(&n.to_le_bytes());
        Key(bytes)
    };
    let now = sched.clock.now();
    let mut learned_blocks = Vec::with_capacity(4_064);
    let mut held_ids = Vec::with_capacity(4_000);
    let mut unheld_keys = Vec::with_capacity(64);
    for n in 0u64..4_064 {
        let k = key_of(n);
        let id = sched.blocks.catalogue.identity_at(k, host_class, now);
        learned_blocks.push((
            id,
            hlse_core::key::Key(k.0),
            0usize,
            hlse_core::contexts::KeyForm::Prefix,
        ));
        if n < 4_000 {
            held_ids.push(id);
        } else {
            unheld_keys.push(k);
        }
    }
    sched.take(hlse_core::serving::Catalogue::learned(
        0,
        learned_blocks,
        Vec::new(),
    ));
    sched.perform();

    // Mark the 4_000 blocks held in `Blocks::catalogue` (matching active running holders) and mark
    // all 64 unheld blocks as in-flight eviction demotions.
    for id in held_ids {
        sched.blocks.catalogue.set_held(id, true);
    }
    assert_eq!(sched.blocks.catalogue.evictable_len(host_class), 64);

    for &k in &unheld_keys {
        sched.tier.eviction_demotes.insert(k, Some((0, host_class)));
        sched.blocks.catalogue.set_demoting_by_key(&k, true);
    }

    assert_eq!(sched.blocks.catalogue.evictable_len(host_class), 0);
    assert_eq!(sched.unheld_named_for_class(0, host_class), 0);
    assert_eq!(sched.evictable_unheld_named_count(0, 0), 0);
    assert!(sched.tier.eviction_demotes.has_group(0));
    assert!(!sched.tier.eviction_demotes.has_group(1));

    // `evict_in` must observe the in-flight demotion places in O(1) and offer zero new victims
    // without scanning any of the 4_000 held or 64 demoting blocks.
    let classes = sched.class_rooms(0);
    let mut wanted = crate::scheduler::serving::Places::default();
    wanted.add((0, PAGE, PAGE), 128);
    let progress = sched.evict_in(0, &wanted, &classes);
    assert_eq!(progress.offered, 0);
    assert!(progress.in_flight_demoting);

    // Clearing demoting on one unheld block restores exact O(1) evictable count.
    assert!(sched.clear_eviction_demote(&unheld_keys[0]));
    assert_eq!(sched.blocks.catalogue.evictable_len(host_class), 1);
    assert_eq!(sched.unheld_named_for_class(0, host_class), 1);
}

/// Regression for `#750`: when a block undergoing eviction-triggered host demotion (or sitting in
/// `pending_evicts`) is already evicted server-side by `SetTarget` and forgotten via
/// `Listing::Shrunk`, neither `stored()` nor `finish_forget_shrunk()` may leave a phantom key in
/// `Reserve::awaiting_evict` (which would keep `returning(group) > 0` forever and deadlock
/// `BoundMode::Compact`).
#[test]
fn eviction_demote_forgotten_by_shrunk_listing_does_not_leak_reserve() {
    use super::super::reserve::EvictOutcome;

    let prompt_a: Vec<u32> = (400..424).collect();
    let prompt_b: Vec<u32> = (500..524).collect();
    let (_prefix_a, snap_a) = derive_hybrid_block_keys(&prompt_a);
    let (_prefix_b, snap_b) = derive_hybrid_block_keys(&prompt_b);

    let (mut sched, mut pool, _, _) = make_hybrid_scheduler();
    finish_listing(&mut sched, &mut pool, Vec::new());

    let (tx, rx) = crossbeam_channel::bounded(1);
    sched.apply(Message::AttachHost(vec![0, 1], None, tx));
    sched.step();
    assert_eq!(rx.try_recv(), Ok(()));

    sched.apply(Message::Relist);
    finish_listing(
        &mut sched,
        &mut pool,
        vec![(snap_a, 1, 16, 0, 1, 0), (snap_b, 1, 16, 0, 1, 0)],
    );

    let id_a = sched.blocks.catalogue.id_of(&snap_a).expect("snap_a");
    let id_b = sched.blocks.catalogue.id_of(&snap_b).expect("snap_b");

    // (1) Start eviction-demote `Store` for `snap_a`.
    assert_eq!(sched.evict_or_demote_block(id_a), EvictOutcome::Demoting);
    sched.flush_stores();
    sched.step();
    let store_a = drain_requests(&mut pool)
        .into_iter()
        .find_map(|(id, req)| match req {
            PoolRequest::Store { keys, .. } if keys.contains(&snap_a) => Some(id),
            _ => None,
        })
        .expect("Request::Store submitted for snap_a");

    // (2) Queue a normal eviction for `snap_b` into `pending_evicts` + `Reserve::awaiting_evict`
    // without flushing it yet (simulating a stale pending evict when `SetTarget` shrinks first).
    let places_b = sched
        .eviction_places_for_class(0, 1)
        .expect("places for class 1");
    sched.blocks.evicts.pending_evicts.push(snap_b);
    sched.blocks.reserve.evicted(0, snap_b, &places_b);
    assert!(!sched.blocks.reserve.returning(0).is_empty());

    // (3) Deliver `Listing::Shrunk` reporting both `snap_a` and `snap_b` already evicted by
    // `SetTarget`: `finish_forget_shrunk` must clear `snap_b` from `Reserve` too.
    sched.relist_shrunk();
    sched.pair.post().unwrap();
    let list_id = drain_requests(&mut pool)
        .into_iter()
        .find_map(|(id, req)| matches!(req, PoolRequest::List).then_some(id))
        .expect("relist_shrunk submitted Request::List");
    push_completion(&mut pool, list_id, Completion::Listing { keys: Vec::new() });
    sched.step();
    assert!(
        sched.blocks.reserve.returning(0).is_empty(),
        "finish_forget_shrunk must clear dropped stale pending evicts from Reserve"
    );
    let _ = id_b;

    // (4) Now complete the in-flight `Store` for the already-forgotten `snap_a`: `stored()` must
    // NOT emit `Request::Evict` and must NOT leak `snap_a` into `Reserve::awaiting_evict`.
    push_completion(
        &mut pool,
        store_a,
        Completion::Stored { keys: vec![snap_a] },
    );
    sched.step();
    assert!(
        sched.blocks.reserve.returning(0).is_empty(),
        "completed eviction-demote for already-forgotten block must not leak into Reserve::returning"
    );
    assert!(
        !drain_requests(&mut pool)
            .iter()
            .any(|(_, req)| matches!(req, PoolRequest::Evict { keys } if keys.contains(&snap_a))),
        "already-forgotten block must not emit a redundant Request::Evict"
    );
}

/// Regression for `#751`: when `BufferPool::store` skips a block (`StoreLoss::Skipped`) because a
/// sibling DP group already stored or is filling its shared canonical host copy (or its device
/// copy is already gone), `Message::DemoteUnheld` must NOT fail with `unkept` (which aborts the
/// entire GPU switch reclaim) and must still reclaim the group's local device entry cleanly.
#[test]
fn demote_unheld_treats_skipped_store_as_non_failing_and_reclaims_local_copy() {
    let prompt_a: Vec<u32> = (600..624).collect();
    let prompt_b: Vec<u32> = (700..724).collect();
    let (_prefix_a, snap_a) = derive_hybrid_block_keys(&prompt_a);
    let (_prefix_b, snap_b) = derive_hybrid_block_keys(&prompt_b);

    let (mut sched, mut pool, _, _) = make_hybrid_scheduler();
    finish_listing(&mut sched, &mut pool, Vec::new());

    let (tx, rx) = crossbeam_channel::bounded(1);
    sched.apply(Message::AttachHost(vec![0, 1], None, tx));
    sched.step();
    assert_eq!(rx.try_recv(), Ok(()));

    sched.apply(Message::Relist);
    finish_listing(
        &mut sched,
        &mut pool,
        vec![(snap_a, 1, 16, 0, 1, 0), (snap_b, 1, 16, 0, 1, 0)],
    );

    let blocks = std::sync::Arc::from(vec![
        storage::protocol::CachedBlock {
            group: storage::runtime::GroupId(0),
            class: 1,
            key: snap_a,
            offset: 0,
            hosted: false,
        },
        storage::protocol::CachedBlock {
            group: storage::runtime::GroupId(0),
            class: 1,
            key: snap_b,
            offset: 0,
            hosted: false,
        },
    ]);
    let (demote_tx, demote_rx) = crossbeam_channel::bounded(1);
    sched.apply(Message::DemoteUnheld(
        0,
        blocks,
        crate::scheduler::Reservations::new(vec![(1, 77, 2)]),
        demote_tx,
    ));
    sched.step();

    let store_id = drain_requests(&mut pool)
        .into_iter()
        .find_map(|(id, req)| match req {
            PoolRequest::Store { keys, .. } if keys.contains(&snap_a) && keys.contains(&snap_b) => {
                Some(id)
            }
            _ => None,
        })
        .expect("DemoteUnheld submitted batched Request::Store");

    // Pool copied `snap_a` and skipped `snap_b` (already hosted / filling by sibling DP group).
    push_completion(
        &mut pool,
        store_id,
        Completion::Stored { keys: vec![snap_a] },
    );
    sched.step();

    let reply = demote_rx
        .try_recv()
        .expect("DemoteUnheld must reply once store finishes");
    assert_eq!(
        reply.unkept, None,
        "StoreLoss::Skipped must not fail DemoteUnheld or abort switch reclaim"
    );
    assert_eq!(reply.blocks, 1, "copied block counted as offloaded");
    assert!(
        sched.blocks.catalogue.id_of(&snap_a).is_none()
            && sched.blocks.catalogue.id_of(&snap_b).is_none(),
        "both copied and skipped blocks must release their local device catalogue entries"
    );
    let evicts = drain_requests(&mut pool);
    assert!(
        evicts
            .iter()
            .any(|(_, req)| matches!(req, PoolRequest::Evict { keys } if keys.contains(&snap_b))),
        "skipped block must still reclaim its local device copy: {evicts:?}"
    );
}

#[test]
fn next_slice_quantum_doubles_and_rate_fits_without_overshoot() {
    use super::next_slice_quantum;
    use std::time::Duration;

    // Zero elapsed time doubles cleanly.
    assert_eq!(
        next_slice_quantum(1, 1, Duration::ZERO, Duration::from_millis(2)),
        2
    );
    assert_eq!(
        next_slice_quantum(8, 15, Duration::ZERO, Duration::from_millis(2)),
        16
    );
    // Plenty of remaining budget doubles up to 2x current quantum.
    assert_eq!(
        next_slice_quantum(4, 7, Duration::from_micros(70), Duration::from_millis(2)),
        8
    );
    // Tight remaining budget clamps to linear rate fit (`100 items / 1000us * 30us = 3`).
    assert_eq!(
        next_slice_quantum(
            64,
            100,
            Duration::from_micros(1_000),
            Duration::from_micros(30)
        ),
        3
    );
    // Tiny remaining budget floors at 1.
    assert_eq!(
        next_slice_quantum(
            64,
            100,
            Duration::from_micros(1_000),
            Duration::from_nanos(1)
        ),
        1
    );
}

/// With an active online request and a measured GPU step time, `Message::TailDemand` defers out
/// of `apply()` so online batch dispatch is never blocked, yields immediately when an online
/// message waits on the inbox (`should_yield`), and answers exact per-class counts once resumed.
#[test]
fn online_tail_demand_defers_to_post_dispatch_and_yields_to_online_messages() {
    let (mut sched, mut pool, _, _) = make_hybrid_scheduler();
    finish_listing(&mut sched, &mut pool, Vec::new());

    let keys: Vec<Key> = (1..=32u32)
        .map(|i| {
            let mut raw = [0u8; 32];
            raw[..4].copy_from_slice(&i.to_le_bytes());
            raw[31] = 0xE1;
            Key(raw)
        })
        .collect();
    sched.apply(Message::Relist);
    finish_listing(
        &mut sched,
        &mut pool,
        keys.iter().map(|&k| (k, 0, 16, 0, 1, 0)).collect(),
    );

    // Put one active online request in the scheduler and record a 5ms measured decode step.
    sched.apply(Message::AddRequest(
        gen_request(1, vec![10, 11, 12, 13]),
        NonZeroU32::new(16).unwrap(),
        Vec::new(),
    ));
    sched
        .exec
        .step_times
        .insert(("decode".to_owned(), 1, 1), 5_000);
    assert!(sched.online_step_time().is_some());

    let (tx, reply_rx) = crossbeam_channel::bounded(1);
    sched.apply(Message::TailDemand(
        cached(0, 0, keys.iter().copied()),
        true,
        tx,
    ));
    assert!(
        reply_rx.try_recv().is_err(),
        "online TailDemand must defer out of apply() instead of blocking dispatch"
    );
    assert!(sched.has_ready_background());

    // Preempted by an incoming online message: yields immediately without consuming the queue.
    sched.step_with_yield(&mut || true);
    assert!(
        reply_rx.try_recv().is_err(),
        "preempted step must yield immediately to online inbox messages"
    );
    assert!(sched.has_ready_background());

    // Unpreempted post-dispatch steps complete the scan and reply with exact counts.
    for _ in 0..8 {
        sched.step();
        if let Ok(demand) = reply_rx.try_recv() {
            assert_eq!(demand, vec![32]);
            assert!(!sched.has_ready_background());
            return;
        }
    }
    panic!("deferred online TailDemand did not complete within 8 steps");
}

/// With `copy_budget == 0`, an active online request, a measured GPU step time, and a calibrated
/// `host_link_bytes_per_second`, `Message::DemoteUnheld`:
/// 1. Defers classification/staging out of `apply()` into post-dispatch `step()`;
/// 2. Caps each `Request::Store` wave strictly by `host_link_bytes_per_second * step_time`
///    (zero magic constants) and keeps at most one wave in flight per region (zero busy-spin);
/// 3. Completes every block cleanly across consecutive waves.
#[test]
fn online_demote_unheld_paces_by_host_link_physics_and_single_wave_in_flight() {
    let (mut sched, mut pool, _, _) = make_hybrid_scheduler();
    finish_listing(&mut sched, &mut pool, Vec::new());

    // Explicitly leave `copy_budget == 0` (unbounded in config, matching default production).
    let mut custom_tuning = (*sched.policy.tuning.load_full()).clone();
    custom_tuning.copy_budget = Some(0);
    sched.policy.tuning.store(Arc::new(custom_tuning));
    sched.policy.budget.copy_budget = 0;

    // Measured step time = 5ms; calibrate host link so `bps * 5ms == 2 * block_bytes` (2 blocks/wave).
    let block_bytes = sched.class_block_bytes(0);
    assert!(block_bytes > 0);
    let step_us = 5_000u64;
    let bps = (2 * block_bytes) * (1_000_000 / step_us);

    let (tx, rx) = crossbeam_channel::bounded(1);
    sched.apply(Message::AttachHost(vec![0], Some(bps), tx));
    sched.step();
    assert_eq!(rx.try_recv(), Ok(()));

    let keys: Vec<Key> = (1..=6u32)
        .map(|i| {
            let mut raw = [0u8; 32];
            raw[..4].copy_from_slice(&i.to_le_bytes());
            raw[31] = 0xE2;
            Key(raw)
        })
        .collect();
    sched.apply(Message::Relist);
    finish_listing(
        &mut sched,
        &mut pool,
        keys.iter().map(|&k| (k, 0, 16, 0, 1, 0)).collect(),
    );

    // Activate one online request + measured step time.
    sched.apply(Message::AddRequest(
        gen_request(2, vec![20, 21, 22, 23]),
        NonZeroU32::new(16).unwrap(),
        Vec::new(),
    ));
    sched
        .exec
        .step_times
        .insert(("decode".to_owned(), 1, 1), step_us);
    assert_eq!(sched.effective_copy_budget(), Some(2 * block_bytes));

    let (demote_tx, demote_rx) = crossbeam_channel::bounded(1);
    sched.apply(Message::DemoteUnheld(
        0,
        cached(0, 0, keys.iter().copied()),
        Reservations::default(),
        demote_tx,
    ));
    sched.pair.post().unwrap();

    // `apply()` must enqueue in O(1) without submitting any `Request::Store` synchronously.
    let after_apply = drain_requests(&mut pool);
    assert!(
        !after_apply
            .iter()
            .any(|(_, req)| matches!(req, PoolRequest::Store { .. })),
        "online DemoteUnheld must not stage stores inside apply(): {after_apply:?}"
    );
    assert!(sched.has_ready_demote_unheld());

    // Advance post-dispatch waves, checking that each wave carries <= 2 keys and never busy-spins
    // while a wave is in flight.
    let mut waves = Vec::new();
    for _ in 0..24 {
        sched.step();
        let reqs = drain_requests(&mut pool);
        let mut store_ids = Vec::new();
        for (id, req) in reqs {
            if let PoolRequest::Store { keys: batch, .. } = req {
                assert!(
                    batch.len() <= 2,
                    "physics-paced wave must not exceed 2 blocks: got {}",
                    batch.len()
                );
                waves.push(batch.len());
                store_ids.push((id, batch));
            }
        }
        if !store_ids.is_empty() {
            // While Wave N is in flight, `has_ready_demote_unheld` must be false (no busy-spin)
            // and another step without completion must not launch Wave N+1.
            assert!(
                !sched.has_ready_demote_unheld(),
                "must not busy-spin while active DemoteUnheld wave is in flight"
            );
            sched.step();
            let extra = drain_requests(&mut pool);
            assert!(
                !extra
                    .iter()
                    .any(|(_, req)| matches!(req, PoolRequest::Store { .. })),
                "single-wave-in-flight pacing must wait for Completion::Stored: {extra:?}"
            );
            for (id, batch) in store_ids {
                push_completion(&mut pool, id, Completion::Stored { keys: batch });
            }
        }
        if let Ok(done) = demote_rx.try_recv() {
            assert_eq!(done.blocks, 6);
            assert_eq!(done.unkept, None);
            assert!(
                waves.len() >= 3 && waves.iter().sum::<usize>() == 6,
                "expected >= 3 physics-paced waves totaling 6 blocks, got {waves:?}"
            );
            return;
        }
    }
    panic!("physics-paced online DemoteUnheld did not finish (waves={waves:?})");
}

/// Regression for S7 front (`07:24:16..25` `1,534ms` pure-CPU `scheduler:step` stalls):
/// 1. Under active online traffic (`online_step_time().is_some()`), background `DemoteUnheld`
///    `Completion::Stored` results defer into `pending_stored` rather than running synchronously
///    inside pre-dispatch completion draining, and `advance_pending_stored` yields cleanly when
///    `should_yield()` fires or `background_deadline` expires.
/// 2. Measured CPU digestion rate (`stored_cpu_keys / stored_cpu_elapsed`) automatically bounds
///    subsequent `DemoteUnheld` wave sizes to one `step_time / 2` CPU budget even when the host
///    link bandwidth (`host_link_bytes_per_second * step_time`) is much larger.
#[test]
fn online_stored_completions_defer_post_dispatch_and_cpu_rate_caps_next_demote_wave() {
    let (mut sched, mut pool, _, _) = make_hybrid_scheduler();
    finish_listing(&mut sched, &mut pool, Vec::new());

    let mut custom_tuning = (*sched.policy.tuning.load_full()).clone();
    custom_tuning.copy_budget = Some(0);
    sched.policy.tuning.store(Arc::new(custom_tuning));
    sched.policy.budget.copy_budget = 0;

    // Very fast host link (`16 * block_bytes` per 10ms step), matching Grace-Blackwell NVLink-C2C.
    let block_bytes = sched.class_block_bytes(0);
    let step_us = 10_000u64;
    let bps = (16 * block_bytes) * (1_000_000 / step_us);

    let (tx, rx) = crossbeam_channel::bounded(1);
    sched.apply(Message::AttachHost(vec![0], Some(bps), tx));
    sched.step();
    assert_eq!(rx.try_recv(), Ok(()));

    let keys: Vec<Key> = (1..=8u32)
        .map(|i| {
            let mut raw = [0u8; 32];
            raw[..4].copy_from_slice(&i.to_le_bytes());
            raw[31] = 0xE9;
            Key(raw)
        })
        .collect();
    sched.apply(Message::Relist);
    finish_listing(
        &mut sched,
        &mut pool,
        keys.iter().map(|&k| (k, 0, 16, 0, 1, 0)).collect(),
    );

    sched.apply(Message::AddRequest(
        gen_request(9, vec![50, 51, 52, 53]),
        NonZeroU32::new(16).unwrap(),
        Vec::new(),
    ));
    sched
        .exec
        .step_times
        .insert(("decode".to_owned(), 1, 1), step_us);

    let (demote_tx, demote_rx) = crossbeam_channel::bounded(1);
    sched.apply(Message::DemoteUnheld(
        0,
        cached(0, 0, keys.iter().copied()),
        Reservations::default(),
        demote_tx,
    ));
    let _ = drain_requests(&mut pool);
    sched.step();
    let store_batch: Vec<Key> = drain_requests(&mut pool)
        .into_iter()
        .find_map(|(_, req)| match req {
            PoolRequest::Store { keys, .. } => Some(keys),
            _ => None,
        })
        .expect("online DemoteUnheld must submit Wave 1 Request::Store");
    assert_eq!(store_batch.len(), 8);

    // 1. Feeding `stored()` directly under online pacing must defer all 8 background keys into
    //    `pending_stored` instead of applying them inline before online dispatch.
    sched.stored(
        store_batch
            .iter()
            .map(|&k| (k, crate::scheduler::serving::StoreEnd::Held)),
    );
    assert_eq!(
        sched.tier.pending_stored.len(),
        8,
        "online DemoteUnheld Completion::Stored must defer into pending_stored"
    );
    assert!(sched.has_ready_background());

    // Calling `advance_pending_stored` with `should_yield == true` yields immediately without
    // consuming any keys.
    let deadline = Some(Instant::now() + std::time::Duration::from_millis(5));
    assert!(!sched.advance_pending_stored(deadline, &mut || true));
    assert_eq!(sched.tier.pending_stored.len(), 8);

    // Advancing with an active deadline drains all 8 keys and settles `DemoteUnheld`.
    assert!(sched.advance_pending_stored(deadline, &mut || false));
    assert!(sched.tier.pending_stored.is_empty());
    let done = demote_rx
        .try_recv()
        .expect("DemoteUnheld must reply once pending_stored finishes");
    assert_eq!(done.blocks, 8);
    assert_eq!(done.unkept, None);

    // 2. Seed a measured slow CPU digestion rate (`2.5ms` per key under a `10ms` step -> `5ms`
    //    half-step budget => `2` keys/wave) even though link physics allows 16 blocks/wave:
    //    the next `DemoteUnheld` wave must be capped to 2 keys.
    let keys2: Vec<Key> = (9..=16u32)
        .map(|i| {
            let mut raw = [0u8; 32];
            raw[..4].copy_from_slice(&i.to_le_bytes());
            raw[31] = 0xEA;
            Key(raw)
        })
        .collect();
    sched.apply(Message::Relist);
    finish_listing(
        &mut sched,
        &mut pool,
        keys2.iter().map(|&k| (k, 0, 16, 0, 1, 0)).collect(),
    );
    sched
        .tier
        .record_stored_cpu(4, std::time::Duration::from_millis(10)); // 2.5ms/key -> 2 keys per 5ms half-step

    let (demote_tx2, _demote_rx2) = crossbeam_channel::bounded(1);
    sched.apply(Message::DemoteUnheld(
        0,
        cached(0, 0, keys2.iter().copied()),
        Reservations::default(),
        demote_tx2,
    ));
    let _ = drain_requests(&mut pool);
    sched.step();
    let wave2: usize = drain_requests(&mut pool)
        .into_iter()
        .filter_map(|(_, req)| match req {
            PoolRequest::Store { keys, .. } => Some(keys.len()),
            _ => None,
        })
        .sum();
    assert_eq!(
        wave2, 2,
        "measured CPU digestion rate (2.5ms/key vs 5ms half-step) must cap next DemoteUnheld wave to 2 keys"
    );
}

/// With an active online request and measured step time, a `Listing::Shrunk` completion defers
/// into post-dispatch `pending_listings`, forgets pre-existing unlisted blocks without emitting
/// `Request::Evict`, and never forgets blocks published after `Completion::Listing` arrived.
#[test]
fn online_pending_listing_defers_shrunk_and_preserves_blocks_published_mid_scan() {
    let (mut sched, mut pool, _, _) = make_hybrid_scheduler();
    finish_listing(&mut sched, &mut pool, Vec::new());

    let mut raw_old = [0u8; 32];
    raw_old[0] = 1;
    raw_old[31] = 0xE3;
    let old_unlisted = Key(raw_old);

    let mut raw_kept = [0u8; 32];
    raw_kept[0] = 2;
    raw_kept[31] = 0xE3;
    let kept = Key(raw_kept);

    let mut raw_new = [0u8; 32];
    raw_new[0] = 3;
    raw_new[31] = 0xE3;
    let published_mid_scan = Key(raw_new);

    sched.apply(Message::Relist);
    finish_listing(
        &mut sched,
        &mut pool,
        vec![(old_unlisted, 0, 16, 0, 1, 0), (kept, 0, 16, 0, 1, 0)],
    );
    assert!(sched.blocks.catalogue.id_of(&old_unlisted).is_some());
    assert!(sched.blocks.catalogue.id_of(&kept).is_some());

    // Activate online request + measured step time.
    sched.apply(Message::AddRequest(
        gen_request(3, vec![30, 31, 32, 33]),
        NonZeroU32::new(16).unwrap(),
        Vec::new(),
    ));
    sched
        .exec
        .step_times
        .insert(("decode".to_owned(), 1, 1), 5_000);

    // Issue a post-shrink `Listing::Shrunk` and answer it with only `kept` (omitting `old_unlisted`).
    sched.relist_shrunk();
    sched.pair.flush(sched.executor.as_ref());
    sched.pair.post().unwrap();
    let list_id = drain_requests(&mut pool)
        .into_iter()
        .find_map(|(id, req)| matches!(req, PoolRequest::List).then_some(id))
        .expect("relist_shrunk submits Request::List");
    push_completion(
        &mut pool,
        list_id,
        Completion::Listing {
            keys: vec![(kept, 0, 16, 0, 1, 0)],
        },
    );

    // Preempted step enqueues `PendingListing` during completion drain and yields before forgetting.
    sched.step_with_yield(&mut || true);
    assert!(sched.has_ready_background());
    assert!(
        sched.blocks.catalogue.id_of(&old_unlisted).is_some(),
        "preempted step must defer shrunk listing reconciliation post-dispatch"
    );

    // Simulate a brand-new block published AFTER `Completion::Listing` arrived (`id >= started_block_id`).
    let new_id = sched
        .blocks
        .catalogue
        .identity_at(published_mid_scan, 0, Instant::now());
    sched.take(hlse_core::serving::Catalogue::learned(
        0,
        vec![(
            new_id,
            hlse_core::key::Key(published_mid_scan.0),
            0,
            hlse_core::contexts::KeyForm::Prefix,
        )],
        Vec::new(),
    ));
    sched.perform();

    // Unpreempted step completes the deferred `Shrunk` reconciliation.
    for _ in 0..8 {
        sched.step();
        if !sched.has_ready_background() {
            break;
        }
    }
    assert!(!sched.has_ready_background());
    assert!(
        sched.blocks.catalogue.id_of(&old_unlisted).is_none(),
        "pre-existing unlisted block must be forgotten"
    );
    assert!(
        sched.blocks.catalogue.id_of(&kept).is_some(),
        "listed block must remain known"
    );
    assert!(
        sched.blocks.catalogue.id_of(&published_mid_scan).is_some(),
        "block published after Completion::Listing arrived must NEVER be forgotten mid-scan"
    );
    let sent = drain_requests(&mut pool);
    assert!(
        !sent.iter().any(
            |(_, req)| matches!(req, PoolRequest::Evict { keys } if keys.contains(&old_unlisted))
        ),
        "shrunk forget must not emit Request::Evict for vanished blocks: {sent:?}"
    );
}

fn make_dual_host_tier_scheduler(
    seg_units: u32,
) -> (
    Scheduler,
    QueuePair,
    crossbeam_channel::Receiver<crate::scheduler::Output>,
) {
    let (sched, pool, out_rx, _) = make_dual_host_tier_scheduler_capturing(seg_units);
    (sched, pool, out_rx)
}

fn make_dual_host_tier_scheduler_capturing(
    seg_units: u32,
) -> (
    Scheduler,
    QueuePair,
    crossbeam_channel::Receiver<crate::scheduler::Output>,
    Arc<Mutex<Vec<ScheduleOutput>>>,
) {
    let (sched, pool, out_rx, submitted, _) = make_dual_host_tier_scheduler_stamped(seg_units);
    (sched, pool, out_rx, submitted)
}

#[allow(clippy::type_complexity)]
fn make_dual_host_tier_scheduler_stamped(
    seg_units: u32,
) -> (
    Scheduler,
    QueuePair,
    crossbeam_channel::Receiver<crate::scheduler::Output>,
    Arc<Mutex<Vec<ScheduleOutput>>>,
    Arc<Mutex<Vec<PoolRequest>>>,
) {
    let executor = TestExecutor::default();
    let submitted = Arc::clone(&executor.submitted);
    let stamped = Arc::clone(&executor.stamped);
    let mut pool = QueuePair::create(1 << 20, 1).unwrap();
    let engine = QueuePair::open(pool.duplicate().unwrap(), true).unwrap();
    let mut scratch = Vec::new();
    while pool.next_request(&mut scratch).unwrap() {}

    let group_id = GroupId(0);
    let layout = Open {
        oldest: storage::runtime::VERSIONS.oldest(),
        newest: Some(storage::runtime::VERSIONS.newest()),
        epoch: 1,
        trial: false,
        regions: vec![
            Region {
                name: "kv-rw".to_owned(),
                tier: Medium::Device,
                space: "kv".to_owned(),
                unit_bytes: PAGE,
                part_bytes: PAGE,
                reserved: 0,
                units: seg_units,
                limit: 3 * seg_units,
                segments: Vec::new(),
                memory: String::new(),
            },
            Region {
                name: "kv-ro".to_owned(),
                tier: Medium::Device,
                space: "kv".to_owned(),
                unit_bytes: PAGE,
                part_bytes: PAGE,
                reserved: 0,
                units: 2 * seg_units,
                limit: 3 * seg_units,
                segments: Vec::new(),
                memory: String::new(),
            },
            Region {
                name: "slots".to_owned(),
                tier: Medium::Device,
                space: "slots".to_owned(),
                unit_bytes: 256,
                part_bytes: 256,
                reserved: 0,
                units: 4,
                limit: 4,
                segments: Vec::new(),
                memory: String::new(),
            },
            Region {
                name: "kv-host".to_owned(),
                tier: Medium::Host,
                space: "kv-host".to_owned(),
                unit_bytes: PAGE,
                part_bytes: PAGE,
                reserved: 0,
                units: 32,
                limit: 32,
                segments: Vec::new(),
                memory: String::new(),
            },
        ],
        classes: vec![
            Class {
                units: 1,
                host: Some((3, 1)),
                tensors: [0; 32],
                encoding: [0; 32],
                context: Some(Context::Appended { positions: 16 }),
                pages: vec![(PAGE, 64)],
            },
            Class {
                units: 0,
                host: None,
                tensors: [0; 32],
                encoding: [0; 32],
                context: None,
                pages: Vec::new(),
            },
        ],
        trajectory: 1,
        groups: vec![Group {
            id: group_id,
            memory: "memory".to_owned(),
            slots: 16,
            regions: vec![vec![0, 1], Vec::new()],
            receives: Vec::new(),
            parts: Vec::new(),
        }],
        schedulers: vec![vec![group_id]],
    };
    let opened = Opened {
        regions: vec![(0, seg_units), (1, 2 * seg_units), (2, 4), (3, 32)],
        segments: vec![
            Segments::default(),
            Segments::default(),
            Segments::default(),
            Segments::default(),
        ],
        limits: vec![3 * seg_units, 3 * seg_units, 4, 32],
        registers: vec![Registers { completed: vec![0] }],
        session: 1,
        version: Some(storage::runtime::VERSIONS.newest()),
        transports: Vec::new(),
    };
    let mut cap = capacity();
    cap.kv_cache = Some(KvCacheConfig {
        block_size: NonZeroU32::new(16),
        host_tier: true,
        ..KvCacheConfig::default()
    });
    cap.cache_groups = vec![(ContextDecl::append(), 16)];
    cap.functions.insert("prefill".to_owned(), 16);
    cap.functions.insert("decode".to_owned(), 16);
    cap.buckets = CapturedShapes::from(vec![
        Shape::prefill(16, 128, StepMode::PREFILL_GREEDY),
        Shape::prefill(16, 128, StepMode::PREFILL_WRITE),
        Shape::prefill(16, 128, StepMode::PREFILL_OUTPUT),
        Shape::decode(16, true),
        Shape::decode(16, false),
    ]);
    let group_cfg = WorkerGroupConfig::data_parallel(
        &["localhost".to_owned()],
        DeviceKind::Cpu,
        1,
        1,
        2,
        BTreeMap::new(),
    )
    .remove(0);
    let (out_tx, out_rx) = crossbeam_channel::unbounded();
    let mut sched = Scheduler::new(
        SchedulerConfig::default(),
        GenerationLimits {
            features: GenerationFeatures::UNDERSTANDING,
            ..GenerationLimits::default()
        },
        &layout,
        &opened,
        0,
        engine,
        vec![(group_cfg, cap)],
        built_in(),
        Box::new(executor),
        out_tx,
        Arc::new(Generations::new(1, 1)),
        tuned(),
    )
    .expect("dual host-tier scheduler builds on CPU");
    sched.apply(Message::PoolCapacity(0, 3 * seg_units, 1));
    (sched, pool, out_rx, submitted, stamped)
}

/// Regression for `#790`: while a background host-tier `Request::Store` copy (`tier.store_copies`)
/// is actively reading blocks from dual-arena `kv_ro`, `BoundMode::Compact` must NOT prematurely
/// probe `migrate(&[])` and answer `Bounded::Held` (falsely pinning `kv_ro` as `DonorPinned`).
/// Once `Request::Finish` completes the store copy, `note_copy_released_class` must immediately
/// retry `SetTarget` so the bound reaches its target cleanly.
#[test]
fn compact_bound_waits_for_in_flight_store_copy_and_retries_on_finish() {
    const SEG_UNITS: u32 = 4;
    let (mut sched, mut pool, _) = make_dual_host_tier_scheduler(SEG_UNITS);
    let key = Key([0xAB; 32]);
    finish_listing(&mut sched, &mut pool, vec![(key, 0, 16, 0, 1, 0)]);

    // Place a cached page past `bound = SEG_UNITS` in `kv_ro` (arena 1) and start an in-flight
    // background `Store` copy reading it (pinning the page in `BufferPool` until `Finish`).
    push_completion(
        &mut pool,
        PoolRequestId(0),
        Completion::Upcall {
            question: 1,
            migrate: false,
            arena: Some(1),
            demands: Vec::new(),
            held: Some(vec![Page {
                arena: 1,
                offset: u64::from(SEG_UNITS) * PAGE,
                bytes: PAGE,
            }]),
        },
    );
    sched.step();
    let _ = drain_requests(&mut pool);

    // Trigger a real host-tier `Request::Store` on `kv_ro` (arena 1) and answer it with
    // `Completion::Copy`, pinning the block in `BufferPool` until `Finish`.
    let (demote_tx, _demote_rx) = crossbeam_channel::bounded(1);
    sched.apply(Message::Demote(1, SEG_UNITS, demote_tx));
    sched.step();
    let copy_id = drain_requests(&mut pool)
        .into_iter()
        .find_map(|(id, req)| match req {
            PoolRequest::Store { keys, .. } if keys.contains(&key) => Some(id),
            _ => None,
        })
        .expect("Demote on kv_ro submitted Request::Store");
    push_completion(
        &mut pool,
        copy_id,
        Completion::Copy {
            group: GroupId(0),
            keys: vec![key],
            from: Vec::new(),
            to: Vec::new(),
            encodings: None,
            parts: Vec::new(),
        },
    );
    sched.step();
    let _ = drain_requests(&mut pool);
    assert!(sched.tier.store_copies.contains_key(&copy_id.0));

    // Request `BoundMode::Compact` shrinking `kv_ro` (arena 1) to `SEG_UNITS`.
    let (bound_tx, bound_rx) = crossbeam_channel::bounded(1);
    sched.apply(Message::Bound(
        1,
        SEG_UNITS,
        None,
        crate::scheduler::BoundMode::Compact,
        bound_tx,
    ));
    sched.step();

    // Answer the initial `SetTarget` as still held at `2 * SEG_UNITS` (the block past the bound is
    // pinned by the in-flight `Store` copy).
    let set_target_1 = drain_requests(&mut pool)
        .into_iter()
        .find_map(|(id, req)| matches!(req, PoolRequest::SetTarget { arena: 1, .. }).then_some(id))
        .expect("BoundMode::Compact issued initial SetTarget on kv_ro");
    push_completion(
        &mut pool,
        set_target_1,
        Completion::Resized {
            bytes: u64::from(2 * SEG_UNITS) * PAGE,
        },
    );
    // Even if a periodic empty `migrate(&[])` upcall arrives while `store_copies` is active,
    // `BoundMode::Compact` must NOT answer `Bounded::Held`.
    push_completion(
        &mut pool,
        PoolRequestId(0),
        Completion::Upcall {
            question: 2,
            migrate: true,
            arena: Some(1),
            demands: Vec::new(),
            held: None,
        },
    );
    sched.step();
    for (id, req) in drain_requests(&mut pool) {
        if matches!(req, PoolRequest::List) {
            push_completion(
                &mut pool,
                id,
                Completion::Listing {
                    keys: vec![(key, 0, 16, 0, 1, 0)],
                },
            );
        }
    }
    sched.step();
    let _ = drain_requests(&mut pool);
    assert!(
        bound_rx.try_recv().is_err(),
        "BoundMode::Compact must wait for in-flight Store copies reading kv_ro instead of \
         prematurely answering Bounded::Held"
    );

    // Complete the `Store` copy through the real worker path (`Message::Submit(Finish)` ->
    // `Completion::Stored`): the newly unpinned block must trigger an immediate retry
    // `Request::SetTarget` on `kv_ro`.
    sched.apply(Message::Submit(vec![PoolRequest::Finish {
        copy: copy_id,
        ok: true,
        after: Vec::new(),
    }]));
    sched.step();
    let finish_id = drain_requests(&mut pool)
        .into_iter()
        .find_map(|(id, req)| {
            matches!(req, PoolRequest::Finish { copy, .. } if copy == copy_id).then_some(id)
        })
        .expect("Message::Submit posted Request::Finish to pool");
    push_completion(&mut pool, finish_id, Completion::Stored { keys: vec![key] });
    sched.step();
    let after_finish = drain_requests(&mut pool);
    let set_target_2 = after_finish
        .into_iter()
        .find_map(|(id, req)| matches!(req, PoolRequest::SetTarget { arena: 1, .. }).then_some(id))
        .expect(
            "finishing Store copy on kv_ro must retry SetTarget for waiting BoundMode::Compact",
        );
    push_completion(
        &mut pool,
        set_target_2,
        Completion::Resized {
            bytes: u64::from(SEG_UNITS) * PAGE,
        },
    );
    sched.step();
    assert_eq!(
        bound_rx.try_recv(),
        Ok(crate::scheduler::Bounded::Reached(SEG_UNITS)),
        "BoundMode::Compact must reach target once Store copy unpins kv_ro"
    );
}

/// Regression for `#1150`/`#1152`/`#1153`:
/// 1. `BoundMode::Compact` holds no host reservation (`mode.reservations().is_none()`), so it
///    must NOT enable `track_unheld` or submit unreserved `Request::Store`s into an attached
///    switch-time host region when a block loses its last holder during compaction.
/// 2. `Message::TailDemand(blocks, true)` counts both unheld and currently-held live tail blocks
///    (and `DemoteUnheld` deduplicates repeated block keys across slices), so blocks held at
///    `TailDemand` time that lose their last holder before `DemoteUnheld` never exceed the
///    reserved unit count.
#[test]
fn compact_bound_skips_unreserved_offload_and_demote_unheld_deduplicates_keys() {
    const SEG_UNITS: u32 = 4;
    let (mut sched, mut pool, _) = make_dual_host_tier_scheduler(SEG_UNITS);
    let key = Key([0xCD; 32]);
    finish_listing(&mut sched, &mut pool, vec![(key, 0, 16, 0, 1, 0)]);

    // Start `BoundMode::Compact` on `kv_ro` (arena 1) while a host tier is attached and notify
    // that `key` lost its last holder: `Compact` must NOT queue unreserved `dirty_unheld` stores.
    let (bound_tx, _bound_rx) = crossbeam_channel::bounded(1);
    sched.apply(Message::Bound(
        1,
        SEG_UNITS,
        None,
        crate::scheduler::BoundMode::Compact,
        bound_tx,
    ));
    sched.note_unheld_key_for_bounds(key);
    sched.step();
    let compact_stores: Vec<_> = drain_requests(&mut pool)
        .into_iter()
        .filter(|(_, req)| matches!(req, PoolRequest::Store { .. }))
        .collect();
    assert!(
        compact_stores.is_empty(),
        "BoundMode::Compact must not submit unreserved host stores on note_unheld_key_for_bounds: {compact_stores:?}"
    );
    sched.apply(Message::LiftBound(Some(1)));
    sched.step();
    let _ = drain_requests(&mut pool);

    // Duplicate `CachedBlock` entries for the same `key` in `TailPages`: `TailDemand(..., true)`
    // counts 1 unit and `DemoteUnheld` submits only 1 `Request::Store` (never double-queueing).
    let dup_blocks: Arc<[storage::protocol::CachedBlock]> = vec![
        storage::protocol::CachedBlock {
            group: GroupId(0),
            class: 0,
            key,
            offset: u64::from(SEG_UNITS) * PAGE,
            hosted: false,
        },
        storage::protocol::CachedBlock {
            group: GroupId(0),
            class: 0,
            key,
            offset: u64::from(SEG_UNITS + 1) * PAGE,
            hosted: false,
        },
    ]
    .into();
    let (td_tx, td_rx) = crossbeam_channel::bounded(1);
    sched.apply(Message::TailDemand(Arc::clone(&dup_blocks), true, td_tx));
    sched.step();
    assert_eq!(td_rx.try_recv(), Ok(vec![1]));

    let (dem_tx, _dem_rx) = crossbeam_channel::bounded(1);
    sched.apply(Message::DemoteUnheld(
        1,
        dup_blocks,
        Reservations::new(vec![(0, 77, 1)]),
        dem_tx,
    ));
    sched.step();
    let store_keys: Vec<Key> = drain_requests(&mut pool)
        .into_iter()
        .filter_map(|(_, req)| match req {
            PoolRequest::Store {
                keys, reservation, ..
            } => {
                assert_eq!(reservation, Some(77));
                Some(keys)
            }
            _ => None,
        })
        .flatten()
        .collect();
    assert_eq!(
        store_keys,
        vec![key],
        "DemoteUnheld must deduplicate repeated block keys across tail entries"
    );
}

/// Regression for `#790`: when `kv_ro` is marked `DonorPinned` and host-loading requests are
/// stranded in `loading.short` with zero `Request::Load`s in flight, releasing a read pin on
/// `kv_ro` (here a `Request::Store` `Finish` calling `expand_donor_freed(ro)`) must clear
/// `donor_pinned` AND wake stranded `loading.short` loads via `load_room()` so the next shortage
/// immediately retries `Output::ExpandArena` instead of deadlocking permanently.
#[test]
fn donor_freed_on_ro_wakes_stranded_host_loads_after_donor_pinned() {
    const SEG_UNITS: u32 = 4;
    let (mut sched, mut pool, out_rx) = make_dual_host_tier_scheduler(SEG_UNITS);

    // Register 2 host-only prompt blocks plus 1 resident block in `kv_ro` being written through.
    let prompt: Vec<u32> = (800..836).collect();
    let computation = sched.serving.contexts().computation();
    let decls = sched.serving.contexts().decls().to_vec();
    let chained = hlse_core::contexts::Chained::new(
        Vec::new(),
        prompt.clone(),
        Vec::new(),
        16,
        computation,
        &decls,
    )
    .expect("chained digests");
    let block_keys: Vec<Key> = chained.block_digests()[0]
        .iter()
        .map(|d| Key(d.0))
        .collect();
    let store_key = Key([0xCD; 32]);
    finish_listing(
        &mut sched,
        &mut pool,
        vec![
            (block_keys[0], 0u8, 16u16, 0u8, 0u64, 1u64),
            (block_keys[1], 0u8, 16u16, 0u8, 0u64, 1u64),
            (store_key, 0u8, 16u16, 0u8, 1u64, 0u64),
        ],
    );

    // Fill `kv_rw` (arena 0) so `Request::Load` hits `Shortage` and asks `kv_ro` (arena 1).
    let held_rw: Vec<Page> = (0..u64::from(SEG_UNITS))
        .map(|i| Page {
            arena: 0,
            offset: i * PAGE,
            bytes: PAGE,
        })
        .collect();
    push_completion(
        &mut pool,
        PoolRequestId(0),
        Completion::Upcall {
            question: 1,
            migrate: false,
            arena: Some(0),
            demands: Vec::new(),
            held: Some(held_rw),
        },
    );
    sched.step();
    let _ = drain_requests(&mut pool);

    // Start a real in-flight `Store` copy reading `kv_ro` (arena 1).
    let (demote_tx, _demote_rx) = crossbeam_channel::bounded(1);
    sched.apply(Message::Demote(1, SEG_UNITS, demote_tx));
    sched.step();
    let copy_id = drain_requests(&mut pool)
        .into_iter()
        .find_map(|(id, req)| match req {
            PoolRequest::Store { keys, .. } if keys.contains(&store_key) => Some(id),
            _ => None,
        })
        .expect("Demote on kv_ro submitted Request::Store");
    push_completion(
        &mut pool,
        copy_id,
        Completion::Copy {
            group: GroupId(0),
            keys: vec![store_key],
            from: Vec::new(),
            to: Vec::new(),
            encodings: None,
            parts: Vec::new(),
        },
    );
    sched.step();
    let _ = drain_requests(&mut pool);

    // Submit host-hitting request and answer both initial `Request::Load`s with `Shortage`.
    sched.apply(Message::AddRequest(
        gen_request(1, prompt),
        NonZeroU32::new(16).unwrap(),
        Vec::new(),
    ));
    let mut load_0 = None;
    for _ in 0..4 {
        sched.step();
        for (id, req) in drain_requests(&mut pool) {
            match req {
                PoolRequest::Attach { .. } => {
                    push_completion(&mut pool, id, Completion::Attached { slot: 0 });
                }
                PoolRequest::Load { class: 0, .. } => {
                    load_0 = Some(id);
                }
                _ => {}
            }
        }
        if load_0.is_some() {
            break;
        }
    }
    let load_0 = load_0.expect("initial host Request::Load submitted");
    push_completion(
        &mut pool,
        load_0,
        Completion::Shortage {
            owner: None,
            rollback_pages: Vec::new(),
        },
    );
    sched.step();
    for (id, req) in drain_requests(&mut pool) {
        if matches!(req, PoolRequest::Load { class: 0, .. }) {
            push_completion(
                &mut pool,
                id,
                Completion::Shortage {
                    owner: None,
                    rollback_pages: Vec::new(),
                },
            );
        }
    }
    sched.step();
    let _ = drain_requests(&mut pool);
    let flight_id = out_rx
        .try_iter()
        .find_map(|out| match out {
            crate::scheduler::Output::ExpandArena {
                target: 0,
                donor: 1,
                flight_id,
                ..
            } => Some(flight_id),
            _ => None,
        })
        .expect("initial ExpandArena emitted");

    // Cancel as `donor_pinned: true`: `load_room()` retries the loads once, which hit `Shortage`
    // while `ro` is `DonorPinned`, stranding the request in `loading.short` with zero in-flight
    // `Request::Load`s.
    sched.apply(Message::CancelExpand {
        target: 0,
        flight_id,
        free_units: None,
        donor_pinned: true,
    });
    sched.step();
    assert!(sched.arenas.expand.donor_pinned(1));
    let mut retried_count = 0usize;
    for _ in 0..4 {
        let loads: Vec<_> = drain_requests(&mut pool)
            .into_iter()
            .filter(|(_, req)| matches!(req, PoolRequest::Load { class: 0, .. }))
            .collect();
        if loads.is_empty() {
            break;
        }
        retried_count += loads.len();
        for (id, _) in loads {
            push_completion(
                &mut pool,
                id,
                Completion::Shortage {
                    owner: None,
                    rollback_pages: Vec::new(),
                },
            );
        }
        sched.step();
    }
    assert!(retried_count > 0);
    let outputs_while_pinned: Vec<_> = out_rx.try_iter().collect();
    assert!(
        !outputs_while_pinned
            .iter()
            .any(|out| matches!(out, crate::scheduler::Output::ExpandArena { .. })),
        "DonorPinned must suppress immediate re-expansion before donor unpins; got: {outputs_while_pinned:?}"
    );
    assert!(!sched.tier.loading[0].short.is_empty());

    // Now the `Store` copy finishes on `kv_ro` through the real worker path
    // (`Message::Submit(Finish)` -> `Completion::Stored`): `note_copy_released_class` ->
    // `expand_donor_freed` must clear `donor_pinned(1)` AND wake `loading.short` via `load_room()`.
    sched.apply(Message::Submit(vec![PoolRequest::Finish {
        copy: copy_id,
        ok: true,
        after: Vec::new(),
    }]));
    sched.step();
    let finish_id = drain_requests(&mut pool)
        .into_iter()
        .find_map(|(id, req)| {
            matches!(req, PoolRequest::Finish { copy, .. } if copy == copy_id).then_some(id)
        })
        .expect("Message::Submit posted Request::Finish to pool");
    push_completion(
        &mut pool,
        finish_id,
        Completion::Stored {
            keys: vec![store_key],
        },
    );
    sched.step();
    assert!(
        !sched.arenas.expand.donor_pinned(1),
        "finishing Store copy on kv_ro must clear donor_pinned(ro)"
    );
    assert!(
        sched.tier.loading[0].short.is_empty(),
        "clearing donor_pinned(ro) must immediately drain stranded loading.short via load_room()"
    );
    // Drain any preceding hot-lane `Evict` (answering with empty `keys` so `Evicted` itself does
    // not call `load_room()`) so the `ring`-sized `Request::Load` queued by `expand_donor_freed`
    // posts onto `pool`.
    let mut woken_load = None;
    for _ in 0..3 {
        for (id, req) in drain_requests(&mut pool) {
            match req {
                PoolRequest::Load { class: 0, .. } => woken_load = Some(id),
                PoolRequest::Evict { .. } => {
                    push_completion(&mut pool, id, Completion::Evicted { keys: Vec::new() });
                }
                _ => {}
            }
        }
        if woken_load.is_some() {
            break;
        }
        sched.step();
    }
    let woken_load = woken_load.expect(
        "clearing donor_pinned(ro) must immediately wake stranded loading.short via load_room()",
    );

    // Answering the woken load with `Shortage` must now immediately emit a fresh `ExpandArena`.
    push_completion(
        &mut pool,
        woken_load,
        Completion::Shortage {
            owner: None,
            rollback_pages: Vec::new(),
        },
    );
    sched.step();
    assert!(
        out_rx.try_iter().any(|out| matches!(
            out,
            crate::scheduler::Output::ExpandArena {
                target: 0,
                donor: 1,
                ..
            }
        )),
        "woken host load must re-trigger ExpandArena once donor_pinned clears"
    );
}

/// Routine buffer-pool completion signals (`pair.signals() != seen`, e.g. online `Commit`/`Grow`
/// completions landing immediately after `pair.post()`) and mid-wave inbox ticks (`Message::Submit`)
/// must NOT truncate an already-started `DemoteUnheld` `Request::Store` wave to 1 block; the wave
/// fills its full physics budget (`host_link_bytes_per_second * online_step_time()`) within
/// `step_time / 2`.
#[test]
fn online_demote_unheld_wave_not_truncated_by_pair_signals_or_mid_wave_submit() {
    let (mut sched, mut pool, _, _) = make_hybrid_scheduler();
    finish_listing(&mut sched, &mut pool, Vec::new());

    let mut custom_tuning = (*sched.policy.tuning.load_full()).clone();
    custom_tuning.copy_budget = Some(0);
    sched.policy.tuning.store(Arc::new(custom_tuning));
    sched.policy.budget.copy_budget = 0;

    // 20ms step time (10ms half-step slice) and host link bandwidth sized to 8 blocks per step.
    let block_bytes = sched.class_block_bytes(0);
    let step_us = 20_000u64;
    let bps = (8 * block_bytes) * (1_000_000 / step_us);

    let (tx, rx) = crossbeam_channel::bounded(1);
    sched.apply(Message::AttachHost(vec![0], Some(bps), tx));
    sched.step();
    assert_eq!(rx.try_recv(), Ok(()));

    let keys: Vec<Key> = (1..=8u32)
        .map(|i| {
            let mut raw = [0u8; 32];
            raw[..4].copy_from_slice(&i.to_le_bytes());
            raw[31] = 0xE4;
            Key(raw)
        })
        .collect();
    sched.apply(Message::Relist);
    finish_listing(
        &mut sched,
        &mut pool,
        keys.iter().map(|&k| (k, 0, 16, 0, 1, 0)).collect(),
    );

    sched.apply(Message::AddRequest(
        gen_request(4, vec![40, 41, 42, 43]),
        NonZeroU32::new(16).unwrap(),
        Vec::new(),
    ));
    sched
        .exec
        .step_times
        .insert(("decode".to_owned(), 1, 1), step_us);

    let (demote_tx, _demote_rx) = crossbeam_channel::bounded(1);
    sched.apply(Message::DemoteUnheld(
        0,
        cached(0, 0, keys.iter().copied()),
        Reservations::default(),
        demote_tx,
    ));

    let _ = drain_requests(&mut pool);
    sched.step();
    let wave1: usize = drain_requests(&mut pool)
        .into_iter()
        .filter_map(|(_, req)| match req {
            PoolRequest::Store { keys, .. } => Some(keys.len()),
            _ => None,
        })
        .sum();
    assert_eq!(
        wave1, 8,
        "Wave 1 must fill full 8-block physics budget instead of truncating to 1-3 blocks"
    );

    // Repeat with an artificial `pair.signals() != sched.seen` mismatch AND a mid-wave
    // `should_yield` flip after the wave starts: must still stage all 8 blocks in one wave.
    let keys2: Vec<Key> = (9..=16u32)
        .map(|i| {
            let mut raw = [0u8; 32];
            raw[..4].copy_from_slice(&i.to_le_bytes());
            raw[31] = 0xE5;
            Key(raw)
        })
        .collect();
    sched.apply(Message::Relist);
    finish_listing(
        &mut sched,
        &mut pool,
        keys2.iter().map(|&k| (k, 0, 16, 0, 1, 0)).collect(),
    );
    sched.tier.store_bytes_in_flight.clear();
    sched.tier.demoting_unheld.clear();

    let (demote_tx2, _demote_rx2) = crossbeam_channel::bounded(1);
    sched.apply(Message::DemoteUnheld(
        0,
        cached(0, 0, keys2.iter().copied()),
        Reservations::default(),
        demote_tx2,
    ));
    let mut calls = 0usize;
    let deadline = Some(Instant::now() + std::time::Duration::from_millis(50));
    // Push a pool completion so `pair.signals()` genuinely differs from `sched.seen`.
    push_completion(
        &mut pool,
        storage::runtime::RequestId(u64::MAX),
        Completion::Done,
    );
    assert_ne!(sched.pair.signals(), sched.seen);
    sched.advance_demote_unheld(deadline, &mut || {
        calls += 1;
        calls > 10
    });
    sched.pair.flush(sched.executor.as_ref());
    sched.pair.post().unwrap();
    let wave2: usize = drain_requests(&mut pool)
        .into_iter()
        .filter_map(|(_, req)| match req {
            PoolRequest::Store { keys, .. } => Some(keys.len()),
            _ => None,
        })
        .sum();
    assert_eq!(
        wave2, 8,
        "mid-wave pair.signals() mismatch or submit tick must not truncate Wave 2 to 1 block"
    );
}

/// Regression for `#829`: while a reverse `RwToRo` conversion (`target = kv_ro`, `donor = kv_rw`)
/// is in flight on a dual-arena pair, `DualExpandPolicy` serializes conversions per pair with
/// `ExpandRule::InFlight`. An `alone` host-loading request hitting `Shortage` on `kv_rw` during
/// that window must observe `below_reach == true` (`is_pair_expanding(rw)`), defer cleanly instead
/// of failing with HTTP 500 (`nothing gives way and no growth is outstanding: Size`), and wake
/// immediately to trigger `RoToRw` once the `RwToRo` conversion settles.
#[test]
fn host_load_shortage_during_reverse_rw_to_ro_defers_and_expands_rw_when_ro_settles() {
    const SEG_UNITS: u32 = 4;
    let (mut sched, mut pool, out_rx) = make_dual_host_tier_scheduler(SEG_UNITS);

    let prompt: Vec<u32> = (900..936).collect();
    let computation = sched.serving.contexts().computation();
    let decls = sched.serving.contexts().decls().to_vec();
    let chained = hlse_core::contexts::Chained::new(
        Vec::new(),
        prompt.clone(),
        Vec::new(),
        16,
        computation,
        &decls,
    )
    .expect("chained digests");
    let block_keys: Vec<Key> = chained.block_digests()[0]
        .iter()
        .map(|d| Key(d.0))
        .collect();
    assert_eq!(block_keys.len(), 2);
    finish_listing(
        &mut sched,
        &mut pool,
        block_keys
            .iter()
            .map(|&key| (key, 0u8, 16u16, 0u8, 0u64, 1u64))
            .collect(),
    );

    // Give `kv_rw` 2 idle units above headroom so `expand_arena(kv_ro)` starts a genuine in-flight
    // reverse `RwToRo` (`target = 1, donor = 0`) conversion (`is_expanding(1) == true`,
    // `is_expanding(0) == false`).
    assert!(
        sched.expand_arena(1, PAGE),
        "idle kv_rw must allow starting reverse RwToRo expansion on kv_ro"
    );
    assert!(
        out_rx.try_iter().any(|out| matches!(
            out,
            crate::scheduler::Output::ExpandArena {
                target: 1,
                donor: 0,
                ..
            }
        )),
        "reverse RwToRo ExpandArena emitted"
    );
    assert!(sched.arenas.is_expanding(1));
    assert!(!sched.arenas.is_expanding(0));
    assert!(sched.arenas.is_pair_expanding(0));
    assert!(
        sched.below_reach(0),
        "below_reach(group) must stay true while reverse RwToRo is in flight on the dual pair"
    );

    // Fill `kv_rw` (arena 0) and `kv_ro` (arena 1) so `free_holds == false` for the alone request
    // (matching live `published_unheld > 0` in `kv_ro` with full `kv_rw`).
    let held_rw: Vec<Page> = (0..u64::from(SEG_UNITS))
        .map(|i| Page {
            arena: 0,
            offset: i * PAGE,
            bytes: PAGE,
        })
        .collect();
    let held_ro: Vec<Page> = (0..u64::from(2 * SEG_UNITS))
        .map(|i| Page {
            arena: 1,
            offset: i * PAGE,
            bytes: PAGE,
        })
        .collect();
    push_completion(
        &mut pool,
        PoolRequestId(0),
        Completion::Upcall {
            question: 1,
            migrate: false,
            arena: Some(0),
            demands: Vec::new(),
            held: Some(held_rw),
        },
    );
    push_completion(
        &mut pool,
        PoolRequestId(0),
        Completion::Upcall {
            question: 2,
            migrate: false,
            arena: Some(1),
            demands: Vec::new(),
            held: Some(held_ro),
        },
    );
    sched.step();
    let _ = drain_requests(&mut pool);

    // Submit the alone host-hitting request and answer its `Request::Load`s with `Shortage` while
    // `RwToRo` is still in flight.
    sched.apply(Message::AddRequest(
        gen_request(15, prompt),
        NonZeroU32::new(16).unwrap(),
        Vec::new(),
    ));
    let mut answered_loads = 0usize;
    for _ in 0..6 {
        sched.step();
        let reqs = drain_requests(&mut pool);
        if reqs.is_empty() && answered_loads > 0 {
            break;
        }
        for (id, req) in reqs {
            match req {
                PoolRequest::Attach { .. } => {
                    push_completion(&mut pool, id, Completion::Attached { slot: 0 });
                }
                PoolRequest::Load { class: 0, .. } => {
                    answered_loads += 1;
                    push_completion(
                        &mut pool,
                        id,
                        Completion::Shortage {
                            owner: None,
                            rollback_pages: Vec::new(),
                        },
                    );
                }
                _ => {}
            }
        }
    }
    assert!(answered_loads > 0);
    let during_rw_to_ro: Vec<_> = out_rx.try_iter().collect();
    assert!(
        !during_rw_to_ro.iter().any(
            |out| matches!(out, crate::scheduler::Output::Events(events) if !events.is_empty())
        ),
        "alone host-load shortage during in-flight reverse RwToRo must defer instead of failing \
         with Size refusal: {during_rw_to_ro:?}"
    );
    assert!(
        sched.requests.get(&ProtoRequestId(15)).is_some()
            && !sched.tier.loading.is_empty()
            && !sched.tier.loading[0].short.is_empty(),
        "request 15 must stay alive and parked in loading.short until RwToRo settles"
    );

    // Now complete the reverse `RwToRo` conversion through the exact `Message::Resize(ro)` ->
    // `Completion::Resized` path (`dual_arena.rs:1038`): `resized(1)` -> `wake_after_expand_settled(1)`
    // must clear `is_expanding(1)`, wake `loading.short` via `load_room()`, and immediately emit
    // `Output::ExpandArena { target: 0, donor: 1 }` (`RoToRw`) for the deferred `kv_rw` shortage.
    let (resize_tx, _resize_rx) = crossbeam_channel::bounded(1);
    sched.apply(Message::Resize(1, 2 * SEG_UNITS + 1, resize_tx));
    sched.step();
    let mut saw_set_target_ro = false;
    for (id, req) in drain_requests(&mut pool) {
        match req {
            PoolRequest::Lease { arena: 1 } => {
                push_completion(&mut pool, id, Completion::Done);
            }
            PoolRequest::SetTarget { arena: 1, .. } => {
                saw_set_target_ro = true;
                push_completion(
                    &mut pool,
                    id,
                    Completion::Resized {
                        bytes: u64::from(2 * SEG_UNITS + 1) * PAGE,
                    },
                );
            }
            _ => {}
        }
    }
    assert!(
        saw_set_target_ro,
        "Message::Resize(ro) submitted SetTarget for reverse RwToRo"
    );
    sched.step();
    assert!(!sched.arenas.is_expanding(1));
    assert!(
        drain_requests(&mut pool)
            .iter()
            .any(|(_, req)| matches!(req, PoolRequest::Load { class: 0, .. })),
        "settling reverse RwToRo must wake stranded loading.short via load_room()"
    );
    assert!(
        out_rx.try_iter().any(|out| matches!(
            out,
            crate::scheduler::Output::ExpandArena {
                target: 0,
                donor: 1,
                ..
            }
        )),
        "settling reverse RwToRo must immediately request RoToRw ExpandArena for deferred kv_rw shortage"
    );
}

fn drain_requests_on(
    pool: &mut QueuePair,
    lane: storage::queue::Lane,
) -> Vec<(PoolRequestId, PoolRequest)> {
    let mut out = Vec::new();
    let mut record = Vec::new();
    while pool.next_request_on(lane, &mut record).unwrap() {
        out.push(PoolRequest::decode(&record).unwrap());
    }
    out
}

fn push_completion_on(
    pool: &mut QueuePair,
    lane: storage::queue::Lane,
    id: PoolRequestId,
    completion: Completion,
) {
    let mut record = Vec::new();
    completion.encode(id, &mut record);
    assert!(pool.complete_on(lane, &record).unwrap());
}

fn continuation_request(id: u64, prompt: Vec<u32>, generated: Vec<u32>) -> Request {
    Request::Generation(Box::new(GenerationRequest {
        request_id: ProtoRequestId(id),
        trace: 0,
        prompt_token_ids: prompt,
        multimodal_inputs: MultimodalInputs::default(),
        sampling: SamplingParams::default(),
        max_und_tokens: 8,
        priority: 0,
        cache: CachePolicy {
            read: true,
            write: true,
            ..CachePolicy::default()
        },
        generated_token_ids: generated,
        adapter: 0,
        transfer: false,
        lend: None,
        extras: Default::default(),
    }))
}

/// While online GPU traffic is active (`online_step_time().is_some()`), multiple concurrent
/// continuation arrivals arriving in the same step must coalesce into a single `Request::List`
/// on `Lane::Cold`, defer reconciliation into `PendingListing` (keeping
/// `is_awaiting_arrival_list` true until completion), resume every coalesced arrival once
/// reconciled, and emit a fresh `Request::List` for any later arrival after `post_pair()`.
#[test]
fn concurrent_continuation_arrivals_coalesce_single_cold_list_and_reconcile_incrementally() {
    let (mut sched, mut pool, _) = make_dual_host_tier_scheduler(16);
    finish_listing(&mut sched, &mut pool, Vec::new());

    // Activate one online request + measured step time so continuation listings pace on `Lane::Cold`.
    sched.apply(Message::AddRequest(
        gen_request(1, vec![10, 11, 12, 13]),
        NonZeroU32::new(16).unwrap(),
        Vec::new(),
    ));
    sched
        .exec
        .step_times
        .insert(("decode".to_owned(), 1, 1), 5_000);
    sched.step();
    for (id, req) in drain_requests(&mut pool) {
        if matches!(req, PoolRequest::Attach { .. }) {
            push_completion(&mut pool, id, Completion::Attached { slot: 0 });
        }
    }
    sched.step();
    let _ = drain_requests(&mut pool);

    // Compute the exact cached prefix block digest for 4 concurrent continuations sharing a prompt.
    let prompt: Vec<u32> = (100..120).collect();
    let computation = sched.serving.contexts().computation();
    let decls = sched.serving.contexts().decls().to_vec();
    let mut full_tokens = prompt.clone();
    full_tokens.push(999);
    let chained = hlse_core::contexts::Chained::new(
        Vec::new(),
        full_tokens,
        Vec::new(),
        16,
        computation,
        &decls,
    )
    .expect("chained digests");
    let block0_appended = Key(chained.block_digests()[0][0].0);

    // Submit 4 concurrent continuations in one step while unpaused so `admit()` admits all 4
    // together and coalesces their `Output::List` emissions into 1 `Request::List` on `Lane::Cold`.
    for req_id in 10..14u64 {
        sched.apply(Message::AddRequest(
            continuation_request(req_id, prompt.clone(), vec![999]),
            NonZeroU32::new(16).unwrap(),
            Vec::new(),
        ));
    }
    sched.step();

    // Must emit ZERO `Request::List` on `Lane::Hot` and EXACTLY ONE coalesced `Request::List` on
    // `Lane::Cold`.
    let hot_reqs = drain_requests_on(&mut pool, storage::queue::Lane::Hot);
    let cold_reqs = drain_requests_on(&mut pool, storage::queue::Lane::Cold);
    assert!(
        !hot_reqs
            .iter()
            .any(|(_, req)| matches!(req, PoolRequest::List)),
        "online continuation arrivals must not submit Request::List on Lane::Hot: {hot_reqs:?}"
    );
    let cold_lists: Vec<PoolRequestId> = cold_reqs
        .iter()
        .filter_map(|&(id, ref req)| matches!(req, PoolRequest::List).then_some(id))
        .collect();
    assert_eq!(
        cold_lists.len(),
        1,
        "4 concurrent continuation arrivals must coalesce into 1 Request::List on Lane::Cold"
    );

    // Pause further batch dispatch while verifying incremental `PendingListing` reconciliation.
    sched.control.take(hlse_core::serving::ControlInput::Pause);
    // Answer the single cold `Request::List` with `block0_appended`. A preempted step must enqueue
    // the reconciliation into `PendingListing` without blocking pre-dispatch.
    push_completion_on(
        &mut pool,
        storage::queue::Lane::Cold,
        cold_lists[0],
        Completion::Listing {
            keys: vec![(block0_appended, 0, 16, 0, 1, 0)],
        },
    );
    sched.step_with_yield(&mut || true);
    assert!(
        sched.has_ready_background(),
        "online Listing::Arrival must defer into post-dispatch PendingListing"
    );
    for req_id in 10..14u64 {
        let id = ProtoRequestId(req_id);
        assert!(
            sched.tier.is_awaiting_arrival_list(id),
            "continuation {req_id} must stay guarded by is_awaiting_arrival_list during PendingListing"
        );
    }

    // Complete deferred reconciliation incrementally: every coalesced arrival must learn `block0_key`
    // and match its cached 16-token prefix (`computed == 16`).
    for _ in 0..8 {
        sched.step();
        if !sched.has_ready_background() {
            break;
        }
    }
    assert!(!sched.has_ready_background());
    for req_id in 10..14u64 {
        let id = ProtoRequestId(req_id);
        assert!(!sched.tier.is_awaiting_arrival_list(id));
        assert_eq!(
            sched.serving.view(id).map(|view| view.computed),
            Some(16),
            "coalesced continuation {req_id} must match cached prefix block 0"
        );
    }

    // Resume admission: a 5th continuation arriving AFTER `post_pair()` must submit a fresh
    // `Request::List` rather than coalescing into any previously posted listing (preserving
    // linearizability).
    sched.control.take(hlse_core::serving::ControlInput::Resume);
    sched.apply(Message::AddRequest(
        continuation_request(20, prompt, vec![999]),
        NonZeroU32::new(16).unwrap(),
        Vec::new(),
    ));
    sched.step();
    let cold_after = drain_requests_on(&mut pool, storage::queue::Lane::Cold);
    assert_eq!(
        cold_after
            .iter()
            .filter(|(_, req)| matches!(req, PoolRequest::List))
            .count(),
        1,
        "post-flush continuation must submit a fresh Request::List"
    );
}

/// In `PendingListing`, a long run of cheap already-known keys must NOT inflate the mutation
/// quantum when the scan reaches a contiguous burst of newly learned keys or forgotten blocks,
/// and all blocks must still reconcile accurately across bounded slices.
#[test]
fn pending_listing_isolates_mutation_quantum_after_large_skip_run() {
    let (mut sched, mut pool, _, _) = make_hybrid_scheduler();
    finish_listing(&mut sched, &mut pool, Vec::new());

    let make_key = |tag: u8, idx: u32| {
        let mut raw = [0u8; 32];
        raw[..4].copy_from_slice(&idx.to_le_bytes());
        raw[31] = tag;
        Key(raw)
    };

    // Pre-populate 1,500 already-known blocks plus 150 soon-to-be-unlisted blocks.
    let known: Vec<Key> = (0..1_500u32).map(|i| make_key(0xA1, i)).collect();
    let vanished: Vec<Key> = (0..150u32).map(|i| make_key(0xA2, i)).collect();
    let initial: Vec<_> = known
        .iter()
        .chain(vanished.iter())
        .map(|&k| (k, 0u8, 16u16, 0u8, 1u64, 0u64))
        .collect();
    sched.apply(Message::Relist);
    finish_listing(&mut sched, &mut pool, initial);

    // Activate online request + measured step time.
    sched.apply(Message::AddRequest(
        gen_request(1, vec![1, 2, 3, 4]),
        NonZeroU32::new(16).unwrap(),
        Vec::new(),
    ));
    sched
        .exec
        .step_times
        .insert(("decode".to_owned(), 1, 1), 1_000);

    // Deliver a `Listing::Catalogue { forget: true }` containing all 1,500 already-known keys
    // followed by 400 brand-new keys (omitting the 150 `vanished` keys).
    let fresh: Vec<Key> = (0..400u32).map(|i| make_key(0xA3, i)).collect();
    let listing_keys: Vec<_> = known
        .iter()
        .chain(fresh.iter())
        .map(|&k| (k, 0u8, 16u16, 0u8, 1u64, 0u64))
        .collect();

    sched.list_catalogue(true);
    sched.post_pair().unwrap();
    let list_id = drain_requests_on(&mut pool, storage::queue::Lane::Cold)
        .into_iter()
        .find_map(|(id, req)| matches!(req, PoolRequest::List).then_some(id))
        .expect("list_catalogue submits Request::List on Lane::Cold");
    push_completion_on(
        &mut pool,
        storage::queue::Lane::Cold,
        list_id,
        Completion::Listing { keys: listing_keys },
    );

    // Preempted step enqueues `PendingListing` without running any slice yet.
    sched.step_with_yield(&mut || true);
    assert!(sched.has_ready_background());

    // Advance with a tight 150 us budget: the fast skip run over 1,500 known keys must NOT inflate
    // `mut_pacer` into dumping all 400 new mutations + 150 forgets in a single slice.
    let deadline = Some(Instant::now() + std::time::Duration::from_micros(150));
    sched.advance_pending_listings(deadline, &mut || false);
    let learned_after_first_slice = fresh
        .iter()
        .filter(|k| sched.blocks.catalogue.id_of(k).is_some())
        .count();
    let vanished_still_known = vanished
        .iter()
        .filter(|k| sched.blocks.catalogue.id_of(k).is_some())
        .count();
    assert!(
        sched.has_ready_background()
            && (learned_after_first_slice < fresh.len() || vanished_still_known > 0),
        "tight bounded slice after 1,500 skips must yield mid-reconciliation rather than dumping \
         all mutations in one inflated quantum (learned={learned_after_first_slice}/{}, vanished_left={vanished_still_known})",
        fresh.len()
    );

    // Drain to completion across subsequent slices and verify exact reconciliation.
    for _ in 0..256 {
        sched.advance_pending_listings(
            Some(Instant::now() + std::time::Duration::from_millis(5)),
            &mut || false,
        );
        if !sched.has_ready_background() {
            break;
        }
    }
    assert!(!sched.has_ready_background());
    assert!(
        fresh
            .iter()
            .all(|k| sched.blocks.catalogue.id_of(k).is_some()),
        "all 400 fresh keys must be learned"
    );
    assert!(
        vanished
            .iter()
            .all(|k| sched.blocks.catalogue.id_of(k).is_none()),
        "all 150 unlisted keys must be forgotten"
    );
    assert!(
        known
            .iter()
            .all(|k| sched.blocks.catalogue.id_of(k).is_some()),
        "all 1,500 known keys must remain present"
    );
}

/// Bulk `preempt_yielding` and `readmit` loops must guarantee forward progress (`>= 1` request per
/// slice), yield once the online step deadline expires returning `more_work == true`, and finish
/// every request cleanly across subsequent steps without dropping any.
#[test]
fn bulk_preempt_yielding_and_readmit_pace_within_online_step_budget() {
    let (mut sched, mut pool, _) = make_dual_host_tier_scheduler(16);
    finish_listing(&mut sched, &mut pool, Vec::new());

    // Admit 4 requests directly without launching GPU batches (`preemptible` is true for all 4).
    let ids: Vec<ProtoRequestId> = (1..=4).map(ProtoRequestId).collect();
    for &id in &ids {
        sched.apply(Message::AddRequest(
            gen_request(id.0, vec![10 + id.0 as u32, 20, 30, 40]),
            NonZeroU32::new(16).unwrap(),
            Vec::new(),
        ));
    }
    sched.admit();
    sched.post_pair().unwrap();
    for (req_id, req) in drain_requests(&mut pool) {
        if matches!(req, PoolRequest::Attach { .. }) {
            push_completion(&mut pool, req_id, Completion::Attached { slot: 0 });
        }
    }
    sched.control.take(hlse_core::serving::ControlInput::Pause);
    sched.step();
    let _ = drain_requests(&mut pool);
    for &id in &ids {
        assert!(
            sched.serving.view(id).is_some() && !sched.serving.preempted().contains(&id),
            "request {} must be admitted before yielding",
            id.0
        );
    }

    // Mark all 4 requests yielding.
    for &id in &ids {
        sched
            .control
            .take(hlse_core::serving::ControlInput::MarkYielding { request: id });
    }

    // With an already-expired deadline, `preempt_yielding` must preempt exactly 1 request per call
    // and return `true` until the last yielding request is preempted.
    for step_idx in 1..=ids.len() {
        let more = sched.preempt_yielding(Some(Instant::now()));
        assert_eq!(
            sched.serving.preempted().len(),
            step_idx,
            "step {step_idx} must preempt exactly 1 yielding request under an expired deadline"
        );
        assert_eq!(
            more,
            step_idx < ids.len(),
            "more_work must be true iff remaining immediately preemptible requests exist"
        );
    }

    // Clear per-group shortage flag so readmission is allowed, then pace `readmit` across 4 slices.
    sched
        .control
        .take(hlse_core::serving::ControlInput::ClearShortages);
    for step_idx in 1..=ids.len() {
        let more = sched.readmit(ids.clone(), Some(Instant::now()));
        assert_eq!(
            sched.serving.preempted().len(),
            ids.len() - step_idx,
            "step {step_idx} must readmit exactly 1 preempted request under an expired deadline"
        );
        assert_eq!(
            more,
            step_idx < ids.len(),
            "readmit must report more_work while additional eligible preempted requests remain"
        );
    }
    assert!(sched.serving.preempted().is_empty());
}

fn uncached_request(id: u64, prompt: Vec<u32>) -> Request {
    Request::Generation(Box::new(GenerationRequest {
        request_id: ProtoRequestId(id),
        trace: 0,
        prompt_token_ids: prompt,
        multimodal_inputs: MultimodalInputs::default(),
        sampling: SamplingParams::default(),
        max_und_tokens: 16,
        priority: 0,
        cache: CachePolicy {
            read: false,
            write: false,
            ..CachePolicy::default()
        },
        generated_token_ids: Vec::new(),
        adapter: 0,
        transfer: false,
        lend: None,
        extras: Default::default(),
    }))
}

/// Regression for `#897` (`outgrow[uncached]`): when a sibling request is preempted and its
/// `Request::Release` has been sent to the worker for stamping (`pending_stamps` /
/// `release_entries_by_owner`, not yet written to `Order::outstanding`), the remaining decoding
/// request becomes `alone == true`. `returning_for_group` must observe the unstamped release so a
/// concurrent `Completion::Shortage` defers cleanly instead of terminating the request prematurely
/// with `FinishReason::CacheCapacity`, and wakes it once the release and freed pages settle.
#[test]
fn alone_decoding_request_waits_for_unstamped_release_instead_of_ending_at_capacity() {
    let (mut sched, mut pool, submitted, stamped) = make_hybrid_scheduler();
    finish_listing(&mut sched, &mut pool, Vec::new());

    // Admit two uncached requests and complete one prefill step each so both are decoding with
    // `in_flight == 0`.
    for id in 1..=2u64 {
        sched.apply(Message::AddRequest(
            uncached_request(id, vec![10 + id as u32, 20, 30, 40]),
            NonZeroU32::new(16).unwrap(),
            Vec::new(),
        ));
    }
    let mut next_slot = 0u32;
    for _ in 0..32 {
        sched.step();
        for (req_id, req) in drain_requests(&mut pool) {
            match req {
                PoolRequest::Attach { .. } => {
                    push_completion(&mut pool, req_id, Completion::Attached { slot: next_slot });
                    next_slot += 1;
                }
                PoolRequest::Grow { items, .. } => {
                    for (owner, reaches) in items {
                        let through = reaches.iter().map(|&(_, t)| t).max().unwrap_or(0);
                        let base = owner.0.saturating_sub(1) * 4;
                        let blocks: Vec<(u8, u32, Vec<Page>)> = reaches
                            .iter()
                            .flat_map(|&(class, through)| {
                                (0..through).map(move |at| {
                                    (
                                        class,
                                        at,
                                        vec![Page {
                                            arena: u32::from(class),
                                            offset: (base + u64::from(at)) * PAGE,
                                            bytes: PAGE,
                                        }],
                                    )
                                })
                            })
                            .collect();
                        push_completion(
                            &mut pool,
                            req_id,
                            Completion::Place {
                                owner,
                                through,
                                blocks,
                            },
                        );
                    }
                }
                _ => {}
            }
        }
        let batches: Vec<_> = std::mem::take(&mut *submitted.lock().unwrap());
        for batch in batches {
            let calls = batch
                .requests
                .iter()
                .map(|&req| {
                    let view = sched.serving.view(req).expect("in-flight request view");
                    let done_prompt = view.computed + view.in_flight >= view.prompt;
                    CallOutput {
                        status: CallStatus::Ok,
                        error_code: None,
                        error_message: None,
                        tokens: if done_prompt { vec![99] } else { Vec::new() },
                        committed: view.in_flight as u32,
                        token_logprobs: Vec::new(),
                        prompt_logprobs: Vec::new(),
                        media_output: None,
                    }
                })
                .collect();
            sched.apply(Message::Output(
                batch,
                Ok(BatchOutput {
                    calls,
                    timing: TimingCounters::default(),
                    forward_stats: None,
                }),
            ));
        }
        if sched
            .serving
            .view(ProtoRequestId(1))
            .is_some_and(|v| v.computed >= v.prompt && v.in_flight == 0)
            && sched
                .serving
                .view(ProtoRequestId(2))
                .is_some_and(|v| v.computed >= v.prompt && v.in_flight == 0)
        {
            break;
        }
    }
    assert!(
        sched
            .serving
            .view(ProtoRequestId(1))
            .is_some_and(|v| v.computed >= 4 && v.in_flight == 0)
            && sched
                .serving
                .view(ProtoRequestId(2))
                .is_some_and(|v| v.computed >= 4 && v.in_flight == 0),
        "both requests must reach decoding state with in_flight == 0"
    );

    // Pause further launches and fill arena 0 completely so `room_holds(&step) == false`.
    sched.control.take(hlse_core::serving::ControlInput::Pause);
    let full_arena: Vec<Page> = (0..8u64)
        .map(|i| Page {
            arena: 0,
            offset: i * PAGE,
            bytes: PAGE,
        })
        .collect();
    push_completion(
        &mut pool,
        PoolRequestId(0),
        Completion::Upcall {
            question: 1,
            migrate: false,
            arena: Some(0),
            demands: Vec::new(),
            held: Some(full_arena.clone()),
        },
    );
    sched.step();
    let _ = drain_requests(&mut pool);
    stamped.lock().unwrap().clear();

    // Preempt request 2: its `Request::Release` is flushed to the worker (`stamped`) awaiting
    // stamping and is NOT yet written to the pool ring (`owes_for_group == false`).
    sched.preempt(ProtoRequestId(2));
    sched.perform();
    sched.pair.flush(sched.executor.as_ref());
    assert!(
        stamped
            .lock()
            .unwrap()
            .iter()
            .any(|req| matches!(req, PoolRequest::Release { .. })),
        "preempting request 2 must send Request::Release to worker for stamping"
    );
    assert!(
        sched.pair.has_pending_releases_for_group(GroupId(0)),
        "pair must report pending unstamped release for group 0"
    );
    assert!(
        sched.returning_for_group(0),
        "returning_for_group must remain true while a preempted sibling's Release awaits stamping"
    );

    // Deliver a shortage for the now-alone decoding request 1 at `top = 17` (< 128-token capacity):
    // must defer (`DeferShortage`) rather than end with `FinishReason::CacheCapacity`.
    sched.relieve(ProtoRequestId(1), 0, 17, Default::default(), "shortage");
    assert!(
        sched
            .requests
            .get(&ProtoRequestId(1))
            .is_some_and(|e| e.delivery.cancelled.is_none()),
        "alone decoding request 1 must NOT end with CacheCapacity while sibling Release awaits stamping"
    );
    assert!(
        sched.serving.is_shortage_waiting(ProtoRequestId(1)),
        "request 1 must park in shortage wait until sibling Release completes"
    );

    // Return the stamped `Release` from the worker, answer with `Completion::Done` +
    // `Completion::Freed`, and resume: `ResolveShortageStall` must wake request 1 cleanly.
    sched.control.take(hlse_core::serving::ControlInput::Resume);
    flush_stamped(&mut sched, &stamped);
    let release_ids: Vec<PoolRequestId> = drain_requests(&mut pool)
        .into_iter()
        .filter_map(|(id, req)| matches!(req, PoolRequest::Release { .. }).then_some(id))
        .collect();
    assert!(!release_ids.is_empty());
    for id in release_ids {
        push_completion(&mut pool, id, Completion::Done);
    }
    push_completion(
        &mut pool,
        PoolRequestId(0),
        Completion::Freed { pages: full_arena },
    );
    sched.step();
    assert!(!sched.pair.has_pending_releases_for_group(GroupId(0)));
    assert!(
        !sched.serving.is_shortage_waiting(ProtoRequestId(1)),
        "request 1 must wake out of shortage wait once sibling Release and Freed pages arrive"
    );
}

/// An alone decoding request that already holds >50% of its arena must NOT be terminated with
/// `FinishReason::CacheCapacity` on a stale shortage when free slots can place its incremental
/// `step` (even though free slots alone cannot hold a second full copy of `top`). A genuine
/// capacity overflow past arena reach must still terminate with `FinishReason::CacheCapacity`.
#[test]
fn alone_decoding_request_past_half_arena_survives_stale_shortage_when_step_fits() {
    let (mut sched, mut pool, submitted, _) = make_hybrid_scheduler();
    finish_listing(&mut sched, &mut pool, Vec::new());

    // Prompt of 64 tokens = 4 blocks out of the 8-block (128-token) arena (50%, single prefill
    // chunk): the next decode step (`top = 65`) requires 5 total blocks (> 4 remaining free
    // blocks), so `free_holds(0, 65, false) == false` while incremental `step` needs only 1 block.
    let prompt: Vec<u32> = (1..=64).collect();
    sched.apply(Message::AddRequest(
        uncached_request(1, prompt),
        NonZeroU32::new(16).unwrap(),
        Vec::new(),
    ));
    for _ in 0..32 {
        sched.step();
        for (req_id, req) in drain_requests(&mut pool) {
            match req {
                PoolRequest::Attach { .. } => {
                    push_completion(&mut pool, req_id, Completion::Attached { slot: 0 });
                }
                PoolRequest::Grow { items, .. } => {
                    for (owner, reaches) in items {
                        let through = reaches.iter().map(|&(_, t)| t).max().unwrap_or(0);
                        let blocks: Vec<(u8, u32, Vec<Page>)> = reaches
                            .iter()
                            .flat_map(|&(class, through)| {
                                (0..through).map(move |at| {
                                    (
                                        class,
                                        at,
                                        vec![Page {
                                            arena: u32::from(class),
                                            offset: u64::from(at) * PAGE,
                                            bytes: PAGE,
                                        }],
                                    )
                                })
                            })
                            .collect();
                        push_completion(
                            &mut pool,
                            req_id,
                            Completion::Place {
                                owner,
                                through,
                                blocks,
                            },
                        );
                    }
                }
                _ => {}
            }
        }
        let batches: Vec<_> = std::mem::take(&mut *submitted.lock().unwrap());
        for batch in batches {
            let calls = batch
                .requests
                .iter()
                .map(|&req| {
                    let view = sched.serving.view(req).expect("in-flight request view");
                    let done_prompt = view.computed + view.in_flight >= view.prompt;
                    CallOutput {
                        status: CallStatus::Ok,
                        error_code: None,
                        error_message: None,
                        tokens: if done_prompt { vec![99] } else { Vec::new() },
                        committed: view.in_flight as u32,
                        token_logprobs: Vec::new(),
                        prompt_logprobs: Vec::new(),
                        media_output: None,
                    }
                })
                .collect();
            sched.apply(Message::Output(
                batch,
                Ok(BatchOutput {
                    calls,
                    timing: TimingCounters::default(),
                    forward_stats: None,
                }),
            ));
        }
        if sched
            .serving
            .view(ProtoRequestId(1))
            .is_some_and(|v| v.computed >= v.prompt && v.in_flight == 0)
        {
            break;
        }
    }
    assert!(
        sched
            .serving
            .view(ProtoRequestId(1))
            .is_some_and(|v| v.computed == 64 && v.in_flight == 0)
    );

    // Pause dispatch and report 4 of 8 pages held (4 free pages): full `top = 65` needs 5 pages
    // (`free_holds(0, 65, false) == false`), while incremental `step` needs only 1 page (fits!).
    sched.control.take(hlse_core::serving::ControlInput::Pause);
    let held_4: Vec<Page> = (0..4u64)
        .map(|i| Page {
            arena: 0,
            offset: i * PAGE,
            bytes: PAGE,
        })
        .collect();
    push_completion(
        &mut pool,
        PoolRequestId(0),
        Completion::Upcall {
            question: 1,
            migrate: false,
            arena: Some(0),
            demands: Vec::new(),
            held: Some(held_4),
        },
    );
    sched.step();
    let _ = drain_requests(&mut pool);
    assert!(
        !sched.free_holds(0, 65, false).unwrap(),
        "sanity check: full top=65 needs 5 pages and exceeds the 4 remaining free pages"
    );

    // Stale shortage for `top = 65` must defer, NOT end with `FinishReason::CacheCapacity`.
    sched.relieve(ProtoRequestId(1), 0, 65, Default::default(), "shortage");
    assert!(
        sched
            .requests
            .get(&ProtoRequestId(1))
            .is_some_and(|e| e.delivery.cancelled.is_none()),
        "incremental step fitting in free slots must NOT kill alone decoding request past 50% arena"
    );

    // Genuine overflow past arena reach (`top = 129 > 128`) must still end with `CacheCapacity`.
    sched.relieve(ProtoRequestId(1), 0, 129, Default::default(), "shortage");
    assert!(
        sched.serving.view(ProtoRequestId(1)).is_none(),
        "overflow past 128-token arena reach must still terminate with CacheCapacity"
    );
}

/// Regression for `#928`: on a dual-arena `[kv_rw, kv_ro]` group where `kv_rw` is full, `kv_ro`
/// has ample free slots, `free_pool == 0`, and `kv_ro` is `DonorPinned` (so `expand_arena(kv_rw)`
/// is refused and `below_reach == false`), an `alone` decoding request hitting `Shortage` on
/// `kv_rw` must NOT treat `kv_ro`'s free slots as writable room for `step`. It must immediately
/// end with `FinishReason::CacheCapacity` rather than park forever in `DeferShortage`.
///
/// Conversely, when `kv_ro` is NOT `DonorPinned`, `expand_dual_mutable_for_shortage` starts an
/// `RoToRw` expansion (`below_reach == true`) and the request defers cleanly instead of ending.
#[test]
fn alone_decoding_request_ends_at_capacity_when_dual_rw_full_and_ro_donor_pinned() {
    const SEG_UNITS: u32 = 4;
    let (mut sched, mut pool, out_rx, submitted) =
        make_dual_host_tier_scheduler_capturing(SEG_UNITS);
    finish_listing(&mut sched, &mut pool, Vec::new());

    // 1. Trigger and cancel an `RoToRw` expansion with `donor_pinned: true`, reproducing the live
    //    `outgrow[uncached]` state (`kv_rw` full, `kv_ro` empty but pinned).
    assert!(
        sched.expand_arena(0, PAGE),
        "unpinned kv_ro must allow starting RoToRw expansion on kv_rw"
    );
    let flight_id = out_rx
        .try_iter()
        .find_map(|out| match out {
            crate::scheduler::Output::ExpandArena {
                target: 0,
                donor: 1,
                flight_id,
                ..
            } => Some(flight_id),
            _ => None,
        })
        .expect("RoToRw ExpandArena emitted");
    sched.apply(Message::CancelExpand {
        target: 0,
        flight_id,
        free_units: None,
        donor_pinned: true,
    });
    assert!(
        !sched.below_reach(0),
        "settled DonorPinned cancellation must leave below_reach false"
    );

    // 2. Drive one alone request through prefill so it is decoding (`computed >= prompt`,
    //    `in_flight == 0`) while `kv_rw` (4 pages = 64 tokens) is completely full and `kv_ro`
    //    (8 pages = 128 tokens) is completely empty.
    let prompt: Vec<u32> = (1..=64).collect();
    sched.apply(Message::AddRequest(
        gen_request(1, prompt),
        NonZeroU32::new(64).unwrap(),
        Vec::new(),
    ));
    for _ in 0..16 {
        sched.step();
        for (id, req) in drain_requests(&mut pool) {
            match req {
                PoolRequest::Attach { .. } => {
                    push_completion(&mut pool, id, Completion::Attached { slot: 0 });
                }
                PoolRequest::Grow { items, .. } => {
                    for (owner, reaches) in items {
                        let through = reaches.iter().map(|&(_, t)| t).max().unwrap_or(0);
                        let blocks: Vec<(u8, u32, Vec<Page>)> = reaches
                            .iter()
                            .flat_map(|&(class, through)| {
                                (0..through).map(move |at| {
                                    (
                                        class,
                                        at,
                                        vec![Page {
                                            arena: u32::from(class),
                                            offset: u64::from(at) * PAGE,
                                            bytes: PAGE,
                                        }],
                                    )
                                })
                            })
                            .collect();
                        push_completion(
                            &mut pool,
                            id,
                            Completion::Place {
                                owner,
                                through,
                                blocks,
                            },
                        );
                    }
                }
                _ => {}
            }
        }
        let batches: Vec<_> = std::mem::take(&mut *submitted.lock().unwrap());
        for batch in batches {
            let calls = batch
                .requests
                .iter()
                .map(|&req| {
                    let view = sched.serving.view(req).expect("in-flight request view");
                    let done_prompt = view.computed + view.in_flight >= view.prompt;
                    CallOutput {
                        status: CallStatus::Ok,
                        error_code: None,
                        error_message: None,
                        tokens: if done_prompt { vec![99] } else { Vec::new() },
                        committed: view.in_flight as u32,
                        token_logprobs: Vec::new(),
                        prompt_logprobs: Vec::new(),
                        media_output: None,
                    }
                })
                .collect();
            sched.apply(Message::Output(
                batch,
                Ok(BatchOutput {
                    calls,
                    timing: TimingCounters::default(),
                    forward_stats: None,
                }),
            ));
        }
        if sched
            .serving
            .view(ProtoRequestId(1))
            .is_some_and(|v| v.computed >= v.prompt && v.in_flight == 0)
        {
            break;
        }
    }
    assert!(
        sched
            .serving
            .view(ProtoRequestId(1))
            .is_some_and(|v| v.computed == 64 && v.in_flight == 0)
    );

    // 3. Fill `kv_rw` (arena 0) completely while leaving `kv_ro` (arena 1) completely empty.
    sched.control.take(hlse_core::serving::ControlInput::Pause);
    let held_rw: Vec<Page> = (0..u64::from(SEG_UNITS))
        .map(|i| Page {
            arena: 0,
            offset: i * PAGE,
            bytes: PAGE,
        })
        .collect();
    push_completion(
        &mut pool,
        PoolRequestId(0),
        Completion::Upcall {
            question: 1,
            migrate: false,
            arena: Some(0),
            demands: Vec::new(),
            held: Some(held_rw),
        },
    );
    sched.step();
    let _ = drain_requests(&mut pool);
    let _ = out_rx.try_iter().count();

    // Sanity checks matching live `pytest-og-1` L491:
    // - `kv_rw` (arena 0) is full; `kv_ro` (arena 1) is empty (8 free pages > step = 1 page).
    // - Joint reach (`12 * PAGE` = 192 tokens) still holds `top = 65` (`holds_alone == true`),
    //   so termination MUST happen at the `lent.is_empty() && blocks.is_empty()` branch.
    assert_eq!(sched.allocator.usage(0).0, u64::from(SEG_UNITS) * PAGE);
    assert_eq!(sched.allocator.usage(1).0, 0);
    assert!(!sched.below_reach(0));
    assert!(!sched.returning_for_group(0));
    assert!(
        sched
            .holds_alone(
                0,
                65,
                true,
                crate::scheduler::serving::relief::Extent::Reach
            )
            .unwrap(),
        "joint reach must hold top=65 so relief exercises the no-victim branch"
    );

    // 4. Trigger shortage for `top = 65`: `room_holds(&step)` must inspect arena 0 alone (false)
    //    and end request 1 immediately with `FinishReason::CacheCapacity`.
    sched.relieve(ProtoRequestId(1), 0, 65, Default::default(), "shortage");
    assert!(
        sched.serving.view(ProtoRequestId(1)).is_none(),
        "alone decoding request must end at CacheCapacity when kv_rw is full and kv_ro is DonorPinned"
    );
    assert!(
        !sched.serving.is_shortage_waiting(ProtoRequestId(1)),
        "ended request must not remain parked in shortage_wait"
    );
    let saw_capacity_finish = out_rx.try_iter().any(|out| {
        matches!(
            out,
            crate::scheduler::Output::Events(events)
                if events.iter().any(|(req, ev)| {
                    *req == ProtoRequestId(1)
                        && matches!(
                            ev,
                            proto::request::Event::Finished {
                                reason: proto::request::FinishReason::CacheCapacity,
                                ..
                            }
                        )
                })
        )
    });
    assert!(
        saw_capacity_finish,
        "expected Output::Events with FinishReason::CacheCapacity for request 1"
    );
}

/// Complementary check to `#928`: when `kv_rw` is full and `kv_ro` is empty and NOT `DonorPinned`,
/// `relieve` on an `alone` decoding request starts an `RoToRw` expansion (`below_reach == true`)
/// and defers cleanly instead of ending at `CacheCapacity`.
#[test]
fn alone_decoding_request_defers_and_expands_when_dual_rw_full_and_ro_unpinned() {
    const SEG_UNITS: u32 = 4;
    let (mut sched, mut pool, out_rx, submitted) =
        make_dual_host_tier_scheduler_capturing(SEG_UNITS);
    finish_listing(&mut sched, &mut pool, Vec::new());

    let prompt: Vec<u32> = (1..=64).collect();
    sched.apply(Message::AddRequest(
        gen_request(1, prompt),
        NonZeroU32::new(64).unwrap(),
        Vec::new(),
    ));
    for _ in 0..16 {
        sched.step();
        for (id, req) in drain_requests(&mut pool) {
            match req {
                PoolRequest::Attach { .. } => {
                    push_completion(&mut pool, id, Completion::Attached { slot: 0 });
                }
                PoolRequest::Grow { items, .. } => {
                    for (owner, reaches) in items {
                        let through = reaches.iter().map(|&(_, t)| t).max().unwrap_or(0);
                        let blocks: Vec<(u8, u32, Vec<Page>)> = reaches
                            .iter()
                            .flat_map(|&(class, through)| {
                                (0..through).map(move |at| {
                                    (
                                        class,
                                        at,
                                        vec![Page {
                                            arena: u32::from(class),
                                            offset: u64::from(at) * PAGE,
                                            bytes: PAGE,
                                        }],
                                    )
                                })
                            })
                            .collect();
                        push_completion(
                            &mut pool,
                            id,
                            Completion::Place {
                                owner,
                                through,
                                blocks,
                            },
                        );
                    }
                }
                _ => {}
            }
        }
        let batches: Vec<_> = std::mem::take(&mut *submitted.lock().unwrap());
        for batch in batches {
            let calls = batch
                .requests
                .iter()
                .map(|&req| {
                    let view = sched.serving.view(req).expect("in-flight request view");
                    let done_prompt = view.computed + view.in_flight >= view.prompt;
                    CallOutput {
                        status: CallStatus::Ok,
                        error_code: None,
                        error_message: None,
                        tokens: if done_prompt { vec![99] } else { Vec::new() },
                        committed: view.in_flight as u32,
                        token_logprobs: Vec::new(),
                        prompt_logprobs: Vec::new(),
                        media_output: None,
                    }
                })
                .collect();
            sched.apply(Message::Output(
                batch,
                Ok(BatchOutput {
                    calls,
                    timing: TimingCounters::default(),
                    forward_stats: None,
                }),
            ));
        }
        if sched
            .serving
            .view(ProtoRequestId(1))
            .is_some_and(|v| v.computed >= v.prompt && v.in_flight == 0)
        {
            break;
        }
    }

    // Fill `kv_rw` (arena 0) while `kv_ro` (arena 1) is empty and unpinned.
    sched.control.take(hlse_core::serving::ControlInput::Pause);
    let held_rw: Vec<Page> = (0..u64::from(SEG_UNITS))
        .map(|i| Page {
            arena: 0,
            offset: i * PAGE,
            bytes: PAGE,
        })
        .collect();
    push_completion(
        &mut pool,
        PoolRequestId(0),
        Completion::Upcall {
            question: 1,
            migrate: false,
            arena: Some(0),
            demands: Vec::new(),
            held: Some(held_rw),
        },
    );
    sched.step();
    let _ = drain_requests(&mut pool);
    let _ = out_rx.try_iter().count();

    sched.relieve(ProtoRequestId(1), 0, 65, Default::default(), "shortage");
    assert!(
        sched.serving.is_shortage_waiting(ProtoRequestId(1)),
        "unpinned kv_ro expansion must defer the alone decoding request instead of ending it"
    );
    assert!(
        out_rx.try_iter().any(|out| matches!(
            out,
            crate::scheduler::Output::ExpandArena {
                target: 0,
                donor: 1,
                ..
            }
        )),
        "expected RoToRw ExpandArena emitted for unpinned kv_ro"
    );
}

/// Regression for `#947`/`#960`: `BoundMode::Compact` on `kv_ro` must NOT prematurely answer
/// `Bounded::Held` while a `Release`/`Detach` on a group using `kv_ro` is still pending in `Pair`,
/// nor while a background `offer()` `Request::Store` `Finish` carries an unreturned `after` batch
/// stamp. Once those transient pins complete, `Compact` retries `SetTarget` and reaches target.
#[test]
fn compact_bound_waits_for_pending_releases_and_background_store_retires() {
    use storage::runtime::{GroupId, OwnerId};

    const SEG_UNITS: u32 = 4;
    let part = u64::from(SEG_UNITS) * PAGE;
    let (mut sched, mut pool, _out_rx, _submitted) =
        make_dual_host_tier_scheduler_capturing(SEG_UNITS);
    finish_listing(&mut sched, &mut pool, Vec::new());

    // Populate `kv_ro` (arena 1) across 2 segments so `Compact` tries to shrink it to 1 segment.
    let ro_pages: Vec<Page> = (0..(2 * u64::from(SEG_UNITS)))
        .map(|i| Page {
            arena: 1,
            offset: i * PAGE,
            bytes: PAGE,
        })
        .collect();
    push_completion(
        &mut pool,
        PoolRequestId(0),
        Completion::Upcall {
            question: 1,
            migrate: false,
            arena: Some(1),
            demands: Vec::new(),
            held: Some(ro_pages),
        },
    );
    sched.step();
    let _ = drain_requests(&mut pool);

    // Part A: enqueue an in-flight `Request::Detach` on group 0 before starting `Compact`.
    let owner = OwnerId(77);
    sched.pair.submit(PoolRequest::Detach {
        owner,
        after: vec![(GroupId(0), 0)],
    });
    assert!(sched.pair.has_pending_releases_for_group(GroupId(0)));

    let (bound_tx, bound_rx) = crossbeam_channel::bounded(1);
    sched.apply(Message::Bound(
        1,
        SEG_UNITS,
        None,
        crate::scheduler::BoundMode::Compact,
        bound_tx,
    ));
    sched.step();

    let mut release_id = None;
    let mut saw_target = false;
    for (id, req) in drain_requests(&mut pool) {
        match req {
            PoolRequest::Detach { owner: o, .. } if o == owner => release_id = Some(id),
            PoolRequest::Lease { .. } => push_completion(&mut pool, id, Completion::Done),
            PoolRequest::SetTarget { arena: 1, bytes } if bytes == part => {
                saw_target = true;
                push_completion(&mut pool, id, Completion::Resized { bytes: 2 * part });
            }
            PoolRequest::List => {
                push_completion(&mut pool, id, Completion::Listing { keys: Vec::new() });
            }
            _ => {}
        }
    }
    assert!(saw_target, "Compact must submit initial SetTarget");
    let release_id = release_id.expect("Release submitted to pool");
    sched.step();
    for (id, req) in drain_requests(&mut pool) {
        if matches!(req, PoolRequest::List) {
            push_completion(&mut pool, id, Completion::Listing { keys: Vec::new() });
        }
    }

    // Even if an empty `migrate(&[])` arrives while `Release` is still pending, `Compact` must
    // NOT declare `Bounded::Held`.
    push_completion(
        &mut pool,
        PoolRequestId(0),
        Completion::Upcall {
            question: 2,
            migrate: true,
            arena: Some(1),
            demands: Vec::new(),
            held: None,
        },
    );
    sched.step();
    let _ = drain_requests(&mut pool);
    assert!(
        bound_rx.try_recv().is_err(),
        "BoundMode::Compact must wait for pending group Releases before answering Held"
    );

    // Part B: simulate a background `offer()` `Store` finishing with an unreturned batch stamp
    // (`stamp = 5 > returned = 0`) right as the `Release` completes: `note_bound_deferred_store`
    // must hold `Compact` until batch 5 returns, then retry `SetTarget` and reach `part`.
    sched.groups[0].submitted = 5;
    sched.groups[0].in_flight = 5;
    let bg_key = Key([0xAB; 32]);
    sched.note_bound_deferred_store(&[bg_key], 0, &[(GroupId(0), 5)]);
    push_completion(&mut pool, release_id, Completion::Done);
    sched.step();
    let _ = drain_requests(&mut pool);

    // Still waiting on deferred store stamp 5: an empty `migrate(&[])` must NOT settle `Held`.
    push_completion(
        &mut pool,
        PoolRequestId(0),
        Completion::Upcall {
            question: 3,
            migrate: true,
            arena: Some(1),
            demands: Vec::new(),
            held: None,
        },
    );
    sched.step();
    let _ = drain_requests(&mut pool);
    assert!(
        bound_rx.try_recv().is_err(),
        "BoundMode::Compact must wait for background Store deferred after-stamps before answering Held"
    );

    // Advance group 0's returned stamp to 5: `clear_bound_deferred_retires` immediately retries
    // `SetTarget(1, part)` and `Compact` reaches target cleanly.
    sched.groups[0].in_flight = 0;
    sched.clear_bound_deferred_retires(GroupId(0), 5);
    sched.step();
    let retry_target = drain_requests(&mut pool)
        .into_iter()
        .find_map(|(id, req)| {
            matches!(req, PoolRequest::SetTarget { arena: 1, bytes } if bytes == part).then_some(id)
        })
        .expect("clearing background Store deferred stamp must retry SetTarget on Compact bound");
    push_completion(&mut pool, retry_target, Completion::Resized { bytes: part });
    sched.step();
    assert_eq!(
        bound_rx.try_recv(),
        Ok(crate::scheduler::Bounded::Reached(SEG_UNITS)),
        "Compact bound must reach target once pending Release and deferred Store stamp drain"
    );
}

/// Regression for `#947`/`#949`/`#960`:
/// 1. Cross-thread `[T0..T2]` lost-wakeup race: when `BoundMode::Compact` answers `Bounded::Held`
///    at `T0`, a `handle_release_done` arrives at `T1` (while `donor_pinned` is still `false`),
///    and the operations thread's `CancelExpand { donor_pinned: true }` arrives at `T2`,
///    `cancel_expand` must detect `donor_free_seq > held_seq` and settle with `donor_pinned = false`
///    instead of permanently deadlocking `kv_rw` behind `ExpandRule::DonorPinned`.
/// 2. When `donor_pinned(ro)` genuinely latches after `Bounded::Held`, below-bound `Completion::Freed`
///    pages on `ro` must NOT clear `donor_pinned(ro)` (no LRU spin), whereas a freed `ro` page
///    strictly past the held bound MUST clear `donor_pinned(ro)` and unlock expansion.
#[test]
fn cancel_expand_clears_stale_donor_pinned_after_post_held_release_and_wakes_on_tail_free() {
    use storage::runtime::OwnerId;

    const SEG_UNITS: u32 = 4;
    let part = u64::from(SEG_UNITS) * PAGE;
    let (mut sched, mut pool, out_rx, _submitted) =
        make_dual_host_tier_scheduler_capturing(SEG_UNITS);
    finish_listing(&mut sched, &mut pool, Vec::new());

    let ro_pages: Vec<Page> = (0..(2 * u64::from(SEG_UNITS)))
        .map(|i| Page {
            arena: 1,
            offset: i * PAGE,
            bytes: PAGE,
        })
        .collect();
    push_completion(
        &mut pool,
        PoolRequestId(0),
        Completion::Upcall {
            question: 1,
            migrate: false,
            arena: Some(1),
            demands: Vec::new(),
            held: Some(ro_pages),
        },
    );
    sched.step();
    let _ = drain_requests(&mut pool);
    let _ = out_rx.try_iter().count();

    // Helper: run `BoundMode::Compact` on arena 1 to `SEG_UNITS` until `Bounded::Held` (`T0`).
    let drive_compact_held =
        |sched: &mut crate::scheduler::Scheduler, pool: &mut _, question: u64| {
            let (tx, rx) = crossbeam_channel::bounded(1);
            sched.apply(Message::Bound(
                1,
                SEG_UNITS,
                None,
                crate::scheduler::BoundMode::Compact,
                tx,
            ));
            sched.step();
            for (id, req) in drain_requests(pool) {
                match req {
                    PoolRequest::Lease { .. } => push_completion(pool, id, Completion::Done),
                    PoolRequest::SetTarget { arena: 1, .. } => {
                        push_completion(pool, id, Completion::Resized { bytes: 2 * part });
                    }
                    PoolRequest::List => {
                        push_completion(pool, id, Completion::Listing { keys: Vec::new() });
                    }
                    _ => {}
                }
            }
            sched.step();
            for (id, req) in drain_requests(pool) {
                if matches!(req, PoolRequest::List) {
                    push_completion(pool, id, Completion::Listing { keys: Vec::new() });
                }
            }
            sched.step();
            let _ = drain_requests(pool);
            push_completion(
                pool,
                PoolRequestId(0),
                Completion::Upcall {
                    question,
                    migrate: true,
                    arena: Some(1),
                    demands: Vec::new(),
                    held: None,
                },
            );
            sched.step();
            assert!(
                matches!(rx.try_recv(), Ok(crate::scheduler::Bounded::Held { .. })),
                "expected Compact bound to answer Held at T0"
            );
        };

    // --- Case 1: `[T0..T2]` race — `handle_release_done` arrives between `T0` and `T2` ---
    assert!(sched.expand_arena(0, PAGE));
    let flight1 = out_rx
        .try_iter()
        .find_map(|out| match out {
            crate::scheduler::Output::ExpandArena {
                target: 0,
                donor: 1,
                flight_id,
                ..
            } => Some(flight_id),
            _ => None,
        })
        .expect("flight 1 emitted");
    drive_compact_held(&mut sched, &mut pool, 2);

    // T1: an owner that dropped a shared `kv_ro` block to zero holders finishes `Release`/`Detach`
    // on the scheduler before `CancelExpand` arrives from the operations thread.
    sched.arenas.ro_releasing_owners.insert(OwnerId(10), 0);
    sched.handle_release_done(&[OwnerId(10)]);

    // T2: stale `CancelExpand { donor_pinned: true }` arrives — must NOT latch `donor_pinned(1)`.
    sched.apply(Message::CancelExpand {
        target: 0,
        flight_id: flight1,
        free_units: None,
        donor_pinned: true,
    });
    sched.step();
    assert!(
        !sched.arenas.expand.donor_pinned(1),
        "post-Held handle_release_done must prevent stale CancelExpand from latching donor_pinned"
    );

    // --- Case 2: genuine `donor_pinned(1)` ignores below-bound frees and wakes on past-bound free ---
    // Return the carrier batch launched by Case 1's Compact probe so Case 2's initial `SetTarget`
    // does not snapshot an unrelated unreturned mock batch in `compact_retiring_until`.
    sched.groups[0].in_flight = 0;
    assert!(
        sched.expand_arena(0, PAGE),
        "cleared stale donor_pinned must allow immediate RoToRw retry"
    );
    let flight2 = out_rx
        .try_iter()
        .find_map(|out| match out {
            crate::scheduler::Output::ExpandArena {
                target: 0,
                donor: 1,
                flight_id,
                ..
            } => Some(flight_id),
            _ => None,
        })
        .expect("flight 2 emitted");
    drive_compact_held(&mut sched, &mut pool, 3);
    sched.apply(Message::CancelExpand {
        target: 0,
        flight_id: flight2,
        free_units: None,
        donor_pinned: true,
    });
    sched.step();
    assert!(
        sched.arenas.expand.donor_pinned(1),
        "without intervening DonorFreed, CancelExpand must latch donor_pinned(1)"
    );

    // Below-bound free on `ro` (`offset = 0 < part`) must NOT clear `donor_pinned(1)`.
    sched.handle_freed(&[Page {
        arena: 1,
        offset: 0,
        bytes: PAGE,
    }]);
    assert!(
        sched.arenas.expand.donor_pinned(1),
        "below-bound LRU free on kv_ro must not spuriously clear donor_pinned"
    );

    // Past-bound free on `ro` (`offset = part >= held bound`) MUST clear `donor_pinned(1)`.
    sched.handle_freed(&[Page {
        arena: 1,
        offset: part,
        bytes: PAGE,
    }]);
    assert!(
        !sched.arenas.expand.donor_pinned(1),
        "past-bound tail free on kv_ro must clear donor_pinned and unlock expansion"
    );
    assert!(
        sched.expand_arena(0, PAGE),
        "unpinned kv_ro must allow RoToRw expansion after past-bound tail free"
    );
}

/// Regression for the `Bounded::Reached -> withdraw_for_migration(Ok(None)) -> CancelExpand`
/// `donor_pinned` deadlock: when `BoundMode::Compact` on `kv_ro` answers `Bounded::Reached` and
/// the operations thread subsequently observes a transient server-side hold in
/// `withdraw_for_migration` and sends `CancelExpand { donor_pinned: true }`, preserving
/// `compact_held[ro]` across `Bounded::Reached` until flight settlement ensures:
/// 1. an intervening `Completion::Returned` (T0..T2 race) prevents stale `donor_pinned(ro)`
///    latching;
/// 2. if `donor_pinned(ro)` genuinely latches, a later past-bound `Completion::Freed` clears it
///    while below-bound LRU frees do not;
/// 3. a successful `RoToRw` `Completion::Resized` clears `compact_held[ro]`.
#[test]
fn compact_reached_preserves_donor_watermark_across_withdraw_failure_and_t0_t2_race() {
    use storage::runtime::OwnerId;

    const SEG_UNITS: u32 = 4;
    let part = u64::from(SEG_UNITS) * PAGE;
    let (mut sched, mut pool, out_rx, _submitted) =
        make_dual_host_tier_scheduler_capturing(SEG_UNITS);
    finish_listing(&mut sched, &mut pool, Vec::new());
    let _ = drain_requests(&mut pool);
    let _ = out_rx.try_iter().count();

    let drive_compact_reached = |sched: &mut crate::scheduler::Scheduler, pool: &mut _| {
        let (tx, rx) = crossbeam_channel::bounded(1);
        sched.apply(Message::Bound(
            1,
            SEG_UNITS,
            None,
            crate::scheduler::BoundMode::Compact,
            tx,
        ));
        sched.step();
        for (id, req) in drain_requests(pool) {
            match req {
                PoolRequest::Lease { .. } => push_completion(pool, id, Completion::Done),
                PoolRequest::SetTarget { arena: 1, .. } => {
                    push_completion(pool, id, Completion::Resized { bytes: part });
                }
                PoolRequest::List => {
                    push_completion(pool, id, Completion::Listing { keys: Vec::new() });
                }
                _ => {}
            }
        }
        sched.step();
        let _ = drain_requests(pool);
        assert_eq!(
            rx.try_recv(),
            Ok(crate::scheduler::Bounded::Reached(SEG_UNITS)),
            "expected Compact bound to answer Reached(SEG_UNITS)"
        );
    };

    // --- Case 1: T0..T2 race after `Bounded::Reached` ---
    assert!(sched.expand_arena(0, PAGE));
    let flight1 = out_rx
        .try_iter()
        .find_map(|out| match out {
            crate::scheduler::Output::ExpandArena {
                target: 0,
                donor: 1,
                flight_id,
                ..
            } => Some(flight_id),
            _ => None,
        })
        .expect("flight 1 emitted");
    drive_compact_reached(&mut sched, &mut pool);
    assert!(
        sched.arenas.compact_held.contains_key(&1),
        "Bounded::Reached on Compact bound must preserve compact_held[ro] until flight settles"
    );

    // T1: P/D standing lend returns while operations thread is restoring `kv_ro` after a failed
    // `withdraw_for_migration`.
    push_completion(
        &mut pool,
        PoolRequestId(0),
        Completion::Returned { owner: OwnerId(99) },
    );
    sched.step();
    let _ = drain_requests(&mut pool);

    // T2: stale `CancelExpand { donor_pinned: true }` arrives — must NOT latch `donor_pinned(1)`.
    sched.apply(Message::CancelExpand {
        target: 0,
        flight_id: flight1,
        free_units: None,
        donor_pinned: true,
    });
    sched.step();
    assert!(
        !sched.arenas.expand.donor_pinned(1),
        "Completion::Returned between Bounded::Reached and CancelExpand must prevent donor_pinned"
    );
    assert!(!sched.arenas.compact_held.contains_key(&1));

    // --- Case 2: genuine `donor_pinned(1)` after `Bounded::Reached` wakes on past-bound free ---
    // Restore `kv_ro` to `2 * part` (as `dual_arena.rs` does before `CancelExpand`) and retry.
    let (restore_tx, restore_rx) = crossbeam_channel::bounded(1);
    sched.apply(Message::Resize(1, 2 * SEG_UNITS, restore_tx));
    sched.step();
    for (id, req) in drain_requests(&mut pool) {
        match req {
            PoolRequest::Lease { .. } => push_completion(&mut pool, id, Completion::Done),
            PoolRequest::SetTarget { arena: 1, .. } => {
                push_completion(&mut pool, id, Completion::Resized { bytes: 2 * part });
            }
            _ => {}
        }
    }
    sched.step();
    assert_eq!(restore_rx.try_recv(), Ok(2 * SEG_UNITS));

    assert!(sched.expand_arena(0, PAGE));
    let flight2 = out_rx
        .try_iter()
        .find_map(|out| match out {
            crate::scheduler::Output::ExpandArena {
                target: 0,
                donor: 1,
                flight_id,
                ..
            } => Some(flight_id),
            _ => None,
        })
        .expect("flight 2 emitted");
    drive_compact_reached(&mut sched, &mut pool);
    sched.apply(Message::CancelExpand {
        target: 0,
        flight_id: flight2,
        free_units: None,
        donor_pinned: true,
    });
    sched.step();
    assert!(
        sched.arenas.expand.donor_pinned(1),
        "without intervening DonorFreed, CancelExpand after Bounded::Reached must latch donor_pinned(1)"
    );

    // Below-bound free on `kv_ro` must NOT clear `donor_pinned(1)`.
    sched.handle_freed(&[Page {
        arena: 1,
        offset: 0,
        bytes: PAGE,
    }]);
    assert!(sched.arenas.expand.donor_pinned(1));

    // Past-bound free on `kv_ro` MUST clear `donor_pinned(1)` using the preserved watermark.
    sched.handle_freed(&[Page {
        arena: 1,
        offset: part,
        bytes: PAGE,
    }]);
    assert!(
        !sched.arenas.expand.donor_pinned(1),
        "past-bound tail free must clear donor_pinned latched after Bounded::Reached"
    );

    // --- Case 3: successful `RoToRw` `Completion::Resized` clears `compact_held[ro]` ---
    assert!(sched.expand_arena(0, PAGE));
    let _ = out_rx.try_iter().count();
    drive_compact_reached(&mut sched, &mut pool);
    assert!(sched.arenas.compact_held.contains_key(&1));
    let (grow_tx, grow_rx) = crossbeam_channel::bounded(1);
    sched.apply(Message::ExpandResize(0, 2 * SEG_UNITS, grow_tx));
    sched.step();
    for (id, req) in drain_requests(&mut pool) {
        match req {
            PoolRequest::Lease { .. } => push_completion(&mut pool, id, Completion::Done),
            PoolRequest::SetTarget { arena: 0, .. } => {
                push_completion(&mut pool, id, Completion::Resized { bytes: 2 * part });
            }
            _ => {}
        }
    }
    sched.step();
    assert_eq!(grow_rx.try_recv(), Ok(Some(2 * SEG_UNITS)));
    assert!(
        !sched.arenas.compact_held.contains_key(&1),
        "settling RoToRw flight via Completion::Resized must clear compact_held[ro]"
    );
}

/// Regression for `#947`/`#949`: when `kv_rw` is full and `kv_ro` is temporarily `DonorPinned`
/// while an in-flight `Request::Store` copy is actively reading `kv_ro` (unshared and above its
/// 1-segment floor), an `alone` request hitting `Shortage` on `kv_rw` whose context fits in the
/// dual arena's reach must defer cleanly rather than being refused with `Cause::Size` or
/// `CacheCapacity`, and once the `Store` finishes `kv_ro` must unpin and allow `RoToRw` expansion.
#[test]
fn alone_shortage_defers_while_unshared_ro_store_copy_drains() {
    use storage::runtime::GroupId;

    const SEG_UNITS: u32 = 4;
    let (mut sched, mut pool, out_rx, submitted) =
        make_dual_host_tier_scheduler_capturing(SEG_UNITS);
    finish_listing(&mut sched, &mut pool, Vec::new());

    // Mark `kv_ro` (arena 1) `DonorPinned` so `below_reach(0)` is `false`.
    assert!(sched.expand_arena(0, PAGE));
    let flight_id = out_rx
        .try_iter()
        .find_map(|out| match out {
            crate::scheduler::Output::ExpandArena {
                target: 0,
                donor: 1,
                flight_id,
                ..
            } => Some(flight_id),
            _ => None,
        })
        .expect("RoToRw flight emitted");
    sched.apply(Message::CancelExpand {
        target: 0,
        flight_id,
        free_units: None,
        donor_pinned: true,
    });
    sched.step();
    assert!(sched.arenas.expand.donor_pinned(1));

    // Fill `kv_rw` (arena 0) and record an active background `Store` copy reading `kv_ro`
    // (class 0 on group 0), then admit an alone prompt (`64` tokens, fitting in joint reach `192`
    // tokens) and answer its `Grow` with `Cause::Shortage` through the real pool path.
    let held_rw: Vec<Page> = (0..u64::from(SEG_UNITS))
        .map(|i| Page {
            arena: 0,
            offset: i * PAGE,
            bytes: PAGE,
        })
        .collect();
    push_completion(
        &mut pool,
        PoolRequestId(0),
        Completion::Upcall {
            question: 1,
            migrate: false,
            arena: Some(0),
            demands: Vec::new(),
            held: Some(held_rw),
        },
    );
    sched.step();
    let _ = drain_requests(&mut pool);

    let store_key = Key([0xCC; 32]);
    sched
        .tier
        .store_copies
        .insert(99, (GroupId(0), 0, vec![store_key]));

    let prompt: Vec<u32> = (1..=64).collect();
    sched.apply(Message::AddRequest(
        gen_request(1, prompt),
        NonZeroU32::new(64).unwrap(),
        Vec::new(),
    ));
    sched.step();
    let mut saw_grow = false;
    for _ in 0..4 {
        for (id, req) in drain_requests(&mut pool) {
            match req {
                PoolRequest::Attach { .. } => {
                    push_completion(&mut pool, id, Completion::Attached { slot: 0 });
                }
                PoolRequest::Grow { .. } => {
                    saw_grow = true;
                    push_completion(
                        &mut pool,
                        id,
                        Completion::Shortage {
                            owner: None,
                            rollback_pages: Vec::new(),
                        },
                    );
                }
                _ => {}
            }
        }
        sched.step();
        if saw_grow {
            break;
        }
    }
    assert!(
        saw_grow,
        "admitted alone prompt must submit PoolRequest::Grow"
    );
    let _ = std::mem::take(&mut *submitted.lock().unwrap());
    let _ = out_rx.try_iter().count();

    assert!(
        sched.serving.view(ProtoRequestId(1)).is_some(),
        "alone prompt fitting dual reach must NOT be refused with Size while kv_ro Store drains"
    );
    assert!(
        sched.serving.is_shortage_waiting(ProtoRequestId(1)),
        "alone prompt must defer cleanly while transient kv_ro Store copy drains"
    );

    // Regression for `#981` (`stall-01-tp8` `DeferShortage <-> ResolveShortageStall` spin):
    // `group_room_pending(0)` must include `dual_donor_releasing_for_group(0)` so subsequent ticks
    // keep the deferred request cleanly parked with ZERO `Allocate`/`Grow` spin while the `Store`
    // copy drains.
    assert!(
        sched.group_room_pending(0),
        "group_room_pending must be true while dual_donor_releasing_for_group defers alone shortage"
    );
    let _ = drain_requests(&mut pool);
    for _ in 0..5 {
        sched.step();
        assert!(
            sched.serving.is_shortage_waiting(ProtoRequestId(1)),
            "ResolveShortageStall must NOT wake alone request while dual_donor_releasing_for_group is true"
        );
        let reqs = drain_requests(&mut pool);
        assert!(
            !reqs
                .iter()
                .any(|(_, req)| matches!(req, PoolRequest::Grow { .. })),
            "shortage-parked alone request must not spin Grow/Allocate while kv_ro Store drains: {reqs:?}"
        );
    }

    // Completing the Store copy clears `donor_pinned(1)`, wakes `DeferShortage`, and launches
    // `RoToRw` expansion automatically.
    sched.tier.store_copies.remove(&99);
    sched.note_copy_released_class(Some(0), 0);
    assert!(
        !sched.arenas.expand.donor_pinned(1),
        "finishing Store copy on kv_ro must clear donor_pinned(1)"
    );
    assert!(
        !sched.dual_donor_releasing_for_group(0),
        "dual_donor_releasing_for_group must clear once kv_ro Store copy finishes"
    );
    assert!(
        !sched.serving.is_shortage_waiting(ProtoRequestId(1)),
        "finishing kv_ro Store copy must deterministically wake DeferShortage"
    );
    assert!(
        sched.arenas.is_expanding(0),
        "clearing donor_pinned(1) after Store finish must automatically start RoToRw expansion"
    );
    assert!(
        out_rx.try_iter().any(|out| matches!(
            out,
            crate::scheduler::Output::ExpandArena {
                target: 0,
                donor: 1,
                ..
            }
        )),
        "automatic wake after Store finish must emit Output::ExpandArena(kv_ro -> kv_rw)"
    );
}

/// Regression for 1P1D prefill-node `Cause::Size` refusals when `kv_ro` is transiently
/// `DonorPinned` by an in-flight same-epoch P/D standing handoff lend (`drain = false`):
/// 1. A cross-epoch `drain = true` standing lend or a lend on another worker group must NOT
///    cause `dual_donor_releasing_for_group(0)` to return `true`.
/// 2. A same-epoch P/D standing lend on group 0 (`drain = false, home = 0`) MUST defer an alone
///    prefill request hitting `Shortage` on `kv_rw` with zero `Grow` spin until
///    `Completion::Returned` arrives, which clears `donor_pinned(1)`, wakes `DeferShortage`, and
///    automatically launches `Output::ExpandArena(kv_ro -> kv_rw)`.
#[test]
fn alone_shortage_defers_while_unshared_ro_handoff_standing_lend_drains() {
    use storage::runtime::OwnerId;

    const SEG_UNITS: u32 = 4;
    let (mut sched, mut pool, out_rx, submitted) =
        make_dual_host_tier_scheduler_capturing(SEG_UNITS);
    finish_listing(&mut sched, &mut pool, Vec::new());

    // Mark `kv_ro` (arena 1) `DonorPinned` so `below_reach(0)` is `false`.
    assert!(sched.expand_arena(0, PAGE));
    let flight_id = out_rx
        .try_iter()
        .find_map(|out| match out {
            crate::scheduler::Output::ExpandArena {
                target: 0,
                donor: 1,
                flight_id,
                ..
            } => Some(flight_id),
            _ => None,
        })
        .expect("RoToRw flight emitted");
    sched.apply(Message::CancelExpand {
        target: 0,
        flight_id,
        free_units: None,
        donor_pinned: true,
    });
    sched.step();
    assert!(sched.arenas.expand.donor_pinned(1));

    // A cross-epoch `drain = true` lend or a lend on another group must NOT keep group 0 deferred.
    let drain_owner = OwnerId(700);
    let other_group_owner = OwnerId(701);
    sched.handoff.standing.insert(
        drain_owner,
        crate::scheduler::handoff::StandingLend {
            request: ProtoRequestId(700),
            home: 0,
            drain: true,
            detaching: false,
        },
    );
    sched.handoff.standing.insert(
        other_group_owner,
        crate::scheduler::handoff::StandingLend {
            request: ProtoRequestId(701),
            home: 1,
            drain: false,
            detaching: false,
        },
    );
    assert!(
        !sched.dual_donor_releasing_for_group(0),
        "drain lends and other-group lends must not mark group 0 dual donor as transiently releasing"
    );
    sched.handoff.standing.remove(&drain_owner);
    sched.handoff.standing.remove(&other_group_owner);

    // Fill `kv_rw` (arena 0) and record an active same-epoch P/D standing handoff lend on group 0.
    let held_rw: Vec<Page> = (0..u64::from(SEG_UNITS))
        .map(|i| Page {
            arena: 0,
            offset: i * PAGE,
            bytes: PAGE,
        })
        .collect();
    push_completion(
        &mut pool,
        PoolRequestId(0),
        Completion::Upcall {
            question: 1,
            migrate: false,
            arena: Some(0),
            demands: Vec::new(),
            held: Some(held_rw),
        },
    );
    sched.step();
    let _ = drain_requests(&mut pool);

    let handoff_owner = OwnerId(702);
    sched.handoff.standing.insert(
        handoff_owner,
        crate::scheduler::handoff::StandingLend {
            request: ProtoRequestId(702),
            home: 0,
            drain: false,
            detaching: false,
        },
    );

    let prompt: Vec<u32> = (1..=64).collect();
    sched.apply(Message::AddRequest(
        gen_request(1, prompt),
        NonZeroU32::new(64).unwrap(),
        Vec::new(),
    ));
    sched.step();
    let mut saw_grow = false;
    for _ in 0..4 {
        for (id, req) in drain_requests(&mut pool) {
            match req {
                PoolRequest::Attach { .. } => {
                    push_completion(&mut pool, id, Completion::Attached { slot: 0 });
                }
                PoolRequest::Grow { .. } => {
                    saw_grow = true;
                    push_completion(
                        &mut pool,
                        id,
                        Completion::Shortage {
                            owner: None,
                            rollback_pages: Vec::new(),
                        },
                    );
                }
                _ => {}
            }
        }
        sched.step();
        if saw_grow {
            break;
        }
    }
    assert!(
        saw_grow,
        "admitted alone prompt must submit PoolRequest::Grow"
    );
    let _ = std::mem::take(&mut *submitted.lock().unwrap());
    let _ = out_rx.try_iter().count();

    assert!(
        sched.serving.view(ProtoRequestId(1)).is_some(),
        "alone prompt fitting dual reach must NOT be refused with Size while P/D standing lend drains"
    );
    assert!(
        sched.serving.is_shortage_waiting(ProtoRequestId(1)),
        "alone prompt must defer cleanly while same-epoch P/D standing lend holds kv_ro"
    );
    assert!(sched.group_room_pending(0));

    let _ = drain_requests(&mut pool);
    for _ in 0..5 {
        sched.step();
        assert!(sched.serving.is_shortage_waiting(ProtoRequestId(1)));
        let reqs = drain_requests(&mut pool);
        assert!(
            !reqs
                .iter()
                .any(|(_, req)| matches!(req, PoolRequest::Grow { .. })),
            "shortage-parked alone request must not spin Grow while P/D standing lend drains: {reqs:?}"
        );
    }

    // Returning the P/D standing lend (`Completion::Returned`) clears `donor_pinned(1)`, wakes
    // `DeferShortage`, and automatically starts `RoToRw` expansion.
    push_completion(
        &mut pool,
        PoolRequestId(0),
        Completion::Returned {
            owner: handoff_owner,
        },
    );
    sched.step();
    assert!(!sched.arenas.expand.donor_pinned(1));
    assert!(!sched.dual_donor_releasing_for_group(0));
    assert!(!sched.serving.is_shortage_waiting(ProtoRequestId(1)));
    assert!(sched.arenas.is_expanding(0));
    assert!(
        out_rx.try_iter().any(|out| matches!(
            out,
            crate::scheduler::Output::ExpandArena {
                target: 0,
                donor: 1,
                ..
            }
        )),
        "automatic wake after standing lend return must emit Output::ExpandArena(kv_ro -> kv_rw)"
    );
}

/// Regression for `#982`: when a remote cross-host P/D `StandingLend` (`BufferPool::borrows`)
/// pins `kv_ro`'s tail with zero local pages past the bound (`allocator.census_past == 0`),
/// `CancelExpand { donor_pinned: true }` must keep `donor_pinned(ro) == true` even when unrelated
/// local requests finish `handle_release_done` or steady-state `Commit`s drain `blocks.publishes`,
/// unlocking ONLY once a real `LendReturned` (`Completion::Returned`) or past-bound free arrives.
#[test]
fn remote_standing_lend_with_zero_local_census_keeps_donor_pinned_until_lend_returned() {
    use storage::runtime::OwnerId;

    const SEG_UNITS: u32 = 4;
    let part = u64::from(SEG_UNITS) * PAGE;
    let (mut sched, mut pool, out_rx, _submitted) =
        make_dual_host_tier_scheduler_capturing(SEG_UNITS);
    finish_listing(&mut sched, &mut pool, Vec::new());

    // Local allocator knows zero pages past `part` in `kv_ro` (arena 1), matching a remote P/D
    // `StandingLend` pinning `kv_ro`'s tail in `BufferPool::borrows`.
    assert_eq!(sched.allocator.census_past(1, part).0, 0);

    assert!(sched.expand_arena(0, PAGE));
    let flight_id = out_rx
        .try_iter()
        .find_map(|out| match out {
            crate::scheduler::Output::ExpandArena {
                target: 0,
                donor: 1,
                flight_id,
                ..
            } => Some(flight_id),
            _ => None,
        })
        .expect("RoToRw flight emitted");

    // Drive `BoundMode::Compact` on `kv_ro` (arena 1) to `Bounded::Held` (`T0`) while `BufferPool`
    // keeps `2 * part` mapped because of the remote `StandingLend`.
    let (tx, rx) = crossbeam_channel::bounded(1);
    sched.apply(Message::Bound(
        1,
        SEG_UNITS,
        None,
        crate::scheduler::BoundMode::Compact,
        tx,
    ));
    sched.step();
    for (id, req) in drain_requests(&mut pool) {
        match req {
            PoolRequest::Lease { .. } => push_completion(&mut pool, id, Completion::Done),
            PoolRequest::SetTarget { arena: 1, .. } => {
                push_completion(&mut pool, id, Completion::Resized { bytes: 2 * part });
            }
            PoolRequest::List => {
                push_completion(&mut pool, id, Completion::Listing { keys: Vec::new() });
            }
            _ => {}
        }
    }
    sched.step();
    for (id, req) in drain_requests(&mut pool) {
        match req {
            PoolRequest::List => {
                push_completion(&mut pool, id, Completion::Listing { keys: Vec::new() });
            }
            PoolRequest::SetTarget { arena: 1, .. } => {
                push_completion(&mut pool, id, Completion::Resized { bytes: 2 * part });
            }
            _ => {}
        }
    }
    // Simulate BufferPool's `Compact` answering `Held` while `census_past == 0`: since `reach_bytes`
    // is 0 locally, put a `compact_held` record via `answer_held` directly (same as a non-zero
    // remote borrow reported by BufferPool while local `census_past` drops to 0 before `T2`).
    let bound = sched
        .arenas
        .bounds
        .pop()
        .unwrap_or_else(|| panic!("expected active Compact bound before answer_held"));
    sched.sync_expand_bound(1);
    sched.answer_held(bound, &std::collections::HashMap::new());
    sched.step();
    for (id, req) in drain_requests(&mut pool) {
        if matches!(req, PoolRequest::SetTarget { arena: 1, .. }) {
            push_completion(&mut pool, id, Completion::Resized { bytes: 2 * part });
        }
    }
    sched.step();
    let _ = drain_requests(&mut pool);
    assert!(!sched.resizing(1));
    assert!(matches!(
        rx.try_recv(),
        Ok(crate::scheduler::Bounded::Held { .. })
    ));

    // Between T0 and T2: an unrelated local request finishes `handle_release_done` (NOT in
    // `ro_releasing_owners`) and a steady-state `Commit` drains `blocks.publishes`. Neither may
    // advance `donor_free_seq(1)` or clear `donor_pinned(1)`.
    sched.handle_release_done(&[OwnerId(999)]);
    sched.note_publish_drained();

    sched.apply(Message::CancelExpand {
        target: 0,
        flight_id,
        free_units: None,
        donor_pinned: true,
    });
    sched.step();
    assert!(
        sched.arenas.expand.donor_pinned(1),
        "remote StandingLend with local census_past == 0 must keep kv_ro DonorPinned across \
         unrelated local releases and commits"
    );

    // Even after `donor_pinned(1)` is latched, unrelated local releases and commits must NOT
    // spuriously unlock `kv_ro`.
    sched.handle_release_done(&[OwnerId(1000)]);
    sched.note_publish_drained();
    assert!(
        sched.arenas.expand.donor_pinned(1),
        "unrelated local release/commit must not clear DonorPinned held by remote StandingLend"
    );

    // Once the remote `StandingLend` actually returns (`Completion::Returned` -> `LendReturned`),
    // `kv_ro` must unpin immediately and allow `RoToRw` expansion.
    push_completion(
        &mut pool,
        PoolRequestId(0),
        Completion::Returned {
            owner: OwnerId(500),
        },
    );
    sched.step();
    assert!(
        !sched.arenas.expand.donor_pinned(1),
        "Completion::Returned (LendReturned) must clear DonorPinned on kv_ro"
    );
    assert!(
        sched.expand_arena(0, PAGE),
        "unpinned kv_ro must allow RoToRw expansion once remote StandingLend returns"
    );
}

/// Regression for `#1018` (`stall-03-tp8`): when a dual-arena `hold_shrink` (`bound.reply == None`)
/// blocks `DualExpandPolicy` with `ExpandRule::Bounded` while `free_pool > 0` and a request holding
/// committed positions (`n > 0`) shares its group with a preempted sibling (`live[0] > 1` ->
/// `ResolveShortageStall` `shared == true`), a shortage on `kv_rw` MUST:
///   1. see `bounded(0) == true` and `group_room_pending(0) == true`,
///   2. stay cleanly parked in `shortage_wait` across repeated ticks with ZERO `Request::Grow`
///      spin, and
///   3. wake deterministically via `wake_shortage_after_bound_end` once `hold_shrink` clears,
///      unblocking `DualExpandPolicy` and resuming scheduling.
#[test]
fn dual_hold_shrink_with_preempted_sibling_parks_shortage_without_spin_and_wakes_on_clear() {
    const SEG_UNITS: u32 = 4;
    let (mut sched, mut pool, out_rx, submitted, stamped) =
        make_dual_host_tier_scheduler_stamped(SEG_UNITS);
    finish_listing(&mut sched, &mut pool, Vec::new());

    // Admit two 16-token uncached requests on group 0 (1 page each; 2-page non-overlapping slices
    // `0..2` and `2..4`) and drive both through prefill to exact block boundary `computed == 16,
    // in_flight == 0` so the next decode step (`top == 17`) crosses a block boundary and requires
    // a new page (`room_holds(&step) == false` once `kv_rw` is full).
    sched.apply(Message::AddRequest(
        uncached_request(1, (1..=16).collect()),
        NonZeroU32::new(64).unwrap(),
        Vec::new(),
    ));
    sched.apply(Message::AddRequest(
        uncached_request(2, (101..=116).collect()),
        NonZeroU32::new(64).unwrap(),
        Vec::new(),
    ));
    let mut next_slot = 0u32;
    let mut pipelined_grow = None;
    for _ in 0..8 {
        sched.step();
        let batches: Vec<_> = std::mem::take(&mut *submitted.lock().unwrap());
        let reqs = drain_requests(&mut pool);
        if !batches.is_empty() {
            // Pause and capture the `queue_depth = 2` pipelined `Grow(17)` so we can settle it
            // with per-owner `Shortage` back to `in_flight == 0` right after committing prefill.
            sched.control.take(hlse_core::serving::ControlInput::Pause);
            for (id, req) in reqs {
                if let PoolRequest::Grow { items, .. } = req {
                    let owners: Vec<_> = items.into_iter().map(|(owner, _)| owner).collect();
                    pipelined_grow = Some((id, owners));
                }
            }
            for batch in batches {
                let calls = batch
                    .requests
                    .iter()
                    .map(|&req| {
                        let view = sched.serving.view(req).expect("in-flight request view");
                        CallOutput {
                            status: CallStatus::Ok,
                            error_code: None,
                            error_message: None,
                            tokens: vec![99],
                            committed: view.prompt as u32,
                            token_logprobs: Vec::new(),
                            prompt_logprobs: Vec::new(),
                            media_output: None,
                        }
                    })
                    .collect();
                sched.apply(Message::Output(
                    batch,
                    Ok(BatchOutput {
                        calls,
                        timing: TimingCounters::default(),
                        forward_stats: None,
                    }),
                ));
            }
            break;
        }
        for (id, req) in reqs {
            match req {
                PoolRequest::Attach { .. } => {
                    let slot = next_slot;
                    next_slot += 1;
                    push_completion(&mut pool, id, Completion::Attached { slot });
                }
                PoolRequest::Grow { items, .. } => {
                    for (owner, reaches) in items {
                        let base = owner.0.saturating_sub(1) * 2;
                        let through = reaches.iter().map(|&(_, t)| t).max().unwrap_or(0);
                        let mut blocks: Vec<(u8, u32, Vec<Page>)> = Vec::new();
                        for &(class, reach) in &reaches {
                            for at in 0..reach.div_ceil(16) {
                                blocks.push((
                                    class,
                                    at,
                                    vec![Page {
                                        arena: u32::from(class),
                                        offset: (base + u64::from(at)) * PAGE,
                                        bytes: PAGE,
                                    }],
                                ));
                            }
                        }
                        push_completion(
                            &mut pool,
                            id,
                            Completion::Place {
                                owner,
                                through,
                                blocks,
                            },
                        );
                    }
                }
                _ => {}
            }
        }
    }

    // Settle the pipelined `Grow(17)` for every owner with per-owner `Completion::Shortage`
    // under a temporary `hold_shrink` (so no `RoToRw` expansion starts), returning both requests
    // cleanly to `computed == 16, in_flight == 0`.
    sched.hold_shrink(1, u64::from(SEG_UNITS) * PAGE);
    if let Some((grow_id, owners)) = pipelined_grow {
        for owner in owners {
            push_completion(
                &mut pool,
                grow_id,
                Completion::Shortage {
                    owner: Some(owner),
                    rollback_pages: Vec::new(),
                },
            );
        }
        sched.step();
    }
    assert!(
        sched
            .serving
            .view(ProtoRequestId(1))
            .is_some_and(|v| v.computed == 16 && v.in_flight == 0),
        "request 1 must finish prefill idle (computed == 16, in_flight == 0), got {:?}",
        sched.serving.view(ProtoRequestId(1))
    );

    // Ensure request 2 is preempted (`live[0] == 2 > 1`, so `ResolveShortageStall` sees
    // `shared == true`), flush its stamped `Release`/`Detach` to `pool`, and settle it.
    if !sched.serving.preempted().contains(&ProtoRequestId(2)) {
        sched.preempt(ProtoRequestId(2));
        sched.perform();
    }
    sched.pair.flush(sched.executor.as_ref());
    flush_stamped(&mut sched, &stamped);
    for (id, req) in drain_requests(&mut pool) {
        match req {
            PoolRequest::Detach { .. } | PoolRequest::Release { .. } => {
                push_completion(&mut pool, id, Completion::Freed { pages: Vec::new() });
            }
            PoolRequest::Commit { .. } | PoolRequest::Seal { .. } => {
                push_completion(&mut pool, id, Completion::Committed);
            }
            _ => {}
        }
    }
    sched.step();
    assert!(
        sched.serving.preempted().contains(&ProtoRequestId(2)),
        "request 2 must be preempted so live[0] == 2 > 1 (shared == true) while request 1 is alone; \
         view2={:?} preempted={:?}",
        sched.serving.view(ProtoRequestId(2)),
        sched.serving.preempted()
    );
    assert!(
        sched.serving.view(ProtoRequestId(1)).is_some(),
        "request 1 must remain live after preempting request 2"
    );

    // Expose unmapped `free_pool > 0` (`pool_units = 4 + 8 + 4 = 16 > mapped 12`, version 2 > 1).
    sched.apply(Message::PoolCapacity(0, 16, 2));
    assert_eq!(
        sched.arenas.expand.free_units(0),
        Some(4),
        "PoolCapacity version 2 must expose 4 unmapped free_pool units"
    );

    // Fill `kv_rw` (arena 0) completely so request 1's next decode `Grow` hits `Shortage`.
    let held_rw: Vec<Page> = (0..u64::from(SEG_UNITS))
        .map(|i| Page {
            arena: 0,
            offset: i * PAGE,
            bytes: PAGE,
        })
        .collect();
    push_completion(
        &mut pool,
        PoolRequestId(0),
        Completion::Upcall {
            question: 1,
            migrate: false,
            arena: Some(0),
            demands: Vec::new(),
            held: Some(held_rw),
        },
    );
    sched.step();
    let _ = drain_requests(&mut pool);

    // Re-install a fresh dual-arena `hold_shrink` (`reply: None`) on `kv_ro` (arena 1) and wake
    // any pre-existing shortage deferral so request 1 freshly triggers `Grow -> Shortage` under
    // `hold_shrink`. Verify `bounded(0)` is the SOLE reason `group_room_pending(0)` is true.
    sched.hold_shrink(1, u64::from(SEG_UNITS) * PAGE);
    let _ = drain_requests(&mut pool);
    assert!(!sched.returning_for_group(0));
    assert!(!sched.below_reach(0));
    assert!(!sched.resizing(0) && !sched.resizing(1));
    assert!(
        sched.bounded(0),
        "dual-arena hold_shrink blocking DualExpandPolicy must count as bounded(0)"
    );
    assert!(
        sched.group_room_pending(0),
        "group_room_pending(0) must be true while dual-arena hold_shrink blocks expansion"
    );
    assert!(
        !sched.expand_arena(0, PAGE),
        "DualExpandPolicy must refuse kv_rw expansion with ExpandRule::Bounded under hold_shrink"
    );

    // Resume serving so request 1 submits its decode `Grow` and hits `Shortage`.
    sched.control.take(hlse_core::serving::ControlInput::Resume);
    let mut saw_shortage_grow = false;
    for _ in 0..6 {
        sched.step();
        flush_stamped(&mut sched, &stamped);
        for (id, req) in drain_requests(&mut pool) {
            if let PoolRequest::Grow { items, .. } = req {
                saw_shortage_grow = true;
                for (owner, _) in items {
                    push_completion(
                        &mut pool,
                        id,
                        Completion::Shortage {
                            owner: Some(owner),
                            rollback_pages: Vec::new(),
                        },
                    );
                }
            }
        }
        if saw_shortage_grow {
            sched.step();
            break;
        }
    }
    assert!(
        saw_shortage_grow,
        "request 1 must submit a decode Grow answered with Shortage"
    );
    assert!(
        sched.serving.view(ProtoRequestId(1)).is_some(),
        "request 1 must not be ended with CacheCapacity while dual-arena hold_shrink is active"
    );
    assert!(
        sched.serving.is_shortage_waiting(ProtoRequestId(1)),
        "request 1 must park in DeferShortage while dual-arena hold_shrink blocks expansion"
    );

    // Repeated ticks while `hold_shrink` stands MUST NOT wake request 1 or spin `Request::Grow`.
    let _ = drain_requests(&mut pool);
    let _ = out_rx.try_iter().count();
    for _ in 0..5 {
        sched.step();
        flush_stamped(&mut sched, &stamped);
        assert!(
            sched.serving.is_shortage_waiting(ProtoRequestId(1)),
            "ResolveShortageStall must NOT wake request 1 while dual-arena hold_shrink is active"
        );
        let reqs = drain_requests(&mut pool);
        assert!(
            !reqs
                .iter()
                .any(|(_, req)| matches!(req, PoolRequest::Grow { .. })),
            "shortage-parked request must not spin Grow/Allocate under dual-arena hold_shrink: {reqs:?}"
        );
    }

    // Clearing `hold_shrink` via `end_bounds` must clear `bounded(0)`, wake `DeferShortage`, and
    // let `DualExpandPolicy` expand `kv_rw` from `free_pool` cleanly.
    sched.end_bounds(Some(1));
    assert!(!sched.bounded(0));
    assert!(
        !sched.serving.is_shortage_waiting(ProtoRequestId(1)),
        "clearing dual-arena hold_shrink must deterministically wake shortage-parked request"
    );
    assert!(
        sched.expand_arena(0, PAGE),
        "kv_rw expansion from free_pool must succeed once hold_shrink clears"
    );
}

/// Regression for `#1018` (`below_reach` vs `group_room_pending` asymmetry): when unmapped
/// `free_pool > 0` exists on a dual pair while `DualExpandPolicy` is draining (`ExpandRule::Draining`
/// forbids all expansion) and no expansion/resize/bound is in flight, `below_reach(0)` and
/// `group_room_pending(0)` must both be `false` so an `alone` request whose step cannot fit ends
/// cleanly rather than spinning `DeferShortage <-> ResolveShortageStall`.
#[test]
fn alone_shortage_with_unclaimable_free_pool_under_draining_ends_without_spin() {
    const SEG_UNITS: u32 = 4;
    let (mut sched, mut pool, _out_rx, _submitted) =
        make_dual_host_tier_scheduler_capturing(SEG_UNITS);
    finish_listing(&mut sched, &mut pool, Vec::new());

    // Expose static unmapped `free_pool > 0` (`pool_units = 16 > mapped 12`, version 2 > 1) with no
    // expansion in flight: neither `below_reach` nor `group_room_pending` may report pending room
    // from static `free_pool` alone.
    sched.apply(Message::PoolCapacity(0, 16, 2));
    assert_eq!(
        sched.arenas.expand.free_units(0),
        Some(4),
        "PoolCapacity version 2 must expose 4 unmapped free_pool units"
    );
    assert!(
        !sched.below_reach(0),
        "static unmapped free_pool with no expansion in flight must not report below_reach == true"
    );
    assert!(
        !sched.group_room_pending(0),
        "group_room_pending must be false when only static free_pool exists without in-flight expansion"
    );

    // Now mark `DualExpandPolicy` draining so `ExpandRule::Draining` refuses every expansion.
    sched.expand_set_draining(true);
    assert!(
        !sched.below_reach(0),
        "below_reach must remain false while expand policy is draining"
    );
    assert!(
        !sched.group_room_pending(0),
        "group_room_pending must remain false when no expansion/resize/bound is pending"
    );

    // Fill `kv_rw` (arena 0) completely and admit one alone prompt whose `Grow` returns `Shortage`.
    let held_rw: Vec<Page> = (0..u64::from(SEG_UNITS))
        .map(|i| Page {
            arena: 0,
            offset: i * PAGE,
            bytes: PAGE,
        })
        .collect();
    push_completion(
        &mut pool,
        PoolRequestId(0),
        Completion::Upcall {
            question: 1,
            migrate: false,
            arena: Some(0),
            demands: Vec::new(),
            held: Some(held_rw),
        },
    );
    sched.step();
    let _ = drain_requests(&mut pool);

    sched.apply(Message::AddRequest(
        gen_request(1, (1..=64).collect()),
        NonZeroU32::new(64).unwrap(),
        Vec::new(),
    ));
    sched.step();

    let mut saw_grow = false;
    for _ in 0..4 {
        for (id, req) in drain_requests(&mut pool) {
            match req {
                PoolRequest::Attach { .. } => {
                    push_completion(&mut pool, id, Completion::Attached { slot: 0 });
                }
                PoolRequest::Grow { .. } => {
                    saw_grow = true;
                    push_completion(
                        &mut pool,
                        id,
                        Completion::Shortage {
                            owner: None,
                            rollback_pages: Vec::new(),
                        },
                    );
                }
                _ => {}
            }
        }
        sched.step();
        if saw_grow {
            break;
        }
    }
    assert!(saw_grow, "alone prompt must submit Grow");
    assert!(
        sched.serving.view(ProtoRequestId(1)).is_none(),
        "alone prompt with unclaimable free_pool and group_room_pending == false must end cleanly instead of spinning"
    );
    assert_eq!(sched.serving.shortage_waiting(), 0);
}

/// Regression for `#1127`: when a `Grow` shortage returns unused tentative allocation pages via
/// `Completion::Undone` right after `Completion::Shortage` while an unanswered cross-epoch
/// `Output::Demand` keeps `group_room_pending(0) == true` (or while `hold_shrink` bounds
/// expansion), `Scheduler::handle_undone` MUST:
/// 1. reclaim the undone tentative pages back into `self.allocator` (zero page leak),
/// 2. NOT emit `Input::WakeShortage`, so parked requests stay quietly in `DeferShortage` with
///    zero `Grow` spin across repeated `step()` ticks, and
/// 3. wake deterministically once `Message::Answered` (or genuine `Completion::Freed`) arrives.
#[test]
fn grow_shortage_with_undone_tentative_pages_parks_without_spin_and_reclaims_allocator() {
    const SEG_UNITS: u32 = 4;
    let (mut sched, mut pool, _out_rx, _submitted) =
        make_dual_host_tier_scheduler_capturing(SEG_UNITS);
    finish_listing(&mut sched, &mut pool, Vec::new());

    // Simulate an unanswered cross-epoch `Output::Demand` on epoch-private `kv_rw` (arena 0) while
    // `kv_ro` (arena 1) is shared across two epochs (`ro_sessions == 2`), so
    // `arena_demanding(0) == true` and `group_room_pending(0) == true` and `kv_rw` cannot expand
    // from `kv_ro`.
    sched.apply(Message::RegionSessions(1, 2, 2));
    sched.arenas.demands.insert(0, PAGE);
    assert!(sched.arena_demanding(0));
    assert!(sched.group_room_pending(0));

    // Occupy 3 of the 4 pages in `kv_rw` (arena 0), leaving 1 page (`offset = 3 * PAGE`) that a
    // tentative `Allocate` upcall allocates and then returns via `Completion::Undone`.
    let held_rw: Vec<Page> = (0..3u64)
        .map(|i| Page {
            arena: 0,
            offset: i * PAGE,
            bytes: PAGE,
        })
        .collect();
    push_completion(
        &mut pool,
        PoolRequestId(0),
        Completion::Upcall {
            question: 1,
            migrate: false,
            arena: Some(0),
            demands: Vec::new(),
            held: Some(held_rw),
        },
    );
    sched.step();
    let _ = drain_requests(&mut pool);
    let (used_before, cap_before) = sched.allocator.usage(0);
    assert_eq!(used_before, 3 * PAGE);
    assert_eq!(cap_before, u64::from(SEG_UNITS) * PAGE);

    // Admit two requests so `live[0] == 2 > 1` (`shared == true` in `ResolveShortageStall`).
    for id in [1u64, 2u64] {
        sched.apply(Message::AddRequest(
            gen_request(id, (1..=64).collect()),
            NonZeroU32::new(64).unwrap(),
            Vec::new(),
        ));
    }
    sched.step();

    // Drive `Attach` -> `Grow`, then reply with:
    //   1. `Upcall::Allocate` taking the remaining free page (`offset = 3 * PAGE`) tentatively,
    //   2. `Completion::Shortage` for every item in `Grow`, followed immediately by
    //   3. `Completion::Undone` returning that exact tentative page (`offset = 3 * PAGE`).
    let mut saw_grow = false;
    for _ in 0..6 {
        for (id, req) in drain_requests(&mut pool) {
            match req {
                PoolRequest::Attach { owner, .. } => {
                    push_completion(
                        &mut pool,
                        id,
                        Completion::Attached {
                            slot: (owner.0 - 1) as u32,
                        },
                    );
                }
                PoolRequest::Grow { items, .. } => {
                    saw_grow = true;
                    // Allocate the last free page (`3 * PAGE`) in the allocator just as an
                    // `Allocate` upcall does before failing on the second class.
                    push_completion(
                        &mut pool,
                        PoolRequestId(0),
                        Completion::Upcall {
                            question: 2,
                            migrate: false,
                            arena: Some(0),
                            demands: vec![storage::runtime::Demand {
                                owner: items[0].0,
                                context: 0,
                                position: 0,
                                arena: 0,
                                bytes: PAGE,
                                align: PAGE,
                                optional: false,
                                copy_of: None,
                            }],
                            held: None,
                        },
                    );
                    sched.step();
                    let _ = drain_requests(&mut pool);
                    assert_eq!(
                        sched.allocator.usage(0).0,
                        4 * PAGE,
                        "tentative Allocate must consume the remaining free page in allocator"
                    );

                    // Deliver `Completion::Shortage` for every item, then `Completion::Undone`
                    // returning the tentative page (exact `Deployment::deliver` ordering).
                    for (owner, _) in items {
                        push_completion(
                            &mut pool,
                            id,
                            Completion::Shortage {
                                owner: Some(owner),
                                rollback_pages: Vec::new(),
                            },
                        );
                    }
                    push_completion(
                        &mut pool,
                        PoolRequestId(0),
                        Completion::Undone {
                            pages: vec![Page {
                                arena: 0,
                                offset: 3 * PAGE,
                                bytes: PAGE,
                            }],
                        },
                    );
                }
                _ => {}
            }
        }
        sched.step();
        if saw_grow {
            break;
        }
    }
    assert!(saw_grow, "must observe initial Grow");

    // 1. Allocator MUST have reclaimed the undone tentative page (zero leak!).
    assert_eq!(
        sched.allocator.usage(0).0,
        used_before,
        "Completion::Undone must return tentative pages to the allocator without leaking"
    );

    // 2. Requests MUST stay parked in `DeferShortage` across repeated steps with ZERO `Grow` spin.
    assert!(
        sched.serving.shortage_waiting() > 0,
        "shortage requests must park in DeferShortage while arena_demanding(0) is true"
    );
    let _ = drain_requests(&mut pool);
    for tick in 0..20 {
        sched.step();
        let reqs = drain_requests(&mut pool);
        let grows = reqs
            .iter()
            .filter(|(_, r)| matches!(r, PoolRequest::Grow { .. }))
            .count();
        assert_eq!(
            grows, 0,
            "tick {tick}: Completion::Undone must NOT wake DeferShortage or spin Grow: {reqs:?}"
        );
        assert!(
            sched.serving.shortage_waiting() > 0,
            "tick {tick}: requests must remain parked until real room event arrives"
        );
    }

    // 3. Delivering `Message::Answered` clears `arena_demanding(0)` and deterministically wakes
    // `DeferShortage` on the next step.
    sched.apply(Message::Answered {
        region: 0,
        refusal: None,
    });
    assert_eq!(
        sched.serving.shortage_waiting(),
        0,
        "Message::Answered must deterministically wake shortage-parked requests"
    );
}

#[test]
fn resolved_handover_fence_preserves_below_fence_prefix_hits_and_blocks_fenced_tail_block() {
    let prompt: Vec<u32> = (1..=24).collect();
    let (key_prefix, key_snapshot) = derive_hybrid_block_keys(&prompt);
    let tail_key = Key([0xAB; 32]);

    let (mut sched, mut pool, _, _) = make_hybrid_scheduler();
    finish_listing(
        &mut sched,
        &mut pool,
        vec![
            (key_prefix, 0, 16, 0, 1, 0),
            (key_snapshot, 1, 16, 0, 1, 0),
            (tail_key, 0, 16, 0, 1, 0),
        ],
    );

    // Seed two unowned cached pages in arena 0: one at `0` (holding `key_prefix`, below the fence)
    // and one at `PAGE` (holding `tail_key`, inside the planned handover tail).
    let below_page = 0_u64;
    let tail_page = PAGE;
    push_completion(
        &mut pool,
        storage::runtime::RequestId(0),
        Completion::Upcall {
            question: 1,
            migrate: false,
            arena: Some(0),
            demands: Vec::new(),
            held: Some(vec![
                Page {
                    arena: 0,
                    offset: below_page,
                    bytes: PAGE,
                },
                Page {
                    arena: 0,
                    offset: tail_page,
                    bytes: PAGE,
                },
            ]),
        },
    );
    sched.step();
    let _ = drain_requests(&mut pool);

    // 1. Fence ONLY from `tail_page` onward and resolve `tail_key` via `Message::Holders`:
    //    `key_prefix` sits below `tail_page`, so arrivals MUST still hit the full prefix cache!
    sched.apply(Message::Fence(0, vec![(tail_page, u64::MAX)]));
    let (htx, hrx) = crossbeam_channel::bounded(1);
    sched.apply(Message::Holders(
        0,
        vec![tail_page],
        Arc::from([storage::protocol::CachedBlock {
            offset: tail_page,
            key: tail_key,
            class: 0,
            group: storage::runtime::GroupId(0),
            hosted: false,
        }]),
        htx,
    ));
    let _ = hrx.try_recv().expect("holders answered immediately");
    assert!(
        !sched.bound_skips_prefix_read(0),
        "resolved handover tail fence must not blanket-disable prefix cache reads"
    );
    let pinned_below = pinned_by_arrival(&mut sched, &mut pool, 10, &prompt);
    assert!(
        pinned_below.contains(&(0, key_prefix)) && pinned_below.contains(&(1, key_snapshot)),
        "arrival under resolved tail fence must hit resident below-fence prefix blocks; got {pinned_below:?}"
    );

    // 2. Now fence from `below_page` onward so `key_prefix` itself lies inside the fenced range:
    //    new arrivals MUST NOT map `key_prefix` (handover monotonicity invariant).
    sched.apply(Message::Fence(0, vec![(below_page, u64::MAX)]));
    let (htx2, hrx2) = crossbeam_channel::bounded(1);
    sched.apply(Message::Holders(
        0,
        vec![below_page],
        Arc::from([
            storage::protocol::CachedBlock {
                offset: below_page,
                key: key_prefix,
                class: 0,
                group: storage::runtime::GroupId(0),
                hosted: false,
            },
            storage::protocol::CachedBlock {
                offset: tail_page,
                key: tail_key,
                class: 0,
                group: storage::runtime::GroupId(0),
                hosted: false,
            },
        ]),
        htx2,
    ));
    let _ = hrx2.try_recv().expect("holders answered immediately");
    let pinned_fenced = pinned_by_arrival(&mut sched, &mut pool, 11, &prompt);
    assert!(
        !pinned_fenced.contains(&(0, key_prefix)),
        "arrival must never pin a cached block overlapping the fenced range; got {pinned_fenced:?}"
    );

    // 3. Lifting the fence (`Message::Unfence`) immediately restores full prefix cache hits.
    sched.apply(Message::Unfence);
    let pinned_after = pinned_by_arrival(&mut sched, &mut pool, 12, &prompt);
    assert!(
        pinned_after.contains(&(0, key_prefix)) && pinned_after.contains(&(1, key_snapshot)),
        "unfencing must restore full prefix cache readability; got {pinned_after:?}"
    );
}

/// Regression for `#1259 (B)`:
/// 1. When a maintenance reclaim (`reclaim_for_maintenance`) waits behind an in-flight host-tier
///    `Store` (`behind_stores`), completing that store must submit the follow-up `Request::Evict`
///    on `Lane::Cold` rather than flooding `Lane::Hot` with synchronous unbounded evictions.
/// 2. When a cold-lane `Request::Evict` leaves a key kept while a batch is in flight, retrying via
///    `evict_kept()` must keep that retry on `Lane::Cold`, whereas an online hot-lane eviction
///    retry stays on `Lane::Hot`.
#[test]
fn maintenance_behind_stores_and_cold_kept_evicts_remain_on_cold_lane() {
    use storage::queue::Lane;

    let (mut sched, mut pool, _, _) = make_hybrid_scheduler();
    let k_maint = Key([0x41; 32]);
    let k_online = Key([0x42; 32]);
    finish_listing(
        &mut sched,
        &mut pool,
        vec![(k_maint, 0, 16, 0, 1, 0), (k_online, 0, 16, 0, 1, 0)],
    );
    // Attach a switch-time host tier for class 0 and drain its catalogue listing.
    sched.attach_host(vec![0], Some(10_000_000_000));
    sched.step();
    for (id, req) in drain_requests_on(&mut pool, Lane::Cold) {
        if matches!(req, PoolRequest::List) {
            push_completion_on(
                &mut pool,
                Lane::Cold,
                id,
                Completion::Listing { keys: Vec::new() },
            );
        }
    }
    sched.step();

    // Start host-tier stores for both keys so reclaiming them parks both in `behind_stores`.
    let b_maint = sched.blocks.catalogue.id_of(&k_maint).expect("k_maint id");
    let b_online = sched
        .blocks
        .catalogue
        .id_of(&k_online)
        .expect("k_online id");
    sched.take(hlse_core::serving::Input::Store { block: b_maint });
    sched.take(hlse_core::serving::Input::Store { block: b_online });
    sched.perform();
    sched.flush_stores();
    sched.step();
    let store_id = drain_requests_on(&mut pool, Lane::Hot)
        .into_iter()
        .find_map(|(id, req)| matches!(req, PoolRequest::Store { .. }).then_some(id))
        .expect("host stores submitted");
    assert!(sched.tier.storing.contains_key(&k_maint));
    assert!(sched.tier.storing.contains_key(&k_online));

    // Reclaim `b_maint` as maintenance and `b_online` as online shortage while both stores are in
    // flight.
    sched.reclaim_for_maintenance(b_maint);
    sched.take(hlse_core::serving::Input::Reclaim { block: b_maint });
    sched.take(hlse_core::serving::Input::Reclaim { block: b_online });
    sched.perform();
    assert_eq!(sched.tier.behind_stores.get(&k_maint), Some(&true));
    assert_eq!(sched.tier.behind_stores.get(&k_online), Some(&false));

    // Complete the store: `k_maint` must evict on `Lane::Cold`, while `k_online` evicts on
    // `Lane::Hot`.
    push_completion_on(
        &mut pool,
        Lane::Hot,
        store_id,
        Completion::Stored {
            keys: vec![k_maint, k_online],
        },
    );
    sched.step();
    let hot_reqs = drain_requests_on(&mut pool, Lane::Hot);
    let cold_reqs = drain_requests_on(&mut pool, Lane::Cold);
    let cold_evict_id = cold_reqs
        .iter()
        .find_map(|(id, req)| match req {
            PoolRequest::Evict { keys } if keys.contains(&k_maint) => Some(*id),
            _ => None,
        })
        .expect("maintenance behind_stores eviction must travel on Lane::Cold");
    assert!(
        !hot_reqs
            .iter()
            .any(|(_, req)| matches!(req, PoolRequest::Evict { keys } if keys.contains(&k_maint))),
        "maintenance behind_stores eviction must NOT travel on Lane::Hot: {hot_reqs:?}"
    );
    let hot_evict_id = hot_reqs
        .iter()
        .find_map(|(id, req)| match req {
            PoolRequest::Evict { keys } if keys.contains(&k_online) => Some(*id),
            _ => None,
        })
        .expect("online behind_stores eviction must travel on Lane::Hot");

    // Simulate an in-flight batch keeping both keys on their respective completion lanes.
    sched.groups[0].in_flight = 1;
    push_completion_on(
        &mut pool,
        Lane::Cold,
        cold_evict_id,
        Completion::Evicted { keys: Vec::new() },
    );
    push_completion_on(
        &mut pool,
        Lane::Hot,
        hot_evict_id,
        Completion::Evicted { keys: Vec::new() },
    );
    sched.step();
    let _ = drain_requests_on(&mut pool, Lane::Hot);
    let _ = drain_requests_on(&mut pool, Lane::Cold);
    assert!(sched.blocks.evicts.kept.contains(&k_maint));
    assert!(sched.blocks.evicts.kept.contains(&k_online));
    assert!(sched.blocks.evicts.kept_maintenance.contains(&k_maint));
    assert!(!sched.blocks.evicts.kept_maintenance.contains(&k_online));

    // Retrying `evict_kept()` must preserve `Lane::Cold` for `k_maint` and `Lane::Hot` for
    // `k_online`.
    sched.evict_kept();
    sched.step();
    let retry_hot = drain_requests_on(&mut pool, Lane::Hot);
    let retry_cold = drain_requests_on(&mut pool, Lane::Cold);
    assert!(
        retry_cold
            .iter()
            .any(|(_, req)| matches!(req, PoolRequest::Evict { keys } if keys.contains(&k_maint))),
        "kept cold-lane maintenance eviction retry must remain on Lane::Cold: {retry_cold:?}"
    );
    assert!(
        !retry_hot
            .iter()
            .any(|(_, req)| matches!(req, PoolRequest::Evict { keys } if keys.contains(&k_maint))),
        "kept cold-lane maintenance eviction retry must NOT jump to Lane::Hot: {retry_hot:?}"
    );
    assert!(
        retry_hot
            .iter()
            .any(|(_, req)| matches!(req, PoolRequest::Evict { keys } if keys.contains(&k_online))),
        "kept hot-lane online eviction retry must remain on Lane::Hot: {retry_hot:?}"
    );
}

/// Regression for `#1377` (Curve 3 S7 `reservation=7 left=Some(0)` -> `Shortage`):
/// `Message::TailDemand(..., include_held = true)` must count unhosted blocks already resolved
/// from `BufferPool` (`CachedBlock`) even when they have not yet been learned into local
/// `Contexts` (e.g. awaiting an in-flight `PendingListing` or `Completion::Committed`). Once
/// `Catalogue::learned` inserts them before `DemoteUnheld`, all blocks fit cleanly inside the
/// reserved unit count with zero oversubscription and empty `shortfall`.
#[test]
fn tail_demand_counts_unlearned_pool_blocks_so_subsequent_listing_and_demote_unheld_never_exceed_reservation()
 {
    let (mut sched, mut pool, _, _) = make_hybrid_scheduler();
    finish_listing(&mut sched, &mut pool, Vec::new());

    let (attach_tx, attach_rx) = crossbeam_channel::bounded(1);
    sched.apply(Message::AttachHost(vec![0], None, attach_tx));
    assert_eq!(attach_rx.try_recv(), Ok(()));
    finish_listing(&mut sched, &mut pool, Vec::new());

    let make_key = |tag: u8| {
        let mut raw = [0u8; 32];
        raw[0] = tag;
        raw[31] = 0xA1;
        Key(raw)
    };
    let k1 = make_key(1);
    let k2 = make_key(2);
    let k3 = make_key(3);
    let k4 = make_key(4);

    // Only `k1` and `k2` are in local `Contexts` when `TailDemand` runs; `k3` and `k4` exist in
    // `BufferPool` (`CachedBlock`) and are still waiting to be learned by a listing.
    sched.apply(Message::Relist);
    finish_listing(
        &mut sched,
        &mut pool,
        vec![(k1, 0, 16, 0, 1, 0), (k2, 0, 16, 0, 1, 0)],
    );

    let tail = cached(0, 0, [k1, k2, k3, k4]);
    let (td_false_tx, td_false_rx) = crossbeam_channel::bounded(1);
    sched.apply(Message::TailDemand(Arc::clone(&tail), false, td_false_tx));
    assert_eq!(
        td_false_rx.try_recv().expect("TailDemand(false) answers"),
        vec![2],
        "include_held=false keeps counting only currently known unheld blocks"
    );

    let (td_true_tx, td_true_rx) = crossbeam_channel::bounded(1);
    sched.apply(Message::TailDemand(Arc::clone(&tail), true, td_true_tx));
    let demand = td_true_rx.try_recv().expect("TailDemand(true) answers");
    assert_eq!(
        demand,
        vec![4],
        "include_held=true must include unlearned BufferPool tail blocks via cached.class"
    );

    // Before `DemoteUnheld` runs, the listing finishes and learns `k3` and `k4`.
    sched.apply(Message::Relist);
    finish_listing(
        &mut sched,
        &mut pool,
        vec![
            (k1, 0, 16, 0, 1, 0),
            (k2, 0, 16, 0, 1, 0),
            (k3, 0, 16, 0, 1, 0),
            (k4, 0, 16, 0, 1, 0),
        ],
    );

    let (demote_tx, demote_rx) = crossbeam_channel::bounded(1);
    sched.apply(Message::DemoteUnheld(
        0,
        Arc::clone(&tail),
        Reservations::new(vec![(0, 77, demand[0])]),
        demote_tx,
    ));
    sched.step();

    let mut stored_under_77 = 0usize;
    for (id, req) in drain_requests(&mut pool) {
        if let PoolRequest::Store {
            keys, reservation, ..
        } = req
        {
            assert_eq!(reservation, Some(77));
            stored_under_77 += keys.len();
            push_completion(&mut pool, id, Completion::Stored { keys });
        }
    }
    assert_eq!(stored_under_77, 4);
    sched.step();

    let demoted = demote_rx
        .try_recv()
        .expect("DemoteUnheld finishes once all 4 stores complete");
    assert_eq!(demoted.unkept, None);
    assert_eq!(demoted.blocks, 4);
    assert!(demoted.shortfall.is_empty());
}

/// Regression for `#1377` Layer 2: when concurrent host-tier drift (e.g. `EvictHost`) leaves more
/// live unheld tail blocks than a pass's granted reservation holds, `DemoteUnheld` must strictly
/// enforce `reserved_stores[res] <= granted`, never submit an over-budget `Request::Store`,
/// report the exact per-class `shortfall`, and finish cleanly on a renewed follow-up pass.
#[test]
fn demote_unheld_caps_stores_at_reservation_limit_and_reports_exact_shortfall_for_renewal() {
    let (mut sched, mut pool, _, _) = make_hybrid_scheduler();
    finish_listing(&mut sched, &mut pool, Vec::new());

    let (attach_tx, attach_rx) = crossbeam_channel::bounded(1);
    sched.apply(Message::AttachHost(vec![0], None, attach_tx));
    assert_eq!(attach_rx.try_recv(), Ok(()));
    finish_listing(&mut sched, &mut pool, Vec::new());

    let keys: Vec<Key> = (1..=5u8)
        .map(|i| {
            let mut raw = [0u8; 32];
            raw[0] = i;
            raw[31] = 0xB2;
            Key(raw)
        })
        .collect();
    sched.apply(Message::Relist);
    finish_listing(
        &mut sched,
        &mut pool,
        keys.iter().map(|&k| (k, 0, 16, 0, 1, 0)).collect(),
    );

    // Pass 1: grant only 3 units for 5 live unheld blocks (simulating 2 blocks losing their host
    // copy between `TailDemand` and `DemoteUnheld`).
    let tail = cached(0, 0, keys.iter().copied());
    let (demote_tx1, demote_rx1) = crossbeam_channel::bounded(1);
    sched.apply(Message::DemoteUnheld(
        0,
        Arc::clone(&tail),
        Reservations::new(vec![(0, 88, 3)]),
        demote_tx1,
    ));
    sched.step();

    let mut pass1_keys = Vec::new();
    for (id, req) in drain_requests(&mut pool) {
        if let PoolRequest::Store {
            keys, reservation, ..
        } = req
        {
            assert_eq!(reservation, Some(88));
            pass1_keys.extend(keys.iter().copied());
            push_completion(&mut pool, id, Completion::Stored { keys });
        }
    }
    assert_eq!(
        pass1_keys.len(),
        3,
        "DemoteUnheld must never submit more Request::Store keys than reservation 88's granted 3 units"
    );
    sched.step();

    let demoted1 = demote_rx1
        .try_recv()
        .expect("Pass 1 replies as soon as the 3 in-flight stores settle");
    assert_eq!(demoted1.unkept, None);
    assert_eq!(demoted1.blocks, 3);
    assert_eq!(demoted1.shortfall, vec![2]);

    // Drain maintenance evictions from Pass 1 before Pass 2 renewal.
    let _ = drain_requests(&mut pool);

    // Pass 2: renew reservation for the exact `shortfall` (`2` units) and re-run `DemoteUnheld`.
    let (demote_tx2, demote_rx2) = crossbeam_channel::bounded(1);
    sched.apply(Message::DemoteUnheld(
        0,
        Arc::clone(&tail),
        Reservations::new(vec![(0, 89, demoted1.shortfall[0])]),
        demote_tx2,
    ));
    sched.step();

    let mut pass2_keys = Vec::new();
    for (id, req) in drain_requests(&mut pool) {
        if let PoolRequest::Store {
            keys, reservation, ..
        } = req
        {
            assert_eq!(reservation, Some(89));
            pass2_keys.extend(keys.iter().copied());
            push_completion(&mut pool, id, Completion::Stored { keys });
        }
    }
    assert_eq!(pass2_keys.len(), 2);
    for key in &pass2_keys {
        assert!(
            !pass1_keys.contains(key),
            "Pass 2 must store only the 2 remaining blocks"
        );
    }
    sched.step();

    let demoted2 = demote_rx2
        .try_recv()
        .expect("Pass 2 finishes remaining 2 blocks cleanly");
    assert_eq!(demoted2.unkept, None);
    assert_eq!(demoted2.blocks, 2);
    assert!(demoted2.shortfall.is_empty());
}

/// A draining epoch (`running == 0`, `requests.is_empty()`) that has previously measured a GPU
/// step duration must keep `online_step_time() == None` and `effective_copy_budget() == None`
/// (full PCIe offload speed) while still pacing CPU background maintenance via
/// `measured_step_time()` and yielding unconditionally whenever `should_yield()` fires, so
/// handover control messages (`Bound`, `Resize`, `Holders`, `Lends`) never stall behind a
/// multi-hundred-millisecond synchronous maintenance burst.
#[test]
fn draining_scheduler_slices_background_work_and_yields_unconditionally() {
    let (mut sched, mut pool, _) = make_dual_host_tier_scheduler(16);
    finish_listing(&mut sched, &mut pool, Vec::new());

    // Simulate a previously serving epoch that has now drained to `running == 0` with a
    // measured 10ms GPU step duration and a calibrated host link.
    sched
        .exec
        .step_times
        .insert(("decode".to_owned(), 1, 1), 10_000);
    sched.tier.host_link_bytes_per_second = Some(16 << 30);
    assert!(sched.requests.is_empty());
    assert_eq!(
        sched.measured_step_time(),
        Some(std::time::Duration::from_millis(10))
    );
    assert!(
        sched.online_step_time().is_none(),
        "draining epoch with zero running requests must keep online_step_time() == None"
    );
    assert!(
        sched.effective_copy_budget().is_none(),
        "draining epoch must keep full PCIe copy speed (unthrottled effective_copy_budget)"
    );
    assert!(
        sched.background_deadline(Instant::now()).is_some(),
        "draining epoch with measured step time must keep a bounded CPU maintenance deadline"
    );

    // 1. `TailDemand` defers into `pending_tail_demands` even at `running == 0`.
    let tail_keys: Vec<Key> = (1..=64u8)
        .map(|i| {
            let mut raw = [0u8; 32];
            raw[0] = i;
            raw[31] = 0xD1;
            Key(raw)
        })
        .collect();
    let tail_blocks = cached(0, 0, tail_keys.iter().copied());
    let (tail_tx, tail_rx) = crossbeam_channel::bounded(1);
    sched.enqueue_or_answer_tail_demand(tail_blocks, false, tail_tx);
    assert!(
        sched.has_ready_background(),
        "draining scheduler must defer TailDemand into incremental slices"
    );
    assert!(
        tail_rx.try_recv().is_err(),
        "deferred TailDemand must not finish synchronously during enqueue"
    );

    // 2. When `should_yield()` reports an inbox message, `advance_background` yields immediately
    //    without touching the queued work (both with a deadline and with `deadline == None`).
    let progressed = sched.advance_background(Instant::now(), &mut || true);
    assert!(!progressed);
    assert!(
        tail_rx.try_recv().is_err(),
        "advance_background must yield before advancing queued work when should_yield() is true"
    );

    // Even when `step_times` is cleared (`deadline == None`), `advance_tail_demands` must still
    // honor `should_yield()` unconditionally rather than running synchronously to completion.
    sched.exec.step_times.clear();
    assert!(sched.background_deadline(Instant::now()).is_none());
    sched.advance_tail_demands(None, &mut || true);
    assert!(
        tail_rx.try_recv().is_err(),
        "advance_tail_demands must honor should_yield() even when deadline is None"
    );

    // 3. Re-enable measured step time and verify normal steps drain the queue cleanly.
    sched
        .exec
        .step_times
        .insert(("decode".to_owned(), 1, 1), 10_000);
    for _ in 0..16 {
        sched.advance_background(Instant::now(), &mut || false);
        if !sched.has_ready_background() {
            break;
        }
    }
    assert!(!sched.has_ready_background());
    assert!(
        tail_rx.try_recv().is_ok(),
        "TailDemand must complete once should_yield() clears"
    );

    // 4. `detach_host` at `running == 0` with measured step time defers `ForgetTier` digests
    //    incrementally instead of firing a monolithic synchronous `ForgetTier` burst.
    let switch_keys: Vec<Key> = (1..=32u8)
        .map(|i| {
            let mut raw = [0u8; 32];
            raw[0] = i;
            raw[31] = 0xD2;
            Key(raw)
        })
        .collect();
    let (mut switch_sched, mut switch_pool) = switch_host_with_cached(&switch_keys);
    switch_sched.list_catalogue(false);
    switch_sched.step();
    let list_id = drain_requests(&mut switch_pool)
        .into_iter()
        .find_map(|(id, req)| matches!(req, PoolRequest::List).then_some(id))
        .expect("list_catalogue submits Request::List");
    push_completion(
        &mut switch_pool,
        list_id,
        Completion::Listing {
            keys: switch_keys
                .iter()
                .map(|&k| (k, 0, 16, 0b010, 0, 1))
                .collect(),
        },
    );
    switch_sched.step();
    assert_eq!(
        switch_sched.serving.contexts().tier_blocks().len(),
        switch_keys.len()
    );
    assert!(switch_sched.requests.is_empty());
    switch_sched
        .exec
        .step_times
        .insert(("decode".to_owned(), 1, 1), 10_000);
    assert!(switch_sched.online_step_time().is_none());
    assert!(switch_sched.measured_step_time().is_some());

    let (detach_tx, detach_rx) = crossbeam_channel::bounded(1);
    switch_sched.apply(Message::DetachHost(vec![0], detach_tx));
    assert_eq!(detach_rx.try_recv(), Ok(()));
    assert_eq!(
        switch_sched.tier.pending_forget_tier.len(),
        switch_keys.len(),
        "draining scheduler with measured step time must defer detached ForgetTier digests"
    );
    // Yielding on `should_yield()` must leave `pending_forget_tier` untouched even when
    // `deadline` is `None`.
    let before = switch_sched.tier.pending_forget_tier.len();
    assert!(!switch_sched.advance_pending_forget_tier(None, &mut || true));
    assert_eq!(switch_sched.tier.pending_forget_tier.len(), before);

    for _ in 0..16 {
        switch_sched.advance_background(Instant::now(), &mut || false);
        if !switch_sched.has_ready_background() {
            break;
        }
    }
    assert!(switch_sched.tier.pending_forget_tier.is_empty());
}

#[test]
fn prefetch_loads_host_tier_blocks_into_group_and_detaches_helper() {
    let (mut sched, mut pool, submitted, stamped) = make_hybrid_scheduler();
    finish_listing(&mut sched, &mut pool, Vec::new());

    let (tx, rx) = crossbeam_channel::bounded(1);
    sched.apply(Message::AttachHost(vec![0], None, tx));
    sched.step();
    assert_eq!(rx.try_recv(), Ok(()));

    let key = Key([0xA1; 32]);
    let digest = hlse_core::key::Key(key.0);
    // Present only in the host tier (`groups = 0`, `host_groups = 1`).
    finish_listing(&mut sched, &mut pool, vec![(key, 0, 16, 0, 0, 1)]);
    assert!(sched.serving.contexts().has_tier_block(&digest));
    assert!(sched.serving.contexts().shared_entry(0, &digest).is_none());

    sched.take(hlse_core::serving::Input::Prefetch {
        group: 0,
        digests: vec![digest],
    });
    sched.perform();
    sched.step();
    assert!(
        !sched.control.is_stopped(),
        "Output::Prefetch must be wired instead of failing the scheduler via unasked()"
    );
    assert_eq!(sched.groups[0].held, 1);

    let reqs = drain_requests(&mut pool);
    let (attach_id, helper_owner) = reqs
        .iter()
        .find_map(|(id, req)| match req {
            PoolRequest::Attach { owner, .. } => Some((*id, *owner)),
            _ => None,
        })
        .expect("Prefetch must attach a temporary helper owner");
    let load_id = reqs
        .iter()
        .find_map(|(id, req)| match req {
            PoolRequest::Load {
                owner,
                class: 0,
                at: 0,
                keys,
            } if *owner == helper_owner && keys == &vec![key] => Some(*id),
            _ => None,
        })
        .expect("Prefetch must submit Request::Load for the host-tier block");

    push_completion(&mut pool, attach_id, Completion::Attached { slot: 0 });
    push_completion(
        &mut pool,
        load_id,
        Completion::Copy {
            group: GroupId(0),
            keys: vec![key],
            from: Vec::new(),
            to: Vec::new(),
            encodings: None,
            parts: Vec::new(),
        },
    );
    sched.step();

    // Idle group launches a copy-carrier batch; deliver its completion and copy Finish stamp.
    for batch in std::mem::take(&mut *submitted.lock().unwrap()) {
        sched.apply(Message::Output(
            batch,
            Ok(BatchOutput {
                calls: Vec::new(),
                timing: TimingCounters::default(),
                forward_stats: None,
            }),
        ));
    }
    sched.apply(Message::Submit(vec![PoolRequest::Finish {
        copy: load_id,
        ok: true,
        after: Vec::new(),
    }]));
    sched.step();

    let finish_id = drain_requests(&mut pool)
        .into_iter()
        .find_map(|(id, req)| match req {
            PoolRequest::Finish { copy, ok: true, .. } if copy == load_id => Some(id),
            _ => None,
        })
        .expect("copy Finish must reach the buffer pool");
    push_completion(&mut pool, finish_id, Completion::Loaded);
    sched.step();
    flush_stamped(&mut sched, &stamped);

    assert!(
        sched.serving.contexts().shared_entry(0, &digest).is_some(),
        "completed Prefetch must teach the group's shared cache the loaded block"
    );
    assert!(sched.tier.prefetching.is_empty());

    let detach_id = drain_requests(&mut pool)
        .into_iter()
        .find_map(|(id, req)| match req {
            PoolRequest::Detach { owner, .. } if owner == helper_owner => Some(id),
            _ => None,
        })
        .expect("completed Prefetch must detach its temporary helper owner");
    push_completion(&mut pool, detach_id, Completion::Done);
    sched.step();

    assert_eq!(
        sched.groups[0].held, 0,
        "detaching the Prefetch helper owner must release its slot cleanly"
    );
    assert!(!sched.control.is_stopped());
}

#[test]
fn prefetch_shortage_and_attach_failure_recover_without_preempting_or_leaking_slots() {
    let (mut sched, mut pool, _submitted, stamped) = make_hybrid_scheduler();
    finish_listing(&mut sched, &mut pool, Vec::new());

    let (tx, rx) = crossbeam_channel::bounded(1);
    sched.apply(Message::AttachHost(vec![0], None, tx));
    sched.step();
    assert_eq!(rx.try_recv(), Ok(()));

    let k1 = Key([0xB1; 32]);
    let k2 = Key([0xB2; 32]);
    let d1 = hlse_core::key::Key(k1.0);
    let d2 = hlse_core::key::Key(k2.0);
    finish_listing(
        &mut sched,
        &mut pool,
        vec![(k1, 0, 16, 0, 0, 1), (k2, 0, 16, 0, 0, 1)],
    );

    // Case 1: `Request::Load` returns `Completion::Shortage` -> speculative prefetch gives up
    // cleanly, detaches its helper owner, and leaves the block unlearned.
    sched.take(hlse_core::serving::Input::Prefetch {
        group: 0,
        digests: vec![d1],
    });
    sched.perform();
    sched.step();
    let reqs = drain_requests(&mut pool);
    let (attach_id, helper1) = reqs
        .iter()
        .find_map(|(id, req)| match req {
            PoolRequest::Attach { owner, .. } => Some((*id, *owner)),
            _ => None,
        })
        .expect("Prefetch must attach helper 1");
    let load_id = reqs
        .iter()
        .find_map(|(id, req)| {
            matches!(req, PoolRequest::Load { owner, .. } if *owner == helper1).then_some(*id)
        })
        .expect("Prefetch must submit Load for helper 1");
    push_completion(&mut pool, attach_id, Completion::Attached { slot: 0 });
    push_completion(
        &mut pool,
        load_id,
        Completion::Shortage {
            owner: Some(helper1),
            rollback_pages: Vec::new(),
        },
    );
    sched.step();
    flush_stamped(&mut sched, &stamped);

    assert!(sched.serving.contexts().shared_entry(0, &d1).is_none());
    let detach_id = drain_requests(&mut pool)
        .into_iter()
        .find_map(|(id, req)| match req {
            PoolRequest::Detach { owner, .. } if owner == helper1 => Some(id),
            _ => None,
        })
        .expect("short Prefetch must detach helper 1");
    push_completion(&mut pool, detach_id, Completion::Done);
    sched.step();
    assert_eq!(sched.groups[0].held, 0);

    // Case 2: `Request::Attach` returns `Completion::Shortage` -> unwind `held` directly without
    // submitting a doomed `Request::Detach`.
    sched.take(hlse_core::serving::Input::Prefetch {
        group: 0,
        digests: vec![d2],
    });
    sched.perform();
    sched.step();
    let reqs = drain_requests(&mut pool);
    let (attach_id, helper2) = reqs
        .iter()
        .find_map(|(id, req)| match req {
            PoolRequest::Attach { owner, .. } => Some((*id, *owner)),
            _ => None,
        })
        .expect("Prefetch must attach helper 2");
    push_completion(
        &mut pool,
        attach_id,
        Completion::Shortage {
            owner: Some(helper2),
            rollback_pages: Vec::new(),
        },
    );
    sched.step();
    flush_stamped(&mut sched, &stamped);

    let after = drain_requests(&mut pool);
    assert!(
        !after
            .iter()
            .any(|(_, req)| matches!(req, PoolRequest::Detach { owner, .. } if *owner == helper2)),
        "failed Prefetch Attach must not emit a doomed Request::Detach"
    );
    assert_eq!(sched.groups[0].held, 0);
    assert!(sched.tier.prefetching.is_empty());
    assert!(!sched.control.is_stopped());
}

#[test]
fn admission_recovers_across_multiple_consecutive_eviction_misses() {
    let prompt: Vec<u32> = (1..=40).collect();
    let (mut sched, mut pool, submitted, stamped) = make_hybrid_scheduler();
    finish_listing(&mut sched, &mut pool, Vec::new());

    // Request 1 prefills and publishes 2 full blocks (tokens 0..16 and 16..32) for class 0 and
    // class 1, then finishes so both blocks stay cached unheld in group 0.
    sched.apply(Message::AddRequest(
        gen_request(1, prompt.clone()),
        NonZeroU32::new(16).unwrap(),
        Vec::new(),
    ));
    let mut r1_committed = false;
    let mut r1_cancelled = false;
    for _ in 0..48 {
        sched.step();
        flush_stamped(&mut sched, &stamped);
        for (id, req) in drain_requests(&mut pool) {
            match req {
                PoolRequest::Attach { .. } => {
                    push_completion(&mut pool, id, Completion::Attached { slot: 0 });
                }
                PoolRequest::Grow { items, .. } => {
                    for (owner, reaches) in items {
                        let through = reaches.iter().map(|&(_, t)| t).max().unwrap_or(0);
                        let blocks: Vec<(u8, u32, Vec<Page>)> = reaches
                            .iter()
                            .flat_map(|&(class, end)| {
                                (0..end).map(move |at| {
                                    (
                                        class,
                                        at,
                                        vec![Page {
                                            arena: u32::from(class),
                                            offset: u64::from(at) * PAGE,
                                            bytes: PAGE,
                                        }],
                                    )
                                })
                            })
                            .collect();
                        push_completion(
                            &mut pool,
                            id,
                            Completion::Place {
                                owner,
                                through,
                                blocks,
                            },
                        );
                    }
                }
                PoolRequest::Commit { .. } => {
                    push_completion(&mut pool, id, Completion::Committed);
                    r1_committed = true;
                }
                PoolRequest::Release { .. } | PoolRequest::Detach { .. } => {
                    push_completion(&mut pool, id, Completion::Done);
                }
                _ => {}
            }
        }
        for batch in std::mem::take(&mut *submitted.lock().unwrap()) {
            let committed = u32::try_from(batch.columns.tokens()).unwrap();
            let calls = batch
                .requests
                .iter()
                .map(|_| CallOutput {
                    status: CallStatus::Ok,
                    tokens: vec![2],
                    committed,
                    token_logprobs: Vec::new(),
                    prompt_logprobs: Vec::new(),
                    error_code: None,
                    error_message: None,
                    media_output: None,
                })
                .collect();
            sched.apply(Message::Output(
                batch,
                Ok(BatchOutput {
                    calls,
                    timing: TimingCounters::default(),
                    forward_stats: None,
                }),
            ));
        }
        if r1_committed && sched.blocks.publishes.is_empty() && !r1_cancelled {
            sched.apply(Message::Cancel(
                ProtoRequestId(1),
                proto::request::FinishReason::Cancelled,
            ));
            r1_cancelled = true;
        }
        if r1_cancelled
            && !sched.requests.contains_key(&ProtoRequestId(1))
            && sched.groups[0].held == 0
        {
            break;
        }
    }
    assert!(
        r1_committed && sched.blocks.publishes.is_empty(),
        "request 1's prefix blocks must finish committing before request 2 arrives"
    );
    assert!(
        !sched.requests.contains_key(&ProtoRequestId(1)),
        "request 1 must finish and leave its prefix blocks cached"
    );
    assert!(
        sched.serving.contexts().shared_blocks(0).len() >= 2,
        "group 0 must cache at least two published prefix blocks"
    );

    // Request 2 arrives with the same 40-token prompt and hits the cached blocks.
    sched.apply(Message::AddRequest(
        gen_request(2, prompt),
        NonZeroU32::new(16).unwrap(),
        Vec::new(),
    ));

    let mut short_pin_misses = 0usize;
    let mut grew_after_misses = false;
    for _ in 0..48 {
        sched.step();
        flush_stamped(&mut sched, &stamped);
        for (id, req) in drain_requests(&mut pool) {
            match req {
                PoolRequest::Attach { .. } => {
                    push_completion(&mut pool, id, Completion::Attached { slot: 0 });
                }
                PoolRequest::Pin { class, keys, .. } => {
                    if short_pin_misses == 0 && keys.len() >= 2 {
                        // Miss #1: keep the first block, report the rest vanished.
                        short_pin_misses += 1;
                        push_completion(
                            &mut pool,
                            id,
                            Completion::Pinned {
                                blocks: vec![vec![Page {
                                    arena: u32::from(class),
                                    offset: 0,
                                    bytes: PAGE,
                                }]],
                                host: 0,
                            },
                        );
                    } else {
                        // Miss #2 (and any companion class pin): report zero blocks pinned so the
                        // request must recover across at least two consecutive eviction misses.
                        short_pin_misses += 1;
                        push_completion(
                            &mut pool,
                            id,
                            Completion::Pinned {
                                blocks: Vec::new(),
                                host: 0,
                            },
                        );
                    }
                }
                PoolRequest::Release { .. } => {
                    push_completion(&mut pool, id, Completion::Done);
                }
                PoolRequest::Grow { items, .. } => {
                    grew_after_misses = true;
                    for (owner, reaches) in items {
                        let through = reaches.iter().map(|&(_, t)| t).max().unwrap_or(0);
                        let blocks: Vec<(u8, u32, Vec<Page>)> = reaches
                            .iter()
                            .flat_map(|&(class, end)| {
                                (0..end).map(move |at| {
                                    (
                                        class,
                                        at,
                                        vec![Page {
                                            arena: u32::from(class),
                                            offset: u64::from(at) * PAGE,
                                            bytes: PAGE,
                                        }],
                                    )
                                })
                            })
                            .collect();
                        push_completion(
                            &mut pool,
                            id,
                            Completion::Place {
                                owner,
                                through,
                                blocks,
                            },
                        );
                    }
                }
                _ => {}
            }
        }
        if grew_after_misses && !submitted.lock().unwrap().is_empty() {
            break;
        }
    }

    assert!(
        short_pin_misses >= 2,
        "test must exercise at least two consecutive short-pin eviction misses, got {short_pin_misses}"
    );
    assert!(
        grew_after_misses,
        "request 2 must survive repeated eviction misses without rejection and reach Grow"
    );
    assert!(
        sched
            .requests
            .get(&ProtoRequestId(2))
            .is_some_and(|entry| !entry.delivery.ended),
        "request 2 must remain live after recovering from consecutive misses"
    );
    assert!(!sched.control.is_stopped());
}

/// `publish_stats_now` reports real host-tier page capacity (from `layout_classes[c].host` and
/// `opened.limits`), real used pages (from `serving.contexts().tier_blocks()`), and reclaimable
/// pages (excluding host blocks with an active in-flight load) rather than always reporting 0.
#[test]
fn host_tier_stats_report_authoritative_capacity_used_and_reclaimable_pages() {
    use std::time::Duration;

    let (mut sched, mut pool, out_rx) = make_dual_host_tier_scheduler(16);

    let take_stats = |sched: &mut Scheduler,
                      out_rx: &crossbeam_channel::Receiver<crate::scheduler::Output>,
                      now: Instant|
     -> proto::report::Pages {
        while out_rx.try_recv().is_ok() {}
        sched.publish_stats_now(now);
        let mut found = None;
        while let Ok(out) = out_rx.try_recv() {
            if let crate::scheduler::Output::Stats(report) = out {
                found = Some(report.host_pages);
            }
        }
        found.expect("publish_stats_now must emit Output::Stats")
    };

    let t0 = Instant::now();
    // 1. Before any host blocks are stored, capacity reflects the permanent host region (`32`
    //    units), while used and reclaimable start at `0`.
    let initial = take_stats(&mut sched, &out_rx, t0);
    assert_eq!(initial.capacity, 32);
    assert_eq!(initial.used, 0);
    assert_eq!(initial.reclaimable, 0);

    // 2. Seed 3 host-only blocks in the catalogue (2 matching `prompt` + 1 unrelated `extra`).
    let prompt: Vec<u32> = (900..936).collect();
    let computation = sched.serving.contexts().computation();
    let decls = sched.serving.contexts().decls().to_vec();
    let chained = hlse_core::contexts::Chained::new(
        Vec::new(),
        prompt.clone(),
        Vec::new(),
        16,
        computation,
        &decls,
    )
    .expect("chained digests");
    let block_keys: Vec<Key> = chained.block_digests()[0]
        .iter()
        .map(|d| Key(d.0))
        .collect();
    let extra_key = Key([0xEE; 32]);
    finish_listing(
        &mut sched,
        &mut pool,
        vec![
            (block_keys[0], 0u8, 16u16, 0u8, 0u64, 1u64),
            (block_keys[1], 0u8, 16u16, 0u8, 0u64, 1u64),
            (extra_key, 0u8, 16u16, 0u8, 0u64, 1u64),
        ],
    );

    let populated = take_stats(&mut sched, &out_rx, t0 + Duration::from_secs(1));
    assert_eq!(populated.capacity, 32);
    assert_eq!(populated.used, 3);
    assert_eq!(populated.reclaimable, 3);

    // 3. Submit a request hitting `block_keys[0..2]` on host tier: while their `Request::Load`s
    //    are in flight, those 2 blocks are pinned (`reclaimable == 1`, `used == 3`).
    sched.apply(Message::AddRequest(
        gen_request(1, prompt),
        NonZeroU32::new(16).unwrap(),
        Vec::new(),
    ));
    let mut load_ids = Vec::new();
    for _ in 0..4 {
        sched.step();
        for (id, req) in drain_requests(&mut pool) {
            match req {
                PoolRequest::Attach { .. } => {
                    push_completion(&mut pool, id, Completion::Attached { slot: 0 });
                }
                PoolRequest::Load { class: 0, .. } => {
                    load_ids.push(id);
                }
                _ => {}
            }
        }
        if load_ids.len() == 2 {
            break;
        }
    }
    assert_eq!(
        load_ids.len(),
        2,
        "host-hitting request must start 2 Request::Loads"
    );

    let loading = take_stats(&mut sched, &out_rx, t0 + Duration::from_secs(2));
    assert_eq!(loading.capacity, 32);
    assert_eq!(loading.used, 3);
    assert_eq!(loading.reclaimable, 1);

    // 4. End the request and evict 2 host-tier blocks via `Message::EvictHost`:
    //    `used` and `reclaimable` drop to 1 while `capacity` stays 32.
    for id in load_ids {
        push_completion(&mut pool, id, Completion::Failed);
    }
    sched.apply(Message::Cancel(
        ProtoRequestId(1),
        proto::request::FinishReason::Cancelled,
    ));
    sched.step();
    let _ = drain_requests(&mut pool);
    let (freed_tx, freed_rx) = crossbeam_channel::bounded(1);
    sched.apply(Message::EvictHost(0, 2, freed_tx));
    sched.step();
    let evictions = host_evictions(&drain_requests(&mut pool));
    assert_eq!(evictions.len(), 1, "EvictHost must emit one pool eviction");
    assert_eq!(evictions[0].1.len(), 2);
    push_completion(
        &mut pool,
        evictions[0].0,
        Completion::Evicted {
            keys: evictions[0].1.clone(),
        },
    );
    sched.step();
    assert_eq!(freed_rx.try_recv(), Ok(2));

    let after_evict = take_stats(&mut sched, &out_rx, t0 + Duration::from_secs(3));
    assert_eq!(after_evict.capacity, 32);
    assert_eq!(after_evict.used, 1);
    assert_eq!(after_evict.reclaimable, 1);
}

/// Steady-state permanent `host_tier = true` LRU eviction:
/// 1. Fill the 32-unit permanent host region with 32 host-only blocks (`k[0..32]`).
/// 2. Hit `k[0]` and `k[1]` via a real `Request::Load` so `touch_host_lru` promotes them to MRU.
/// 3. Demote 2 new device-only blocks (`new_a`, `new_b`) with unreserved `Message::Demote`:
///    - `flush_stores` must proactively emit `Request::EvictHost` for the oldest untouched LRU
///      victims (`k[2]`, `k[3]`)—never the recently loaded `k[0]` / `k[1]`—and defer
///      `Request::Store` while the `Lane::Cold` eviction is in flight so `Lane::Hot` never
///      overtakes it into a `Shortage`.
///    - Once `Completion::Evicted` arrives, `host_evicted` immediately flushes `Request::Store`
///      for `new_a` and `new_b`, which complete as `Completion::Stored`, leaving `k[0]`, `k[1]`,
///      `new_a`, and `new_b` resident on host tier at `32 / 32` capacity.
#[test]
fn steady_state_host_tier_evicts_lru_blocks_when_full_and_preserves_recently_hit_blocks() {
    const SEG_UNITS: u32 = 16;
    let (mut sched, mut pool, _out_rx) = make_dual_host_tier_scheduler(SEG_UNITS);

    let prompt: Vec<u32> = (1000..1036).collect();
    let computation = sched.serving.contexts().computation();
    let decls = sched.serving.contexts().decls().to_vec();
    let chained = hlse_core::contexts::Chained::new(
        Vec::new(),
        prompt.clone(),
        Vec::new(),
        16,
        computation,
        &decls,
    )
    .expect("chained digests");
    let hit_keys: Vec<Key> = chained.block_digests()[0]
        .iter()
        .map(|d| Key(d.0))
        .collect();
    assert_eq!(hit_keys.len(), 2);

    // Build 32 host-only blocks in insertion order: `hit_keys[0], hit_keys[1], filler[0..30]`.
    let fillers: Vec<Key> = (2u8..32u8).map(|i| Key([i; 32])).collect();
    let new_a = Key([0xD0; 32]);
    let new_b = Key([0xD1; 32]);
    let mut listing = Vec::with_capacity(34);
    listing.push((hit_keys[0], 0u8, 16u16, 0u8, 0u64, 1u64));
    listing.push((hit_keys[1], 0u8, 16u16, 0u8, 0u64, 1u64));
    for &key in &fillers {
        listing.push((key, 0u8, 16u16, 0u8, 0u64, 1u64));
    }
    // Two device-only blocks that will be demoted into the full 32-unit permanent host region.
    listing.push((new_a, 0u8, 16u16, 0u8, 1u64, 0u64));
    listing.push((new_b, 0u8, 16u16, 0u8, 1u64, 0u64));
    finish_listing(&mut sched, &mut pool, listing);
    assert_eq!(sched.serving.contexts().tier_blocks().count(), 32);

    // Promote `hit_keys[0]` and `hit_keys[1]` to MRU via a real host-tier `Request::Load` hit.
    sched.apply(Message::AddRequest(
        gen_request(1, prompt),
        NonZeroU32::new(16).unwrap(),
        Vec::new(),
    ));
    let mut load_ids = Vec::new();
    for _ in 0..4 {
        sched.step();
        for (id, req) in drain_requests(&mut pool) {
            match req {
                PoolRequest::Attach { .. } => {
                    push_completion(&mut pool, id, Completion::Attached { slot: 0 });
                }
                PoolRequest::Load { class: 0, .. } => {
                    load_ids.push(id);
                }
                _ => {}
            }
        }
        if load_ids.len() == 2 {
            break;
        }
    }
    assert_eq!(load_ids.len(), 2);
    for id in load_ids {
        push_completion(&mut pool, id, Completion::Loaded);
    }
    sched.step();
    let _ = drain_requests(&mut pool);

    // Cancel request 1 and release its device pages so `hit_keys[0..2]` are no longer loading.
    sched.apply(Message::Cancel(
        ProtoRequestId(1),
        proto::request::FinishReason::Cancelled,
    ));
    sched.step();
    for (id, req) in drain_requests(&mut pool) {
        if matches!(req, PoolRequest::Release { .. }) {
            push_completion(&mut pool, id, Completion::Done);
        }
    }
    sched.step();
    let _ = drain_requests(&mut pool);

    // Demote the 2 device-only blocks (`new_a`, `new_b`) into the 32/32 full permanent host tier.
    let (demote_tx, demote_rx) = crossbeam_channel::bounded(1);
    sched.apply(Message::Demote(1, 0, demote_tx));
    sched.step();
    let reqs = drain_requests(&mut pool);

    // `flush_stores` MUST emit `Request::EvictHost` for the 2 oldest untouched fillers
    // (`fillers[0]`, `fillers[1]`) and MUST NOT submit `Request::Store` yet while the `Lane::Cold`
    // eviction is in flight.
    assert!(
        reqs.iter()
            .all(|(_, r)| !matches!(r, PoolRequest::Store { .. })),
        "unreserved Store must wait for in-flight LRU EvictHost so Lane::Hot never overtakes Lane::Cold"
    );
    let evictions = host_evictions(&reqs);
    assert_eq!(evictions.len(), 1);
    assert_eq!(
        evictions[0].1,
        vec![fillers[0], fillers[1]],
        "LRU eviction must pick the 2 oldest untouched blocks and preserve recently loaded hit_keys"
    );

    // Complete the LRU eviction: `host_evicted` must immediately flush `Request::Store` for both
    // `new_a` and `new_b`.
    push_completion(
        &mut pool,
        evictions[0].0,
        Completion::Evicted {
            keys: evictions[0].1.clone(),
        },
    );
    sched.step();
    let store_reqs: Vec<(PoolRequestId, Vec<Key>)> = drain_requests(&mut pool)
        .into_iter()
        .filter_map(|(id, req)| match req {
            PoolRequest::Store { keys, .. } => Some((id, keys)),
            _ => None,
        })
        .collect();
    assert_eq!(store_reqs.len(), 1);
    let mut stored_keys = store_reqs[0].1.clone();
    stored_keys.sort();
    let mut expected_new = vec![new_a, new_b];
    expected_new.sort();
    assert_eq!(stored_keys, expected_new);

    push_completion(
        &mut pool,
        store_reqs[0].0,
        Completion::Stored {
            keys: store_reqs[0].1.clone(),
        },
    );
    sched.step();
    let _ = drain_requests(&mut pool);
    assert!(demote_rx.try_recv().is_ok());

    // Final host-tier membership: 32/32 blocks, with `hit_keys[0..2]`, `new_a`, and `new_b`
    // retained and `fillers[0..2]` evicted.
    let contexts = sched.serving.contexts();
    assert_eq!(contexts.tier_blocks().count(), 32);
    assert!(contexts.has_tier_block(&hlse_core::key::Key(hit_keys[0].0)));
    assert!(contexts.has_tier_block(&hlse_core::key::Key(hit_keys[1].0)));
    assert!(contexts.has_tier_block(&hlse_core::key::Key(new_a.0)));
    assert!(contexts.has_tier_block(&hlse_core::key::Key(new_b.0)));
    assert!(!contexts.has_tier_block(&hlse_core::key::Key(fillers[0].0)));
    assert!(!contexts.has_tier_block(&hlse_core::key::Key(fillers[1].0)));
}

/// Reactive fallback on `Completion::Shortage` when a shared permanent host region is filled by a
/// sibling session (so this scheduler's own `used < capacity` does not trigger proactive eviction):
/// receiving `Completion::Shortage` for an unreserved permanent-host store must immediately trigger
/// LRU `Request::EvictHost` for the oldest resident host block so subsequent stores succeed.
#[test]
fn steady_state_host_tier_shortage_triggers_reactive_lru_eviction() {
    const SEG_UNITS: u32 = 16;
    let (mut sched, mut pool, _out_rx) = make_dual_host_tier_scheduler(SEG_UNITS);

    let oldest = Key([0x11; 32]);
    let newer = Key([0x22; 32]);
    let device_only = Key([0x33; 32]);
    finish_listing(
        &mut sched,
        &mut pool,
        vec![
            (oldest, 0u8, 16u16, 0u8, 0u64, 1u64),
            (newer, 0u8, 16u16, 0u8, 0u64, 1u64),
            (device_only, 0u8, 16u16, 0u8, 1u64, 0u64),
        ],
    );

    // Local `used == 2 < 32`, so `Request::Store` is submitted immediately without proactive
    // eviction.
    let (demote_tx, _demote_rx) = crossbeam_channel::bounded(1);
    sched.apply(Message::Demote(1, 0, demote_tx));
    sched.step();
    let store_id = drain_requests(&mut pool)
        .into_iter()
        .find_map(|(id, req)| match req {
            PoolRequest::Store { keys, .. } if keys == vec![device_only] => Some(id),
            _ => None,
        })
        .expect("unreserved Store submitted when local used < capacity");

    // Simulate a sibling session having filled the shared host region: pool replies `Shortage`.
    push_completion(
        &mut pool,
        store_id,
        Completion::Shortage {
            owner: None,
            rollback_pages: Vec::new(),
        },
    );
    sched.step();
    let evictions = host_evictions(&drain_requests(&mut pool));
    assert_eq!(
        evictions.len(),
        1,
        "Shortage on permanent host tier must trigger reactive LRU EvictHost"
    );
    assert_eq!(evictions[0].1, vec![oldest]);
}
