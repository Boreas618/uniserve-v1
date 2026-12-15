//! Cross-layout shared-prefix seeding unit tests.

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::num::NonZeroU32;
use std::sync::{Arc, Mutex, OnceLock};

use arc_swap::ArcSwap;
use crossbeam_channel::unbounded;
use hlse_core::contexts::{Chained, KeyForm};
use proto::config::{DeviceKind, SchedulerConfig, WorkerGroupConfig};
use proto::request::{GenerationLimits, GenerationRequest, Request, RequestId};
use service::lock;
use storage::runtime::{
    Class, Completion, Context, Group, GroupId, Medium, Open, Opened, OwnerId, Region, Registers,
    Request as PoolRequest, RequestId as PoolRequestId, Segments, TransportCode, VERSIONS,
};
use storage::{Key, QueuePair};

use super::*;
use crate::batch::capacity::CapturedShapes;
use crate::batch::{Generations, Numerics, ScheduleOutput, Shape, StepMode};
use crate::scheduler::serving::isolation_salt;
use crate::scheduler::tests::{built_in, capacity, tuned};
use crate::scheduler::{Executor, Message, Scheduler};
use hlse_core::contexts::ContextDecl;

struct DummyExecutor {
    stamped: Arc<Mutex<Vec<PoolRequest>>>,
}

impl DummyExecutor {
    fn new() -> (Self, Arc<Mutex<Vec<PoolRequest>>>) {
        let stamped = Arc::new(Mutex::new(Vec::new()));
        (
            Self {
                stamped: Arc::clone(&stamped),
            },
            stamped,
        )
    }
}

impl Executor for DummyExecutor {
    fn submit(&self, _batch: ScheduleOutput) {}

    fn map(&self, _: GroupId, _: Vec<crate::scheduler::Mapping>) {}

    fn stamp(&self, _group: GroupId, requests: Vec<PoolRequest>) {
        lock(&self.stamped).extend(requests);
    }
}

fn take_stamped(stamped: &Mutex<Vec<PoolRequest>>) -> Vec<PoolRequest> {
    std::mem::take(&mut *lock(stamped))
}

fn cached_builtins() -> registry::Module {
    static BUILTINS: OnceLock<registry::Module> = OnceLock::new();
    BUILTINS.get_or_init(|| built_in().0).clone()
}

fn hybrid_scheduler(
    epoch: u64,
    session: u32,
    seed_byte: u8,
    numerics_byte: u8,
    page_scale: u64,
    host_tier: bool,
    prefix_caching: bool,
) -> (Scheduler, QueuePair, Arc<Mutex<Vec<PoolRequest>>>) {
    let mut pool_pair = QueuePair::create(1 << 20, 1).expect("QueuePair::create");
    let sched_pair = QueuePair::open(pool_pair.duplicate().expect("QueuePair::duplicate"), true)
        .expect("QueuePair::open");
    let mut scratch = Vec::new();
    while pool_pair.next_request(&mut scratch).expect("drain init") {}

    let block_size = 4u32;
    let host_region = host_tier.then_some((1u8, 1u32));
    let classes = vec![
        // Class 0: full-attention appended KV (`after = 0`)
        Class {
            units: 1,
            host: host_region,
            tensors: [1; 32],
            encoding: [seed_byte; 32],
            context: Some(Context::Appended {
                positions: block_size,
            }),
            pages: vec![(64 * page_scale, 64)],
        },
        // Class 1: overwritten recurrent state
        Class {
            units: 2,
            host: host_region,
            tensors: [2; 32],
            encoding: [seed_byte.wrapping_add(1); 32],
            context: Some(Context::Overwritten),
            pages: vec![(128 * page_scale, 64)],
        },
        // Class 2: appended MTP drafter (`after = 1`)
        Class {
            units: 1,
            host: host_region,
            tensors: [3; 32],
            encoding: [seed_byte.wrapping_add(2); 32],
            context: Some(Context::Appended {
                positions: block_size,
            }),
            pages: vec![(64 * page_scale, 64)],
        },
        // Class 3: trajectory class (no context)
        Class {
            units: 0,
            host: None,
            tensors: [0; 32],
            encoding: [0; 32],
            context: None,
            pages: Vec::new(),
        },
    ];
    let mut regions = vec![Region {
        name: format!("kv-e{epoch}"),
        tier: Medium::Device,
        space: format!("kv-e{epoch}"),
        unit_bytes: 64,
        part_bytes: 64,
        reserved: 0,
        units: 1024,
        limit: 1024,
        segments: Vec::new(),
        memory: String::new(),
    }];
    let mut opened_regions = vec![(0u8, 1024u32)];
    let mut limits = vec![1024u32];
    if host_tier {
        regions.push(Region {
            name: format!("host-e{epoch}"),
            tier: Medium::Host,
            space: format!("host-e{epoch}"),
            unit_bytes: 64,
            part_bytes: 64,
            reserved: 0,
            units: 1024,
            limit: 1024,
            segments: Vec::new(),
            memory: String::new(),
        });
        opened_regions.push((1u8, 1024u32));
        limits.push(1024u32);
    }
    let open = Open {
        oldest: VERSIONS.oldest(),
        newest: Some(VERSIONS.newest()),
        epoch,
        trial: false,
        regions,
        classes,
        trajectory: 3,
        groups: vec![Group {
            id: GroupId(0),
            memory: format!("mem-e{epoch}"),
            slots: 16,
            regions: vec![vec![0], vec![0], vec![0], Vec::new()],
            receives: Vec::new(),
            parts: Vec::new(),
        }],
        schedulers: vec![vec![GroupId(0)]],
    };
    let opened = Opened {
        regions: opened_regions,
        segments: vec![Segments::default(); open.regions.len()],
        limits,
        registers: vec![Registers { completed: vec![0] }],
        session,
        version: Some(VERSIONS.newest()),
        transports: vec![TransportCode(0)],
    };

    let mut cap = capacity();
    cap.kv_cache = Some(Default::default());
    cap.functions.insert("prefill".to_owned(), 16);
    cap.functions.insert("decode".to_owned(), 16);
    cap.buckets = CapturedShapes::from(vec![
        Shape::decode(16, true),
        Shape::prefill(16, 64, StepMode::PREFILL_OUTPUT),
    ]);
    cap.cache_groups = vec![
        (ContextDecl::append(), 0),
        (ContextDecl::overwrite(), 0),
        (ContextDecl::append().after(1), 0),
    ];
    cap.seeds = vec![
        Key([seed_byte; 32]),
        Key([seed_byte; 32]),
        Key([seed_byte; 32]),
    ];

    let group_cfg = WorkerGroupConfig::data_parallel(
        &["localhost".to_owned()],
        DeviceKind::Cpu,
        1,
        1,
        2,
        BTreeMap::new(),
    )
    .remove(0);

    let tuning_arc = tuned();
    let mut tuning = (**tuning_arc.load()).clone();
    tuning.prefix_caching = prefix_caching;
    let tuning_arc = Arc::new(ArcSwap::from_pointee(tuning));

    let builtins = cached_builtins();
    let (executor, stamped) = DummyExecutor::new();
    let (out_tx, _out_rx) = unbounded();
    let sched = Scheduler::new(
        SchedulerConfig {
            max_running_requests: 16,
            ..Default::default()
        },
        GenerationLimits::default(),
        &open,
        &opened,
        0,
        sched_pair,
        vec![(group_cfg, cap)],
        (builtins, None, Numerics(Key([numerics_byte; 32]))),
        Box::new(executor),
        out_tx,
        Arc::new(Generations::new(1, 1)),
        tuning_arc,
    )
    .expect("construct hybrid test scheduler");
    (sched, pool_pair, stamped)
}

fn drain_requests(pool: &mut QueuePair) -> Vec<(PoolRequestId, PoolRequest)> {
    let mut out = Vec::new();
    let mut record = Vec::new();
    while pool.next_request(&mut record).expect("next_request") {
        out.push(PoolRequest::decode(&record).expect("decode PoolRequest"));
    }
    out
}

fn push_completion(pool: &mut QueuePair, id: PoolRequestId, completion: Completion) {
    let mut record = Vec::new();
    completion.encode(id, &mut record);
    assert!(pool.complete(&record).expect("complete"));
}

fn finish_initial_list(
    sched: &mut Scheduler,
    pool: &mut QueuePair,
    keys: Vec<(Key, u8, u16, u8, u64, u64)>,
) {
    sched.step();
    let reqs = drain_requests(pool);
    if let Some(list_id) = reqs
        .iter()
        .find_map(|(id, req)| matches!(req, PoolRequest::List).then_some(*id))
    {
        push_completion(pool, list_id, Completion::Listing { keys });
        sched.step();
        let _ = drain_requests(pool);
    } else if !keys.is_empty() {
        sched.apply(Message::Relist);
        let reqs = drain_requests(pool);
        let list_id = reqs
            .iter()
            .find_map(|(id, req)| matches!(req, PoolRequest::List).then_some(*id))
            .expect("Relist submits Request::List");
        push_completion(pool, list_id, Completion::Listing { keys });
        sched.step();
        let _ = drain_requests(pool);
    }
}

/// End-to-end pure-CPU behavioral test of cross-layout shared-prefix seeding across a hybrid
/// model (appended KV, overwritten recurrent-state checkpoint, and `after = 1` lookahead):
/// 1. Predecessor holds 2 active requests sharing a 3-block (12-token) prefix + 1 `after`
///    token, with appended blocks resident on device and the boundary overwritten snapshot in
///    the host tier;
/// 2. `Message::PinSharedPrefixes` deduplicates both requests into 1 helper owner, pins the
///    appended blocks on device, loads the overwritten snapshot from host tier (via `Copy` +
///    `Finish`), and returns the verified `PinnedSharedPrefix`;
/// 3. Target (`TP2`, distinct `key_root` & `lend_root`, identical `Numerics`) receives
///    `Message::SeedSharedPrefixes`, submits `Import` from the predecessor helper owner,
///    computes target-rooted digests under target's own `key_root`, submits
///    `Request::Commit { after: [] }` for every appended block + overwritten `KeyForm::Snapshot`,
///    detaches its helper owner, and refreshes its catalogue so `target.serving.contexts()`
///    knows ALL seeded blocks + `KeyForm::Snapshot` BEFORE replying;
/// 4. `Message::UnpinSharedPrefixes` detaches the predecessor helper owner cleanly.
#[test]
fn cross_layout_prefix_seed_pins_imports_commits_and_learns_catalogue_including_overwritten_snapshot()
 {
    // Predecessor models TP4 (`page_scale = 1`); target models TP2 (`page_scale = 2`), where
    // per-rank `ContextDecl::bytes_per_position` doubles across layouts.
    let (mut pred, mut pred_pool, pred_stamped) =
        hybrid_scheduler(1, 10, 0x11, 0xAA, 1, true, true);
    let (mut target, mut target_pool, target_stamped) =
        hybrid_scheduler(2, 20, 0x22, 0xAA, 2, false, true);
    assert_ne!(
        pred.serving.contexts().decls(),
        target.serving.contexts().decls(),
        "cross-TP target must have distinct per-rank bytes_per_position"
    );
    assert!(decls_keying_compatible(
        pred.serving.contexts().decls(),
        target.serving.contexts().decls()
    ));

    // Shared 13-token prefix (`3 * 4 + 1 = 13`, covering `blocks = 3` for both `after = 0` KV
    // and `after = 1` MTP) plus distinct per-request suffixes.
    let shared: Vec<u32> = (100..113).collect();
    let mut prompt1 = shared.clone();
    prompt1.extend([201, 202, 203, 204]);
    let mut prompt2 = shared.clone();
    prompt2.extend([301, 302, 303, 304]);

    // Pre-populate predecessor's catalogue: appended classes 0 & 2 on device (held=1, host=0),
    // overwritten class 1 boundary snapshot at k=3 in host tier (held=0, host=1).
    let pred_root = pred.key_root(0);
    let pred_salt = isolation_salt(Some(42), 0);
    let pred_ver = pred.serving.contexts().computation();
    let pred_decls = pred.serving.contexts().decls().to_vec();
    let pred_chain = Chained::new(
        pred_salt,
        shared.clone(),
        Vec::new(),
        4,
        pred_ver,
        &pred_decls,
    )
    .expect("pred Chained");

    let mut pred_catalogue = Vec::new();
    for &d in &pred_chain.block_digests()[0] {
        pred_catalogue.push((Key(d.0), 0u8, 4u16, 0u8, 1u64, 0u64));
    }
    for &d in &pred_chain.block_digests()[2] {
        pred_catalogue.push((Key(d.0), 2u8, 4u16, 0u8, 1u64, 0u64));
    }
    let pred_snap = pred_chain
        .snapshot_digest(pred_ver, 1, 3)
        .expect("pred snapshot k=3");
    // Put the overwritten snapshot in host tier (`held = 0, hosts = 1`).
    pred_catalogue.push((Key(pred_snap.0), 1u8, 4u16, 0u8, 0u64, 1u64));
    finish_initial_list(&mut pred, &mut pred_pool, pred_catalogue);
    // Ensure `pred`'s serving contexts holds the snapshot in `tier` under `KeyForm::Snapshot`
    // regardless of current `tier.rs` Snapshot classification.
    pred.take(hlse_core::serving::Catalogue::learned(
        0,
        Vec::new(),
        vec![(pred_snap, 1, KeyForm::Snapshot)],
    ));
    pred.perform();

    // Target opens with an empty prefix catalogue (`learned = 0`), just like Stage 3/4.
    finish_initial_list(&mut target, &mut target_pool, Vec::new());
    assert_eq!(target.serving.contexts().shared_blocks(0).len(), 0);

    // Insert 2 active running requests on predecessor sharing `shared` under isolation 42.
    for (req_id, prompt) in [(1u64, prompt1), (2u64, prompt2)] {
        let mut gen_req = GenerationRequest {
            request_id: RequestId(req_id),
            trace: 0,
            prompt_token_ids: prompt,
            multimodal_inputs: Default::default(),
            sampling: Default::default(),
            max_und_tokens: 16,
            priority: 0,
            cache: Default::default(),
            generated_token_ids: Vec::new(),
            adapter: 0,
            transfer: false,
            lend: None,
            extras: Default::default(),
        };
        gen_req.cache.isolation_key = Some(42);
        pred.apply(Message::AddRequest(
            Request::Generation(Box::new(gen_req)),
            NonZeroU32::new(8).expect("non-zero"),
            Vec::new(),
        ));
        pred.requests.homes.insert(RequestId(req_id), 0);
        if let Some(entry) = pred.requests.get_mut(&RequestId(req_id)) {
            entry.binding.cached = 12;
        }
    }
    assert_eq!(pred.requests.len(), 2, "both predecessor requests accepted");
    // Treat both requests as already admitted & running so `pred.step()` drives only
    // `PinSharedPrefixes` without re-admitting them from `waiting`.
    pred.requests.waiting.clear();
    let _ = drain_requests(&mut pred_pool);

    // 1. Predecessor pins/loads deduplicated shared prefix. Because `Request::Load` reserves a
    //    full ring in `Pair::response_bytes`, `Attach` + `Pin` post first and `Load` posts on
    //    the next `step()` once those completions arrive.
    let (pin_tx, pin_rx) = crossbeam_channel::bounded(1);
    pred.apply(Message::PinSharedPrefixes(pin_tx));
    pred.step();
    let mut helper_owner = None;
    let mut load_copy_id = None;
    for _round in 0..4 {
        let reqs = drain_requests(&mut pred_pool);
        if reqs.is_empty() {
            break;
        }
        for (id, req) in reqs {
            match req {
                PoolRequest::Attach { owner, .. } => {
                    helper_owner = Some(owner);
                    push_completion(&mut pred_pool, id, Completion::Attached { slot: 5 });
                }
                PoolRequest::Pin { keys, .. } => {
                    let blocks = vec![vec![]; keys.len()];
                    push_completion(&mut pred_pool, id, Completion::Pinned { blocks, host: 0 });
                }
                PoolRequest::Load { class, at, .. } => {
                    assert_eq!(class, 1);
                    assert_eq!(at, 3);
                    load_copy_id = Some(id);
                    push_completion(
                        &mut pred_pool,
                        id,
                        Completion::Copy {
                            group: GroupId(0),
                            keys: vec![Key(pred_snap.0)],
                            from: Vec::new(),
                            to: Vec::new(),
                            encodings: None,
                            parts: Vec::new(),
                        },
                    );
                }
                other => panic!("unexpected predecessor request: {other:?}"),
            }
        }
        pred.step();
        if load_copy_id.is_some() {
            break;
        }
    }
    let helper_owner = helper_owner.expect("predecessor attached helper owner");
    let load_copy_id = load_copy_id.expect("predecessor issued host Load for snapshot");
    assert!(pin_rx.try_recv().is_err());

    // Complete the worker's `Request::Finish { copy }` for the snapshot host Load.
    pred.apply(Message::Submit(vec![PoolRequest::Finish {
        copy: load_copy_id,
        ok: true,
        after: Vec::new(),
    }]));
    pred.step();
    let finish_reqs = drain_requests(&mut pred_pool);
    assert_eq!(finish_reqs.len(), 1);
    assert!(matches!(finish_reqs[0].1, PoolRequest::Finish { .. }));
    push_completion(&mut pred_pool, finish_reqs[0].0, Completion::Loaded);
    pred.step();

    let pinned = pin_rx
        .try_recv()
        .expect("predecessor replied with pinned prefix");
    assert_eq!(
        pinned.len(),
        1,
        "two requests sharing prefix must deduplicate to 1"
    );
    assert_eq!(pinned[0].pred_owner, helper_owner);
    assert_eq!(pinned[0].blocks, 3);
    assert_eq!(pinned[0].prompt_prefix, shared);
    assert_eq!(pinned[0].tables, vec![(0, 0, 3), (1, 3, 1), (2, 0, 3)]);

    // 2. Target seeds from `pinned`.
    let (seed_tx, seed_rx) = crossbeam_channel::bounded(1);
    target.apply(Message::SeedSharedPrefixes(pinned.clone(), seed_tx));
    target.step();
    let reqs = drain_requests(&mut target_pool);
    let mut seed_owner = None;
    for (id, req) in reqs {
        match req {
            PoolRequest::Attach { owner, .. } => {
                seed_owner = Some(owner);
                push_completion(&mut target_pool, id, Completion::Attached { slot: 1 });
            }
            PoolRequest::Import {
                owner,
                tables,
                lender,
                ..
            } => {
                assert_eq!(Some(owner), seed_owner);
                assert_eq!(lender.session, 10);
                assert_eq!(lender.owner, helper_owner);
                assert_eq!(tables, vec![(0, 0, 3), (1, 3, 1), (2, 0, 3)]);
                push_completion(
                    &mut target_pool,
                    id,
                    Completion::Imported { pages: Vec::new() },
                );
            }
            other => panic!("unexpected target import request: {other:?}"),
        }
    }
    let seed_owner = seed_owner.expect("target attached seed_owner");
    target.step();

    // Target must now submit 7 `Request::Commit { after: [] }` under target's OWN `key_root`
    // (3 class-0 + 1 class-1 snapshot + 3 class-2 MTP).
    let target_root = target.key_root(0);
    assert_ne!(target_root, pred_root);
    let target_salt = isolation_salt(Some(42), 0);
    let target_ver = target.serving.contexts().computation();
    let target_decls = target.serving.contexts().decls().to_vec();
    let target_chain = Chained::new(
        target_salt,
        shared,
        Vec::new(),
        4,
        target_ver,
        &target_decls,
    )
    .expect("target Chained");
    let target_snap = target_chain
        .snapshot_digest(target_ver, 1, 3)
        .expect("target snapshot k=3");

    let commit_reqs = drain_requests(&mut target_pool);
    assert_eq!(commit_reqs.len(), 7);
    let mut committed_keys = BTreeSet::new();
    let mut class0_order = Vec::new();
    let mut class2_order = Vec::new();
    let mut target_catalogue = Vec::new();
    for (id, req) in commit_reqs {
        match req {
            PoolRequest::Commit {
                owner,
                class,
                at,
                key,
                tokens,
                after,
            } => {
                assert_eq!(owner, seed_owner);
                assert_eq!(tokens, 4);
                assert!(after.is_empty(), "imported commit must carry empty `after`");
                if class == 0 {
                    class0_order.push(at);
                } else if class == 2 {
                    class2_order.push(at);
                }
                committed_keys.insert((class, at, key));
                target_catalogue.push((key, class, tokens, 0u8, 1u64, 0u64));
                push_completion(&mut target_pool, id, Completion::Committed);
            }
            other => panic!("expected Commit, got {other:?}"),
        }
    }
    assert_eq!(
        class0_order,
        vec![2, 1, 0],
        "seeded appended KV blocks must commit leaf-first so block 0 lands at the newest LRU end"
    );
    assert_eq!(
        class2_order,
        vec![2, 1, 0],
        "seeded appended MTP blocks must commit leaf-first so block 0 lands at the newest LRU end"
    );
    for i in 0..3 {
        assert!(committed_keys.contains(&(0, i as u32, Key(target_chain.block_digests()[0][i].0))));
        assert!(committed_keys.contains(&(2, i as u32, Key(target_chain.block_digests()[2][i].0))));
    }
    assert!(committed_keys.contains(&(1, 3, Key(target_snap.0))));
    target.step();

    // Target must now stamp `Detach` of `seed_owner` via executor and issue `Request::List`
    // before replying.
    assert!(
        seed_rx.try_recv().is_err(),
        "must wait for catalogue refresh before replying"
    );
    let stamped_detach = take_stamped(&target_stamped);
    assert_eq!(stamped_detach.len(), 1);
    assert!(matches!(
        stamped_detach[0],
        PoolRequest::Detach { owner, .. } if owner == seed_owner
    ));
    target.apply(Message::Submit(stamped_detach));
    target.step();

    let mut saw_detach = false;
    let mut saw_list = false;
    for _round in 0..4 {
        let finish_reqs = drain_requests(&mut target_pool);
        if finish_reqs.is_empty() {
            break;
        }
        for (id, req) in finish_reqs {
            match req {
                PoolRequest::Detach { owner, .. } => {
                    assert_eq!(owner, seed_owner);
                    saw_detach = true;
                    push_completion(&mut target_pool, id, Completion::Done);
                }
                PoolRequest::List => {
                    saw_list = true;
                    push_completion(
                        &mut target_pool,
                        id,
                        Completion::Listing {
                            keys: target_catalogue.clone(),
                        },
                    );
                }
                other => panic!("expected Detach/List, got {other:?}"),
            }
        }
        target.step();
        if saw_detach && saw_list {
            break;
        }
    }
    assert!(saw_detach && saw_list);

    let summary = seed_rx.try_recv().expect("target replied with SeedSummary");
    assert_eq!(summary.prefixes, 1);
    assert_eq!(summary.imported_blocks, 7);
    assert_eq!(summary.committed_blocks, 7);

    // Verify target's serving machine learned ALL 7 blocks including `KeyForm::Snapshot`!
    let learned: HashMap<hlse_core::key::Key, KeyForm> = target
        .serving
        .contexts()
        .shared_blocks(0)
        .map(|(k, s)| (k, s.form))
        .collect();
    assert_eq!(learned.len(), 7);
    assert_eq!(learned.get(&target_snap), Some(&KeyForm::Snapshot));
    for i in 0..3 {
        assert_eq!(
            learned.get(&target_chain.block_digests()[0][i]),
            Some(&KeyForm::Prefix)
        );
        assert_eq!(
            learned.get(&target_chain.block_digests()[2][i]),
            Some(&KeyForm::Prefix)
        );
    }

    // Verify the seeded overwritten snapshot is anchored to the final appended prefix block
    // (`index = 2`) and that LRU eviction order gives up leaf block `2` ahead of root block `0`.
    let snap_id = target
        .blocks
        .catalogue
        .id_of(&Key(target_snap.0))
        .expect("target tracks seeded snapshot identity");
    let last_app_key = Key(target_chain.block_digests()[0][2].0);
    assert!(
        target
            .blocks
            .catalogue
            .is_shared_prefix_snapshot(snap_id, |k| usize::from(*k == last_app_key) * 2),
        "seeded overwritten snapshot must be anchored to final appended prefix block"
    );
    let root_id = target
        .blocks
        .catalogue
        .id_of(&Key(target_chain.block_digests()[0][0].0))
        .expect("target tracks root block 0");
    let leaf_id = target
        .blocks
        .catalogue
        .id_of(&last_app_key)
        .expect("target tracks leaf block 2");
    let oldest_class0: Vec<usize> = target
        .blocks
        .catalogue
        .oldest_unheld_skipping(0, 3, |_| 0, |_| false)
        .into_iter()
        .map(|(id, _)| id)
        .collect();
    assert_eq!(
        oldest_class0.first().copied(),
        Some(leaf_id),
        "leaf block 2 must sit at the oldest LRU end ahead of root block 0"
    );
    assert_eq!(
        oldest_class0.last().copied(),
        Some(root_id),
        "root block 0 must sit at the newest LRU end behind leaf block 2"
    );

    // 3. Unpin stamps and detaches predecessor helper owner cleanly.
    pred.apply(Message::UnpinSharedPrefixes(vec![helper_owner]));
    let pred_detach = take_stamped(&pred_stamped);
    assert_eq!(pred_detach.len(), 1);
    assert!(matches!(
        pred_detach[0],
        PoolRequest::Detach { owner, .. } if owner == helper_owner
    ));
    pred.apply(Message::Submit(pred_detach));
    pred.step();
    let unpin_reqs = drain_requests(&mut pred_pool);
    assert_eq!(unpin_reqs.len(), 1);
    assert!(matches!(
        unpin_reqs[0].1,
        PoolRequest::Detach { owner, .. } if owner == helper_owner
    ));
}

/// When a cross-layout `Request::Import` fails/refuses (e.g. arena shortage or incompatible
/// copy manifest), `SeedSharedPrefixes` must still detach its temporary `seed_owner` cleanly
/// and reply `committed_blocks == 0` without leaking group slots.
#[test]
fn failed_seed_import_detaches_seed_owner_and_reports_zero_committed() {
    let (mut target, mut target_pool, target_stamped) =
        hybrid_scheduler(2, 20, 0x22, 0xAA, 2, false, true);
    finish_initial_list(&mut target, &mut target_pool, Vec::new());
    let held_before = target.groups[0].held;

    let pinned = PinnedSharedPrefix {
        pred_session: 10,
        pred_owner: OwnerId(99),
        pred_lend_root: [0xFF; 32],
        pred_numerics: Numerics(Key([0xAA; 32])),
        block_size: 4,
        contexts: vec![0, 1, 2],
        overwritten: vec![1],
        decls: target.serving.contexts().decls().to_vec(),
        prompt_prefix: (0..13).collect(),
        isolation_key: None,
        adapter: 0,
        blocks: 3,
        tables: vec![(0, 0, 3), (1, 3, 1), (2, 0, 3)],
        covered_owners: Vec::new(),
    };

    let (tx, rx) = crossbeam_channel::bounded(1);
    target.apply(Message::SeedSharedPrefixes(vec![pinned], tx));
    target.step();
    let reqs = drain_requests(&mut target_pool);
    let mut seed_owner = None;
    for (id, req) in reqs {
        match req {
            PoolRequest::Attach { owner, .. } => {
                seed_owner = Some(owner);
                push_completion(&mut target_pool, id, Completion::Attached { slot: 1 });
            }
            PoolRequest::Import { .. } => {
                push_completion(&mut target_pool, id, Completion::Failed);
            }
            other => panic!("unexpected request: {other:?}"),
        }
    }
    let seed_owner = seed_owner.expect("seed_owner attached");
    target.step();

    let summary = rx.try_recv().expect("replied after failed import");
    assert_eq!(summary.prefixes, 0);
    assert_eq!(summary.committed_blocks, 0);

    let stamped_detach = take_stamped(&target_stamped);
    assert_eq!(stamped_detach.len(), 1);
    assert!(matches!(
        stamped_detach[0],
        PoolRequest::Detach { owner, .. } if owner == seed_owner
    ));
    target.apply(Message::Submit(stamped_detach));
    target.step();
    let detach_reqs = drain_requests(&mut target_pool);
    assert_eq!(detach_reqs.len(), 1);
    assert!(matches!(
        detach_reqs[0].1,
        PoolRequest::Detach { owner, .. } if owner == seed_owner
    ));
    push_completion(&mut target_pool, detach_reqs[0].0, Completion::Done);
    target.step();
    assert_eq!(target.groups[0].held, held_before);
}

/// Regression for P1 (`Scheduler::attach_failed` on `ImportPhase::Seed`): when `BufferPool`
/// refuses or reports `Shortage` on a seed helper owner's `Request::Attach`, `attach_failed` must
/// remove the `Seed` entry from `handoff.imports`, unwind `groups[home].held` without submitting a
/// doomed `Detach`, ignore the pipelined `Request::Import` `Cause::Owner` refusal, and complete
/// `Message::SeedSharedPrefixes` cleanly instead of hanging.
#[test]
fn failed_seed_attach_unwinds_held_and_completes_seed_without_detach() {
    let (mut target, mut target_pool, target_stamped) =
        hybrid_scheduler(2, 20, 0x22, 0xAA, 2, false, true);
    finish_initial_list(&mut target, &mut target_pool, Vec::new());
    let held_before = target.groups[0].held;

    let pinned = PinnedSharedPrefix {
        pred_session: 10,
        pred_owner: OwnerId(99),
        pred_lend_root: [0xFF; 32],
        pred_numerics: Numerics(Key([0xAA; 32])),
        block_size: 4,
        contexts: vec![0, 1, 2],
        overwritten: vec![1],
        decls: target.serving.contexts().decls().to_vec(),
        prompt_prefix: (0..13).collect(),
        isolation_key: None,
        adapter: 0,
        blocks: 3,
        tables: vec![(0, 0, 3), (1, 3, 1), (2, 0, 3)],
        covered_owners: Vec::new(),
    };

    let (tx, rx) = crossbeam_channel::bounded(1);
    target.apply(Message::SeedSharedPrefixes(vec![pinned], tx));
    target.step();
    let reqs = drain_requests(&mut target_pool);
    let mut seed_owner = None;
    for (id, req) in reqs {
        match req {
            PoolRequest::Attach { owner, .. } => {
                seed_owner = Some(owner);
                push_completion(
                    &mut target_pool,
                    id,
                    Completion::Shortage {
                        owner: Some(owner),
                        rollback_pages: Vec::new(),
                    },
                );
            }
            PoolRequest::Import { .. } => {
                push_completion(
                    &mut target_pool,
                    id,
                    Completion::Refused {
                        cause: storage::runtime::Cause::Owner,
                    },
                );
            }
            other => panic!("unexpected request: {other:?}"),
        }
    }
    let seed_owner = seed_owner.expect("seed_owner Attach submitted");
    target.step();

    let summary = rx
        .try_recv()
        .expect("SeedSharedPrefixes must complete immediately after Seed Attach failure");
    assert_eq!(summary.prefixes, 0);
    assert_eq!(summary.committed_blocks, 0);
    assert!(
        target.handoff.imports.is_empty(),
        "failed Seed Attach must remove Seed entry from handoff.imports"
    );
    assert_eq!(
        target.groups[0].held, held_before,
        "failed Seed Attach must unwind groups[0].held immediately"
    );
    let follow_up_stamped = take_stamped(&target_stamped);
    assert!(
        !follow_up_stamped
            .iter()
            .any(|req| matches!(req, PoolRequest::Detach { owner, .. } if *owner == seed_owner)),
        "failed Seed Attach must never submit a doomed Detach: {follow_up_stamped:?}"
    );
    let follow_up_pool = drain_requests(&mut target_pool);
    assert!(
        !follow_up_pool.iter().any(
            |(_, req)| matches!(req, PoolRequest::Detach { owner, .. } if *owner == seed_owner)
        ),
        "failed Seed Attach must never submit a doomed Detach: {follow_up_pool:?}"
    );
}

/// Same-layout (`pred_lend_root == target_lend_root`), mismatched `Numerics`, and
/// `prefix_caching == false` must all be cleanly skipped with zero pool requests submitted.
#[test]
fn seed_skips_same_layout_mismatched_numerics_and_disabled_prefix_caching() {
    let (mut same_target, mut same_pool, _) = hybrid_scheduler(2, 20, 0x11, 0xAA, 1, false, true);
    finish_initial_list(&mut same_target, &mut same_pool, Vec::new());

    let (mut diff_num_target, mut diff_num_pool, _) =
        hybrid_scheduler(2, 21, 0x22, 0xBB, 2, false, true);
    finish_initial_list(&mut diff_num_target, &mut diff_num_pool, Vec::new());

    let (mut no_cache_target, mut no_cache_pool, _) =
        hybrid_scheduler(2, 22, 0x22, 0xAA, 2, false, false);
    finish_initial_list(&mut no_cache_target, &mut no_cache_pool, Vec::new());

    let (mut diff_after_target, mut diff_after_pool, _) =
        hybrid_scheduler(2, 23, 0x22, 0xAA, 2, false, true);
    finish_initial_list(&mut diff_after_target, &mut diff_after_pool, Vec::new());

    let pinned = PinnedSharedPrefix {
        pred_session: 10,
        pred_owner: OwnerId(99),
        pred_lend_root: same_target.lend_root(0),
        pred_numerics: Numerics(Key([0xAA; 32])),
        block_size: 4,
        contexts: vec![0, 1, 2],
        overwritten: vec![1],
        decls: same_target.serving.contexts().decls().to_vec(),
        prompt_prefix: (0..13).collect(),
        isolation_key: None,
        adapter: 0,
        blocks: 3,
        tables: vec![(0, 0, 3), (1, 3, 1), (2, 0, 3)],
        covered_owners: Vec::new(),
    };

    let mut incompatible_after = pinned.clone();
    incompatible_after.decls[2].after = 0;

    for (label, sched, pool, item) in [
        ("same_layout", &mut same_target, &mut same_pool, &pinned),
        (
            "diff_numerics",
            &mut diff_num_target,
            &mut diff_num_pool,
            &pinned,
        ),
        (
            "no_prefix_caching",
            &mut no_cache_target,
            &mut no_cache_pool,
            &pinned,
        ),
        (
            "incompatible_after",
            &mut diff_after_target,
            &mut diff_after_pool,
            &incompatible_after,
        ),
    ] {
        let (tx, rx) = crossbeam_channel::bounded(1);
        sched.apply(Message::SeedSharedPrefixes(vec![item.clone()], tx));
        let summary = rx.try_recv().expect(label);
        assert_eq!(summary.committed_blocks, 0, "{label} must not seed");
        assert!(
            drain_requests(pool).is_empty(),
            "{label} must submit zero pool requests"
        );
    }
}

fn insert_active_request(
    sched: &mut Scheduler,
    req_id: u64,
    prompt: Vec<u32>,
    isolation_key: Option<u64>,
    cached: u32,
) {
    let mut gen_req = GenerationRequest {
        request_id: RequestId(req_id),
        trace: 0,
        prompt_token_ids: prompt,
        multimodal_inputs: Default::default(),
        sampling: Default::default(),
        max_und_tokens: 16,
        priority: 0,
        cache: Default::default(),
        generated_token_ids: Vec::new(),
        adapter: 0,
        transfer: false,
        lend: None,
        extras: Default::default(),
    };
    gen_req.cache.isolation_key = isolation_key;
    sched.apply(Message::AddRequest(
        Request::Generation(Box::new(gen_req)),
        NonZeroU32::new(8).expect("non-zero"),
        Vec::new(),
    ));
    sched.requests.homes.insert(RequestId(req_id), 0);
    if let Some(entry) = sched.requests.get_mut(&RequestId(req_id)) {
        entry.binding.cached = cached;
    }
}

/// Regression test for the two root causes found in `fig2-5d754859e5`:
/// 1. Cross-TP (`TP4 -> TP2`) doubles per-rank `ContextDecl::bytes_per_position`, which must
///    be accepted by `decls_keying_compatible`;
/// 2. When one lane's repeat request has `entry.binding.cached` deeper into its lane-private suffix
///    than the cross-lane LCP (e.g. `131,008 > 126,976`) and `checkpoint_interval` places
///    overwritten snapshots on even blocks (`k = 2, 4`), `PinSharedPrefixes` must stay at the
///    true shared prefix boundary (`k = 2`) rather than advancing into lane 0's private suffix
///    (`k = 4`), so every other lane hits the seeded `KeyForm::Snapshot` on the target layout.
#[test]
fn cross_tp_multi_lane_deeper_cached_private_suffix_seeds_shared_boundary_snapshot() {
    let (mut pred, mut pred_pool, _) = hybrid_scheduler(1, 10, 0x11, 0xAA, 1, false, true);
    let (mut target, mut target_pool, target_stamped) =
        hybrid_scheduler(2, 20, 0x22, 0xAA, 2, false, true);
    assert_ne!(
        pred.serving.contexts().decls(),
        target.serving.contexts().decls()
    );

    // 3 lanes share a 13-token prefix (`3 * 4 + 1 = 13`, aligned_lcp = 12 = 3 blocks), plus
    // distinct 8-token (2-block) per-lane suffixes (`total = 21` tokens).
    let shared: Vec<u32> = (100..113).collect();
    let mut lane0 = shared.clone();
    lane0.extend(1000..1008);
    let mut lane1 = shared.clone();
    lane1.extend(2000..2008);
    let mut lane2 = shared.clone();
    lane2.extend(3000..3008);

    let pred_salt = isolation_salt(None, 0);
    let pred_ver = pred.serving.contexts().computation();
    let pred_decls = pred.serving.contexts().decls().to_vec();
    let lane0_chain = Chained::new(
        pred_salt,
        lane0.clone(),
        Vec::new(),
        4,
        pred_ver,
        &pred_decls,
    )
    .expect("lane0 Chained");

    // Predecessor holds all 5 appended blocks of lane0 AND overwritten snapshots only on even
    // blocks `k = 2` (inside shared prefix) and `k = 4` (inside lane0's private suffix),
    // modeling `checkpoint_interval = 128` (= 2 blocks).
    let mut pred_catalogue = Vec::new();
    for &d in &lane0_chain.block_digests()[0] {
        pred_catalogue.push((Key(d.0), 0u8, 4u16, 0u8, 1u64, 0u64));
    }
    for &d in &lane0_chain.block_digests()[2] {
        pred_catalogue.push((Key(d.0), 2u8, 4u16, 0u8, 1u64, 0u64));
    }
    let shared_snap_k2 = lane0_chain
        .snapshot_digest(pred_ver, 1, 2)
        .expect("snapshot k=2");
    let private_snap_k4 = lane0_chain
        .snapshot_digest(pred_ver, 1, 4)
        .expect("snapshot k=4");
    pred_catalogue.push((Key(shared_snap_k2.0), 1u8, 4u16, 0u8, 1u64, 0u64));
    pred_catalogue.push((Key(private_snap_k4.0), 1u8, 4u16, 0u8, 1u64, 0u64));
    finish_initial_list(&mut pred, &mut pred_pool, pred_catalogue);
    finish_initial_list(&mut target, &mut target_pool, Vec::new());

    // Lane 0 has `cached = 20` (5 full blocks, deeper than shared LCP!); lanes 1 & 2 hit only
    // the shared prefix (`cached = 8`).
    insert_active_request(&mut pred, 1, lane0.clone(), None, 20);
    insert_active_request(&mut pred, 2, lane1, None, 8);
    insert_active_request(&mut pred, 3, lane2, None, 8);
    pred.requests.waiting.clear();
    let _ = drain_requests(&mut pred_pool);

    let (pin_tx, pin_rx) = crossbeam_channel::bounded(1);
    pred.apply(Message::PinSharedPrefixes(pin_tx));
    pred.step();
    let mut pinned_gdn_keys = Vec::new();
    for (id, req) in drain_requests(&mut pred_pool) {
        match req {
            PoolRequest::Attach { .. } => {
                push_completion(&mut pred_pool, id, Completion::Attached { slot: 4 });
            }
            PoolRequest::Pin {
                class, at, keys, ..
            } => {
                if class == 1 {
                    pinned_gdn_keys.push((at, keys.clone()));
                }
                push_completion(
                    &mut pred_pool,
                    id,
                    Completion::Pinned {
                        blocks: vec![vec![]; keys.len()],
                        host: 0,
                    },
                );
            }
            other => panic!("unexpected predecessor request: {other:?}"),
        }
    }
    pred.step();

    let pinned = pin_rx.try_recv().expect("predecessor replied");
    // Full-trie seeding emits BOTH the shared boundary (`k=2`, first by priority so every other
    // lane hits `gdn@2`) AND lane0's deeper resident private suffix delta (`k=4`, `2..4 + gdn@4`)
    // without re-pinning shared ancestor blocks `0..2`.
    assert_eq!(pinned.len(), 2);
    assert_eq!(
        pinned[0].blocks, 2,
        "shared boundary k=2 must be emitted first for all lanes sharing `shared`"
    );
    assert_eq!(pinned[0].prompt_prefix, shared[..9]);
    assert_eq!(pinned[0].tables, vec![(0, 0, 2), (1, 2, 1), (2, 0, 2)]);
    assert_eq!(
        pinned[1].blocks, 4,
        "lane0 deeper resident suffix delta k=4"
    );
    assert_eq!(pinned[1].prompt_prefix, lane0[..17]);
    assert_eq!(pinned[1].tables, vec![(0, 2, 2), (1, 4, 1), (2, 2, 2)]);
    assert_eq!(
        pinned_gdn_keys,
        vec![
            (2, vec![Key(shared_snap_k2.0)]),
            (4, vec![Key(private_snap_k4.0)]),
        ]
    );

    // Seed onto TP2 target (`2x` per-rank bytes_per_position).
    let (seed_tx, seed_rx) = crossbeam_channel::bounded(1);
    target.apply(Message::SeedSharedPrefixes(pinned, seed_tx));
    target.step();
    let mut seen_tables = Vec::new();
    for (id, req) in drain_requests(&mut target_pool) {
        match req {
            PoolRequest::Attach { .. } => {
                push_completion(&mut target_pool, id, Completion::Attached { slot: 1 });
            }
            PoolRequest::Import { tables, .. } => {
                seen_tables.push(tables);
                push_completion(
                    &mut target_pool,
                    id,
                    Completion::Imported { pages: Vec::new() },
                );
            }
            other => panic!("unexpected target request: {other:?}"),
        }
    }
    assert_eq!(
        seen_tables,
        vec![
            vec![(0, 0, 2), (1, 2, 1), (2, 0, 2)],
            vec![(0, 2, 2), (1, 4, 1), (2, 2, 2)],
        ]
    );
    target.step();

    let mut target_catalogue = Vec::new();
    let commits = drain_requests(&mut target_pool);
    assert_eq!(
        commits.len(),
        10,
        "5 shared trunk (2 kv + 1 gdn@2 + 2 mtp) + 5 lane0 delta (2 kv + 1 gdn@4 + 2 mtp)"
    );
    for (id, req) in commits {
        match req {
            PoolRequest::Commit {
                class,
                key,
                tokens,
                after,
                ..
            } => {
                assert!(after.is_empty());
                target_catalogue.push((key, class, tokens, 0u8, 1u64, 0u64));
                push_completion(&mut target_pool, id, Completion::Committed);
            }
            other => panic!("expected Commit, got {other:?}"),
        }
    }
    target.step();

    let stamped_detach = take_stamped(&target_stamped);
    target.apply(Message::Submit(stamped_detach));
    target.step();
    for _ in 0..3 {
        let reqs = drain_requests(&mut target_pool);
        if reqs.is_empty() {
            break;
        }
        for (id, req) in reqs {
            match req {
                PoolRequest::Detach { .. } => {
                    push_completion(&mut target_pool, id, Completion::Done);
                }
                PoolRequest::List => {
                    push_completion(
                        &mut target_pool,
                        id,
                        Completion::Listing {
                            keys: target_catalogue.clone(),
                        },
                    );
                }
                other => panic!("unexpected request: {other:?}"),
            }
        }
        target.step();
    }

    let summary = seed_rx.try_recv().expect("target replied");
    assert_eq!(summary.prefixes, 2);
    assert_eq!(summary.imported_blocks, 10);
    assert_eq!(summary.committed_blocks, 10);

    // Verify target's serving contexts learned BOTH the shared snapshot at k=2 (for lanes 1 & 2)
    // AND lane0's deeper suffix snapshot at k=4.
    let target_chain = Chained::new(
        isolation_salt(None, 0),
        lane0[..17].to_vec(),
        Vec::new(),
        4,
        target.serving.contexts().computation(),
        target.serving.contexts().decls(),
    )
    .expect("target Chained");
    let target_snap_k2 = target_chain
        .snapshot_digest(target.serving.contexts().computation(), 1, 2)
        .expect("target snapshot k=2");
    let target_snap_k4 = target_chain
        .snapshot_digest(target.serving.contexts().computation(), 1, 4)
        .expect("target snapshot k=4");
    let learned: HashMap<hlse_core::key::Key, KeyForm> = target
        .serving
        .contexts()
        .shared_blocks(0)
        .map(|(k, s)| (k, s.form))
        .collect();
    assert_eq!(learned.get(&target_snap_k2), Some(&KeyForm::Snapshot));
    assert_eq!(learned.get(&target_snap_k4), Some(&KeyForm::Snapshot));
}

/// Multi-group hierarchical shared-prefix workload (`[Sys + DocA]` and `[Sys + DocB]`):
/// 1. `PinSharedPrefixes` must extract BOTH deep document branches (never collapsing them into
///    just the 1-block `Sys` ancestor);
/// 2. `SeedSharedPrefixes` must wait for ALL sibling `Request::Import`s to finish before
///    submitting any `Request::Commit` (preventing `has_inflight_import_reuse` refusals) and
///    deduplicate shared ancestor block commits across sibling owners.
#[test]
fn multi_group_hierarchical_shared_prefixes_seed_both_branches_with_deduped_commits() {
    let (mut pred, mut pred_pool, _) = hybrid_scheduler(1, 10, 0x11, 0xAA, 1, false, true);
    let (mut target, mut target_pool, target_stamped) =
        hybrid_scheduler(2, 20, 0x22, 0xAA, 2, false, true);

    // Common 1-block system prompt (4 tokens), branching into two 3-block documents (13
    // tokens including the `after = 1` token), each shared by 2 requests with unique tails.
    let sys: Vec<u32> = vec![10, 11, 12, 13];
    let mut doc_a = sys.clone();
    doc_a.extend([100, 101, 102, 103, 104, 105, 106, 107, 108]);
    let mut doc_b = sys.clone();
    doc_b.extend([200, 201, 202, 203, 204, 205, 206, 207, 208]);

    let mut req_a1 = doc_a.clone();
    req_a1.extend([1001, 1002, 1003, 1004]);
    let mut req_a2 = doc_a.clone();
    req_a2.extend([1011, 1012, 1013, 1014]);
    let mut req_b1 = doc_b.clone();
    req_b1.extend([2001, 2002, 2003, 2004]);
    let mut req_b2 = doc_b.clone();
    req_b2.extend([2011, 2012, 2013, 2014]);

    let pred_salt = isolation_salt(None, 0);
    let pred_ver = pred.serving.contexts().computation();
    let pred_decls = pred.serving.contexts().decls().to_vec();

    let mut pred_catalogue = Vec::new();
    let mut inserted_keys = HashSet::new();
    for prefix in [&doc_a, &doc_b] {
        let chain = Chained::new(
            pred_salt.clone(),
            prefix.clone(),
            Vec::new(),
            4,
            pred_ver,
            &pred_decls,
        )
        .expect("doc Chained");
        for class in [0usize, 2usize] {
            for &d in &chain.block_digests()[class] {
                let k = Key(d.0);
                if inserted_keys.insert((class as u8, k)) {
                    pred_catalogue.push((k, class as u8, 4u16, 0u8, 1u64, 0u64));
                }
            }
        }
        for depth in [1usize, 3usize] {
            let snap = chain.snapshot_digest(pred_ver, 1, depth).expect("snap");
            let k = Key(snap.0);
            if inserted_keys.insert((1u8, k)) {
                pred_catalogue.push((k, 1u8, 4u16, 0u8, 1u64, 0u64));
            }
        }
    }
    finish_initial_list(&mut pred, &mut pred_pool, pred_catalogue);
    finish_initial_list(&mut target, &mut target_pool, Vec::new());

    insert_active_request(&mut pred, 1, req_a1, None, 12);
    insert_active_request(&mut pred, 2, req_a2, None, 12);
    insert_active_request(&mut pred, 3, req_b1, None, 12);
    insert_active_request(&mut pred, 4, req_b2, None, 12);
    pred.requests.waiting.clear();
    let _ = drain_requests(&mut pred_pool);

    let (pin_tx, pin_rx) = crossbeam_channel::bounded(1);
    pred.apply(Message::PinSharedPrefixes(pin_tx));
    pred.step();
    for _ in 0..4 {
        let reqs = drain_requests(&mut pred_pool);
        if reqs.is_empty() {
            break;
        }
        for (id, req) in reqs {
            match req {
                PoolRequest::Attach { .. } => {
                    push_completion(&mut pred_pool, id, Completion::Attached { slot: 2 });
                }
                PoolRequest::Pin { keys, .. } => {
                    push_completion(
                        &mut pred_pool,
                        id,
                        Completion::Pinned {
                            blocks: vec![vec![]; keys.len()],
                            host: 0,
                        },
                    );
                }
                other => panic!("unexpected pred request: {other:?}"),
            }
        }
        pred.step();
    }

    let pinned = pin_rx.try_recv().expect("predecessor replied");
    // Expect DocA (3 blocks, holders=2, score=6) and DocB (3 blocks, holders=2, score=6).
    // Sys alone has `lcp = 4`, which yields `(4 - 1)/4 = 0` aligned blocks under `after = 1`.
    assert_eq!(pinned.len(), 2, "must extract both DocA and DocB branches");
    let prefixes: BTreeSet<Vec<u32>> = pinned.iter().map(|p| p.prompt_prefix.clone()).collect();
    assert!(prefixes.contains(&doc_a));
    assert!(prefixes.contains(&doc_b));

    // Phase 1 barrier check: complete ONLY the first Import; verify ZERO Commits are submitted
    // while the second Import is still in flight.
    let (seed_tx, seed_rx) = crossbeam_channel::bounded(1);
    target.apply(Message::SeedSharedPrefixes(pinned, seed_tx));
    target.step();
    let mut import_ids = Vec::new();
    for (id, req) in drain_requests(&mut target_pool) {
        match req {
            PoolRequest::Attach { .. } => {
                push_completion(&mut target_pool, id, Completion::Attached { slot: 1 });
            }
            PoolRequest::Import { .. } => {
                import_ids.push(id);
            }
            other => panic!("unexpected target request: {other:?}"),
        }
    }
    assert_eq!(import_ids.len(), 2);

    push_completion(
        &mut target_pool,
        import_ids[0],
        Completion::Imported { pages: Vec::new() },
    );
    target.step();
    assert!(
        drain_requests(&mut target_pool).is_empty(),
        "must NOT submit Commit while sibling Import is still in flight"
    );

    // Now finish the second Import -> Phase 2 submits deduplicated Commits across both docs.
    push_completion(
        &mut target_pool,
        import_ids[1],
        Completion::Imported { pages: Vec::new() },
    );
    target.step();

    let commit_reqs = drain_requests(&mut target_pool);
    // DocA and DocB share block 0 of `kv` (4 tokens = `sys`, `after=0`), while `mtp` block 0
    // depends on token index 4 (`100` vs `200`, `after=1`) so it differs! Thus unique blocks =
    // 5 `kv` (1 shared + 2 DocA + 2 DocB) + 6 `mtp` (3 DocA + 3 DocB) + 2 `gdn` snapshots = 13.
    assert_eq!(
        commit_reqs.len(),
        13,
        "shared Sys kv block 0 must be deduplicated across DocA and DocB commits"
    );
    let mut target_catalogue = Vec::new();
    let mut seen_commit_keys = HashSet::new();
    for (id, req) in commit_reqs {
        match req {
            PoolRequest::Commit {
                class,
                key,
                tokens,
                after,
                ..
            } => {
                assert!(after.is_empty());
                assert!(
                    seen_commit_keys.insert((class, key)),
                    "no duplicate Commit key across sibling seed owners"
                );
                target_catalogue.push((key, class, tokens, 0u8, 1u64, 0u64));
                push_completion(&mut target_pool, id, Completion::Committed);
            }
            other => panic!("expected Commit, got {other:?}"),
        }
    }
    target.step();

    let stamped_detach = take_stamped(&target_stamped);
    assert_eq!(stamped_detach.len(), 2);
    target.apply(Message::Submit(stamped_detach));
    target.step();
    for _ in 0..4 {
        let reqs = drain_requests(&mut target_pool);
        if reqs.is_empty() {
            break;
        }
        for (id, req) in reqs {
            match req {
                PoolRequest::Detach { .. } => {
                    push_completion(&mut target_pool, id, Completion::Done);
                }
                PoolRequest::List => {
                    push_completion(
                        &mut target_pool,
                        id,
                        Completion::Listing {
                            keys: target_catalogue.clone(),
                        },
                    );
                }
                other => panic!("unexpected finish request: {other:?}"),
            }
        }
        target.step();
    }

    let summary = seed_rx.try_recv().expect("target replied");
    assert_eq!(summary.prefixes, 2);
    // Predecessor-side delta deduplication skips re-pinning/re-importing shared `kv` block 0 on
    // DocB, so both imported and committed counts match the 13 unique blocks exactly.
    assert_eq!(summary.imported_blocks, 13);
    assert_eq!(summary.committed_blocks, 13);
    assert_eq!(target.serving.contexts().shared_blocks(0).len(), 13);
}

/// Dropping the `PinSharedPrefixes` receiver (for example after an orchestrator timeout) must
/// immediately detach every pinned helper owner on the predecessor so no `groups[home].held`
/// slot or buffer-pool pin leaks (`S2-SCH-004`).
#[test]
fn pin_shared_prefixes_detaches_owners_when_reply_dropped() {
    let (mut pred, mut pred_pool, pred_stamped) =
        hybrid_scheduler(1, 10, 0x11, 0xAA, 1, true, true);
    let shared: Vec<u32> = (100..113).collect();
    let mut prompt1 = shared.clone();
    prompt1.extend([201, 202, 203, 204]);
    let mut prompt2 = shared.clone();
    prompt2.extend([301, 302, 303, 304]);

    let pred_salt = isolation_salt(None, 0);
    let pred_ver = pred.serving.contexts().computation();
    let pred_decls = pred.serving.contexts().decls().to_vec();
    let pred_chain = Chained::new(pred_salt, shared, Vec::new(), 4, pred_ver, &pred_decls)
        .expect("pred Chained");

    let mut pred_catalogue = Vec::new();
    for &d in &pred_chain.block_digests()[0] {
        pred_catalogue.push((Key(d.0), 0u8, 4u16, 0u8, 1u64, 0u64));
    }
    for &d in &pred_chain.block_digests()[2] {
        pred_catalogue.push((Key(d.0), 2u8, 4u16, 0u8, 1u64, 0u64));
    }
    let pred_snap = pred_chain
        .snapshot_digest(pred_ver, 1, 3)
        .expect("pred snapshot k=3");
    pred_catalogue.push((Key(pred_snap.0), 1u8, 4u16, 0u8, 1u64, 0u64));
    finish_initial_list(&mut pred, &mut pred_pool, pred_catalogue);
    let snap_id = pred.blocks.catalogue.identity(Key(pred_snap.0), 1);
    pred.take(hlse_core::serving::Catalogue::learned(
        0,
        vec![(snap_id, pred_snap, 1, KeyForm::Snapshot)],
        Vec::new(),
    ));
    pred.perform();

    for (req_id, prompt) in [(1u64, prompt1), (2u64, prompt2)] {
        let gen_req = GenerationRequest {
            request_id: RequestId(req_id),
            trace: 0,
            prompt_token_ids: prompt,
            multimodal_inputs: Default::default(),
            sampling: Default::default(),
            max_und_tokens: 16,
            priority: 0,
            cache: Default::default(),
            generated_token_ids: Vec::new(),
            adapter: 0,
            transfer: false,
            lend: None,
            extras: Default::default(),
        };
        pred.apply(Message::AddRequest(
            Request::Generation(Box::new(gen_req)),
            NonZeroU32::new(8).expect("non-zero"),
            Vec::new(),
        ));
        pred.requests.homes.insert(RequestId(req_id), 0);
    }
    pred.requests.waiting.clear();
    let _ = drain_requests(&mut pred_pool);

    let (pin_tx, pin_rx) = crossbeam_channel::bounded(1);
    pred.apply(Message::PinSharedPrefixes(pin_tx));
    pred.step();
    assert_eq!(pred.groups[0].held, 1, "helper owner occupies one slot");

    // Orchestrator times out and drops `pin_rx` before the pins complete.
    drop(pin_rx);

    let mut helper_owner = None;
    for (id, req) in drain_requests(&mut pred_pool) {
        match req {
            PoolRequest::Attach { owner, .. } => {
                helper_owner = Some(owner);
                push_completion(&mut pred_pool, id, Completion::Attached { slot: 3 });
            }
            PoolRequest::Pin { keys, .. } => {
                push_completion(
                    &mut pred_pool,
                    id,
                    Completion::Pinned {
                        blocks: vec![Vec::new(); keys.len()],
                        host: 0,
                    },
                );
            }
            other => panic!("unexpected pin request: {other:?}"),
        }
    }
    pred.step();
    assert!(pred.handoff.prefix_pin.is_none());

    // `finish_prefix_pin` must immediately queue `Detach` via stamp -> `Submit`.
    let stamped = take_stamped(&pred_stamped);
    assert_eq!(stamped.len(), 1);
    assert!(matches!(
        stamped[0],
        PoolRequest::Detach { owner, .. } if Some(owner) == helper_owner
    ));
    pred.apply(Message::Submit(stamped));
    pred.step();
    for (id, req) in drain_requests(&mut pred_pool) {
        assert!(matches!(req, PoolRequest::Detach { .. }));
        push_completion(&mut pred_pool, id, Completion::Done);
    }
    pred.step();
    assert_eq!(
        pred.groups[0].held, 0,
        "dropped reply receiver must detach helper owner and release its group slot"
    );
}

/// An unrelated in-flight `Listing::Catalogue { seed: None }` must NOT prematurely complete
/// `PrefixSeed` while its post-commit `seed: true` catalogue refresh is still pending
/// (`S2-SCH-004`).
#[test]
fn prefix_seed_ignores_unrelated_catalogue_list_while_awaiting_seed_list() {
    let (mut target, mut target_pool, target_stamped) =
        hybrid_scheduler(2, 20, 0x22, 0xAA, 2, false, true);
    finish_initial_list(&mut target, &mut target_pool, Vec::new());

    let shared: Vec<u32> = (100..113).collect();
    let target_salt = isolation_salt(None, 0);
    let ver = target.serving.contexts().computation();
    let decls = target.serving.contexts().decls().to_vec();
    let target_chain = Chained::new(target_salt, shared.clone(), Vec::new(), 4, ver, &decls)
        .expect("target Chained");
    let kv_key = Key(target_chain.block_digests()[0][0].0);

    let prefix = PinnedSharedPrefix {
        pred_session: 10,
        pred_owner: OwnerId(99),
        pred_lend_root: [0x11; 32],
        pred_numerics: target.policy.numerics,
        block_size: 4,
        contexts: target.arenas.contexts.clone(),
        overwritten: target.arenas.overwritten.clone(),
        decls,
        prompt_prefix: shared,
        isolation_key: None,
        adapter: 0,
        blocks: 1,
        tables: vec![(0, 0, 1)],
        covered_owners: Vec::new(),
    };

    let (seed_tx, seed_rx) = crossbeam_channel::bounded(1);
    target.apply(Message::SeedSharedPrefixes(vec![prefix], seed_tx));
    target.step();

    let mut import_seen = false;
    for (id, req) in drain_requests(&mut target_pool) {
        match req {
            PoolRequest::Attach { .. } => {
                push_completion(&mut target_pool, id, Completion::Attached { slot: 1 });
            }
            PoolRequest::Import { .. } => {
                import_seen = true;
                push_completion(
                    &mut target_pool,
                    id,
                    Completion::Imported { pages: Vec::new() },
                );
            }
            other => panic!("unexpected import-phase req: {other:?}"),
        }
    }
    assert!(import_seen, "seed Import must be posted");
    target.step();

    let commit_id = drain_requests(&mut target_pool)
        .into_iter()
        .find_map(|(id, req)| matches!(req, PoolRequest::Commit { .. }).then_some(id))
        .expect("seed Commit posted");

    // Queue an unrelated non-seed `list_catalogue(false)` BEFORE the commit finishes so
    // `target.tier.listing` holds `[Catalogue { seed: None }, Catalogue { seed: Some(_) }]`
    // in FIFO order on `Lane::Cold` once the commit triggers `list_catalogue_for_seed()`.
    target.list_catalogue(false);
    push_completion(&mut target_pool, commit_id, Completion::Committed);
    target.step();
    let stamped = take_stamped(&target_stamped);
    assert_eq!(stamped.len(), 1);
    target.apply(Message::Submit(stamped));
    target.step();

    let mut unrelated_list_id = None;
    let mut seed_list_id = None;
    let mut record = Vec::new();
    while let Some(lane) = target_pool.next_request_prioritized(&mut record).unwrap() {
        let (id, req) = PoolRequest::decode(&record).unwrap();
        match req {
            PoolRequest::List => {
                assert_eq!(
                    lane,
                    storage::queue::Lane::Cold,
                    "both catalogue lists must submit on Lane::Cold"
                );
                if unrelated_list_id.is_none() {
                    unrelated_list_id = Some(id);
                } else {
                    seed_list_id = Some(id);
                }
            }
            PoolRequest::Detach { .. } => {
                push_completion(&mut target_pool, id, Completion::Done);
            }
            other => panic!("unexpected post-commit req: {other:?}"),
        }
    }
    let unrelated_list_id =
        unrelated_list_id.expect("unrelated cold list posted once Commit freed the ring");

    // Completing the earlier unrelated empty `List` must NOT complete `PrefixSeed`.
    push_completion(
        &mut target_pool,
        unrelated_list_id,
        Completion::Listing { keys: Vec::new() },
    );
    target.step();
    assert!(
        seed_rx.try_recv().is_err(),
        "unrelated pre-commit catalogue list must not prematurely resolve PrefixSeed"
    );
    assert!(target.handoff.prefix_seed.is_some());

    for _ in 0..4 {
        if seed_list_id.is_some() {
            break;
        }
        let reqs = drain_requests(&mut target_pool);
        if reqs.is_empty() {
            break;
        }
        for (id, req) in reqs {
            match req {
                PoolRequest::Detach { .. } => {
                    push_completion(&mut target_pool, id, Completion::Done);
                }
                PoolRequest::List => {
                    seed_list_id = Some(id);
                }
                other => panic!("unexpected post-commit req: {other:?}"),
            }
        }
        if seed_list_id.is_some() {
            break;
        }
        target.step();
    }
    let seed_list_id = seed_list_id.expect("seed list posted after unrelated list completed");

    // Completing the seed's own `List` learns the seeded key and resolves `PrefixSeed`.
    push_completion(
        &mut target_pool,
        seed_list_id,
        Completion::Listing {
            keys: vec![(kv_key, 0u8, 4u16, 0u8, 1u64, 0u64)],
        },
    );
    target.step();
    let summary = seed_rx
        .try_recv()
        .expect("seed resolves once its own post-commit List completes");
    assert_eq!(summary.committed_blocks, 1);
    assert_eq!(target.serving.contexts().shared_blocks(0).len(), 1);
}

/// Regression test for Figure 2 cross-layout (`TP4 <-> TP2`) 16-lane unique-suffix misses:
/// 16 active lanes share a common trunk (`k = 2`) plus 16 distinct resident prompt suffixes
/// (`k = 4`, each with appended blocks `2..4` and overwritten snapshot `gdn@4`).
///
/// Verifies:
/// 1. All 17 trie prefixes (1 shared trunk + 16 active lane leaves) are pinned & seeded even when
///    a lane's `entry.binding.cached` was only the trunk at admission while `entry.binding.writes`
///    committed its full suffix;
/// 2. Delta deduplication omits ancestor blocks `0..2` from all 16 leaf owners (no duplicate pins
///    or imports of the shared trunk);
/// 3. Shared trunk is delivered first by `PinSharedPrefixes` (so tight slot budgets always seed
///    the shared trunk first), while target Phase 2 commits deeper leaves BEFORE the shared trunk
///    so leaves sit at the oldest LRU end ahead of the shared trunk;
/// 4. Target learns BOTH `gdn@2` (common trunk) AND all 16 lanes' `gdn@4` snapshots.
#[test]
fn cross_layout_16_lane_trie_seeds_shared_trunk_and_all_unique_suffixes_with_delta_and_lru_order() {
    let (mut pred, mut pred_pool, _) = hybrid_scheduler(1, 10, 0x11, 0xAA, 1, false, true);
    let (mut target, mut target_pool, target_stamped) =
        hybrid_scheduler(2, 20, 0x22, 0xAA, 2, false, true);
    // Match realistic serving headroom (`max_running_requests = 128` -> `slots >= 64`).
    pred.groups[0].capacity.slots = 64;
    target.groups[0].capacity.slots = 64;

    let shared: Vec<u32> = (100..109).collect(); // 9 tokens = 2 blocks + 1 lookahead (`after = 1`)
    let pred_salt = isolation_salt(None, 0);
    let pred_ver = pred.serving.contexts().computation();
    let pred_decls = pred.serving.contexts().decls().to_vec();

    let mut pred_catalogue = Vec::new();
    let mut inserted = HashSet::new();
    let mut lane_prompts = Vec::new();
    for lane in 0u32..16 {
        let mut prompt = shared.clone();
        // Distinct 8-token suffix (2 extra blocks -> total 17 tokens = 4 blocks + 1 lookahead).
        let base = 10_000 + lane * 100;
        prompt.extend(base..base + 8);
        let chain = Chained::new(
            pred_salt.clone(),
            prompt.clone(),
            Vec::new(),
            4,
            pred_ver,
            &pred_decls,
        )
        .expect("lane Chained");
        for class in [0usize, 2usize] {
            for &d in &chain.block_digests()[class] {
                let key = Key(d.0);
                if inserted.insert((class as u8, key)) {
                    pred_catalogue.push((key, class as u8, 4u16, 0u8, 1u64, 0u64));
                }
            }
        }
        for depth in [2usize, 4usize] {
            let snap = chain.snapshot_digest(pred_ver, 1, depth).expect("snap");
            let key = Key(snap.0);
            if inserted.insert((1u8, key)) {
                pred_catalogue.push((key, 1u8, 4u16, 0u8, 1u64, 0u64));
            }
        }
        lane_prompts.push(prompt);
    }
    finish_initial_list(&mut pred, &mut pred_pool, pred_catalogue);
    finish_initial_list(&mut target, &mut target_pool, Vec::new());

    for (lane, prompt) in lane_prompts.iter().enumerate() {
        // Half the lanes had `cached = 8` (trunk-only hit at admission) and computed their 4K
        // suffix via `writes = true`; the other half already had `cached = 16`.
        let cached = if lane % 2 == 0 { 8 } else { 16 };
        insert_active_request(&mut pred, (lane + 1) as u64, prompt.clone(), None, cached);
    }
    pred.requests.waiting.clear();
    let _ = drain_requests(&mut pred_pool);

    let (pin_tx, pin_rx) = crossbeam_channel::bounded(1);
    pred.apply(Message::PinSharedPrefixes(pin_tx));
    pred.step();
    let mut slot = 1u32;
    for _ in 0..8 {
        let reqs = drain_requests(&mut pred_pool);
        if reqs.is_empty() {
            break;
        }
        for (id, req) in reqs {
            match req {
                PoolRequest::Attach { .. } => {
                    push_completion(&mut pred_pool, id, Completion::Attached { slot });
                    slot += 1;
                }
                PoolRequest::Pin { keys, .. } => {
                    push_completion(
                        &mut pred_pool,
                        id,
                        Completion::Pinned {
                            blocks: vec![vec![]; keys.len()],
                            host: 0,
                        },
                    );
                }
                other => panic!("unexpected pred request: {other:?}"),
            }
        }
        pred.step();
    }

    let pinned = pin_rx.try_recv().expect("predecessor replied");
    assert_eq!(pinned.len(), 17, "1 shared trunk + 16 active lane leaves");
    assert_eq!(
        pinned[0].blocks, 2,
        "shared trunk must be first by priority"
    );
    assert_eq!(pinned[0].tables, vec![(0, 0, 2), (1, 2, 1), (2, 0, 2)]);
    for leaf in &pinned[1..] {
        assert_eq!(leaf.blocks, 4);
        assert_eq!(
            leaf.tables,
            vec![(0, 2, 2), (1, 4, 1), (2, 2, 2)],
            "leaf must carry only uncovered suffix delta blocks and leaf snapshot"
        );
    }

    // Seed all 17 prefixes onto target.
    let (seed_tx, seed_rx) = crossbeam_channel::bounded(1);
    target.apply(Message::SeedSharedPrefixes(pinned, seed_tx));
    target.step();
    let mut tslot = 1u32;
    let mut imports_done = 0usize;
    for _ in 0..8 {
        let reqs = drain_requests(&mut target_pool);
        if reqs.is_empty() {
            break;
        }
        for (id, req) in reqs {
            match req {
                PoolRequest::Attach { .. } => {
                    push_completion(&mut target_pool, id, Completion::Attached { slot: tslot });
                    tslot += 1;
                }
                PoolRequest::Import { .. } => {
                    imports_done += 1;
                    push_completion(
                        &mut target_pool,
                        id,
                        Completion::Imported { pages: Vec::new() },
                    );
                }
                other => panic!("unexpected Phase 1 target request: {other:?}"),
            }
        }
        target.step();
        if imports_done == 17 {
            break;
        }
    }
    assert_eq!(imports_done, 17);

    // Phase 2 commits: verify all 85 unique blocks (5 trunk + 16 * 5 leaf deltas), and verify
    // leaf positions (at >= 2) are submitted BEFORE trunk positions (at < 2) for LRU protection.
    let mut commit_positions = Vec::new();
    let mut target_catalogue = Vec::new();
    let mut seen_commits = HashSet::new();
    for _ in 0..8 {
        let reqs = drain_requests(&mut target_pool);
        if reqs.is_empty() {
            break;
        }
        for (id, req) in reqs {
            match req {
                PoolRequest::Commit {
                    class,
                    at,
                    key,
                    tokens,
                    after,
                    ..
                } => {
                    assert!(after.is_empty());
                    assert!(seen_commits.insert((class, key)), "no duplicate commit key");
                    commit_positions.push((class, at));
                    target_catalogue.push((key, class, tokens, 0u8, 1u64, 0u64));
                    push_completion(&mut target_pool, id, Completion::Committed);
                }
                other => panic!("unexpected Phase 2 target request: {other:?}"),
            }
        }
        target.step();
        if commit_positions.len() == 85 {
            break;
        }
    }
    assert_eq!(
        commit_positions.len(),
        85,
        "5 trunk + 16 * 5 leaf delta blocks"
    );
    // The final 5 commits must belong to the shared trunk (`blocks = 2`), entering the newest LRU
    // end after all 80 leaf suffix commits.
    assert!(
        commit_positions[..80].iter().all(|&(_, at)| at >= 2),
        "all 80 leaf suffix commits must precede the shared trunk commits"
    );
    assert!(
        commit_positions[80..].iter().all(|&(_, at)| at <= 2),
        "shared trunk commits must land last at the newest LRU end"
    );

    let stamped_detach = take_stamped(&target_stamped);
    assert_eq!(stamped_detach.len(), 17);
    target.apply(Message::Submit(stamped_detach));
    target.step();
    for _ in 0..8 {
        let reqs = drain_requests(&mut target_pool);
        if reqs.is_empty() {
            break;
        }
        for (id, req) in reqs {
            match req {
                PoolRequest::Detach { .. } => {
                    push_completion(&mut target_pool, id, Completion::Done);
                }
                PoolRequest::List => {
                    push_completion(
                        &mut target_pool,
                        id,
                        Completion::Listing {
                            keys: target_catalogue.clone(),
                        },
                    );
                }
                other => panic!("unexpected finish request: {other:?}"),
            }
        }
        target.step();
    }

    let summary = seed_rx.try_recv().expect("target replied");
    assert_eq!(summary.prefixes, 17);
    assert_eq!(summary.imported_blocks, 85);
    assert_eq!(summary.committed_blocks, 85);

    let learned: HashMap<hlse_core::key::Key, KeyForm> = target
        .serving
        .contexts()
        .shared_blocks(0)
        .map(|(k, s)| (k, s.form))
        .collect();
    let target_ver = target.serving.contexts().computation();
    let target_decls = target.serving.contexts().decls();
    let target_salt = isolation_salt(None, 0);
    for (lane, prompt) in lane_prompts.iter().enumerate() {
        let chain = Chained::new(
            target_salt.clone(),
            prompt.clone(),
            Vec::new(),
            4,
            target_ver,
            target_decls,
        )
        .expect("target lane Chained");
        let snap2 = chain.snapshot_digest(target_ver, 1, 2).expect("snap k=2");
        let snap4 = chain.snapshot_digest(target_ver, 1, 4).expect("snap k=4");
        assert_eq!(
            learned.get(&snap2),
            Some(&KeyForm::Snapshot),
            "lane {lane} must see shared trunk snapshot k=2"
        );
        assert_eq!(
            learned.get(&snap4),
            Some(&KeyForm::Snapshot),
            "lane {lane} must see its own full-prompt snapshot k=4"
        );
    }
}

/// Verifies that with background `Chains` workers enabled (`hash_prompts_on`), both
/// `PinSharedPrefixes` and `SeedSharedPrefixes` hash their prefix tries off the scheduler thread,
/// overlap target hashing with Phase 1 `Request::Import`, and converge to bit-for-bit identical
/// KV and recurrent snapshot digests via `Scheduler::step()`.
#[test]
fn prefix_seed_off_thread_trie_hashing_overlaps_and_matches_direct_chained() {
    use std::num::NonZeroUsize;

    let (mut source, mut source_pool, _source_stamped) =
        hybrid_scheduler(1, 1, 0x31, 0x41, 1, false, true);
    let (mut target, mut target_pool, target_stamped) =
        hybrid_scheduler(2, 2, 0x32, 0x41, 2, false, true);
    source.groups[0].capacity.slots = 64;
    target.groups[0].capacity.slots = 64;
    source.hash_prompts_on(NonZeroUsize::new(2).unwrap());
    target.hash_prompts_on(NonZeroUsize::new(2).unwrap());

    let shared_trunk: Vec<u32> = (100..109).collect(); // 9 tokens = 2 full blocks + 1 lookahead (`after = 1`)
    let lane_prompts: Vec<Vec<u32>> = (0..4u32)
        .map(|lane| {
            let mut p = shared_trunk.clone();
            p.extend((0..8u32).map(|j| 2000 + lane * 100 + j));
            p
        })
        .collect();

    let source_ver = source.serving.contexts().computation();
    let source_decls = source.serving.contexts().decls();
    let source_salt = isolation_salt(None, 0);
    let mut listing_map = BTreeMap::new();
    for prompt in &lane_prompts {
        let chain = Chained::new(
            source_salt.clone(),
            prompt.clone(),
            Vec::new(),
            4,
            source_ver,
            source_decls,
        )
        .expect("source lane Chained");
        for &d in &chain.block_digests()[0] {
            listing_map.insert((Key(d.0), 0), (Key(d.0), 0, 4, 0, 1, 0));
        }
        for &d in &chain.block_digests()[2] {
            listing_map.insert((Key(d.0), 2), (Key(d.0), 2, 4, 0, 1, 0));
        }
        for k in [2usize, 4] {
            let snap = chain.snapshot_digest(source_ver, 1, k).expect("snap");
            listing_map.insert((Key(snap.0), 1), (Key(snap.0), 1, 4, 0, 1, 0));
        }
    }
    finish_initial_list(
        &mut source,
        &mut source_pool,
        listing_map.into_values().collect(),
    );
    finish_initial_list(&mut target, &mut target_pool, Vec::new());

    for (lane, prompt) in lane_prompts.iter().enumerate() {
        insert_active_request(&mut source, (lane + 1) as u64, prompt.clone(), None, 16);
    }
    source.requests.waiting.clear();
    let _ = drain_requests(&mut source_pool);

    // Source pins via off-thread trie hash; wait on `chains.ready()` (no sleep) then drive `step`.
    let (pin_tx, pin_rx) = crossbeam_channel::bounded(1);
    source.apply(Message::PinSharedPrefixes(pin_tx));
    let mut slot = 1u32;
    let mut source_pins = Vec::new();
    for _ in 0..32 {
        if pin_rx.is_full() {
            break;
        }
        let reqs = drain_requests(&mut source_pool);
        if reqs.is_empty() {
            let _ = source
                .chains
                .ready()
                .recv_timeout(std::time::Duration::from_millis(50));
        }
        for (id, req) in reqs {
            match req {
                PoolRequest::Attach { .. } => {
                    push_completion(&mut source_pool, id, Completion::Attached { slot });
                    slot += 1;
                }
                PoolRequest::Pin { keys, .. } => {
                    source_pins.push(id);
                    push_completion(
                        &mut source_pool,
                        id,
                        Completion::Pinned {
                            blocks: vec![vec![]; keys.len()],
                            host: 0,
                        },
                    );
                }
                other => panic!("unexpected source request: {other:?}"),
            }
        }
        source.step();
    }
    let pinned = pin_rx.try_recv().expect("source off-thread pin replied");
    assert_eq!(pinned.len(), 5, "1 shared trunk + 4 leaves");
    assert!(!source_pins.is_empty());

    // Target seeds with off-thread commit-plan hashing overlapping Phase 1 `Import`.
    let (seed_tx, seed_rx) = crossbeam_channel::bounded(1);
    target.apply(Message::SeedSharedPrefixes(pinned, seed_tx));
    target.step();

    // Phase 1 imports submit immediately before target commit hashing finishes.
    let mut target_catalogue = Vec::new();
    let mut tslot = 1u32;
    let mut phase1_imports = 0usize;
    let mut phase2_commits = 0usize;
    for _ in 0..64 {
        if seed_rx.is_full() {
            break;
        }
        let reqs = drain_requests(&mut target_pool);
        if reqs.is_empty() {
            let stamped = take_stamped(&target_stamped);
            if !stamped.is_empty() {
                target.apply(Message::Submit(stamped));
            } else {
                let _ = target
                    .chains
                    .ready()
                    .recv_timeout(std::time::Duration::from_millis(50));
            }
        }
        for (id, req) in reqs {
            match req {
                PoolRequest::Attach { .. } => {
                    push_completion(&mut target_pool, id, Completion::Attached { slot: tslot });
                    tslot += 1;
                }
                PoolRequest::Import { .. } => {
                    phase1_imports += 1;
                    push_completion(
                        &mut target_pool,
                        id,
                        Completion::Imported { pages: Vec::new() },
                    );
                }
                PoolRequest::Commit {
                    class, key, tokens, ..
                } => {
                    phase2_commits += 1;
                    target_catalogue.push((key, class, tokens, 0u8, 1u64, 0u64));
                    push_completion(&mut target_pool, id, Completion::Committed);
                }
                PoolRequest::Detach { .. } => {
                    push_completion(&mut target_pool, id, Completion::Done);
                }
                PoolRequest::List => {
                    push_completion(
                        &mut target_pool,
                        id,
                        Completion::Listing {
                            keys: target_catalogue.clone(),
                        },
                    );
                }
                other => panic!("unexpected target request: {other:?}"),
            }
        }
        target.step();
    }

    let summary = seed_rx.try_recv().expect("target off-thread seed replied");
    assert_eq!(summary.prefixes, 5);
    assert_eq!(phase1_imports, 5, "5 prefix owners imported in Phase 1");
    assert_eq!(phase2_commits, 25, "5 trunk + 4 * 5 leaf delta blocks");
    assert_eq!(summary.imported_blocks, 25);
    assert_eq!(summary.committed_blocks, 25);

    let target_ver = target.serving.contexts().computation();
    let target_decls = target.serving.contexts().decls();
    let target_salt = isolation_salt(None, 0);
    for (lane, prompt) in lane_prompts.iter().enumerate() {
        let chain = Chained::new(
            target_salt.clone(),
            prompt.clone(),
            Vec::new(),
            4,
            target_ver,
            target_decls,
        )
        .expect("direct target Chained");
        let snap2 = chain.snapshot_digest(target_ver, 1, 2).expect("snap k=2");
        let snap4 = chain.snapshot_digest(target_ver, 1, 4).expect("snap k=4");
        assert!(
            target.serving.contexts().shared_entry(0, &snap2).is_some(),
            "lane {lane} missing shared trunk snapshot k=2"
        );
        assert!(
            target.serving.contexts().shared_entry(0, &snap4).is_some(),
            "lane {lane} missing leaf snapshot k=4"
        );
    }
}

/// Zero-hit unique prompts (`shared_depth == 0 && cached < block_size`) must not be broadcast by
/// `Message::PinSharedPrefixes` (they are already migrated directly to their single destination
/// replica via pre-copy + handoff), while an isolated prompt that demonstrated prefix-cache reuse
/// (`cached >= block_size`) is still seeded.
#[test]
fn pin_shared_prefixes_skips_unshared_zero_hit_prompts_but_keeps_reused_leaves() {
    let (mut pred, mut pred_pool, _) = hybrid_scheduler(1, 10, 0x33, 0xBB, 1, false, true);
    pred.groups[0].capacity.slots = 64;

    let pred_salt = isolation_salt(None, 0);
    let pred_ver = pred.serving.contexts().computation();
    let pred_decls = pred.serving.contexts().decls().to_vec();

    let mut pred_catalogue = Vec::new();
    let mut inserted = HashSet::new();
    let mut unique_prompts: Vec<Vec<u32>> = Vec::new();
    for lane in 0u32..5 {
        let base = 50_000 + lane * 1_000;
        let prompt: Vec<u32> = (base..base + 13).collect(); // 3 full blocks + 1 lookahead (`after = 1`)
        let chain = Chained::new(
            pred_salt.clone(),
            prompt.clone(),
            Vec::new(),
            4,
            pred_ver,
            &pred_decls,
        )
        .expect("unique prompt Chained");
        for class in [0usize, 2usize] {
            for &d in &chain.block_digests()[class] {
                let key = Key(d.0);
                if inserted.insert((class as u8, key)) {
                    pred_catalogue.push((key, class as u8, 4u16, 0u8, 1u64, 0u64));
                }
            }
        }
        let snap = chain.snapshot_digest(pred_ver, 1, 3).expect("snap k=3");
        let snap_key = Key(snap.0);
        if inserted.insert((1u8, snap_key)) {
            pred_catalogue.push((snap_key, 1u8, 4u16, 0u8, 1u64, 0u64));
        }
        unique_prompts.push(prompt);
    }
    finish_initial_list(&mut pred, &mut pred_pool, pred_catalogue);

    // Phase 1: 4 completely disjoint active prompts with `cached = 0` (`writes = true`).
    for (idx, prompt) in unique_prompts[..4].iter().enumerate() {
        insert_active_request(&mut pred, (idx + 1) as u64, prompt.clone(), None, 0);
    }
    pred.requests.waiting.clear();
    let _ = drain_requests(&mut pred_pool);

    let (pin_tx, pin_rx) = crossbeam_channel::bounded(1);
    pred.apply(Message::PinSharedPrefixes(pin_tx));
    pred.step();
    assert!(
        drain_requests(&mut pred_pool).is_empty(),
        "zero-hit unshared prompts must submit zero Attach/Pin requests"
    );
    let pinned = pin_rx
        .try_recv()
        .expect("predecessor replies immediately with no candidates");
    assert!(
        pinned.is_empty(),
        "zero-hit unshared prompts must not be seeded"
    );

    // Phase 2: add one disjoint prompt that already hit the prefix cache on admission (`cached = 8`).
    insert_active_request(&mut pred, 5, unique_prompts[4].clone(), None, 8);
    pred.requests.waiting.clear();
    let _ = drain_requests(&mut pred_pool);

    let (pin_tx2, pin_rx2) = crossbeam_channel::bounded(1);
    pred.apply(Message::PinSharedPrefixes(pin_tx2));
    pred.step();
    let mut slot = 1u32;
    for _ in 0..8 {
        let reqs = drain_requests(&mut pred_pool);
        if reqs.is_empty() {
            break;
        }
        for (id, req) in reqs {
            match req {
                PoolRequest::Attach { .. } => {
                    push_completion(&mut pred_pool, id, Completion::Attached { slot });
                    slot += 1;
                }
                PoolRequest::Pin { keys, .. } => {
                    push_completion(
                        &mut pred_pool,
                        id,
                        Completion::Pinned {
                            blocks: vec![vec![]; keys.len()],
                            host: 0,
                        },
                    );
                }
                other => panic!("unexpected pred request: {other:?}"),
            }
        }
        pred.step();
    }

    let pinned2 = pin_rx2
        .try_recv()
        .expect("predecessor replies with reused isolated leaf");
    assert_eq!(
        pinned2.len(),
        1,
        "only the isolated prompt with admission cache reuse should be pinned"
    );
    assert_eq!(pinned2[0].blocks, 3);
    assert_eq!(pinned2[0].prompt_prefix, unique_prompts[4]);
}

/// Pure-CPU behavioral test of the `seed_from_predecessors` orchestrator:
/// 1. Skips a newer compatible predecessor that yields zero pinned prefixes and falls through to
///    the next compatible predecessor in newest-first order;
/// 2. Fans out `Message::SeedSharedPrefixes` across all target schedulers, aggregates imported
///    and committed block totals, sends `Message::UnpinSharedPrefixes` back to the pinned
///    predecessor, and stops without querying older predecessors;
/// 3. Guarantees RAII `Message::UnpinSharedPrefixes` cleanup even when a target scheduler
///    disconnects before replying.
#[test]
fn seed_from_predecessors_skips_empty_newer_predecessor_seeds_targets_and_unpins_on_disconnect() {
    let make_prefix = |owner: u64| PinnedSharedPrefix {
        pred_session: 7,
        pred_owner: OwnerId(owner),
        pred_lend_root: [0x11; 32],
        pred_numerics: Numerics(Key([0xAA; 32])),
        block_size: 4,
        contexts: vec![0],
        overwritten: Vec::new(),
        decls: Vec::new(),
        prompt_prefix: vec![1, 2, 3, 4],
        isolation_key: None,
        adapter: 0,
        blocks: 1,
        tables: vec![(0, 0, 1)],
        covered_owners: Vec::new(),
    };

    // Case 1: newer predecessor (epoch 5) returns empty, older predecessor (epoch 4) pins 1
    // prefix, oldest predecessor (epoch 3) must NOT be queried once epoch 4 succeeds.
    let (pred5_tx, pred5_rx) = unbounded::<Message>();
    let (pred4_tx, pred4_rx) = unbounded::<Message>();
    let (pred3_tx, pred3_rx) = unbounded::<Message>();
    let (tgt0_tx, tgt0_rx) = unbounded::<Message>();
    let (tgt1_tx, tgt1_rx) = unbounded::<Message>();

    let pred4_unpinned = Arc::new(Mutex::new(Vec::<OwnerId>::new()));
    let pred4_unpinned_bg = Arc::clone(&pred4_unpinned);
    let pred3_queried = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let pred3_queried_bg = Arc::clone(&pred3_queried);

    let prefix_for_4 = make_prefix(9001);
    let summary = std::thread::scope(|scope| {
        scope.spawn(move || {
            if let Ok(Message::PinSharedPrefixes(reply)) = pred5_rx.recv() {
                let _ = reply.send(Vec::new());
            }
        });
        scope.spawn(move || {
            while let Ok(msg) = pred4_rx.recv() {
                match msg {
                    Message::PinSharedPrefixes(reply) => {
                        let _ = reply.send(vec![prefix_for_4.clone()]);
                    }
                    Message::UnpinSharedPrefixes(owners) => {
                        lock(&pred4_unpinned_bg).extend(owners);
                        break;
                    }
                    other => panic!(
                        "unexpected pred4 message: {}",
                        std::any::type_name_of_val(&other)
                    ),
                }
            }
        });
        scope.spawn(move || {
            if pred3_rx.recv().is_ok() {
                pred3_queried_bg.store(true, std::sync::atomic::Ordering::Release);
            }
        });
        for rx in [tgt0_rx, tgt1_rx] {
            scope.spawn(move || {
                if let Ok(Message::SeedSharedPrefixes(pinned, reply)) = rx.recv() {
                    assert_eq!(pinned.len(), 1);
                    let _ = reply.send(SeedSummary {
                        prefixes: 1,
                        imported_blocks: 3,
                        committed_blocks: 3,
                        elapsed_ms: 1,
                    });
                }
            });
        }

        let predecessors = [
            (5, vec![pred5_tx]),
            (4, vec![pred4_tx]),
            (3, vec![pred3_tx]),
        ];
        seed_from_predecessors("dep-a", 6, &predecessors, &[tgt0_tx, tgt1_tx])
    });

    assert_eq!(summary.prefixes, 2);
    assert_eq!(summary.imported_blocks, 6);
    assert_eq!(summary.committed_blocks, 6);
    assert_eq!(*lock(&pred4_unpinned), vec![OwnerId(9001)]);
    assert!(
        !pred3_queried.load(std::sync::atomic::Ordering::Acquire),
        "older predecessors must not be queried after a newer predecessor seeded prefixes"
    );

    // Case 2: target disconnects mid-seed without replying; RAII `UnpinGuard` must still return
    // `Message::UnpinSharedPrefixes` to the predecessor so helper owners never leak.
    let (pred_tx, pred_rx) = unbounded::<Message>();
    let (dead_tgt_tx, dead_tgt_rx) = unbounded::<Message>();
    drop(dead_tgt_rx);
    let unpinned_on_err = Arc::new(Mutex::new(Vec::<OwnerId>::new()));
    let unpinned_on_err_bg = Arc::clone(&unpinned_on_err);
    let prefix_err = make_prefix(9002);

    let err_summary = std::thread::scope(|scope| {
        scope.spawn(move || {
            while let Ok(msg) = pred_rx.recv() {
                match msg {
                    Message::PinSharedPrefixes(reply) => {
                        let _ = reply.send(vec![prefix_err.clone()]);
                    }
                    Message::UnpinSharedPrefixes(owners) => {
                        lock(&unpinned_on_err_bg).extend(owners);
                        break;
                    }
                    _ => {}
                }
            }
        });
        let predecessors = [(6, vec![pred_tx])];
        seed_from_predecessors("dep-a", 7, &predecessors, &[dead_tgt_tx])
    });

    assert_eq!(err_summary.prefixes, 0);
    assert_eq!(err_summary.committed_blocks, 0);
    assert_eq!(
        *lock(&unpinned_on_err),
        vec![OwnerId(9002)],
        "RAII UnpinGuard must unpin predecessor owners even when target disconnects"
    );
}

/// End-to-end cross-layout `prefix_seed -> PrecopyDemand -> Precopy` contract:
/// 1. `PinSharedPrefixes` captures the active predecessor owner's `OwnerId` in `covered_owners`,
///    and `SeedSharedPrefixes` commits those shared prefix blocks into target's device catalogue
///    while retaining the passive `(home, pred_session, pred_owner) -> class -> pos -> key` map.
/// 2. `Message::PrecopyDemand` deducts every seeded block from raw demand, reporting ONLY the
///    unseeded tail bytes.
/// 3. `Message::Precopy` mounts seeded prefix blocks via zero-copy `Request::Pin` and imports ONLY
///    the unseeded tail via `Request::Import`; if a `Request::Pin` returns short (concurrent
///    eviction), the unpinned suffix is evicted from the passive seeded index and imported cleanly
///    on the very next round without looping or falsely tripping stagnation.
#[test]
fn prefix_seed_deducts_precopy_demand_zero_copy_pins_and_falls_back_on_short_pin() {
    let (mut pred, mut pred_pool, _pred_stamped) =
        hybrid_scheduler(1, 10, 0xA1, 0x55, 1, false, true);
    let (mut target, mut target_pool, target_stamped) =
        hybrid_scheduler(2, 20, 0xB2, 0x55, 1, false, true);

    // Build a 17-token (`4 * 4 + 1 = 17`, covering `blocks = 4` for both `after = 0` KV and
    // `after = 1` MTP) shared prompt prefix resident in `pred`'s catalogue.
    let prompt: Vec<u32> = (100..117).collect();
    let pred_salt = isolation_salt(None, 0);
    let pred_decls = pred.serving.contexts().decls().to_vec();
    let pred_ver = pred.serving.contexts().computation();
    let chain = Chained::new(
        pred_salt,
        prompt.clone(),
        Vec::new(),
        4,
        pred_ver,
        &pred_decls,
    )
    .expect("chain");
    let digests = chain.block_digests();
    let mut pred_catalogue = Vec::new();
    for ctx_idx in [0usize, 2usize] {
        let class = pred.arenas.contexts[ctx_idx];
        for digest in digests[ctx_idx].iter().take(4) {
            pred_catalogue.push((Key(digest.0), class, 4u16, 0u8, 1u64, 0u64));
        }
    }
    let snap = chain.snapshot_digest(pred_ver, 1, 4).expect("snap");
    pred_catalogue.push((Key(snap.0), 1u8, 4u16, 0u8, 1u64, 0u64));

    finish_initial_list(&mut pred, &mut pred_pool, pred_catalogue);
    finish_initial_list(&mut target, &mut target_pool, Vec::new());

    // Register an active predecessor request covering the 16-token prefix and attach its `OwnerId`.
    insert_active_request(&mut pred, 500, prompt.clone(), None, 16);
    let pred_owner = OwnerId(500);
    pred.requests
        .set_owner(RequestId(500), pred_owner, GroupId(0));
    pred.requests.waiting.clear();
    let _ = drain_requests(&mut pred_pool);

    // Phase 1: Pin shared prefixes on predecessor.
    let (pin_tx, pin_rx) = crossbeam_channel::bounded(1);
    pred.apply(Message::PinSharedPrefixes(pin_tx));
    pred.step();
    let mut pslot = 1u32;
    for _ in 0..8 {
        let reqs = drain_requests(&mut pred_pool);
        if reqs.is_empty() {
            break;
        }
        for (id, req) in reqs {
            match req {
                PoolRequest::Attach { .. } => {
                    push_completion(&mut pred_pool, id, Completion::Attached { slot: pslot });
                    pslot += 1;
                }
                PoolRequest::Pin { keys, .. } => {
                    push_completion(
                        &mut pred_pool,
                        id,
                        Completion::Pinned {
                            blocks: vec![vec![]; keys.len()],
                            host: 0,
                        },
                    );
                }
                other => panic!("unexpected pred request: {other:?}"),
            }
        }
        pred.step();
    }
    let pinned = pin_rx.try_recv().expect("predecessor pinned");
    assert_eq!(pinned.len(), 1);
    assert_eq!(
        pinned[0].covered_owners,
        vec![(10u32, pred_owner)],
        "pinned prefix must record covered active predecessor (session, owner)"
    );

    // Phase 2: Seed shared prefix onto target (before precopy).
    let (seed_tx, seed_rx) = crossbeam_channel::bounded(1);
    target.apply(Message::SeedSharedPrefixes(pinned, seed_tx));
    target.step();
    let mut tslot = 1u32;
    let mut target_catalogue = Vec::new();
    for _ in 0..16 {
        let reqs = drain_requests(&mut target_pool);
        let stamped = take_stamped(&target_stamped);
        if !stamped.is_empty() {
            target.apply(Message::Submit(stamped));
            target.step();
        }
        if reqs.is_empty() {
            if seed_rx.try_recv().is_ok() {
                break;
            }
            target.step();
            continue;
        }
        for (id, req) in reqs {
            match req {
                PoolRequest::Attach { .. } => {
                    push_completion(&mut target_pool, id, Completion::Attached { slot: tslot });
                    tslot += 1;
                }
                PoolRequest::Import { .. } => {
                    push_completion(
                        &mut target_pool,
                        id,
                        Completion::Imported { pages: Vec::new() },
                    );
                }
                PoolRequest::Commit {
                    class, key, tokens, ..
                } => {
                    target_catalogue.push((key, class, tokens, 0u8, 1u64, 0u64));
                    push_completion(&mut target_pool, id, Completion::Committed);
                }
                PoolRequest::Detach { .. } => {
                    push_completion(&mut target_pool, id, Completion::Done);
                }
                PoolRequest::List => {
                    push_completion(
                        &mut target_pool,
                        id,
                        Completion::Listing {
                            keys: target_catalogue.clone(),
                        },
                    );
                }
                other => panic!("unexpected seed request: {other:?}"),
            }
        }
        target.step();
    }
    assert!(
        target.has_seeded_owners(),
        "completed prefix seed must retain passive seeded owner index for precopy"
    );

    // Phase 3: `Message::PrecopyDemand` when predecessor owner holds 6 blocks `[0..6)` on classes
    // 0 and 2 (4 seeded prefix blocks + 2 unseeded decode tail blocks each).
    let owner_runs = vec![
        (10u32, pred_owner, 0u8, 0u32, 6u32),
        (10u32, pred_owner, 2u8, 0u32, 6u32),
    ];
    let (demand_tx, demand_rx) = crossbeam_channel::bounded(1);
    target.apply(Message::PrecopyDemand(demand_tx));
    target.step();
    let reqs = drain_requests(&mut target_pool);
    assert_eq!(reqs.len(), 1);
    assert!(matches!(reqs[0].1, PoolRequest::Owners));
    push_completion(
        &mut target_pool,
        reqs[0].0,
        Completion::Owners {
            runs: owner_runs.clone(),
        },
    );
    target.step();
    let demand = demand_rx.try_recv().expect("PrecopyDemand replied");
    // Class 0 block = 64B (2 unseeded + 1 active tail = 192B), Class 2 block = 64B (2 unseeded +
    // 1 active tail = 192B), Class 1 overwritten = 128B (live + checkpoint = 256B) -> 640B total,
    // strictly deducting all 4 seeded prefix blocks per appended class (512B).
    assert_eq!(demand.owners, 1);
    assert_eq!(
        demand.regions,
        vec![(0u8, 640u64)],
        "PrecopyDemand must deduct all 4 seeded prefix blocks per class while reserving active \
         tail blocks and overwritten live+checkpoint state for switch instant"
    );

    // Phase 4: `Message::Precopy` lists `Owners` to start, submits zero-copy `Request::Pin` for
    // `[0..4)` and `Request::Import { follow: true }` ONLY for `[4..6)`. Simulate class 0 Pin
    // returning short (only 2 of 4 blocks) so the evicted `[2..4)` falls back directly to a
    // streaming `Request::Import { follow: true }` without polling `Owners` again or retrying `Pin`.
    let (precopy_tx, precopy_rx) = crossbeam_channel::bounded(1);
    target.apply(Message::Precopy(precopy_tx));
    target.step();

    let mut pin_calls: Vec<(u8, u32, usize)> = Vec::new();
    let mut import_calls: Vec<Vec<(u8, u32, u32)>> = Vec::new();
    let mut owners_rounds = 0usize;
    for _ in 0..24 {
        let reqs = drain_requests(&mut target_pool);
        if reqs.is_empty() {
            if precopy_rx.try_recv().is_ok() {
                break;
            }
            target.step();
            continue;
        }
        for (id, req) in reqs {
            match req {
                PoolRequest::Owners => {
                    owners_rounds += 1;
                    push_completion(
                        &mut target_pool,
                        id,
                        Completion::Owners {
                            runs: owner_runs.clone(),
                        },
                    );
                }
                PoolRequest::Attach { .. } => {
                    push_completion(&mut target_pool, id, Completion::Attached { slot: tslot });
                    tslot += 1;
                }
                PoolRequest::Pin {
                    class, at, keys, ..
                } => {
                    pin_calls.push((class, at, keys.len()));
                    let granted = if class == 0 { 2 } else { keys.len() };
                    push_completion(
                        &mut target_pool,
                        id,
                        Completion::Pinned {
                            blocks: vec![vec![]; granted],
                            host: 0,
                        },
                    );
                }
                PoolRequest::Import { tables, follow, .. } => {
                    assert!(follow, "Precopy must use streaming follow: true");
                    // Mock BufferPool delivers the predecessor's currently committed blocks
                    // (`0..6`) intersecting `tables` with `done: false` so the open-ended follow
                    // stays alive until `Lend`.
                    let blocks: Vec<(u8, u32)> = tables
                        .iter()
                        .flat_map(|&(c, at, n)| {
                            let end = at.saturating_add(n).min(6);
                            (at..end).map(move |pos| (c, pos))
                        })
                        .collect();
                    import_calls.push(tables);
                    push_completion(
                        &mut target_pool,
                        id,
                        Completion::Followed {
                            blocks,
                            pages: Vec::new(),
                            done: false,
                        },
                    );
                }
                other => panic!("unexpected precopy request: {other:?}"),
            }
        }
        target.step();
    }

    assert_eq!(
        owners_rounds, 2,
        "streaming precopy lists Request::Owners once to start its follows and once more to \
         confirm what the owners still hold, and never polls"
    );
    assert_eq!(
        pin_calls,
        vec![(0, 0, 4), (2, 0, 4)],
        "short-pinned positions must be evicted from seeded index and never retried via Pin"
    );
    assert_eq!(
        import_calls,
        vec![vec![(0, 2, u32::MAX - 2), (2, 4, u32::MAX - 4)]],
        "short-pinned tail [2..4) and unseeded open-ended tail [4..u32::MAX) must coalesce into ONE open-ended follow"
    );
    let holder_owner = target
        .handoff
        .holder_owner_for(10u32, pred_owner.0)
        .expect("holder present");
    let holder = &target.handoff.imports[&holder_owner];
    assert!(holder.held.lacking(0, 0, 6).is_empty());
    assert!(holder.held.lacking(2, 0, 6).is_empty());
    assert!(
        !target.has_seeded_owners(),
        "passive seeded owner index must be cleared once precopy catches up"
    );
}

/// Streaming pre-copy lists `Owners` to start and once more to confirm its targets, launches one
/// `Request::Import { follow: true }` per listed predecessor owner, replies ready once the targets
/// land, and keeps any still-open follow streaming newly committed blocks into the holder until
/// `done: true`.
#[test]
fn streaming_precopy_confirms_its_listing_once_and_continues_streaming_new_commits() {
    let (mut target, mut target_pool, _) = hybrid_scheduler(2, 20, 0xB2, 0x55, 1, false, true);
    finish_initial_list(&mut target, &mut target_pool, Vec::new());
    assert!(!target.has_seeded_owners());

    let (precopy_tx, precopy_rx) = crossbeam_channel::bounded(1);
    target.apply(Message::Precopy(precopy_tx));
    target.step();

    let mut tslot = 1u32;
    let mut owners_rounds = 0usize;
    let mut follow_ids: Vec<(storage::runtime::RequestId, OwnerId)> = Vec::new();
    let mut done = false;

    for _ in 0..16 {
        let reqs = drain_requests(&mut target_pool);
        if reqs.is_empty() {
            if precopy_rx.try_recv().is_ok() {
                done = true;
                break;
            }
            target.step();
            continue;
        }
        for (id, req) in reqs {
            match req {
                PoolRequest::Owners => {
                    owners_rounds += 1;
                    push_completion(
                        &mut target_pool,
                        id,
                        Completion::Owners {
                            runs: vec![
                                (10u32, OwnerId(10), 0u8, 0u32, 4u32),
                                (10u32, OwnerId(20), 0u8, 0u32, 4u32),
                                (10u32, OwnerId(30), 0u8, 0u32, 4u32),
                            ],
                        },
                    );
                }
                PoolRequest::Attach { .. } => {
                    push_completion(&mut target_pool, id, Completion::Attached { slot: tslot });
                    tslot += 1;
                }
                PoolRequest::Import {
                    owner,
                    tables,
                    follow,
                    ..
                } => {
                    assert!(follow, "Precopy must submit follow: true");
                    assert_eq!(
                        tables,
                        vec![(0, 0, u32::MAX), (2, 0, u32::MAX)],
                        "Precopy follow must stay open-ended (`u32::MAX`) across all appended classes (skipping overwritten class 1) so post-Owners commits stream until Lend"
                    );
                    let blocks: Vec<(u8, u32)> = tables
                        .iter()
                        .flat_map(|&(c, at, n)| {
                            let end = at.saturating_add(n).min(4);
                            (at..end).map(move |pos| (c, pos))
                        })
                        .collect();
                    follow_ids.push((id, owner));
                    // Deliver initial committed blocks with `done: false` (follow stays open!).
                    push_completion(
                        &mut target_pool,
                        id,
                        Completion::Followed {
                            blocks,
                            pages: Vec::new(),
                            done: false,
                        },
                    );
                }
                other => panic!("unexpected precopy request: {other:?}"),
            }
        }
        target.step();
    }

    assert!(
        done,
        "precopy must reply ready as soon as initial targets land"
    );
    assert_eq!(
        owners_rounds, 2,
        "lists Owners once to start the follows and once to confirm the targets, never more"
    );
    assert_eq!(follow_ids.len(), 3);

    // While switch/drain proceeds, the open follow streams additional newly committed blocks
    // (positions 4..6) into owner 20's holder with zero extra `Owners` polling, then closes.
    let (fid, _) = follow_ids
        .iter()
        .copied()
        .find(|(_, o)| target.handoff.imports[o].lender == Some((10, OwnerId(20))))
        .expect("follow for owner 20");
    push_completion(
        &mut target_pool,
        fid,
        Completion::Followed {
            blocks: vec![(0, 4), (0, 5)],
            pages: Vec::new(),
            done: true,
        },
    );
    target.step();
    let holder_20 = target
        .handoff
        .holder_owner_for(10, 20)
        .expect("holder for owner 20");
    assert!(
        target.handoff.imports[&holder_20]
            .held
            .lacking(0, 0, 6)
            .is_empty()
    );
    assert!(!target.handoff.imports[&holder_20].is_follow_active());
}

/// Multi-DP predecessor deduplication: when 2 sibling predecessor schedulers pin the identical
/// shared prefix, `pin_from_predecessors` deduplicates them to 1 `PinnedSharedPrefix`, merges all
/// `(pred_session, OwnerId)` `covered_owners` from both schedulers, immediately unpins the
/// redundant helper owner before returning, and unpins the kept helper owner when the RAII
/// `PredecessorPinGuard` drops.
#[test]
fn pin_from_predecessors_deduplicates_across_sibling_dp_schedulers_and_unpins_redundant() {
    let make = |session: u32, helper: u64, covered: Vec<(u32, OwnerId)>| PinnedSharedPrefix {
        pred_session: session,
        pred_owner: OwnerId(helper),
        pred_lend_root: [0x11; 32],
        pred_numerics: Numerics(Key([0xAA; 32])),
        block_size: 4,
        contexts: vec![0],
        overwritten: Vec::new(),
        decls: Vec::new(),
        prompt_prefix: vec![1, 2, 3, 4],
        isolation_key: None,
        adapter: 0,
        blocks: 1,
        tables: vec![(0, 0, 1)],
        covered_owners: covered,
    };

    let (pred0_tx, pred0_rx) = unbounded::<Message>();
    let (pred1_tx, pred1_rx) = unbounded::<Message>();
    let p0 = make(10, 8001, vec![(10, OwnerId(101))]);
    let p1 = make(11, 8002, vec![(11, OwnerId(202)), (10, OwnerId(101))]);

    let immediate_unpin_1 = Arc::new(Mutex::new(Vec::<OwnerId>::new()));
    let immediate_unpin_1_bg = Arc::clone(&immediate_unpin_1);
    let final_unpin_0 = Arc::new(Mutex::new(Vec::<OwnerId>::new()));
    let final_unpin_0_bg = Arc::clone(&final_unpin_0);
    let (redundant_done_tx, redundant_done_rx) = crossbeam_channel::bounded::<()>(1);

    std::thread::scope(|scope| {
        scope.spawn(move || {
            while let Ok(msg) = pred0_rx.recv() {
                match msg {
                    Message::PinSharedPrefixes(reply) => {
                        let _ = reply.send(vec![p0.clone()]);
                    }
                    Message::UnpinSharedPrefixes(owners) => {
                        lock(&final_unpin_0_bg).extend(owners);
                        break;
                    }
                    _ => {}
                }
            }
        });
        scope.spawn(move || {
            while let Ok(msg) = pred1_rx.recv() {
                match msg {
                    Message::PinSharedPrefixes(reply) => {
                        let _ = reply.send(vec![p1.clone()]);
                    }
                    Message::UnpinSharedPrefixes(owners) => {
                        lock(&immediate_unpin_1_bg).extend(owners);
                        let _ = redundant_done_tx.send(());
                        break;
                    }
                    _ => {}
                }
            }
        });

        let predecessors = [(4, vec![pred0_tx, pred1_tx])];
        let (epoch, pinned, guard) =
            pin_from_predecessors(&predecessors).expect("deduplicated pin result");
        assert_eq!(epoch, 4);
        assert_eq!(
            pinned.len(),
            1,
            "identical prefixes across sibling DP schedulers must deduplicate to 1"
        );
        assert_eq!(pinned[0].pred_owner, OwnerId(8001));
        assert_eq!(
            pinned[0].covered_owners,
            vec![(10, OwnerId(101)), (11, OwnerId(202))],
            "covered_owners from all merged sibling schedulers must be preserved without duplicates"
        );
        // Redundant helper on pred1 must ALREADY be unpinned BEFORE `guard` drops!
        redundant_done_rx
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("redundant helper unpinned immediately");
        assert_eq!(*lock(&immediate_unpin_1), vec![OwnerId(8002)]);
        assert!(
            lock(&final_unpin_0).is_empty(),
            "kept helper must remain pinned until PredecessorPinGuard drops"
        );
        drop(guard);
    });

    assert_eq!(*lock(&final_unpin_0), vec![OwnerId(8001)]);
}

/// When the newest predecessor epoch yields pinned prefixes that the target rejects as
/// incompatible (`committed_blocks == 0`), `seed_from_predecessors` must unpin that predecessor
/// and fall through to earlier compatible predecessor epochs until one commits blocks.
#[test]
fn seed_from_predecessors_falls_through_when_newest_predecessor_is_rejected() {
    let make_prefix = |owner: u64, pred_session: u32| PinnedSharedPrefix {
        pred_session,
        pred_owner: OwnerId(owner),
        pred_lend_root: [0x11; 32],
        pred_numerics: Numerics(Key([0x41; 32])),
        block_size: 4,
        contexts: vec![0],
        overwritten: Vec::new(),
        decls: Vec::new(),
        prompt_prefix: vec![1; 4],
        isolation_key: None,
        adapter: 0,
        blocks: 1,
        tables: vec![(0, 0, 1)],
        covered_owners: Vec::new(),
    };

    let (pred_new_tx, pred_new_rx) = unbounded::<Message>();
    let (pred_old_tx, pred_old_rx) = unbounded::<Message>();
    let (tgt_tx, tgt_rx) = unbounded::<Message>();

    let new_unpinned = Arc::new(Mutex::new(Vec::<OwnerId>::new()));
    let old_unpinned = Arc::new(Mutex::new(Vec::<OwnerId>::new()));
    let new_unpinned_bg = Arc::clone(&new_unpinned);
    let old_unpinned_bg = Arc::clone(&old_unpinned);
    let p_new = make_prefix(7001, 10);
    let p_old = make_prefix(7002, 20);

    let summary = std::thread::scope(|scope| {
        scope.spawn(move || {
            while let Ok(msg) = pred_new_rx.recv() {
                match msg {
                    Message::PinSharedPrefixes(reply) => {
                        let _ = reply.send(vec![p_new.clone()]);
                    }
                    Message::UnpinSharedPrefixes(owners) => {
                        lock(&new_unpinned_bg).extend(owners);
                        break;
                    }
                    _ => {}
                }
            }
        });
        scope.spawn(move || {
            while let Ok(msg) = pred_old_rx.recv() {
                match msg {
                    Message::PinSharedPrefixes(reply) => {
                        let _ = reply.send(vec![p_old.clone()]);
                    }
                    Message::UnpinSharedPrefixes(owners) => {
                        lock(&old_unpinned_bg).extend(owners);
                        break;
                    }
                    _ => {}
                }
            }
        });
        scope.spawn(move || {
            while let Ok(msg) = tgt_rx.recv() {
                if let Message::SeedSharedPrefixes(prefixes, reply) = msg {
                    if prefixes[0].pred_session == 10 {
                        // Reject newest predecessor (incompatible layout/numerics).
                        let _ = reply.send(SeedSummary::default());
                    } else {
                        let _ = reply.send(SeedSummary {
                            prefixes: 1,
                            imported_blocks: 2,
                            committed_blocks: 2,
                            elapsed_ms: 1,
                        });
                        break;
                    }
                }
            }
        });

        let predecessors = [(5, vec![pred_new_tx]), (4, vec![pred_old_tx])];
        seed_from_predecessors("dep-fallthrough", 6, &predecessors, &[tgt_tx])
    });

    assert_eq!(summary.prefixes, 1);
    assert_eq!(summary.committed_blocks, 2);
    assert_eq!(*lock(&new_unpinned), vec![OwnerId(7001)]);
    assert_eq!(*lock(&old_unpinned), vec![OwnerId(7002)]);
}

/// A stale `Listing::Catalogue { seed: Some(old_id) }` left in flight when an earlier
/// `SeedSharedPrefixes` was aborted must NOT complete a newer `SeedSharedPrefixes` waiting for
/// its own catalogue listing.
#[test]
fn stale_aborted_seed_listing_cannot_complete_newer_seed() {
    let (mut target, mut pool, stamped) = hybrid_scheduler(2, 2, 0x32, 0x41, 2, false, true);
    target.groups[0].capacity.slots = 16;
    finish_initial_list(&mut target, &mut pool, Vec::new());

    let prompt: Vec<u32> = (10..15).collect();
    let decls = target.serving.contexts().decls().to_vec();
    let prefix = PinnedSharedPrefix {
        pred_session: 1,
        pred_owner: OwnerId(500),
        pred_lend_root: [0xAA; 32],
        pred_numerics: target.policy.numerics,
        block_size: 4,
        contexts: target.arenas.contexts.clone(),
        overwritten: target.arenas.overwritten.clone(),
        decls,
        prompt_prefix: prompt,
        isolation_key: None,
        adapter: 0,
        blocks: 1,
        tables: vec![(0, 0, 1)],
        covered_owners: Vec::new(),
    };

    // Drive seed #1 all the way until it emits its post-commit `Request::List`, then abort it
    // by starting seed #2 BEFORE answering seed #1's `List`.
    let (tx1, rx1) = unbounded();
    target.apply(Message::SeedSharedPrefixes(vec![prefix.clone()], tx1));
    let mut seed1_list_id = None;
    let mut slot = 1u32;
    for _ in 0..16 {
        target.step();
        let stamped_reqs = take_stamped(&stamped);
        if !stamped_reqs.is_empty() {
            target.apply(Message::Submit(stamped_reqs));
            target.step();
        }
        for (id, req) in drain_requests(&mut pool) {
            match req {
                PoolRequest::Attach { .. } => {
                    push_completion(&mut pool, id, Completion::Attached { slot });
                    slot += 1;
                }
                PoolRequest::Import { .. } => {
                    push_completion(&mut pool, id, Completion::Imported { pages: Vec::new() });
                }
                PoolRequest::Commit { .. } => {
                    push_completion(&mut pool, id, Completion::Committed);
                }
                PoolRequest::Detach { .. } => {
                    push_completion(&mut pool, id, Completion::Done);
                }
                PoolRequest::List => {
                    seed1_list_id = Some(id);
                }
                _ => {}
            }
        }
        if seed1_list_id.is_some() {
            break;
        }
    }
    let stale_list_id = seed1_list_id.expect("seed #1 submitted its post-commit List");

    // Start seed #2, aborting seed #1 while seed #1's `List` is still unanswered on `Lane::Hot`.
    let (tx2, rx2) = unbounded();
    target.apply(Message::SeedSharedPrefixes(vec![prefix], tx2));
    assert!(rx1.try_recv().is_ok(), "seed #1 replies on abort");

    // Answering seed #1's stale `List` (`seed: Some(1)`) unblocks `Lane::Hot` and invokes
    // `on_prefix_seed_listed(1)` while seed #2 (`seed_id = 2`) is active; it MUST NOT complete
    // or corrupt seed #2.
    push_completion(
        &mut pool,
        stale_list_id,
        Completion::Listing { keys: Vec::new() },
    );
    target.step();
    assert!(
        rx2.try_recv().is_err(),
        "stale List from aborted seed #1 must not complete active seed #2"
    );

    // Drive seed #2 through Attach -> Import -> Commit -> Detach until it queues its own `List`.
    let mut seed2_list_id = None;
    for _ in 0..16 {
        target.step();
        let stamped_reqs = take_stamped(&stamped);
        if !stamped_reqs.is_empty() {
            target.apply(Message::Submit(stamped_reqs));
            target.step();
        }
        for (id, req) in drain_requests(&mut pool) {
            match req {
                PoolRequest::Attach { .. } => {
                    push_completion(&mut pool, id, Completion::Attached { slot });
                    slot += 1;
                }
                PoolRequest::Import { .. } => {
                    push_completion(&mut pool, id, Completion::Imported { pages: Vec::new() });
                }
                PoolRequest::Commit { .. } => {
                    push_completion(&mut pool, id, Completion::Committed);
                }
                PoolRequest::Detach { .. } => {
                    push_completion(&mut pool, id, Completion::Done);
                }
                PoolRequest::List => {
                    seed2_list_id = Some(id);
                }
                _ => {}
            }
        }
        if seed2_list_id.is_some() {
            break;
        }
    }
    let fresh_list_id = seed2_list_id.expect("seed #2 submitted its post-commit List");
    assert!(
        rx2.try_recv().is_err(),
        "seed #2 must remain pending until its own List completes"
    );

    // Also verify directly that a late stale seed-id callback arriving while seed #2 is in
    // `awaiting_lists == Some(1)` is ignored.
    target.on_prefix_seed_listed(1);
    assert!(
        rx2.try_recv().is_err(),
        "mismatched seed_id callback must not decrement active seed #2 awaiting_lists"
    );

    // Answering seed #2's own `List` completes seed #2 cleanly.
    push_completion(
        &mut pool,
        fresh_list_id,
        Completion::Listing { keys: Vec::new() },
    );
    target.step();
    let summary = rx2
        .try_recv()
        .expect("seed #2 must complete once its own List finishes");
    assert_eq!(summary.prefixes, 1);
    assert_eq!(summary.committed_blocks, 1);
}
