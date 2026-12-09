//! Host-tier and switch-host detach unit tests.

use std::collections::BTreeMap;
use std::num::NonZeroU32;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use hlse_core::contexts::KeyForm;
use proto::config::{DeviceKind, KvCacheConfig, SchedulerConfig, WorkerGroupConfig};
use proto::request::{
    CachePolicy, GenerationFeatures, GenerationLimits, GenerationRequest, MigrationCause,
    MultimodalInputs, Request, RequestId as ProtoRequestId, SamplingParams,
};
use storage::runtime::{
    Class, Completion, Context, Group, GroupId, Medium, Open, Opened, Page, Region, Registers,
    Request as PoolRequest, RequestId as PoolRequestId, Segments,
};
use storage::{Key, QueuePair};

use crate::batch::cache::ContextPolicy;
use crate::batch::capacity::CapturedShapes;
use crate::batch::{
    BatchOutput, CallOutput, CallStatus, Generations, ScheduleOutput, Shape, StepMode,
    TimingCounters,
};
use crate::scheduler::types::tests::{built_in, capacity, tuned};
use crate::scheduler::{Executor, Message, Scheduler};

const PAGE: u64 = 4096;

#[derive(Default)]
struct TestExecutor {
    submitted: Arc<Mutex<Vec<ScheduleOutput>>>,
    stamped: Arc<Mutex<Vec<PoolRequest>>>,
}

impl Executor for TestExecutor {
    fn submit(&self, batch: ScheduleOutput) {
        self.submitted.lock().unwrap().push(batch);
    }

    fn map(&self, _: GroupId, _: u32, _: PoolRequestId, _: Option<PoolRequest>, _: Completion) {}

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
        groups: vec![Group {
            id: group_id,
            memory: "memory".to_owned(),
            slots: 16,
            regions: vec![vec![0], vec![1], Vec::new()],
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
        limits: vec![8, 8, 4],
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
    cap.cache_groups = vec![
        (ContextPolicy::append(), 16),
        (ContextPolicy::overwrite(), 16),
    ];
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
        0,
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
    sched.step();
    for (id, req) in drain_requests(pool) {
        if matches!(req, PoolRequest::List) {
            push_completion(pool, id, Completion::Listing { keys: keys.clone() });
        }
    }
    sched.step();
    let _ = drain_requests(pool);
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

#[test]
fn detach_host_reloads_snapshots_then_prefixes_relists_and_forgets_tier() {
    let (mut sched, mut pool, _, stamped) = make_hybrid_scheduler();
    finish_listing(&mut sched, &mut pool, Vec::new());

    let (tx, rx) = crossbeam_channel::bounded(1);
    sched.apply(Message::AttachHost(vec![0, 1], None, tx));
    sched.step();
    assert_eq!(rx.try_recv(), Ok(()));

    let key_prefix = Key([0x11; 32]);
    let key_snapshot = Key([0x22; 32]);
    sched.apply(Message::Relist);
    finish_listing(
        &mut sched,
        &mut pool,
        vec![(key_prefix, 0, 16, 0, 0, 1), (key_snapshot, 1, 16, 0, 0, 1)],
    );

    // Begin `Message::DetachHost`: must reload host-only blocks (overwritten snapshot class 1
    // FIRST, then appended prefix class 0) before replying.
    let (detach_tx, detach_rx) = crossbeam_channel::bounded(1);
    sched.apply(Message::DetachHost(vec![0, 1], detach_tx));
    sched.step();
    assert!(
        detach_rx.try_recv().is_err(),
        "DetachHost must wait until pre-detach GPU reload and relist finish"
    );

    // Wave 1: temporary owner attaches first, then `Pair` releases Wave 1's `Request::Load`
    // for overwritten snapshot (class 1, at = 1) ahead of appended prefix (class 0).
    let mut wave1 = drain_requests(&mut pool);
    let temp_owner = wave1
        .iter()
        .find_map(|(id, req)| match *req {
            PoolRequest::Attach { owner, .. } => {
                push_completion(&mut pool, *id, Completion::Attached { slot: 0 });
                Some(owner)
            }
            _ => None,
        })
        .expect("DetachHost attaches temporary reload owner");
    sched.step();
    wave1.extend(drain_requests(&mut pool));
    let snap_load_id = wave1
        .iter()
        .find_map(|(id, req)| match req {
            PoolRequest::Attach { .. } => None,
            PoolRequest::Load {
                owner,
                class: 1,
                at: 1,
                keys,
            } if *owner == temp_owner && *keys == vec![key_snapshot] => Some(*id),
            other => panic!("unexpected wave 1 request before snapshot loads: {other:?}"),
        })
        .expect("Wave 1 must prioritize overwritten KeyForm::Snapshot block");

    // Complete snapshot H2D copy (`Copy` -> `Finish -> Loaded`).
    push_completion(
        &mut pool,
        snap_load_id,
        Completion::Copy {
            group: GroupId(0),
            keys: vec![key_snapshot],
            from: Vec::new(),
            to: Vec::new(),
            encodings: None,
            parts: Vec::new(),
        },
    );
    sched.step();
    let _ = drain_requests(&mut pool);
    sched.apply(Message::Submit(vec![PoolRequest::Finish {
        copy: snap_load_id,
        ok: true,
        after: Vec::new(),
    }]));
    sched.step();
    let finish_id = drain_requests(&mut pool)
        .into_iter()
        .find_map(|(id, req)| matches!(req, PoolRequest::Finish { .. }).then_some(id))
        .expect("Finish submitted for snapshot load");
    push_completion(&mut pool, finish_id, Completion::Loaded);
    sched.step();
    flush_stamped(&mut sched, &stamped);

    // Wave 1 releases `(temp_owner, class=1, at=1, count=1)` keeping the block cached on GPU.
    let rel1_id = drain_requests(&mut pool)
        .into_iter()
        .find_map(|(id, req)| {
            matches!(
                req,
                PoolRequest::Release {
                    owner,
                    class: 1,
                    at: 1,
                    count: 1,
                    ..
                } if owner == temp_owner
            )
            .then_some(id)
        })
        .expect("Wave 1 releases reloaded snapshot position");
    push_completion(&mut pool, rel1_id, Completion::Done);
    sched.step();

    // Wave 2: loads appended prefix block (`class = 0, at = 0`).
    let pref_load_id = drain_requests(&mut pool)
        .into_iter()
        .find_map(|(id, req)| {
            matches!(
                req,
                PoolRequest::Load {
                    owner,
                    class: 0,
                    at: 0,
                    ref keys,
                } if owner == temp_owner && *keys == vec![key_prefix]
            )
            .then_some(id)
        })
        .expect("Wave 2 loads appended prefix block");
    push_completion(
        &mut pool,
        pref_load_id,
        Completion::Copy {
            group: GroupId(0),
            keys: vec![key_prefix],
            from: Vec::new(),
            to: Vec::new(),
            encodings: None,
            parts: Vec::new(),
        },
    );
    sched.step();
    let _ = drain_requests(&mut pool);
    sched.apply(Message::Submit(vec![PoolRequest::Finish {
        copy: pref_load_id,
        ok: true,
        after: Vec::new(),
    }]));
    sched.step();
    let finish2_id = drain_requests(&mut pool)
        .into_iter()
        .find_map(|(id, req)| matches!(req, PoolRequest::Finish { .. }).then_some(id))
        .expect("Finish submitted for prefix load");
    push_completion(&mut pool, finish2_id, Completion::Loaded);
    sched.step();
    flush_stamped(&mut sched, &stamped);
    let rel2_id = drain_requests(&mut pool)
        .into_iter()
        .find_map(|(id, req)| {
            matches!(
                req,
                PoolRequest::Release {
                    owner,
                    class: 0,
                    at: 0,
                    count: 1,
                    ..
                } if owner == temp_owner
            )
            .then_some(id)
        })
        .expect("Wave 2 releases reloaded prefix position");
    push_completion(&mut pool, rel2_id, Completion::Done);
    sched.step();
    flush_stamped(&mut sched, &stamped);

    // After all waves: scheduler submits `Request::List` before `ForgetTier` (which consumes
    // the completion ring budget while outstanding, holding the stamped `Request::Detach` in
    // `Pair::held` until `Completion::Listing` completes).
    let finalize_reqs = drain_requests(&mut pool);
    let list_id = finalize_reqs
        .iter()
        .find_map(|(id, req)| matches!(req, PoolRequest::List).then_some(*id))
        .expect("DetachHost lists catalogue before ForgetTier");
    push_completion(
        &mut pool,
        list_id,
        Completion::Listing {
            keys: vec![(key_prefix, 0, 16, 0, 1, 1), (key_snapshot, 1, 16, 0, 1, 1)],
        },
    );
    sched.step();
    flush_stamped(&mut sched, &stamped);

    let after_list_reqs = drain_requests(&mut pool);
    let detach_id = finalize_reqs
        .iter()
        .chain(after_list_reqs.iter())
        .find_map(|(id, req)| {
            matches!(req, PoolRequest::Detach { owner, .. } if *owner == temp_owner).then_some(*id)
        })
        .unwrap_or_else(|| {
            panic!(
                "DetachHost detaches temporary reload owner {temp_owner:?}; \
                 finalize_reqs={finalize_reqs:?}, after_list_reqs={after_list_reqs:?}"
            )
        });
    push_completion(&mut pool, detach_id, Completion::Done);
    sched.step();

    assert_eq!(
        detach_rx.try_recv(),
        Ok(()),
        "DetachHost replies once post-reload catalogue has been learned and tier forgotten"
    );
    assert_eq!(
        sched.groups[0].held, 0,
        "temporary reload owner's slot must be returned after Detach completes"
    );
    assert!(sched.tier.switch_hosted.is_empty());
    assert_eq!(
        sched.serving.contexts().tier_blocks().len(),
        0,
        "host tier blocks must be forgotten after DetachHost"
    );
    let gpu_keys: Vec<Key> = sched
        .serving
        .contexts()
        .shared_blocks(0)
        .filter_map(|(digest, shared)| shared.id.map(|_| Key(digest.0)))
        .collect();
    assert!(
        gpu_keys.contains(&key_snapshot) && gpu_keys.contains(&key_prefix),
        "both reloaded blocks must remain learned on GPU after DetachHost: {gpu_keys:?}"
    );
}

#[test]
fn detach_host_stops_cleanly_on_shortage_and_skips_reload_when_draining() {
    // (a) Shortage stops reload cleanly without evicting GPU cache or hanging.
    let (mut sched, mut pool, _, stamped) = make_hybrid_scheduler();
    finish_listing(&mut sched, &mut pool, Vec::new());

    let (tx, rx) = crossbeam_channel::bounded(1);
    sched.apply(Message::AttachHost(vec![0], None, tx));
    sched.step();
    assert_eq!(rx.try_recv(), Ok(()));

    let k1 = Key([0x31; 32]);
    let k2 = Key([0x32; 32]);
    sched.apply(Message::Relist);
    finish_listing(
        &mut sched,
        &mut pool,
        vec![(k1, 0, 16, 0, 0, 1), (k2, 0, 16, 0, 0, 1)],
    );

    let (detach_tx, detach_rx) = crossbeam_channel::bounded(1);
    sched.apply(Message::DetachHost(vec![0], detach_tx));
    sched.step();
    let mut temp_owner = None;
    for (id, req) in drain_requests(&mut pool) {
        if let PoolRequest::Attach { owner, .. } = req {
            temp_owner = Some(owner);
            push_completion(&mut pool, id, Completion::Attached { slot: 0 });
        }
    }
    let temp_owner = temp_owner.expect("temporary owner attached");
    // Wave 1 may contain multiple `Request::Load`s (up to `copy_budget` / free capacity);
    // answer every load in the wave with `Shortage` and confirm no second wave is issued.
    let mut saw_load = 0usize;
    let mut cleanup = Vec::new();
    for _ in 0..4 {
        sched.step();
        flush_stamped(&mut sched, &stamped);
        let batch = drain_requests(&mut pool);
        let mut answered_load = false;
        for (id, req) in batch {
            if let PoolRequest::Load { owner, .. } = req {
                saw_load += 1;
                answered_load = true;
                push_completion(&mut pool, id, Completion::Shortage { owner: Some(owner) });
            } else {
                cleanup.push((id, req));
            }
        }
        if !answered_load && !cleanup.is_empty() {
            break;
        }
    }
    assert!(
        saw_load > 0,
        "expected at least one pre-detach Request::Load"
    );
    assert!(
        cleanup.iter().any(
            |(_, req)| matches!(req, PoolRequest::Detach { owner, .. } if *owner == temp_owner)
        ),
        "Shortage must immediately detach temporary owner: {cleanup:?}"
    );
    assert!(
        !cleanup
            .iter()
            .any(|(_, req)| matches!(req, PoolRequest::Evict { .. })),
        "pre-detach reload Shortage must never evict existing GPU blocks: {cleanup:?}"
    );
    assert_eq!(detach_rx.try_recv(), Ok(()));
    assert!(sched.tier.switch_hosted.is_empty());
    assert_eq!(sched.serving.contexts().tier_blocks().len(), 0);

    // (b) When draining, `DetachHost` skips reload completely and replies at once.
    let (mut sched2, mut pool2, _, _) = make_hybrid_scheduler();
    finish_listing(&mut sched2, &mut pool2, Vec::new());

    let (tx2, rx2) = crossbeam_channel::bounded(1);
    sched2.apply(Message::AttachHost(vec![0], None, tx2));
    sched2.step();
    assert_eq!(rx2.try_recv(), Ok(()));

    sched2.apply(Message::Relist);
    finish_listing(&mut sched2, &mut pool2, vec![(k1, 0, 16, 0, 0, 1)]);

    let (drain_tx, _drain_rx) = crossbeam_channel::bounded(1);
    sched2.apply(Message::Drain(
        MigrationCause::Drain,
        Some(Instant::now()),
        false,
        false,
        drain_tx,
    ));
    sched2.step();
    let _ = drain_requests(&mut pool2);

    let (detach_tx2, detach_rx2) = crossbeam_channel::bounded(1);
    sched2.apply(Message::DetachHost(vec![0], detach_tx2));
    sched2.step();
    let drain_reqs = drain_requests(&mut pool2);
    assert!(
        !drain_reqs
            .iter()
            .any(|(_, req)| matches!(req, PoolRequest::Attach { .. } | PoolRequest::Load { .. })),
        "draining scheduler must skip pre-detach host reload: {drain_reqs:?}"
    );
    assert_eq!(detach_rx2.try_recv(), Ok(()));
    assert!(sched2.tier.switch_hosted.is_empty());
    assert_eq!(sched2.serving.contexts().tier_blocks().len(), 0);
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
    push_completion(&mut pool, store_b, Completion::Shortage { owner: None });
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
    sched.apply(Message::DemoteUnheld(0, vec![key], demote_tx));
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
        sched.exec.pending_carriers.get(&GroupId(0)),
        Some(&false),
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
    assert!(!sched.exec.pending_carriers.contains_key(&GroupId(0)));
}

/// Slab-granularity (`2 MiB`) page size for dual-arena tests so the built-in `slab` allocator
/// models exact whole-slab room on `kv-rw` and `kv-ro`.
const DUAL_SEG: u64 = 2 << 20;

/// Dual-arena hybrid scheduler where both class 0 (`Appended`) and class 1 (`Overwritten`)
/// share dual arenas `[kv-rw (0), kv-ro (1)]` of `rw_units` / `ro_units` 2 MiB slabs each,
/// with `host_tier = false`.
fn make_dual_hybrid_scheduler(rw_units: u32, ro_units: u32) -> TestHarness {
    let mut pool = QueuePair::create(1 << 20, 1).unwrap();
    let engine = QueuePair::open(pool.duplicate().unwrap(), true).unwrap();
    let mut scratch = Vec::new();
    while pool.next_request(&mut scratch).unwrap() {}

    let group_id = GroupId(0);
    let limit = rw_units.saturating_add(ro_units).max(16);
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
                unit_bytes: DUAL_SEG,
                part_bytes: DUAL_SEG,
                reserved: 0,
                units: rw_units,
                limit,
                segments: Vec::new(),
                memory: String::new(),
            },
            Region {
                name: "kv-ro".to_owned(),
                tier: Medium::Device,
                space: "kv".to_owned(),
                unit_bytes: DUAL_SEG,
                part_bytes: DUAL_SEG,
                reserved: 0,
                units: ro_units,
                limit,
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
                pages: vec![(DUAL_SEG, 64)],
            },
            Class {
                units: 1,
                host: None,
                tensors: [1; 32],
                encoding: [1; 32],
                context: Some(Context::Overwritten),
                pages: vec![(DUAL_SEG, 64)],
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
        regions: vec![(0, rw_units), (1, ro_units), (2, 4)],
        segments: vec![
            Segments::default(),
            Segments::default(),
            Segments::default(),
        ],
        limits: vec![limit, limit, 4],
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
    cap.cache_groups = vec![
        (ContextPolicy::append(), 16),
        (ContextPolicy::overwrite(), 16),
    ];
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
        0,
        engine,
        vec![(group_cfg, cap)],
        built_in(),
        Box::new(executor),
        out_tx,
        Arc::new(Generations::new(1, 1)),
        tuned(),
    )
    .expect("dual hybrid scheduler builds on CPU");
    (sched, pool, submitted, stamped)
}

fn chain_for_prompt(sched: &Scheduler, prompt: &[u32]) -> hlse_core::contexts::Chained {
    let contexts = sched.serving.contexts();
    hlse_core::contexts::Chained::new(
        sched.key_root(0).to_vec(),
        prompt.to_vec(),
        Vec::new(),
        sched.arenas.block_size,
        contexts.version(),
        contexts.decls(),
    )
    .expect("chained digests for hybrid prompt")
}

/// Registers an active in-place adopted continuation holding `shared_blocks` in context 0 so
/// tests can exercise post-import eviction and detach paths before any new arrival arrives.
fn register_adopted_continuation(
    sched: &mut Scheduler,
    id: u64,
    prompt: Vec<u32>,
    shared_blocks: &[Key],
) {
    let req_id = ProtoRequestId(id);
    let Request::Generation(req) = gen_request(id, prompt) else {
        unreachable!();
    };
    let mut entry = crate::scheduler::entry::Entry::new(*req, 1, Instant::now(), 16, false);
    for (idx, &key) in shared_blocks.iter().enumerate() {
        entry.binding.shared.insert((0, idx), key);
    }
    sched.requests.insert(req_id, entry);
    sched.requests.homes.insert(req_id, 0);
    let entries: Vec<(usize, usize, Key)> = shared_blocks
        .iter()
        .enumerate()
        .map(|(idx, &key)| (0, idx, key))
        .collect();
    sched.track_adopted_holders(req_id, 0, &entries);
}

/// A resident overwritten snapshot shallower than the exact shared-prefix branch boundary
/// (e.g. `k = 2` inside a 4-block shared prefix) must be anchored on both lazy post-import
/// eviction (`AdoptedHolders`, before any new arrival) and host-tier arrival anchoring, so
/// LRU eviction recycles ordinary cold snapshots first and subsequent arrivals still hit the
/// shared prefix instead of dropping to `0`.
#[test]
fn non_boundary_shared_prefix_snapshot_anchored_and_preserved_across_eviction() {
    use super::super::reserve::{ClassRoom, Places};

    let (mut sched, mut pool, _, _) = make_hybrid_scheduler();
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
    let ver = sched.serving.contexts().version();

    let app_shared: Vec<Key> = chain_a.block_digests()[0][..4]
        .iter()
        .map(|d| Key(d.0))
        .collect();
    // Only the shallower snapshot `k = 2` (32 tokens) is resident; exact branch `k = 4` (64
    // tokens) and `k = 3` (48 tokens) do not exist.
    let snap_shared_k2 = Key(chain_a
        .snapshot_digest(ver, 1, 2)
        .expect("k = 2 shared snapshot digest")
        .0);
    let snap_cold_1 = Key(chain_cold_1
        .snapshot_digest(ver, 1, 1)
        .expect("cold_1 snapshot digest")
        .0);
    let snap_cold_2 = Key(chain_cold_2
        .snapshot_digest(ver, 1, 1)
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

    // (1) Post-import `AdoptedHolders` window BEFORE any brand-new arrival arrives: two
    //     continuations share `app_shared[0..4]`. Evicting 2 overwritten blocks must lazily
    //     anchor `snap_shared_k2` to `app_shared[1]` and recycle `snap_cold_1` + `snap_cold_2`
    //     while preserving `snap_shared_k2`.
    register_adopted_continuation(&mut sched, 10, prompt_a.clone(), &app_shared);
    register_adopted_continuation(&mut sched, 11, prompt_b.clone(), &app_shared);
    assert!(sched.blocks.shared_snapshot_anchors_dirty);

    let mut class1_page = Places::default();
    class1_page.add((1, PAGE, 64), 1);
    let wanted = class1_page.times(2);
    let rooms = vec![ClassRoom {
        class: 1,
        places: class1_page,
        demand: 2,
    }];
    let evicted = sched.evict_in(0, &wanted, &rooms, 0);
    assert_eq!(evicted, 2);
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
    let (mut sched_host, mut pool_host, _, _) = make_hybrid_scheduler();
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
    register_adopted_continuation(&mut sched_host, 20, prompt_a, &app_shared);
    register_adopted_continuation(&mut sched_host, 21, prompt_b, &app_shared);
    sched_host.anchor_shared_prefix_snapshots(0, &chain_c);
    assert!(
        sched_host
            .blocks
            .catalogue
            .is_anchored_shared_key(&snap_shared_k2, |anchor| {
                sched_host.handoff.adopted_holders.effective_holder_count(
                    sched_host.serving.contexts(),
                    0,
                    anchor,
                )
            }),
        "host-tier non-boundary shared snapshot k = 2 must be anchored to shared prefix"
    );
}

/// During `Message::DetachHost` on a dual-arena hybrid scheduler with active serving requests,
/// anchored shared-prefix overwritten snapshots must reload strictly FIRST (even when listed
/// after ordinary cold snapshots), and ordinary cold host blocks must stop without breaching
/// active `ro` publish reserve or evicting live GPU cache. When the group is idle, ordinary
/// cold host blocks may still use the full free `ro` room (`reserve == 0`).
#[test]
fn detach_host_prioritizes_anchored_shared_snapshot_and_preserves_active_ro_reserve() {
    let (mut sched, mut pool, _, stamped) = make_dual_hybrid_scheduler(32, 32);
    finish_listing(&mut sched, &mut pool, Vec::new());

    let (tx, rx) = crossbeam_channel::bounded(1);
    sched.apply(Message::AttachHost(vec![0, 1], None, tx));
    sched.step();
    assert_eq!(rx.try_recv(), Ok(()));

    // Admit one active running request on group 0 and satisfy its `Attach` + `Grow` so it is
    // actively running (`in_flight == 1`, `serving.view(1).is_some()`) with zero pending pool
    // requests blocking `QueuePair`.
    let active_req = GenerationRequest {
        request_id: ProtoRequestId(1),
        trace: 0,
        prompt_token_ids: vec![7; 24],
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
                                            arena: 0,
                                            offset: u64::from(at) * DUAL_SEG,
                                            bytes: DUAL_SEG,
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
                PoolRequest::Instance | PoolRequest::Lease { .. } => {
                    push_completion(&mut pool, id, Completion::Done);
                    progressed = true;
                }
                _ => {}
            }
        }
        if !progressed {
            break;
        }
    }
    assert!(sched.serving.view(1).is_some());
    assert!(
        !sched.pair.owes(),
        "setup must settle all pool requests before DetachHost"
    );

    let shared_prefix: Vec<u32> = (100..164).collect();
    let mut prompt_a = shared_prefix.clone();
    prompt_a.extend(1000..1024);
    let mut prompt_b = shared_prefix.clone();
    prompt_b.extend(2000..2024);
    let chain_a = chain_for_prompt(&sched, &prompt_a);
    let ver = sched.serving.contexts().version();
    let app_shared: Vec<Key> = chain_a.block_digests()[0][..4]
        .iter()
        .map(|d| Key(d.0))
        .collect();
    let snap_shared = Key(chain_a
        .snapshot_digest(ver, 1, 2)
        .expect("shared k = 2 snapshot digest")
        .0);
    let snap_cold = Key([0xC1; 32]);
    let prefix_cold = Key([0xC2; 32]);

    // List ordinary `snap_cold` and `prefix_cold` BEFORE `snap_shared` on the host tier,
    // and adopt two active continuations holding `app_shared[0..4]` before tightening `kv_ro`.
    let mut listed = vec![
        (snap_cold, 1, 16, 0, 0, 1),
        (prefix_cold, 0, 16, 0, 0, 1),
        (snap_shared, 1, 16, 0, 0, 1),
    ];
    for &app_key in &app_shared {
        listed.push((app_key, 0, 16, 0, 1, 0));
    }
    sched.apply(Message::Relist);
    finish_listing(&mut sched, &mut pool, listed);
    register_adopted_continuation(&mut sched, 10, prompt_a, &app_shared);
    register_adopted_continuation(&mut sched, 11, prompt_b, &app_shared);

    let ro_reserve = sched.switch_host_detach_ro_reserve(0, 0, 1);
    let (_, ro_cap) = sched.allocator.usage(1);
    assert!(
        ro_reserve >= 2 * DUAL_SEG && ro_cap >= ro_reserve + 2 * DUAL_SEG,
        "expected positive active ro_reserve={ro_reserve} inside ro_cap={ro_cap}"
    );

    // Leave exactly `ro_reserve + DUAL_SEG` free in `kv_ro` (arena 1): enough for 1 priority
    // shared snapshot to reload, after which `ro_free == ro_reserve` must stop ordinary cold
    // host blocks from breaching active publish reserve.
    let initial_held_pages = ((ro_cap - ro_reserve - DUAL_SEG) / DUAL_SEG) as usize;
    let held_pages: Vec<Page> = (0..initial_held_pages)
        .map(|i| Page {
            arena: 1,
            offset: (i as u64) * DUAL_SEG,
            bytes: DUAL_SEG,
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
            held: Some(held_pages.clone()),
        },
    );
    sched.step();
    for (id, req) in drain_requests(&mut pool) {
        if matches!(req, PoolRequest::Instance | PoolRequest::Lease { .. }) {
            push_completion(&mut pool, id, Completion::Done);
        }
    }
    sched.step();
    let _ = drain_requests(&mut pool);
    assert_eq!(
        sched.allocator.usage(1),
        ((initial_held_pages as u64) * DUAL_SEG, ro_cap)
    );
    assert!(
        !sched.pair.owes(),
        "pool queue must have zero outstanding requests before DetachHost"
    );

    // Start `DetachHost`: Wave 1 must lazily anchor `snap_shared` and reload ONLY
    // `snap_shared` FIRST, ahead of `snap_cold` and `prefix_cold`.
    let (detach_tx, detach_rx) = crossbeam_channel::bounded(1);
    sched.apply(Message::DetachHost(vec![0, 1], detach_tx));
    sched.step();

    let mut wave1 = drain_requests(&mut pool);
    let temp_owner = wave1
        .iter()
        .find_map(|(id, req)| match *req {
            PoolRequest::Attach { owner, .. } => {
                push_completion(&mut pool, *id, Completion::Attached { slot: 1 });
                Some(owner)
            }
            _ => None,
        })
        .expect("DetachHost attaches temporary reload owner");
    sched.step();
    wave1.extend(drain_requests(&mut pool));
    let loads: Vec<(PoolRequestId, u8, u32, Vec<Key>)> = wave1
        .iter()
        .filter_map(|(id, req)| match req {
            PoolRequest::Load {
                owner,
                class,
                at,
                keys,
            } if *owner == temp_owner => Some((*id, *class, *at, keys.clone())),
            _ => None,
        })
        .collect();
    assert_eq!(
        loads.len(),
        1,
        "Wave 1 must load only the homogeneous priority-shared snapshot batch: {loads:?}"
    );
    assert_eq!(loads[0].1, 1);
    assert_eq!(loads[0].3, vec![snap_shared]);
    let snap_load_id = loads[0].0;

    // Complete Wave 1 load and record its published page in `kv_ro` (`ro_free == ro_reserve`).
    push_completion(
        &mut pool,
        snap_load_id,
        Completion::Copy {
            group: GroupId(0),
            keys: vec![snap_shared],
            from: Vec::new(),
            to: Vec::new(),
            encodings: None,
            parts: Vec::new(),
        },
    );
    sched.step();
    let _ = drain_requests(&mut pool);
    let mut held_after_wave1 = held_pages;
    held_after_wave1.push(Page {
        arena: 1,
        offset: (initial_held_pages as u64) * DUAL_SEG,
        bytes: DUAL_SEG,
    });
    push_completion(
        &mut pool,
        PoolRequestId(0),
        Completion::Upcall {
            question: 2,
            migrate: false,
            arena: Some(1),
            demands: Vec::new(),
            held: Some(held_after_wave1),
        },
    );
    sched.apply(Message::Submit(vec![PoolRequest::Finish {
        copy: snap_load_id,
        ok: true,
        after: Vec::new(),
    }]));
    sched.step();
    let mut finish_id = None;
    for (id, req) in drain_requests(&mut pool) {
        match req {
            PoolRequest::Finish { .. } => finish_id = Some(id),
            PoolRequest::Instance | PoolRequest::Lease { .. } => {
                push_completion(&mut pool, id, Completion::Done);
            }
            _ => {}
        }
    }
    let finish_id = finish_id.expect("Finish submitted for shared snapshot load");
    push_completion(&mut pool, finish_id, Completion::Loaded);
    sched.step();
    flush_stamped(&mut sched, &stamped);

    let rel_id = drain_requests(&mut pool)
        .into_iter()
        .find_map(|(id, req)| {
            matches!(
                req,
                PoolRequest::Release { owner, class: 1, at: 1, count: 1, .. }
                    if owner == temp_owner
            )
            .then_some(id)
        })
        .expect("Wave 1 releases reloaded shared snapshot position");
    push_completion(&mut pool, rel_id, Completion::Done);
    sched.step();
    flush_stamped(&mut sched, &stamped);

    // Now `ro_free == ro_reserve`: ordinary cold blocks (`snap_cold`, `prefix_cold`) must NOT
    // load and ZERO GPU evictions may be emitted; scheduler moves straight to `List` + `Detach`.
    let post_wave1 = drain_requests(&mut pool);
    assert!(
        !post_wave1
            .iter()
            .any(|(_, req)| matches!(req, PoolRequest::Load { .. })),
        "ordinary cold host blocks must not breach active ro_reserve: {post_wave1:?}"
    );
    assert!(
        !post_wave1
            .iter()
            .any(|(_, req)| matches!(req, PoolRequest::Evict { .. })),
        "pre-detach reload must never evict GPU cache: {post_wave1:?}"
    );
    let list_id = post_wave1
        .iter()
        .find_map(|(id, req)| matches!(req, PoolRequest::List).then_some(*id))
        .expect("DetachHost proceeds to catalogue List once reserve stops cold blocks");
    push_completion(
        &mut pool,
        list_id,
        Completion::Listing {
            keys: vec![
                (snap_shared, 1, 16, 0, 1, 1),
                (snap_cold, 1, 16, 0, 0, 1),
                (prefix_cold, 0, 16, 0, 0, 1),
            ],
        },
    );
    sched.step();
    flush_stamped(&mut sched, &stamped);
    let after_list = drain_requests(&mut pool);
    let detach_id = post_wave1
        .iter()
        .chain(after_list.iter())
        .find_map(|(id, req)| {
            matches!(req, PoolRequest::Detach { owner, .. } if *owner == temp_owner).then_some(*id)
        })
        .expect("DetachHost detaches temporary owner");
    push_completion(&mut pool, detach_id, Completion::Done);
    sched.step();
    assert_eq!(detach_rx.try_recv(), Ok(()));

    // Idle check: with no active serving requests on group 0, `ro` publish reserve is `0` so
    // ordinary cold host blocks can reload down to the last free `ro` page.
    let (mut idle_sched, mut idle_pool, _, _) = make_dual_hybrid_scheduler(8, 12);
    finish_listing(&mut idle_sched, &mut idle_pool, Vec::new());
    assert_eq!(idle_sched.switch_host_detach_ro_reserve(0, 0, 1), 0);
}

/// `Message::InspectTail` must exclude superseded decode checkpoints and sub-block tails from
/// `tail_by_class` (so switch reclaim does not size/attach host RAM for them), and
/// `Message::DemoteUnheld` must directly reclaim superseded/tail blocks via `Request::Evict`
/// even when no host tier is attached while offloading only live full blocks via
/// `Request::Store`.
#[test]
fn demote_unheld_and_inspect_tail_filter_superseded_and_tail_blocks() {
    // (a) With temporary switch host attached: only live full block counts in `tail_by_class`
    //     and copies to host; superseded checkpoint and sub-block tail evict directly.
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

    let (inspect_tx, inspect_rx) = crossbeam_channel::bounded(1);
    sched.apply(Message::InspectTail(
        0,
        0,
        vec![snap_live, snap_superseded, kv_tail],
        inspect_tx,
    ));
    sched.step();
    let tail_state = inspect_rx
        .try_recv()
        .expect("InspectTail replies immediately");
    assert_eq!(
        tail_state.tail_by_class.get(1).copied(),
        Some(1),
        "only live full snapshot should count in tail_by_class[1]: {:?}",
        tail_state.tail_by_class
    );
    assert_eq!(
        tail_state.tail_by_class.first().copied(),
        Some(0),
        "sub-block tail must be excluded from tail_by_class[0]: {:?}",
        tail_state.tail_by_class
    );

    let (demote_tx, demote_rx) = crossbeam_channel::bounded(1);
    sched.apply(Message::DemoteUnheld(
        0,
        vec![snap_live, snap_superseded, kv_tail],
        demote_tx,
    ));
    sched.step();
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
        0,
        vec![snap_live_2, snap_superseded_2],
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

/// Regression for P0-5 (batched superseded decode checkpoint reclamation): superseded
/// checkpoints buffer until `SUPERSEDED_RECLAIM_BATCH` accumulate (avoiding 1-by-1 RPCs),
/// then evict in one batch, skip reused checkpoints (`blocks.reused`), and force-flush any
/// remaining `< SUPERSEDED_RECLAIM_BATCH` checkpoints immediately on `Message::InspectTail`.
#[test]
fn superseded_decode_checkpoints_reclaim_in_batch_and_before_inspect_tail() {
    let (mut sched, mut pool, _, _) = make_hybrid_scheduler();
    finish_listing(&mut sched, &mut pool, Vec::new());

    let make_key = |i: u16| {
        let mut b = [0u8; 32];
        b[0] = 0xA1;
        b[1] = (i >> 8) as u8;
        b[2] = (i & 0xFF) as u8;
        Key(b)
    };
    let keys: Vec<Key> = (0..20u16).map(make_key).collect();
    sched.apply(Message::Relist);
    finish_listing(
        &mut sched,
        &mut pool,
        keys.iter()
            .map(|&k| (k, 1u8, 16u16, 0u8, 1u64, 0u64))
            .collect(),
    );

    // Queue 15 (< SUPERSEDED_RECLAIM_BATCH = 16) superseded checkpoints: non-forced flush
    // must defer so we batch into a single `Request::Evict`.
    for &k in &keys[..15] {
        let id = sched.blocks.catalogue.id_of(&k).expect("tracked");
        sched.blocks.catalogue.supersede(id);
        sched.blocks.evicts.pending_superseded_reclaims.push(id);
    }
    sched.flush_superseded_reclaims(false);
    sched.pair.post().unwrap();
    let before_batch = drain_requests(&mut pool);
    assert!(
        before_batch
            .iter()
            .all(|(_, r)| !matches!(r, PoolRequest::Evict { .. })),
        "fewer than SUPERSEDED_RECLAIM_BATCH checkpoints should buffer: {before_batch:?}"
    );

    // Mark key[0] reused (another request mapped it as a prefix) before the 16th arrives.
    let reused_id = sched.blocks.catalogue.id_of(&keys[0]).expect("tracked");
    sched.blocks.catalogue.reused(reused_id);

    // 16th superseded checkpoint triggers one batched `Request::Evict` for the 15 still
    // superseded checkpoints, leaving `keys[0]` intact.
    let id15 = sched.blocks.catalogue.id_of(&keys[15]).expect("tracked");
    sched.blocks.catalogue.supersede(id15);
    sched.blocks.evicts.pending_superseded_reclaims.push(id15);
    sched.flush_superseded_reclaims(false);
    sched.pair.post().unwrap();
    let batch_reqs = drain_requests(&mut pool);
    let evicted: Vec<Key> = batch_reqs
        .into_iter()
        .filter_map(|(_, r)| match r {
            PoolRequest::Evict { keys } => Some(keys),
            _ => None,
        })
        .flatten()
        .collect();
    assert_eq!(
        evicted.len(),
        15,
        "expected 15 non-reused superseded keys evicted"
    );
    assert!(
        !evicted.contains(&keys[0]),
        "reused checkpoint must not be evicted"
    );
    assert!(sched.blocks.catalogue.id_of(&keys[0]).is_some());

    // Queue 2 more (< 16) and send `Message::InspectTail`: must force-flush before
    // inspecting tail so zero dead checkpoints survive into `InspectTail` or Epoch 2.
    for &k in &keys[16..18] {
        let id = sched.blocks.catalogue.id_of(&k).expect("tracked");
        sched.blocks.catalogue.supersede(id);
        sched.blocks.evicts.pending_superseded_reclaims.push(id);
    }
    let (inspect_tx, inspect_rx) = crossbeam_channel::bounded(1);
    sched.apply(Message::InspectTail(
        0,
        0,
        keys[16..20].to_vec(),
        inspect_tx,
    ));
    sched.step();
    let tail_state = inspect_rx.try_recv().expect("InspectTail replies");
    assert_eq!(
        tail_state.tail_by_class.get(1).copied(),
        Some(2),
        "only the 2 live snapshots (18, 19) should count in tail_by_class[1]: {:?}",
        tail_state.tail_by_class
    );
    let inspect_evicts: Vec<Key> = drain_requests(&mut pool)
        .into_iter()
        .filter_map(|(_, r)| match r {
            PoolRequest::Evict { keys } => Some(keys),
            _ => None,
        })
        .flatten()
        .collect();
    assert!(
        inspect_evicts.contains(&keys[16]) && inspect_evicts.contains(&keys[17]),
        "InspectTail must force-evict buffered superseded checkpoints: {inspect_evicts:?}"
    );
}

/// Regression for P0-5 (`DemoteUnheld` wave streaming): offloading 150 unheld blocks must
/// stream in bounded `<= 64`-block waves rather than freezing one scheduler tick, keep the
/// reply pending until the final wave's stores complete, and report all 150 blocks offloaded.
#[test]
fn demote_unheld_streams_large_batch_in_bounded_waves() {
    let (mut sched, mut pool, _, _) = make_hybrid_scheduler();
    finish_listing(&mut sched, &mut pool, Vec::new());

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
    sched.apply(Message::DemoteUnheld(0, keys.clone(), demote_tx));

    // First wave emitted inside `apply(DemoteUnheld)` must stay bounded (`<= 64` blocks)
    // with remaining blocks queued and reply still pending.
    let queued_after_wave1 = sched
        .tier
        .demoting_unheld
        .as_ref()
        .map(|d| d.reclaims.len() + d.demotes.len())
        .expect("demoting_unheld active");
    assert_eq!(
        queued_after_wave1, 86,
        "150 - 64 = 86 blocks should remain queued after wave 1"
    );
    assert!(
        demote_rx.try_recv().is_err(),
        "DemoteUnheld must not reply before all waves and stores complete"
    );

    // Drive all remaining waves and `Completion::Stored` completions.
    let mut total_stored = 0usize;
    for _ in 0..32 {
        sched.step();
        let reqs = drain_requests(&mut pool);
        for (id, req) in reqs {
            if let PoolRequest::Store { keys: batch, .. } = req {
                total_stored += batch.len();
                push_completion(&mut pool, id, Completion::Stored { keys: batch });
            }
        }
        if let Ok(done) = demote_rx.try_recv() {
            assert_eq!(done.blocks, 150);
            assert_eq!(total_stored, 150);
            return;
        }
    }
    panic!("DemoteUnheld wave stream did not complete within 32 steps (stored={total_stored})");
}

/// Regression for P0-5 (`forget_unlisted` wave streaming): forgetting 300 vanished blocks
/// after a `Listing::Shrunk` catalogue reconciliation must bound each tick to
/// `FORGET_WAVE_BLOCKS` (128), queue the remainder in `pending_forgets`, emit zero `Evict`s,
/// and drain cleanly across subsequent ticks.
#[test]
fn forget_unlisted_streams_large_shrunk_listing_in_bounded_waves() {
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

    // First `step()` runs `forget_shrunk` (128 blocks) + `advance_pending_forgets` (128 blocks)
    // leaving 44 queued (never forgetting all 300 in one synchronous burst!).
    sched.step();
    assert_eq!(
        sched.blocks.evicts.pending_forgets.len(),
        44,
        "300 vanished blocks must stream across bounded 128-block waves"
    );
    let wave_reqs = drain_requests(&mut pool);
    assert!(
        wave_reqs
            .iter()
            .all(|(_, r)| !matches!(r, PoolRequest::Evict { .. })),
        "vanished blocks must never emit Request::Evict: {wave_reqs:?}"
    );

    // Next `step()` finishes the remaining 44 blocks with zero Evicts.
    sched.step();
    assert!(sched.blocks.evicts.pending_forgets.is_empty());
    assert!(sched.blocks.catalogue.published().is_empty());
    let final_reqs = drain_requests(&mut pool);
    assert!(
        final_reqs
            .iter()
            .all(|(_, r)| !matches!(r, PoolRequest::Evict { .. })),
        "vanished blocks must never emit Request::Evict: {final_reqs:?}"
    );
}

/// Verifies bounded-wave live `Message::Relist` streaming (`> CATALOGUE_WAVE_KEYS = 4096`),
/// non-blocking empty-`unheld_keys` `Message::InspectTail` during an active catalogue wave, and
/// delta-skipping already-known `(id, ctx, form)` blocks on subsequent relists.
#[test]
fn live_relist_streams_large_catalogue_in_waves_and_delta_skips_known_blocks() {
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

    // First live `Message::Relist` of 5,000 new keys streams in `<= 4096`-key waves.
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

    // `step()` runs wave 1 inside `catalogued()` plus wave 2 inside `advance_pending_catalogue()`,
    // so test single-wave deferral directly by injecting a 9,000-key live relist or observing
    // pending catalogue mid-wave via `Message::InspectTail` with empty `unheld_keys`.
    let big_keys: Vec<(Key, u8, u16, u8, u64, u64)> = (0..9_000u32)
        .map(|i| {
            let mut b = [0u8; 32];
            b[0] = 0xD5;
            b[1..5].copy_from_slice(&i.to_le_bytes());
            (Key(b), 0u8, 16u16, 0u8, 1u64, 0u64)
        })
        .collect();
    sched.step();
    while sched.tier.has_pending_catalogue() || sched.serving.has_pending() {
        sched.step();
    }
    assert_eq!(sched.blocks.catalogue.len(), 5_000);

    // Second live `Relist` with the exact same 5,000 resident keys must delta-skip every block
    // without enqueueing redundant `Serving` maintenance work.
    sched.apply(Message::Relist);
    sched.pair.post().unwrap();
    let list_id_2 = drain_requests(&mut pool)
        .into_iter()
        .find_map(|(id, r)| matches!(r, PoolRequest::List).then_some(id))
        .expect("second Relist submits Request::List");
    push_completion(&mut pool, list_id_2, Completion::Listing { keys });
    sched.step();
    assert!(
        !sched.serving.has_pending(),
        "re-listing 5,000 already-known blocks must enqueue zero redundant Catalogue::learned work"
    );
    assert_eq!(sched.blocks.catalogue.len(), 5_000);

    // Live 9,000-key `Relist`: after one `step()` (`2 * 4096 = 8192` keys ingested), `pending_catalogue`
    // is still active (`808` keys left), and empty-`unheld_keys` `InspectTail` replies immediately
    // without forcing a synchronous flush of `pending_catalogue`.
    sched.apply(Message::Relist);
    sched.pair.post().unwrap();
    let list_id_3 = drain_requests(&mut pool)
        .into_iter()
        .find_map(|(id, r)| matches!(r, PoolRequest::List).then_some(id))
        .expect("third Relist submits Request::List");
    push_completion(&mut pool, list_id_3, Completion::Listing { keys: big_keys });
    sched.step();
    assert!(
        sched.tier.has_pending_catalogue(),
        "9,000-key live Relist must stay wave-bounded after one step"
    );

    let (inspect_tx, inspect_rx) = crossbeam_channel::bounded(1);
    sched.apply(Message::InspectTail(0, 0, Vec::new(), inspect_tx));
    let _tail = inspect_rx
        .try_recv()
        .expect("empty-unheld_keys InspectTail replies immediately");
    assert!(
        sched.tier.has_pending_catalogue(),
        "empty-unheld_keys InspectTail must not synchronously drain pending_catalogue"
    );

    // Drain remaining catalogue, serving, and forget waves and verify all 9,000 new keys are
    // learned while the superseded 5,000 keys are forgotten cleanly.
    for _ in 0..80 {
        if !sched.tier.has_pending_catalogue()
            && !sched.serving.has_pending()
            && sched.blocks.evicts.pending_forgets.is_empty()
        {
            break;
        }
        sched.step();
    }
    assert!(!sched.tier.has_pending_catalogue());
    assert!(!sched.serving.has_pending());
    assert!(sched.blocks.evicts.pending_forgets.is_empty());
    assert_eq!(sched.blocks.catalogue.len(), 9_000);
}

/// Regression for `#1423(b)`: when a `Message::DemoteUnheld` host-tier `Request::Store` wave fails
/// with `Completion::Shortage` (e.g. a saturated shared switch-host region), Wave 1 must fall back
/// to direct GPU reclaim (`PoolRequest::Evict`) instead of leaving unheld blocks leaked in the GPU
/// tail, and subsequent waves of that full class must fast-circuit directly to `PoolRequest::Evict`
/// with zero redundant `PoolRequest::Store` RPCs.
#[test]
fn demote_unheld_falls_back_to_reclaim_on_host_shortage_and_fast_circuits_class() {
    let (mut sched, mut pool, _, _) = make_hybrid_scheduler();
    finish_listing(&mut sched, &mut pool, Vec::new());

    let (tx, rx) = crossbeam_channel::bounded(1);
    sched.apply(Message::AttachHost(vec![0], None, tx));
    sched.step();
    assert_eq!(rx.try_recv(), Ok(()));

    // Catalogue 70 unheld cold blocks (> 1 wave of `DEMOTE_UNHELD_WAVE_BLOCKS = 64`).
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
    sched.apply(Message::DemoteUnheld(0, keys, demote_tx));
    sched.pair.post().unwrap();

    // Wave 1 (issued by `apply`) submits `Request::Store` for 64 keys; simulate a 100%-full host
    // region (`Shortage`).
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
    assert_eq!(wave1_stored_keys, 64, "Wave 1 must submit 64 store keys");
    for id in wave1_store_ids {
        push_completion(&mut pool, id, Completion::Shortage { owner: None });
    }

    // Drain remaining waves: every Wave 1 key must fall back to `PoolRequest::Evict`, and the
    // remaining 6 keys in Wave 2 must fast-circuit directly to `PoolRequest::Evict` with ZERO
    // additional `PoolRequest::Store` submissions.
    let mut total_evicted = 0usize;
    let mut extra_stores = 0usize;
    let mut replied = None;
    for _ in 0..8 {
        sched.step();
        for (_, req) in drain_requests(&mut pool) {
            match req {
                PoolRequest::Evict { keys } => total_evicted += keys.len(),
                PoolRequest::Store { keys, .. } => extra_stores += keys.len(),
                _ => {}
            }
        }
        if let Ok(done) = demote_rx.try_recv() {
            replied = Some(done);
            break;
        }
    }
    let done = replied.expect("DemoteUnheld must reply once all fallback evictions settle");
    assert_eq!(done.blocks, 0);
    assert_eq!(done.bytes, 0);
    assert_eq!(
        extra_stores, 0,
        "full host class must fast-circuit remaining waves directly to Evict without extra Store RPCs"
    );
    assert_eq!(
        total_evicted, 70,
        "all 70 unheld tail blocks must fall back to GPU Evict instead of leaking in tail"
    );
    assert_eq!(
        sched.blocks.catalogue.len(),
        0,
        "reclaimed unheld tail blocks must be removed from GPU catalogue"
    );
}

/// Regressions for `#1423(c)` and `#1432(2)`:
/// (a) On active serving workloads with `< 1%` prefix hit rate (e.g. `1 / 4000 = 0.025%`),
///     `Message::DetachHost` must skip cold snapshots and prefixes completely (0 `Attach`/`Load`/`List`).
/// (b) On active serving workloads with `>= 1%` hit rate, `DetachHost` respects `rw` active
///     headroom reserve (`switch_host_detach_rw_reserve`), caps cold reloads to
///     `MAX_ACTIVE_SERVING_COLD_RELOAD_BLOCKS`, and wave-streams large post-reload `Listing`
///     completions (`> CATALOGUE_WAVE_KEYS`) without blocking a single step.
#[test]
fn detach_host_skips_cold_on_low_hit_rate_enforces_rw_reserve_and_streams_large_catalogue() {
    // (a) Low hit rate (`0.025% < 1%`) with active request: cold blocks skip immediately.
    let (mut sched, mut pool, _, _) = make_dual_hybrid_scheduler(32, 32);
    finish_listing(&mut sched, &mut pool, Vec::new());

    let (tx, rx) = crossbeam_channel::bounded(1);
    sched.apply(Message::AttachHost(vec![0, 1], None, tx));
    sched.step();
    assert_eq!(rx.try_recv(), Ok(()));

    let req = GenerationRequest {
        request_id: ProtoRequestId(1),
        trace: 0,
        prompt_token_ids: vec![7; 24],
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
        Request::Generation(Box::new(req)),
        NonZeroU32::new(16).unwrap(),
        Vec::new(),
    ));
    sched.admit();
    assert!(sched.serving.view(1).is_some());
    let _ = drain_requests(&mut pool);

    // Record `0.025%` prefix hit rate (`1 / 4000`).
    sched.obs.stats.prefix_cache_stats.base.queries = 4_000;
    sched.obs.stats.prefix_cache_stats.base.hits = 1;

    let cold_snap = Key([0xA1; 32]);
    let cold_pref = Key([0xA2; 32]);
    sched.apply(Message::Relist);
    finish_listing(
        &mut sched,
        &mut pool,
        vec![(cold_snap, 1, 16, 0, 0, 1), (cold_pref, 0, 16, 0, 0, 1)],
    );

    let (detach_tx, detach_rx) = crossbeam_channel::bounded(1);
    sched.apply(Message::DetachHost(vec![0, 1], detach_tx));
    sched.step();
    assert_eq!(
        detach_rx.try_recv(),
        Ok(()),
        "DetachHost must reply immediately when hit rate < 1% skips all cold host blocks"
    );
    let post = drain_requests(&mut pool);
    assert!(
        !post.iter().any(|(_, r)| matches!(
            r,
            PoolRequest::Attach { .. } | PoolRequest::Load { .. } | PoolRequest::List
        )),
        "0.025% hit rate DetachHost must emit zero Attach/Load/List requests: {post:?}"
    );
    assert!(
        sched.serving.contexts().tier_blocks().next().is_none(),
        "detached host tier blocks must be forgotten"
    );

    // (b) High hit rate (`50%`) with active request: `rw_reserve > 0` blocks cold reload when
    // `rw_free <= rw_reserve`, and when `rw` has room, large post-reload `Listing` (> 4096)
    // streams across `PendingCatalogue` waves before replying to `DetachHost`.
    let (mut sched2, mut pool2, _, stamped2) = make_dual_hybrid_scheduler(32, 32);
    finish_listing(&mut sched2, &mut pool2, Vec::new());

    let (tx2, rx2) = crossbeam_channel::bounded(1);
    sched2.apply(Message::AttachHost(vec![0], None, tx2));
    sched2.step();
    assert_eq!(rx2.try_recv(), Ok(()));

    let req2 = GenerationRequest {
        request_id: ProtoRequestId(2),
        trace: 0,
        prompt_token_ids: vec![9; 24],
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
    sched2.apply(Message::AddRequest(
        Request::Generation(Box::new(req2)),
        NonZeroU32::new(16).unwrap(),
        Vec::new(),
    ));
    for _ in 0..4 {
        sched2.step();
        let batch = drain_requests(&mut pool2);
        let mut progressed = false;
        for (id, req) in batch {
            match req {
                PoolRequest::Attach { .. } => {
                    push_completion(&mut pool2, id, Completion::Attached { slot: 0 });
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
                                            arena: 0,
                                            offset: u64::from(at) * DUAL_SEG,
                                            bytes: DUAL_SEG,
                                        }],
                                    )
                                })
                            })
                            .collect();
                        push_completion(
                            &mut pool2,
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
                PoolRequest::Instance | PoolRequest::Lease { .. } => {
                    push_completion(&mut pool2, id, Completion::Done);
                    progressed = true;
                }
                _ => {}
            }
        }
        if !progressed {
            break;
        }
    }
    assert!(sched2.serving.view(2).is_some());
    assert!(sched2.switch_host_detach_rw_reserve(0, 0) > 0);
    sched2.obs.stats.prefix_cache_stats.base.queries = 1_000;
    sched2.obs.stats.prefix_cache_stats.base.hits = 500;

    let hot_pref = Key([0xB1; 32]);
    sched2.apply(Message::Relist);
    finish_listing(&mut sched2, &mut pool2, vec![(hot_pref, 0, 16, 0, 0, 1)]);

    let (detach_tx2, detach_rx2) = crossbeam_channel::bounded(1);
    sched2.apply(Message::DetachHost(vec![0], detach_tx2));
    sched2.step();

    let mut reqs2 = drain_requests(&mut pool2);
    let temp_owner = reqs2
        .iter()
        .find_map(|(id, req)| match *req {
            PoolRequest::Attach { owner, .. } => {
                push_completion(&mut pool2, *id, Completion::Attached { slot: 1 });
                Some(owner)
            }
            _ => None,
        })
        .expect("50% hit rate DetachHost attaches temporary reload owner");
    sched2.step();
    reqs2.extend(drain_requests(&mut pool2));
    let load_id = reqs2
        .iter()
        .find_map(|(id, req)| match req {
            PoolRequest::Load { owner, keys, .. }
                if *owner == temp_owner && *keys == vec![hot_pref] =>
            {
                Some(*id)
            }
            _ => None,
        })
        .expect("50% hit rate DetachHost reloads hot_pref");
    push_completion(
        &mut pool2,
        load_id,
        Completion::Copy {
            group: GroupId(0),
            keys: vec![hot_pref],
            from: Vec::new(),
            to: Vec::new(),
            encodings: None,
            parts: Vec::new(),
        },
    );
    sched2.step();
    let _ = drain_requests(&mut pool2);
    sched2.apply(Message::Submit(vec![PoolRequest::Finish {
        copy: load_id,
        ok: true,
        after: Vec::new(),
    }]));
    sched2.step();
    let finish_id = drain_requests(&mut pool2)
        .into_iter()
        .find_map(|(id, req)| matches!(req, PoolRequest::Finish { .. }).then_some(id))
        .expect("Finish submitted");
    push_completion(&mut pool2, finish_id, Completion::Loaded);
    sched2.step();
    flush_stamped(&mut sched2, &stamped2);
    let rel_id = drain_requests(&mut pool2)
        .into_iter()
        .find_map(|(id, req)| {
            matches!(req, PoolRequest::Release { owner, .. } if owner == temp_owner).then_some(id)
        })
        .expect("Release submitted");
    push_completion(&mut pool2, rel_id, Completion::Done);
    sched2.step();
    let post_rel = drain_requests(&mut pool2);
    let list_id = post_rel
        .iter()
        .find_map(|(id, req)| matches!(req, PoolRequest::List).then_some(*id))
        .expect("post-reload List submitted");

    // Answer with `9,000 > 2 * CATALOGUE_WAVE_KEYS (8192)` keys: must stream via
    // `PendingCatalogue` across multiple scheduler steps (not synchronously blocking one step)
    // and finalize `DetachHost` ONLY once the final wave completes.
    let mut large_listing: Vec<(Key, u8, u16, u8, u64, u64)> = (0..9_000u32)
        .map(|i| {
            let mut raw = [0u8; 32];
            raw[..4].copy_from_slice(&i.to_le_bytes());
            (Key(raw), 0, 16, 0, 1, 0)
        })
        .collect();
    large_listing[0] = (hot_pref, 0, 16, 0, 1, 1);
    push_completion(
        &mut pool2,
        list_id,
        Completion::Listing {
            keys: large_listing,
        },
    );
    sched2.step();
    assert!(
        sched2.tier.has_pending_catalogue(),
        "9,000-key post-reload DetachHost listing must remain wave-streamed after 1 step"
    );
    assert!(
        detach_rx2.try_recv().is_err(),
        "DetachHost must wait until wave-streamed post-reload catalogue finishes all waves"
    );
    let mut finalized = false;
    for _ in 0..8 {
        sched2.step();
        if detach_rx2.try_recv().is_ok() {
            finalized = true;
            break;
        }
    }
    assert!(
        finalized,
        "wave-streamed post-reload catalogue must finalize DetachHost cleanly"
    );
    assert!(
        !sched2.tier.has_pending_catalogue(),
        "post-reload catalogue must drain cleanly"
    );
    assert!(sched2.blocks.catalogue.id_of(&hot_pref).is_some());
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
    cap.cache_groups = vec![
        (ContextPolicy::append(), 16),
        (ContextPolicy::overwrite(), 16),
    ];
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
    sched.lifecycle.paused = true;
    sched.step();
    sched.lifecycle.paused = false;
    let _ = drain_requests(&mut pool);

    // Activate shrinking bound on `kv_ro` (`8 -> 4` cells): Class 1 has 1 live page past `bound`
    // and ZERO unheld Class-1 blocks; Class 0 has 10 unheld cold blocks.
    let (bound_tx, _bound_rx) = crossbeam_channel::bounded(1);
    sched.apply(Message::Bound(
        1,
        4,
        Instant::now() + std::time::Duration::from_secs(30),
        false,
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

/// Regression for `#1493`: a large shared-block catalogue (`12,000` blocks > `2 *
/// FORGET_SCAN_WAVE_BLOCKS`) receiving an empty `Listing::Shrunk` must stream unlisted-block
/// discovery across bounded backward-cursor waves (never scanning all blocks in one step),
/// deduplicate duplicate `Listing::Shrunk` completions against `vanished` without re-enqueuing
/// `pending_forgets`, emit zero `Request::Evict`s, and leave zero state leaks on completion.
#[test]
fn forget_unlisted_large_catalogue_streams_scan_waves_and_deduplicates_relists() {
    use super::FORGET_SCAN_WAVE_BLOCKS;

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

    // Load all 12,000 blocks via live `Message::Relist` and drain ingestion waves completely.
    sched.apply(Message::Relist);
    sched.pair.post().unwrap();
    let init_list_id = drain_requests(&mut pool)
        .into_iter()
        .find_map(|(id, r)| matches!(r, PoolRequest::List).then_some(id))
        .expect("Relist submits Request::List");
    push_completion(&mut pool, init_list_id, Completion::Listing { keys });
    for _ in 0..128 {
        sched.step();
        let _ = drain_requests(&mut pool);
        if !sched.tier.has_pending_catalogue() && !sched.serving.has_pending() {
            break;
        }
    }
    assert_eq!(sched.serving.contexts().shared_blocks(0).len(), TOTAL);
    assert_eq!(sched.blocks.catalogue.len(), TOTAL);

    // Trigger `Listing::Shrunk` with empty listing (all 12,000 blocks vanished).
    sched.relist_shrunk();
    sched.pair.post().unwrap();
    let list_id_1 = drain_requests(&mut pool)
        .into_iter()
        .find_map(|(id, r)| matches!(r, PoolRequest::List).then_some(id))
        .expect("first relist_shrunk submits Request::List");
    push_completion(
        &mut pool,
        list_id_1,
        Completion::Listing { keys: Vec::new() },
    );

    // One `step()` runs Wave 1 inside `forget_shrunk` + Wave 2 inside `advance_pending_catalogue`
    // (`2 * 4096 = 8192` scanned), so `pending_catalogue` must still have the remaining `3808`
    // entries queued rather than scanning all `12,000` synchronously!
    sched.step();
    assert!(
        sched.tier.has_pending_catalogue(),
        "12,000-block empty Listing::Shrunk must stay wave-bounded after one step"
    );
    assert!(
        sched.blocks.evicts.pending_forgets.len() <= 2 * FORGET_SCAN_WAVE_BLOCKS,
        "one step must scan at most 2 * FORGET_SCAN_WAVE_BLOCKS entries, got {}",
        sched.blocks.evicts.pending_forgets.len()
    );

    // Enqueue a SECOND duplicate `Listing::Shrunk` (`keys: []`) while wave 1 is still active:
    // already-vanished IDs must be skipped with zero duplicate `pending_forgets` entries.
    sched.relist_shrunk();
    sched.pair.post().unwrap();
    let list_id_2 = drain_requests(&mut pool)
        .into_iter()
        .find_map(|(id, r)| matches!(r, PoolRequest::List).then_some(id))
        .expect("second relist_shrunk submits Request::List");
    push_completion(
        &mut pool,
        list_id_2,
        Completion::Listing { keys: Vec::new() },
    );

    let mut max_queued = sched.blocks.evicts.pending_forgets.len();
    for _ in 0..256 {
        sched.step();
        max_queued = max_queued.max(sched.blocks.evicts.pending_forgets.len());
        let reqs = drain_requests(&mut pool);
        assert!(
            reqs.iter()
                .all(|(_, r)| !matches!(r, PoolRequest::Evict { .. })),
            "vanished blocks must never emit Request::Evict: {reqs:?}"
        );
        if !sched.tier.has_pending_catalogue()
            && sched.blocks.evicts.pending_forgets.is_empty()
            && !sched.serving.has_pending()
        {
            break;
        }
    }

    assert!(
        max_queued <= TOTAL,
        "duplicate Listing::Shrunk must not push duplicate pending_forgets (max_queued={max_queued} > TOTAL={TOTAL})"
    );
    assert!(!sched.tier.has_pending_catalogue());
    assert!(sched.blocks.evicts.pending_forgets.is_empty());
    assert!(
        sched.blocks.evicts.vanished.is_empty(),
        "vanished set must drain cleanly with zero leaked IDs"
    );
    assert!(sched.blocks.catalogue.published().is_empty());
    assert_eq!(sched.serving.contexts().shared_blocks(0).len(), 0);
}
