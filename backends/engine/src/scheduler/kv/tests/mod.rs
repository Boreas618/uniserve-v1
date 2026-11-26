//! A request's tables as a scheduler's admissions, calls and responds change them, over a
//! session of one worker group whose cache classes are the model's cache groups, each a
//! one-unit block in one device region with a host region beside it, responded to by hand on a
//! real queue pair.

mod commits;
mod numerics;

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use crate::batch::cache::ContextPolicy;
use crate::batch::{Batch, BatchId, Columns, Shape, StepMode};
use proto::config::{KvCacheConfig, SchedulerConfig, WorkerGroupConfig};
use proto::request::{Event, FinishReason, GenerationLimits, GenerationRequest, RequestId};
use storage::runtime::{self, Class, Completion, GroupId, Medium, OwnerId, Region};
use storage::{Key, QueuePair};

/// The event window a test's consumer states in its welcome.
const WINDOW: std::num::NonZeroU32 = std::num::NonZeroU32::new(64).unwrap();

use super::super::tests::{capacity, serve_functions};
use super::super::{Blocks, Executor, Output, Request, RequestStatus, Scheduler};
use super::commits::settled;
use super::tables::{ahead, count_asked, holds_blocks_for};
use super::{DEVICE, HOST, REMOTE};

const A: GroupId = GroupId(0);

/// What the executor was passed to stamp.
struct Stamps(Arc<Mutex<Vec<runtime::Request>>>);

impl Executor for Stamps {
    fn submit(&self, _: Batch) {}

    fn map(&self, _: GroupId, _: u32, _: runtime::RequestId, _: runtime::Request, _: Completion) {}

    fn stamp(&self, _: GroupId, requests: Vec<runtime::Request>) {
        self.0.lock().unwrap().extend(requests);
    }
}

struct Session {
    scheduler: Scheduler,
    pool: QueuePair,
    stamped: Arc<Mutex<Vec<runtime::Request>>>,
}

/// A session whose group A serves prefills and decodes of a model of `shapes`: regions 4
/// (the device's KV units), 5 (the host's) and 6 (slot rows), one class per cache group and
/// the class of trajectories after them.
fn serving(shapes: &[(ContextPolicy, u32)], kv: KvCacheConfig) -> Session {
    layout_with_ring(shapes, kv, 0, 1 << 16)
}

fn serving_with_ring(
    shapes: &[(ContextPolicy, u32)],
    kv: KvCacheConfig,
    ring_bytes: usize,
) -> Session {
    layout_with_ring(shapes, kv, 0, ring_bytes)
}

/// A session as [`serving`] states it, with `sized` sized classes before the trajectories':
/// with 14, the encoder-output class and the product classes.
fn layout(shapes: &[(ContextPolicy, u32)], kv: KvCacheConfig, sized: usize) -> Session {
    layout_with_ring(shapes, kv, sized, 1 << 16)
}

fn layout_with_ring(
    shapes: &[(ContextPolicy, u32)],
    kv: KvCacheConfig,
    sized: usize,
    ring_bytes: usize,
) -> Session {
    let region = |name: &str, tier| Region {
        name: name.to_owned(),
        tier,
        space: name.to_owned(),
        unit_bytes: 1 << 20,
        part_bytes: 1 << 20,
        reserved: 1,
        units: 256,
        limit: 256,
        segments: Vec::new(),
        memory: String::new(),
    };
    let class = |units| Class {
        units,
        host: Some((1, 0)),
        tensors: [0; 32],
        encoding: [0; 32],
    };
    let mut classes: Vec<Class> = shapes.iter().map(|_| class(1)).collect();
    classes.extend((0..=sized).map(|_| class(0)));
    let layout = runtime::Open {
        oldest: runtime::VERSIONS.oldest(),
        newest: Some(runtime::VERSIONS.newest()),
        epoch: 1,
        trial: false,
        regions: vec![
            region("kv", Medium::Device),
            region("host", Medium::Host),
            region("slots", Medium::Device),
        ],
        trajectory: u8::try_from(shapes.len() + sized).unwrap(),
        groups: vec![runtime::Group {
            id: A,
            memory: "memory".to_owned(),
            slots: 2,
            regions: classes.iter().map(|_| vec![0]).collect(),
            receives: Vec::new(),
            parts: Vec::new(),
        }],
        classes,
        schedulers: vec![vec![A]],
    };
    let opened = runtime::Opened {
        regions: vec![(4, 256), (5, 256), (6, 256)],
        segments: Vec::new(),
        limits: Vec::new(),
        registers: vec![runtime::Registers {
            completed: vec![0],
            capacity: vec![(4, 1), (5, 4), (6, 7)],
        }],
        session: 0,
        version: None,
    };

    let pool = QueuePair::create(ring_bytes, 10).unwrap();
    let engine = QueuePair::open(pool.duplicate().unwrap(), true).unwrap();
    let groups = WorkerGroupConfig::data_parallel(
        &["localhost".to_owned()],
        proto::config::DeviceKind::Cpu,
        1,
        1,
        2,
        BTreeMap::new(),
    );
    let mut stated = capacity();
    serve_functions(&mut stated, &["prefill", "decode", "encode_image"]);
    stated.feature_bytes = 1 << 16;
    stated.kv_cache = Some(kv);
    stated.cache_groups = shapes.to_vec();
    stated.eos_token_ids = vec![2];

    let stamped = Arc::new(Mutex::new(Vec::new()));
    let (output, _) = crossbeam_channel::unbounded();
    // As many running requests as the group holds slots, which the startup checks require
    // of a deployment with a KV cache.
    let config = SchedulerConfig {
        max_running_requests: stated.slots as usize,
        ..SchedulerConfig::default()
    };
    let mut scheduler = Scheduler::new(
        config,
        GenerationLimits::default(),
        &layout,
        &opened,
        0,
        engine,
        vec![(groups[0].clone(), stated)],
        crate::scheduler::tests::built_in(),
        Box::new(Stamps(Arc::clone(&stamped))),
        output,
        Arc::new(crate::batch::Generations::default()),
        crate::scheduler::tests::tuned(),
    )
    .unwrap();
    scheduler.tune(|tuning| tuning.chunked_prefill_size = std::num::NonZeroUsize::new(8));
    let mut session = Session {
        scheduler,
        pool,
        stamped,
    };

    // The scheduler's first request is its startup `List` (SD §4.5): responded with an empty
    // `Listing`, every case starts with an empty cache and nothing outstanding.
    let listing = Completion::Listing { keys: Vec::new() };
    session.respond(&[], &[listing]);
    session
}

fn full(block: u32) -> (ContextPolicy, u32) {
    (ContextPolicy::append(), block)
}

fn window(window: u32, block: u32) -> (ContextPolicy, u32) {
    (ContextPolicy::windowed(window), block)
}

impl Session {
    /// Token request `id` of `prompt`, placed and attached on group A as owner `id`, with its
    /// keys set and its tables sized to the session's classes.
    fn request(&mut self, id: u64, prompt: Vec<u32>) -> RequestId {
        let input = GenerationRequest {
            trace: 0,
            request_id: RequestId(id),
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
        };
        let mut request = Request::new(input.into(), 1, Instant::now(), WINDOW, 0);
        for function in ["prefill", "decode", "encode_image"] {
            request.groups.insert(function.to_owned(), A);
        }
        request.attachments = vec![(A, OwnerId(id), 1, true)];
        request.blocks = vec![Blocks::default(); self.scheduler.kv.class_count()];
        request.keys = self.scheduler.kv.keys_of(&request, &self.scheduler.groups);
        self.scheduler.owners.insert(OwnerId(id), RequestId(id));
        self.scheduler.requests.insert(RequestId(id), request);
        RequestId(id)
    }

    fn row(&self, id: RequestId) -> &Request {
        &self.scheduler.requests[&id]
    }

    fn row_mut(&mut self, id: RequestId) -> &mut Request {
        self.scheduler.requests.get_mut(&id).unwrap()
    }

    /// The buffer pool lists `keys`, each of `class` with its tiers, on the device of group A.
    fn list(&mut self, keys: &[(Key, u8, u8)]) {
        let keys = keys
            .iter()
            .map(|&(key, class, tiers)| (key, class, 4, tiers, 1, 0))
            .collect();
        self.respond(&[runtime::Request::List], &[Completion::Listing { keys }]);
    }

    /// Writes `requests`, responds to each with its completion in order, and applies every
    /// completion read as an admission does; returns the requests the responses call for.
    fn respond(
        &mut self,
        requests: &[runtime::Request],
        completions: &[Completion],
    ) -> Vec<runtime::Request> {
        for request in requests {
            self.scheduler.submit(request.clone());
        }
        self.scheduler.post().unwrap();
        let mut record = Vec::new();
        let mut numbers = Vec::new();
        while self.pool.next_request(&mut record).unwrap() {
            numbers.push(runtime::Request::decode(&record).unwrap().0);
        }
        assert_eq!(
            numbers.len(),
            completions.len(),
            "one response per request written"
        );
        for (number, completion) in numbers.into_iter().zip(completions) {
            record.clear();
            completion.encode(number, &mut record);
            assert!(self.pool.complete(&record).unwrap());
        }

        let mut follow = Vec::new();
        while let Some((_, owner, request, completion)) = self.scheduler.next_completion().unwrap()
        {
            if let Some(id) = owner.and_then(|owner| self.scheduler.owners.get(&owner).copied()) {
                follow.extend(self.scheduler.filled(id, &request, &completion));
            }
        }
        follow
    }

    fn stamped(&self) -> Vec<runtime::Request> {
        std::mem::take(&mut self.stamped.lock().unwrap())
    }
}

fn pin(owner: u64, class: u8, at: u32, keys: &[Key]) -> runtime::Request {
    runtime::Request::Pin {
        owner: OwnerId(owner),
        class,
        at,
        keys: keys.to_vec(),
    }
}

fn allocate(owner: u64, class: u8, at: u32, count: u32) -> runtime::Request {
    runtime::Request::Allocate {
        owner: OwnerId(owner),
        class,
        at,
        count,
        units: 0,
    }
}

/// An `Allocate` of one block of a sized class, of `units` units.
fn sized(owner: u64, class: u8, at: u32, units: u32) -> runtime::Request {
    runtime::Request::Allocate {
        owner: OwnerId(owner),
        class,
        at,
        count: 1,
        units,
    }
}

fn release(owner: u64, class: u8, at: u32, count: u32) -> runtime::Request {
    runtime::Request::Release {
        owner: OwnerId(owner),
        class,
        at,
        count,
        after: Vec::new(),
    }
}

fn pinned(blocks: u32) -> Completion {
    Completion::Pinned {
        blocks: (0..blocks).map(|unit| vec![(4, unit + 1, 1)]).collect(),
        host: 0,
    }
}

fn allocated(count: u32) -> Completion {
    Completion::Allocated {
        runs: (0..count).map(|unit| (4, unit + 100, 1)).collect(),
        evicted: Vec::new(),
    }
}

/// A batch of `function` whose one row kept the recurrent state at `checkpoint` (0: none).
fn batch(function: &'static str, checkpoint: i32) -> Batch {
    let shape = match function {
        "prefill" => Shape::prefill(1, 1, StepMode::PREFILL_OUTPUT),
        "verify" => Shape::verify(1, 1, true),
        "encode_image" => Shape::encode_image(1, 0),
        _ => Shape::decode(1, true),
    };
    Batch {
        id: BatchId(1),
        group: A,
        function: Cow::Borrowed(function),
        kernels: 0,
        schedule: 0,
        revision: 0,
        copy_budget: proto::config::DEFAULT_COPY_BUDGET,
        shape,
        requests: Vec::new(),
        columns: Columns {
            checkpoints: vec![checkpoint],
            ..Columns::default()
        },
        media: Vec::new(),
        new_slots: Vec::new(),
    }
}

fn hex(key: &Key) -> String {
    key.0.iter().map(|byte| format!("{byte:02x}")).collect()
}

/// The chain of class 0 over the blocks of four tokens of `tokens` under the zero seed bound to
/// the tests' numerics and under `isolation` (SD §4.3): each block's key chains its parent's,
/// from the root of the bound seed and the isolation key.
fn chain(tokens: &[u32], isolation: Option<u64>) -> Vec<Key> {
    let seed = crate::scheduler::tests::numerics().key(&Key([0; 32]));
    let mut parent = storage::key::page_root(&seed, isolation);
    tokens
        .chunks_exact(4)
        .map(|block| {
            parent = storage::key::page_key(&parent, 0, 0, block);
            parent
        })
        .collect()
}

#[test]
fn keys_chain_the_prompt_under_the_seed_and_the_isolation_key() {
    // SD §4.3: zero seed, group 0, blocks of 4 tokens, prompt 1..=8.
    let mut session = serving(&[full(4)], KvCacheConfig::default());
    let prompt: Vec<u32> = (1..=8).collect();
    let id = session.request(1, prompt.clone());
    let keys: Vec<String> = session.row(id).keys[0].iter().map(hex).collect();
    let expected: Vec<String> = chain(&prompt, None).iter().map(hex).collect();
    assert_eq!(keys, expected);

    let mut isolated = session.row(id).clone();
    if let proto::request::Request::Generation(input) = &mut isolated.input {
        input.cache.isolation_key = Some(7);
    }
    let keys: Vec<String> = session
        .scheduler
        .kv
        .keys_of(&isolated, &session.scheduler.groups)[0]
        .iter()
        .map(hex)
        .collect();
    let expected: Vec<String> = chain(&prompt, Some(7)).iter().map(hex).collect();
    assert_eq!(keys, expected);
}

/// A class whose entry at a position embeds the token after it (a drafter's, SD §4.3) keys a
/// block over that token too: two prompts that part right after a block share the block of
/// every other class and not the drafter's, and a block whose next token the request does not
/// hold yet is neither keyed nor published.
#[test]
fn a_block_whose_entries_depend_on_the_token_after_it_is_keyed_and_published_with_it() {
    let drafter = (ContextPolicy::append().after(1), 4);
    let mut session = serving(&[full(4), drafter], KvCacheConfig::default());
    let id = session.request(1, (1..=8).collect());
    let parted = session.request(2, [1, 2, 3, 4, 50, 6, 7, 8].into());

    // The drafter's first block covers tokens 1..=5; its second waits for the token after 8.
    let keys = session.row(id).keys.clone();
    assert_eq!((keys[0].len(), keys[1].len()), (2, 1));
    let root = crate::scheduler::tests::numerics().key(&Key([0; 32]));
    let expected = storage::key::page_key(
        &storage::key::page_root(&root, None),
        1,
        0,
        &[1, 2, 3, 4, 5],
    );
    assert_eq!(keys[1][0], expected);
    let other = &session.row(parted).keys;
    assert_eq!(other[0][0], keys[0][0]);
    assert_ne!(other[1][0], keys[1][0]);

    // The prompt computed and its first token sampled: every block of the attention class and
    // the drafter's first are published; the drafter's second once the step after it lands.
    let request = session.row_mut(id);
    request.status = RequestStatus::Running;
    request.queued = false;
    request.num_computed_tokens = 8;
    for class in [0, 1] {
        request.blocks[class] = Blocks {
            first: 0,
            shared: 0,
            end: 3,
            asked: 3,
        };
    }
    let committed = |session: &Session| -> Vec<(u8, u32)> {
        session
            .stamped()
            .into_iter()
            .filter_map(|request| match request {
                runtime::Request::Commit { class, at, .. } => Some((class, at)),
                _ => None,
            })
            .collect()
    };
    session
        .scheduler
        .commit_filled(id, (&batch("prefill", 0), 0, 0));
    assert_eq!(committed(&session), [(0, 0), (0, 1), (1, 0)]);

    session.row_mut(id).token_ids.push(9);
    session.row_mut(id).num_computed_tokens = 9;
    session
        .scheduler
        .commit_filled(id, (&batch("decode", 0), 0, 8));
    assert_eq!(committed(&session), [(1, 1)]);
    assert_eq!(session.row(id).keys[1].len(), 2);
}

#[test]
fn the_hit_is_the_deepest_boundary_every_class_accepts_read_by_pins_then_loads() {
    // A full-attention class and a window of one block, blocks of 4 tokens; a 25-token
    // prompt may reuse up to 24 tokens.
    let mut session = serving(&[full(4), window(4, 4)], KvCacheConfig::default());
    let id = session.request(1, (1..=25).collect());
    let (full_keys, window_keys) = (
        session.row(id).keys[0].clone(),
        session.row(id).keys[1].clone(),
    );

    // Full blocks 0 to 4 on the device; the window holds block 3 but not block 4: 20 is
    // rejected and the search goes on to 16.
    let mut listed: Vec<(Key, u8, u8)> =
        full_keys[..5].iter().map(|key| (*key, 0, DEVICE)).collect();
    listed.push((window_keys[3], 1, DEVICE));
    session.list(&listed);
    assert_eq!(
        session.scheduler.kv.expected(
            session.row(id),
            &session.scheduler.groups,
            &session.scheduler.budget
        ),
        16
    );

    let asks = session.scheduler.admission_requests(id);
    // From the hit, the first chunk of the prompt left (8 tokens) and one block beyond.
    assert_eq!(
        asks,
        [
            pin(1, 0, 0, &full_keys[..4]),
            pin(1, 1, 3, &window_keys[3..4]),
            allocate(1, 0, 4, 3),
            allocate(1, 1, 4, 3),
        ]
    );
    assert_eq!(session.row(id).num_cached_tokens, 16);

    // With the window's block 4 on the host, 20 is accepted: what the device lacks is loaded.
    listed.push((window_keys[4], 1, HOST));
    listed[4].2 = HOST;
    session.list(&listed);
    let asks = session.scheduler.admission_requests(id);
    let load = |class, at, keys: &[Key]| runtime::Request::Load {
        owner: OwnerId(1),
        class,
        at,
        keys: keys.to_vec(),
    };
    assert_eq!(
        asks,
        [
            pin(1, 0, 0, &full_keys[..4]),
            load(0, 4, &full_keys[4..5]),
            load(1, 4, &window_keys[4..5]),
            allocate(1, 0, 5, 3),
            allocate(1, 1, 5, 3),
        ]
    );
    assert_eq!(session.row(id).num_cached_tokens, 20);
}

#[test]
fn a_partial_last_block_is_cloned_and_its_allocations_wait_for_the_responses() {
    let mut session = serving(&[full(4)], KvCacheConfig::default());
    let id = session.request(1, (1..=11).collect());
    let keys = session.row(id).keys[0].clone();
    let tail = session
        .scheduler
        .kv
        .tail_key(session.row(id), (0, 10), &session.scheduler.groups)
        .unwrap();
    session.list(&[
        (keys[0], 0, DEVICE),
        (keys[1], 0, DEVICE),
        (tail, 0, DEVICE),
    ]);

    // The hit reaches token 10, past the reuse limit of 8, in a clone of the tail.
    let asks = session.scheduler.admission_requests(id);
    let clone = runtime::Request::Clone {
        owner: OwnerId(1),
        class: 0,
        at: 2,
        key: tail,
    };
    assert_eq!(asks, [pin(1, 0, 0, &keys[..2]), clone.clone()]);
    assert_eq!(session.row(id).num_cached_tokens, 10);

    // The pins and the clone arrive; the request holds no block for its first chunk yet.
    session.respond(&asks[..1], &[pinned(2)]);
    session.scheduler.filled(id, &clone, &Completion::Cloned);
    assert!(!settled(
        session.row(id),
        &session.scheduler.groups,
        &session.scheduler.budget
    ));

    // The hit is final at 10; the blocks after the clone are allocated.
    assert_eq!(
        session.scheduler.missing_requests(id),
        [allocate(1, 0, 3, 1)]
    );
    session.respond(&[allocate(1, 0, 3, 1)], &[allocated(1)]);
    assert!(settled(
        session.row(id),
        &session.scheduler.groups,
        &session.scheduler.budget
    ));
    assert_eq!(session.row(id).num_cached_tokens, 10);
}

#[test]
fn responses_that_fall_short_make_the_hit_final_at_what_they_hold() {
    let mut session = serving(&[full(4)], KvCacheConfig::default());
    let id = session.request(1, (1..=17).collect());
    let keys = session.row(id).keys[0].clone();
    let listed: Vec<(Key, u8, u8)> = keys[..4].iter().map(|key| (*key, 0, DEVICE)).collect();
    session.list(&listed);

    let asks = session.scheduler.admission_requests(id);
    assert_eq!(asks, [pin(1, 0, 0, &keys[..4]), allocate(1, 0, 4, 2)]);

    // Two of the four blocks were evicted since `cache` saw them.
    session.respond(&asks, &[pinned(2), allocated(2)]);
    assert!(!settled(
        session.row(id),
        &session.scheduler.groups,
        &session.scheduler.budget
    ));

    // The hit falls to 8; the positions between it and the blocks allocated are allocated.
    assert_eq!(
        session.scheduler.missing_requests(id),
        [allocate(1, 0, 2, 2)]
    );
    assert_eq!(session.row(id).num_cached_tokens, 8);
    session.respond(&[allocate(1, 0, 2, 2)], &[allocated(2)]);
    assert!(settled(
        session.row(id),
        &session.scheduler.groups,
        &session.scheduler.budget
    ));
    assert_eq!(
        session.row(id).blocks[0],
        Blocks {
            first: 0,
            shared: 2,
            end: 6,
            asked: 6
        }
    );
}

#[test]
fn a_pin_that_falls_short_reads_what_it_lost_from_the_host_or_the_remote_store() {
    let load = |at, keys: &[Key]| runtime::Request::Load {
        owner: OwnerId(1),
        class: 0,
        at,
        keys: keys.to_vec(),
    };
    // `cache` believes the first ten blocks are on the device, and stored in the remote store;
    // block 12 is on the host.
    let admission = |session: &mut Session| {
        let id = session.request(1, (1..=1000).collect());
        let keys = session.row(id).keys[0].clone();
        let mut listed: Vec<(Key, u8, u8)> = keys[..10]
            .iter()
            .map(|key| (*key, 0, DEVICE | REMOTE))
            .collect();
        listed.push((keys[12], 0, HOST));
        session.list(&listed);
        let asks = session.scheduler.admission_requests(id);
        assert_eq!(asks, [pin(1, 0, 0, &keys[..10]), allocate(1, 0, 10, 2)]);
        session.row_mut(id).status = RequestStatus::WaitingForRemoteKvs;
        (id, keys, asks)
    };
    let held = |blocks: u32, host: u32| Completion::Pinned {
        blocks: (0..blocks).map(|unit| vec![(4, unit + 1, 1)]).collect(),
        host,
    };

    // Eight of the blocks left the device, and the host holds three of them: those three are
    // loaded at the positions the pin lost.
    let mut session = serving(&[full(64)], KvCacheConfig::default());
    let (_, keys, asks) = admission(&mut session);
    let follow = session.respond(&asks, &[held(2, 3), allocated(2)]);
    assert_eq!(follow, [load(2, &keys[2..5])]);

    // None of them is on the host: the remote store, which holds all eight, is asked for
    // them, and what it found is loaded at the positions the pin lost.
    let mut session = serving(&[full(64)], KvCacheConfig::default());
    let (id, keys, asks) = admission(&mut session);
    let follow = session.respond(&asks, &[held(2, 0), allocated(2)]);
    let [
        runtime::Request::Prefetch {
            class: 0,
            keys: wanted,
            ..
        },
    ] = &follow[..]
    else {
        panic!("one prefetch from the remote store, not {follow:?}");
    };
    assert_eq!(wanted, &keys[2..10]);
    // It found six, on the host now, in blocks for which it evicted block 12's host copy.
    let found = Completion::Prefetched {
        found: 6,
        evicted: vec![keys[12]],
    };
    session.respond(&follow, std::slice::from_ref(&found));
    assert_eq!(
        session.scheduler.kv.expected_hit(&keys[2..13], A),
        [&[HOST | REMOTE; 6][..], &[REMOTE, REMOTE, 0, 0, 0]].concat()
    );
    assert_eq!(
        session.scheduler.filled(id, &follow[0], &found),
        [load(2, &keys[2..8])]
    );

    // Three blocks lost, 192 tokens, are short of the policy's 256: they are computed.
    let mut session = serving(&[full(64)], KvCacheConfig::default());
    let (_, _, asks) = admission(&mut session);
    assert!(
        session
            .respond(&asks, &[held(7, 0), allocated(2)])
            .is_empty()
    );
}

/// Two admissions of one prompt wait at once, each for a prefetch of the blocks its pin lost:
/// the response to a prefetch loads what it found for the admission that asked it, at the
/// positions that admission lost, and asks nothing for the other, whose own reads fill the
/// same positions.
#[test]
fn a_prefetch_responds_to_the_admission_that_asked_it() {
    let held = |blocks: u32| Completion::Pinned {
        blocks: (0..blocks).map(|unit| vec![(4, unit + 1, 1)]).collect(),
        host: 0,
    };
    let mut session = serving(&[full(64)], KvCacheConfig::default());
    let first = session.request(1, (1..=1000).collect());
    let second = session.request(2, (1..=1000).collect());
    let keys = session.row(first).keys[0].clone();
    let listed: Vec<(Key, u8, u8)> = keys[..10]
        .iter()
        .map(|key| (*key, 0, DEVICE | REMOTE))
        .collect();
    session.list(&listed);

    // Both admissions pin the ten blocks `cache` expects on the device; the first pin finds
    // two of them, the second five, and each asks the remote store for the blocks it lost.
    let mut asks = session.scheduler.admission_requests(first);
    asks.extend(session.scheduler.admission_requests(second));
    for id in [first, second] {
        session.row_mut(id).status = RequestStatus::WaitingForRemoteKvs;
        session.scheduler.waiting.push_back(id);
    }
    let responses = [held(2), allocated(2), held(5), allocated(2)];
    let follow = session.respond(&asks, &responses);
    let mut prefetches = Vec::new();
    for ((id, found), prefetch) in [(first, 2), (second, 5)].into_iter().zip(&follow) {
        let runtime::Request::Prefetch { keys: wanted, .. } = prefetch else {
            panic!("a prefetch from the remote store, not {prefetch:?}");
        };
        assert_eq!(wanted, &keys[found..10]);
        prefetches.push((id, prefetch.clone()));
    }
    assert_eq!(follow.len(), 2);
    for (id, prefetch) in &prefetches {
        session.scheduler.ask(*id, prefetch.clone());
    }

    // The second admission's prefetch is responded to first, having found its five blocks.
    session.scheduler.post().unwrap();
    let mut record = Vec::new();
    let mut written = Vec::new();
    while session.pool.next_request(&mut record).unwrap() {
        written.push(runtime::Request::decode(&record).unwrap());
    }
    let (number, _) = written
        .iter()
        .find(|(_, request)| *request == prefetches[1].1)
        .expect("both prefetches are written");
    record.clear();
    let found = Completion::Prefetched {
        found: 5,
        evicted: Vec::new(),
    };
    found.encode(*number, &mut record);
    assert!(session.pool.complete(&record).unwrap());
    while let Some((number, owner, request, completion)) =
        session.scheduler.next_completion().unwrap()
    {
        session
            .scheduler
            .responded(number, owner, request, completion);
    }

    // What it found is loaded for the second admission alone, at the positions its pin lost.
    session.scheduler.post().unwrap();
    let mut asked = Vec::new();
    while session.pool.next_request(&mut record).unwrap() {
        asked.push(runtime::Request::decode(&record).unwrap().1);
    }
    let load = runtime::Request::Load {
        owner: OwnerId(2),
        class: 0,
        at: 5,
        keys: keys[5..10].to_vec(),
    };
    assert_eq!(asked, [load]);
    assert_eq!(session.row(first).pending, 1);
}

#[test]
fn a_window_that_falls_short_gives_up_the_blocks_it_no_longer_reads() {
    let mut session = serving(&[full(4), window(4, 4)], KvCacheConfig::default());
    let id = session.request(1, (1..=17).collect());
    let (full_keys, window_keys) = (
        session.row(id).keys[0].clone(),
        session.row(id).keys[1].clone(),
    );
    let mut listed: Vec<(Key, u8, u8)> =
        full_keys[..4].iter().map(|key| (*key, 0, DEVICE)).collect();
    listed.push((window_keys[3], 1, DEVICE));
    session.list(&listed);

    let asks = session.scheduler.admission_requests(id);
    assert_eq!(session.row(id).num_cached_tokens, 16);
    // The full class's pin falls short at 8, where the window's block 1 was never pinned:
    // the hit ends at 0, and every read-only block goes.
    session.respond(&asks, &[pinned(2), pinned(1), allocated(2), allocated(2)]);
    let missing = session.scheduler.missing_requests(id);
    assert_eq!(session.row(id).num_cached_tokens, 0);
    assert_eq!(
        missing,
        [
            release(1, 0, 0, 2),
            allocate(1, 0, 0, 4),
            release(1, 1, 3, 1),
            allocate(1, 1, 0, 4),
        ]
    );
}

#[test]
fn a_remote_hit_long_enough_is_prefetched_before_the_chunk_is_allocated() {
    let mut session = serving(&[full(64)], KvCacheConfig::default());
    let id = session.request(1, (1..=1000).collect());
    let keys = session.row(id).keys[0].clone();
    let tiers = |remote: usize| -> Vec<(Key, u8, u8)> {
        let device = keys[..2].iter().map(|key| (*key, 0, DEVICE));
        let stored = keys[2..remote].iter().map(|key| (*key, 0, REMOTE));
        device.chain(stored).collect()
    };

    // The remote store deepens the hit of 128 tokens to 640: a prefetch, and no allocation.
    session.list(&tiers(10));
    let asks = session.scheduler.admission_requests(id);
    assert_eq!(asks.len(), 2);
    assert_eq!(asks[0], pin(1, 0, 0, &keys[..2]));
    let runtime::Request::Prefetch {
        class,
        keys: fetched,
        ..
    } = &asks[1]
    else {
        panic!("a prefetch, not {:?}", asks[1]);
    };
    assert_eq!((*class, &fetched[..]), (0, &keys[2..10]));

    // 192 tokens more is short of the policy's 256: the chunk is allocated instead.
    session.list(&tiers(5));
    let asks = session.scheduler.admission_requests(id);
    assert_eq!(asks, [pin(1, 0, 0, &keys[..2]), allocate(1, 0, 2, 1 + 1)]);
}

#[test]
fn a_running_request_asks_ahead_and_writes_only_blocks_it_holds_writable() {
    let mut session = serving(&[full(4)], KvCacheConfig::default());
    let id = session.request(1, (1..=10).collect());
    let request = session.row_mut(id);
    request.status = RequestStatus::Running;
    request.num_computed_tokens = 10;
    request.blocks[0] = Blocks {
        first: 0,
        shared: 0,
        end: 3,
        asked: 3,
    };

    // The next decode writes token 10 into block 2, which it holds; one more block is the
    // low watermark, which the call does not write.
    assert_eq!(
        ahead(session.row(id), &session.scheduler.kv_step()),
        [(0, 3, 1, 0)]
    );
    assert!(holds_blocks_for(
        session.row(id),
        ("decode", 1),
        &session.scheduler.groups,
        &session.scheduler.config
    ));
    assert!(!holds_blocks_for(
        session.row(id),
        ("prefill", 3),
        &session.scheduler.groups,
        &session.scheduler.config
    ));
    count_asked(session.row_mut(id), 0, 3, 1);
    assert!(ahead(session.row(id), &session.scheduler.kv_step()).is_empty());

    // A block marked read-only by its commit is not written again.
    session.row_mut(id).blocks[0].shared = 3;
    assert!(!holds_blocks_for(
        session.row(id),
        ("decode", 1),
        &session.scheduler.groups,
        &session.scheduler.config
    ));
}

/// A request whose calls in flight may sample the last token its limit allows makes no
/// further call, and asks for no block ahead of one: a prompt that fills its blocks and may
/// generate one token is not short of the block a decode would write (SD §3.3 `Decode`, §3.6).
#[test]
fn a_request_whose_calls_in_flight_reach_its_limit_asks_for_nothing_ahead() {
    let mut session = serving(&[full(4)], KvCacheConfig::default());
    let id = session.request(1, (1..=8).collect());
    let limit = |session: &mut Session, tokens: usize| {
        if let proto::request::Request::Generation(input) = &mut session.row_mut(id).input {
            input.max_und_tokens = tokens;
        }
    };
    // The prompt's last chunk, which samples the first token, is in flight; the blocks hold
    // the prompt and its low watermark.
    let request = session.row_mut(id);
    request.status = RequestStatus::Running;
    request.num_computed_tokens = 8;
    request.scheduled.insert("prefill".to_owned(), 1);
    request.blocks[0] = Blocks {
        first: 0,
        shared: 0,
        end: 3,
        asked: 3,
    };
    limit(&mut session, 1);
    assert!(ahead(session.row(id), &session.scheduler.kv_step()).is_empty());

    // Allowed a second token, its decode writes token 8 into block 2, which it holds; the
    // block after it is the low watermark.
    limit(&mut session, 2);
    assert_eq!(
        ahead(session.row(id), &session.scheduler.kv_step()),
        [(0, 3, 1, 0)]
    );
    session.row_mut(id).blocks[0].end = 2;
    session.row_mut(id).blocks[0].asked = 2;
    assert_eq!(
        ahead(session.row(id), &session.scheduler.kv_step()),
        [(0, 2, 2, 1)]
    );
}

/// The low watermark of an attention class stays within the blocks a sequence of the group's
/// `max_model_len` holds, the positions every rank's page table holds per request slot
/// (SD §4.4): a request whose first chunk or next decode writes its last such block asks for
/// none beyond it. A model length of one block is a warm-up request's on a deployment whose
/// length is its block size.
#[test]
fn the_low_watermark_stays_within_the_blocks_of_the_model_s_length() {
    let mut session = serving(&[full(4)], KvCacheConfig::default());
    session.scheduler.groups[0].capacity.max_model_len = 4;
    let one = session.request(1, vec![1]);
    assert_eq!(
        session.scheduler.admission_requests(one),
        [allocate(1, 0, 0, 1)]
    );

    // A model length of two blocks: a five-token prompt's chunk writes both.
    session.scheduler.groups[0].capacity.max_model_len = 8;
    let id = session.request(2, (1..=5).collect());
    assert_eq!(
        session.scheduler.admission_requests(id),
        [allocate(2, 0, 0, 2)]
    );

    // Running at six tokens, its next decode writes token 6 into block 1, its last: nothing
    // is asked ahead, and its units to its end are the two blocks it holds.
    let request = session.row_mut(id);
    request.status = RequestStatus::Running;
    request.num_computed_tokens = 6;
    request.token_ids = (1..=6).collect();
    request.blocks[0] = Blocks {
        first: 0,
        shared: 0,
        end: 2,
        asked: 2,
    };
    assert!(ahead(session.row(id), &session.scheduler.kv_step()).is_empty());
    let running = [session.row(id).clone()];
    let left = session.scheduler.kv.units_to_end(
        running.iter(),
        &session.scheduler.groups,
        &session.scheduler.budget,
    );
    assert!(left.iter().all(|&units| units == 0), "{left:?}");
}

/// A request the whole cache cannot hold ends with `CacheCapacity`, at the length the cache
/// holds, once its calls in flight have returned: they write within its blocks and may end
/// it themselves, and their outputs are applied (SD §3.6, §3.7).
#[test]
fn a_request_the_cache_cannot_hold_ends_once_its_calls_in_flight_return() {
    let mut session = serving(&[full(4)], KvCacheConfig::default());
    let (output, outputs) = crossbeam_channel::unbounded();
    session.scheduler.output = output;
    // The device region holds four blocks, every one the request's: its prompt.
    session.scheduler.kv.resized(0, 4);
    let id = session.request(1, (1..=16).collect());
    session.scheduler.running.push(id);
    let request = session.row_mut(id);
    request.status = RequestStatus::Running;
    request.queued = false;
    request.num_computed_tokens = 16;
    request.scheduled.insert("prefill".to_owned(), 1);
    request.blocks[0] = Blocks {
        first: 0,
        shared: 0,
        end: 4,
        asked: 4,
    };

    // Its next decode writes block 4, which no victim could free; its prefill is in flight.
    session.scheduler.preempt(id, 0);
    assert_eq!(session.row(id).status, RequestStatus::Running);
    assert!(outputs.try_recv().is_err());

    session
        .row_mut(id)
        .completed
        .insert("prefill".to_owned(), 1);
    session.scheduler.preempt(id, 0);
    let ended: Vec<Event> = outputs
        .try_iter()
        .flat_map(|output| match output {
            Output::Events(events) => events,
            _ => Vec::new(),
        })
        .filter_map(|(of, event)| (of == id).then_some(event))
        .collect();
    let [Event::Finished { reason, .. }] = &ended[..] else {
        panic!("{ended:?}");
    };
    assert_eq!(*reason, FinishReason::CacheCapacity);
    assert!(!session.scheduler.requests.contains_key(&id));
}

/// A step installs the eviction order, whose head its `available` counts, ahead of the
/// allocations it asks for: the buffer pool takes the `Victims` first, so those allocations
/// may evict the blocks it names (SD §4.5).
#[test]
fn a_step_installs_the_eviction_order_ahead_of_its_allocations() {
    let mut session = serving(&[full(4)], KvCacheConfig::default());
    // One cached block no request holds; the region has room for the request's blocks.
    let cached = Key([7; 32]);
    session.list(&[(cached, 0, DEVICE)]);
    session.pool.register(1).store(8, Ordering::Release);
    let id = session.request(1, (1..=10).collect());
    session.scheduler.running.push(id);
    let request = session.row_mut(id);
    request.status = RequestStatus::Running;
    request.queued = false;
    request.num_computed_tokens = 10;
    request.blocks[0] = Blocks {
        first: 0,
        shared: 0,
        end: 3,
        asked: 3,
    };

    session.scheduler.step();
    let mut record = Vec::new();
    let mut written = Vec::new();
    while session.pool.next_request(&mut record).unwrap() {
        written.push(runtime::Request::decode(&record).unwrap().1);
    }
    let victims = runtime::Request::Victims {
        region: 4,
        keys: vec![cached],
    };
    assert_eq!(written, [victims, allocate(1, 0, 3, 1)]);
}

/// Ordering a warm prefix cache with thousands of unpinned blocks chunks `Schedule::preempt`
/// calls so the Wasm schedule stays within `DEFAULT_SCHEDULE_FUEL` and installs victims without
/// faulting.
#[test]
fn install_victims_chunks_large_warm_cache_within_schedule_fuel() {
    let mut session = serving(&[full(4)], KvCacheConfig::default());
    let (output, outputs) = crossbeam_channel::unbounded();
    session.scheduler.output = output;
    let count = 1024usize;
    let listed: Vec<(Key, u8, u8)> = (0..count)
        .map(|i| {
            let mut bytes = [0u8; 32];
            bytes[..8].copy_from_slice(&(i as u64 + 1).to_le_bytes());
            (Key(bytes), 0, DEVICE)
        })
        .collect();
    session.list(&listed);
    session
        .pool
        .register(1)
        .store(count as u64, Ordering::Release);

    // Trigger whole-region installation via a smaller bound (matching shrink/excess on switch).
    session.scheduler.kv.resized(0, 1);
    session.scheduler.install_victims();
    session.scheduler.post().unwrap();

    for output in outputs.try_iter() {
        assert!(
            !matches!(output, Output::ScheduleRolledBack(_)),
            "schedule faulted while chunking warm cache victims: {output:?}"
        );
    }
    let mut record = Vec::new();
    let mut installed = 0usize;
    while session.pool.next_request(&mut record).unwrap() {
        if let runtime::Request::Victims { keys, .. } = runtime::Request::decode(&record).unwrap().1
        {
            installed = keys.len();
        }
    }
    assert!(
        installed > crate::scheduler::kv::cache::SHORTAGE_BLOCKS,
        "expected chunked victim installation beyond one batch, got {installed}"
    );
}

/// When a region's view becomes stale (`Completion::Full` latches `beyond = 0`), `install_victims`
/// must install unpinned blocks past `MAX_VICTIM_HEAD` up to the ring record limit so the buffer
/// pool's `available` word still exposes the full evictable cache rather than capping effective
/// capacity at `MAX_VICTIM_HEAD` blocks (e.g. 262K tokens on a 1M-context pool).
#[test]
fn stale_region_installs_victims_past_max_victim_head() {
    use crate::scheduler::kv::cache::MAX_VICTIM_HEAD;

    let mut session = serving_with_ring(&[full(4)], KvCacheConfig::default(), 1 << 20);
    let (output, outputs) = crossbeam_channel::unbounded();
    session.scheduler.output = output;
    let count = MAX_VICTIM_HEAD + 1024;
    let listed: Vec<(Key, u8, u8)> = (0..count)
        .map(|i| {
            let mut bytes = [0u8; 32];
            bytes[..8].copy_from_slice(&(i as u64 + 1).to_le_bytes());
            (Key(bytes), 0, DEVICE)
        })
        .collect();
    session.list(&listed);
    session
        .pool
        .register(1)
        .store(count as u64, Ordering::Release);

    // Trigger a stale view via `Completion::Full` on an allocation in region 0 (pool number 4).
    session.scheduler.kv.judge_view((
        &runtime::Request::Allocate {
            owner: OwnerId(1),
            class: 0,
            at: 0,
            count: 1,
            units: 1,
        },
        &Completion::Full { region: 4 },
    ));
    assert!(session.scheduler.kv.stale(0));

    session.scheduler.install_victims();
    session.scheduler.post().unwrap();

    for output in outputs.try_iter() {
        assert!(
            !matches!(output, Output::ScheduleRolledBack(_)),
            "schedule faulted while installing stale-region victims: {output:?}"
        );
    }
    let mut record = Vec::new();
    let mut installed = 0usize;
    while session.pool.next_request(&mut record).unwrap() {
        if let runtime::Request::Victims { keys, .. } = runtime::Request::decode(&record).unwrap().1
        {
            installed = keys.len();
        }
    }
    assert_eq!(
        installed, count,
        "stale region must install all {count} unpinned blocks past MAX_VICTIM_HEAD ({MAX_VICTIM_HEAD})"
    );
}
