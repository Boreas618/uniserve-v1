//! A request's tables as a scheduler's admissions, calls and responds change them, over a
//! session of one worker group whose cache classes are the model's cache groups, each a
//! one-unit block in one device region with a host region beside it, responded to by hand on a
//! real queue pair.

use std::collections::BTreeMap;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use crate::batch::cache::CacheGroupKind;
use crate::batch::{Batch, BatchId, Columns, Phase, Shape, Variant};
use proto::config::{KvCacheConfig, SchedulerConfig, WorkerGroupConfig};
use proto::request::{GenerationLimits, GenerationRequest, RequestId};
use storage::runtime::{self, Class, Completion, GroupId, OwnerId, Region, Tier};
use storage::{Key, QueuePair};

use storage::key::{Digest, encoder_output};

/// The event window a test's consumer states in its welcome.
const WINDOW: std::num::NonZeroU32 = std::num::NonZeroU32::new(64).unwrap();

use super::super::super::tests::capacity;
use super::super::super::{Blocks, Executor, Request, RequestStatus, Scheduler};
use super::super::DEVICE;
use super::{
    ahead, commit, count_asked, draft_order, fit_chunk, holds_blocks_for, kept_for, restored, run,
    settled, state_position,
};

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
fn serving(shapes: &[(CacheGroupKind, u32)], kv: KvCacheConfig) -> Session {
    layout(shapes, kv, 0)
}

/// A session as [`serving`] states it, with `sized` sized classes before the trajectories':
/// with 14, the encoder-output class and the product classes.
fn layout(shapes: &[(CacheGroupKind, u32)], kv: KvCacheConfig, sized: usize) -> Session {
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
            region("kv", Tier::Device),
            region("host", Tier::Host),
            region("slots", Tier::Device),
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

    let pool = QueuePair::create(1 << 16, 10).unwrap();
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
    stated.phases = [Phase::Prefill, Phase::Decode, Phase::VisionEncode]
        .iter()
        .fold(0, |phases, phase| phases | (1 << phase.index()));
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
        None,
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

fn full(block: u32) -> (CacheGroupKind, u32) {
    (CacheGroupKind::Full, block)
}

fn window(window: u32, block: u32) -> (CacheGroupKind, u32) {
    (CacheGroupKind::SlidingWindow { window }, block)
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
            stop_strings: Vec::new(),
            stop_token_ids: Vec::new(),
            priority: 0,
            cache: Default::default(),
            include_stop_token: false,
            generated_token_ids: Vec::new(),
            adapter: 0,
            transfer: false,
            lend: None,
        };
        let mut request = Request::new(input.into(), 1, Instant::now(), WINDOW, 0, 0);
        request.placement_mut_for_test()[Phase::Prefill.index()] = Some(A);
        request.placement_mut_for_test()[Phase::Decode.index()] = Some(A);
        request.placement_mut_for_test()[Phase::VisionEncode.index()] = Some(A);
        request.set_attachments_for_test(vec![(A, OwnerId(id), 1, true)]);
        request.set_blocks_for_test(vec![
            Blocks::default();
            usize::from(self.scheduler.kv.class_count())
        ]);
        *request.keys_mut_for_test() = self.scheduler.kv.keys_of(&request, &self.scheduler.groups);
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

/// A batch of `phase` whose one row kept the recurrent state at `checkpoint` (0: none).
fn batch(phase: Phase, checkpoint: i32) -> Batch {
    Batch {
        id: BatchId(1),
        group: A,
        phase,
        kernels: 0,
        schedule: 0,
        revision: 0,
        copy_budget: proto::config::DEFAULT_COPY_BUDGET,
        shape: Shape::decode(1, Variant::DecodeGreedy),
        requests: Vec::new(),
        columns: Columns {
            checkpoints: vec![checkpoint],
            ..Columns::default()
        },
        media: Vec::new(),
        new_slots: Vec::new(),
    }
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
    request.set_status_for_test(RequestStatus::Running);
    request.set_queued_for_test(false);
    request.set_computed_tokens_for_test(10);
    request.blocks_mut_for_test()[0] = Blocks {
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

/// A port no socket of the host listens on now.
fn free_port() -> u16 {
    std::net::TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port()
}

/// A ZMQ payload read as SGLang's consumers read it (`sgl-router`'s `kv_events/wire.rs`):
/// a MessagePack array `[ts, events, attn_dp_rank]` whose events are maps tagged by `type`.
fn decoded(payload: &[u8]) -> (f64, Vec<serde_json::Value>, serde_json::Value) {
    let batch: serde_json::Value = rmp_serde::from_slice(payload).unwrap();
    let [time, events, rank] = batch.as_array().unwrap().as_slice() else {
        panic!("a batch is an array of three: {batch}");
    };
    (
        time.as_f64().unwrap(),
        events.as_array().unwrap().clone(),
        rank.clone(),
    )
}

/// SGLang's block hashes of `tokens` in pages of `block` (`mem_cache/utils.py`,
/// `get_hash_str` and `hash_str_to_int64`): each page's SHA-256 over the previous digest and
/// its tokens as little-endian `u32`s, its leading eight bytes as a big-endian `i64`.
fn sglang_hashes(tokens: &[u32], block: usize) -> Vec<i64> {
    use sha2::Digest as _;
    let mut previous: Option<Vec<u8>> = None;
    let mut hashes = Vec::new();
    for page in tokens.chunks_exact(block) {
        let mut digest = sha2::Sha256::new();
        if let Some(previous) = &previous {
            digest.update(previous);
        }
        for token in page {
            digest.update(token.to_le_bytes());
        }
        let digest = digest.finalize().to_vec();
        hashes.push(i64::from_be_bytes(digest[..8].try_into().unwrap()));
        previous = Some(digest);
    }
    hashes
}

/// With `kv_events_config` stated, the scheduler publishes the pages its queue pair commits
/// and learns evicted in SGLang's ZMQ format: a subscriber reads each step's batch as
/// three frames, the stores of a request's full pages with their tokens, SGLang's block
/// hashes and the page size, and the removal of the page the cache no longer lists; the
/// replay socket responds to every batch from a sequence number on, then its end marker.
#[test]
fn the_pages_it_commits_and_loses_are_published_as_sglang_kv_events() {
    use zeromq::{Socket as _, SocketRecv as _, SocketSend as _};

    let mut session = serving(&[full(4)], KvCacheConfig::default());
    let (live, replay) = (free_port(), free_port());
    session.scheduler.tune(|tuning| {
        tuning.kv_events.endpoint = Some(format!("tcp://127.0.0.1:{live}"));
        tuning.kv_events.replay_endpoint = Some(format!("tcp://127.0.0.1:{replay}"));
        tuning.kv_events.topic = "kv".to_owned();
        // No page is offloaded, so the cache's requests are the case's own.
        tuning.host_tier = false;
    });
    // The step takes the settings: the publisher binds and states that it holds nothing.
    session.scheduler.step();

    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let mut subscriber = zeromq::SubSocket::new();
    let mut dealer = zeromq::DealerSocket::new();
    runtime.block_on(async {
        subscriber
            .connect(&format!("tcp://127.0.0.1:{live}"))
            .await
            .unwrap();
        subscriber.subscribe("kv").await.unwrap();
        dealer
            .connect(&format!("tcp://127.0.0.1:{replay}"))
            .await
            .unwrap();
        // The subscription reaches the publisher before the next batch is sent.
        tokio::time::sleep(std::time::Duration::from_millis(300)).await;
    });

    // A request of ten tokens fills two pages of four, whose commits are responded to.
    let id = session.request(1, (1..=10).collect());
    let keys = session.row(id).keys_for_test()[0].clone();
    let request = session.row_mut(id);
    request.set_status_for_test(RequestStatus::Running);
    request.set_computed_tokens_for_test(10);
    request.blocks_mut_for_test()[0] = Blocks {
        first: 0,
        shared: 0,
        end: 3,
        asked: 3,
    };
    session
        .scheduler
        .commit_filled(id, &batch(Phase::Prefill, 0), 0);
    let commits: Vec<runtime::Request> = session
        .stamped()
        .into_iter()
        .map(|mut commit| {
            if let runtime::Request::Commit { after, .. } = &mut commit {
                after.push((A, 1));
            }
            commit
        })
        .collect();
    assert_eq!(commits.len(), 2);
    session.scheduler.stamped(commits);
    session.scheduler.post().unwrap();
    let mut record = Vec::new();
    while session.pool.next_request(&mut record).unwrap() {
        let (number, _) = runtime::Request::decode(&record).unwrap();
        record.clear();
        Completion::Committed.encode(number, &mut record);
        assert!(session.pool.complete(&record).unwrap());
        record.clear();
    }
    session.scheduler.step();

    // The buffer pool lists only the first page: the second left the device.
    session.list(&[(keys[0], 0, DEVICE)]);
    session.scheduler.step();

    let hashes = sglang_hashes(&(1..=8).collect::<Vec<u32>>(), 4);
    let received = runtime.block_on(async {
        let mut received = Vec::new();
        for _ in 0..2 {
            let message =
                tokio::time::timeout(std::time::Duration::from_secs(10), subscriber.recv())
                    .await
                    .expect("a batch arrives")
                    .unwrap();
            received.push(message.into_vec());
        }
        received
    });

    // Batch 1: the two pages, stored on the device as one chain from no parent.
    let [topic, sequence, payload] = &received[0][..] else {
        panic!("a batch is three frames");
    };
    assert_eq!(&topic[..], b"kv");
    assert_eq!(&sequence[..], &1u64.to_be_bytes());
    let (time, events, rank) = decoded(payload);
    assert!(time > 1.0e9, "the publisher's wall clock in seconds");
    assert_eq!(rank, serde_json::json!(0));
    assert_eq!(
        events,
        [serde_json::json!({
            "type": "BlockStored",
            "block_hashes": hashes,
            "parent_block_hash": null,
            "token_ids": [1, 2, 3, 4, 5, 6, 7, 8],
            "block_size": 4,
            "lora_id": null,
            "medium": "GPU",
        })]
    );

    // Batch 2: the second page left the device.
    let [_, sequence, payload] = &received[1][..] else {
        panic!("a batch is three frames");
    };
    assert_eq!(&sequence[..], &2u64.to_be_bytes());
    assert_eq!(
        decoded(payload).1,
        [serde_json::json!({
            "type": "BlockRemoved",
            "block_hashes": [hashes[1]],
            "medium": "GPU",
        })]
    );

    // The replay responds from batch 0, the publisher's start, which states it holds nothing.
    let replayed = runtime.block_on(async {
        let mut request = zeromq::ZmqMessage::from(Vec::new());
        request.push_back(0u64.to_be_bytes().to_vec().into());
        dealer.send(request).await.unwrap();
        let mut replayed = Vec::new();
        loop {
            let message = tokio::time::timeout(std::time::Duration::from_secs(10), dealer.recv())
                .await
                .expect("the replay responds")
                .unwrap()
                .into_vec();
            let end = message[2][..] == (-1i64).to_be_bytes();
            replayed.push(message);
            if end {
                break replayed;
            }
        }
    });
    let sequences: Vec<&[u8]> = replayed.iter().map(|message| &message[2][..]).collect();
    assert_eq!(
        sequences,
        [
            &0u64.to_be_bytes()[..],
            &1u64.to_be_bytes()[..],
            &2u64.to_be_bytes()[..],
            &(-1i64).to_be_bytes()[..],
        ]
    );
    assert_eq!(
        decoded(&replayed[0][3]).1,
        [serde_json::json!({"type": "AllBlocksCleared"})]
    );
    assert_eq!(&replayed[1][3], &received[0][2]);
}

#[test]
fn filled_blocks_are_committed_in_order_and_a_migrating_tail_under_its_tail_key() {
    let mut session = serving(&[full(4)], KvCacheConfig::default());
    let id = session.request(1, (1..=10).collect());
    let keys = session.row(id).keys_for_test()[0].clone();
    let request = session.row_mut(id);
    request.set_status_for_test(RequestStatus::Running);
    // Its prompt is computed, and its prefill sampled its first token.
    request.set_computed_tokens_for_test(10);
    request.token_ids_mut_for_test().push(11);
    request.blocks_mut_for_test()[0] = Blocks {
        first: 0,
        shared: 0,
        end: 3,
        asked: 3,
    };

    let commit = |at: u32, key: Key, tokens: u16| runtime::Request::Commit {
        owner: OwnerId(1),
        class: 0,
        at,
        key,
        tokens,
        after: Vec::new(),
    };
    session
        .scheduler
        .commit_filled(id, &batch(Phase::Prefill, 0), 0);
    assert_eq!(
        session.stamped(),
        [commit(0, keys[0], 4), commit(1, keys[1], 4)]
    );
    assert_eq!(session.row(id).blocks_for_test()[0].shared, 2);

    // Leaving as migratable, its partial last block is committed under its tail key.
    let tail = session
        .scheduler
        .kv
        .tail_key(session.row(id), (0, 10), &session.scheduler.groups)
        .unwrap();
    session.scheduler.commit_tails(id);
    assert_eq!(session.stamped(), [commit(2, tail, 2)]);

    // A request that does not write commits nothing as it fills.
    let other = session.request(2, (1..=10).collect());
    if let proto::request::Request::Generation(input) = session.row_mut(other).input_mut_for_test()
    {
        input.cache.write = false;
    }
    session.row_mut(other).set_computed_tokens_for_test(10);
    session.row_mut(other).blocks_mut_for_test()[0] = Blocks {
        first: 0,
        shared: 0,
        end: 3,
        asked: 3,
    };
    session
        .scheduler
        .commit_filled(other, &batch(Phase::Prefill, 0), 0);
    assert!(session.stamped().is_empty());
}

/// A request that leaves as migratable with a decode in flight commits its tail as its
/// resubmission looks it up: up to the token before the last it was sent, whose entry the
/// decode in flight wrote and which the resubmission computes again (SD §4.4 "The hit").
#[test]
fn a_tail_left_with_a_decode_in_flight_ends_where_its_resubmission_looks_it_up() {
    let mut session = serving(&[full(4)], KvCacheConfig::default());
    let id = session.request(1, (1..=10).collect());
    let request = session.row_mut(id);
    request.set_status_for_test(RequestStatus::Running);
    // Two tokens were sent; the decode that read the second wrote position 11 and its
    // output was dropped as the request left.
    request.token_ids_mut_for_test().extend([11, 12]);
    request.set_computed_tokens_for_test(12);
    request.blocks_mut_for_test()[0] = Blocks {
        first: 0,
        shared: 2,
        end: 4,
        asked: 4,
    };

    let tail = session
        .scheduler
        .kv
        .tail_key(session.row(id), (0, 11), &session.scheduler.groups)
        .unwrap();
    session.scheduler.commit_tails(id);
    let commit = runtime::Request::Commit {
        owner: OwnerId(1),
        class: 0,
        at: 2,
        key: tail,
        tokens: 3,
        after: Vec::new(),
    };
    assert_eq!(session.stamped(), [commit]);
}

/// A migratable request's tail is committed as it leaves, and its response arrives after the
/// owner's `Detach`: the commit outlives the `Detach` (BP §9, R6), so the response is applied
/// and the write policy stores the block to the host from the group that stamped it.
#[test]
fn a_tail_committed_as_its_request_leaves_is_stored_after_the_detach() {
    let kv = KvCacheConfig {
        host_tier: true,
        ..KvCacheConfig::default()
    };
    let mut session = serving(&[full(4)], kv);
    let id = session.request(1, (1..=10).collect());
    let request = session.row_mut(id);
    request.set_status_for_test(RequestStatus::Running);
    request.set_computed_tokens_for_test(10);
    request.token_ids_mut_for_test().push(11);
    request.blocks_mut_for_test()[0] = Blocks {
        first: 0,
        shared: 2,
        end: 3,
        asked: 3,
    };
    let tail = session
        .scheduler
        .kv
        .tail_key(session.row(id), (0, 10), &session.scheduler.groups)
        .unwrap();

    session.scheduler.commit_tails(id);
    session.scheduler.submit(runtime::Request::Detach {
        owner: OwnerId(1),
        after: Vec::new(),
    });
    let [commit @ runtime::Request::Commit { .. }, _] = &session.stamped()[..] else {
        panic!("the tail's `Commit` and the `Detach` are passed to group A");
    };
    let mut commit = commit.clone();
    if let runtime::Request::Commit { after, .. } = &mut commit {
        after.push((A, 1));
    }
    session.scheduler.stamped(vec![commit]);

    session.scheduler.post().unwrap();
    let mut record = Vec::new();
    assert!(session.pool.next_request(&mut record).unwrap());
    let (number, _) = runtime::Request::decode(&record).unwrap();
    record.clear();
    Completion::Committed.encode(number, &mut record);
    assert!(session.pool.complete(&record).unwrap());
    while let Some((number, owner, request, completion)) =
        session.scheduler.next_completion().unwrap()
    {
        session
            .scheduler
            .responded(number, owner, request, completion);
    }

    let store = runtime::Request::Store {
        group: A,
        keys: vec![tail],
        tier: Tier::Host,
    };
    session.scheduler.post().unwrap();
    record.clear();
    assert!(session.pool.next_request(&mut record).unwrap());
    assert_eq!(runtime::Request::decode(&record).unwrap().1, store);
}

#[test]
fn a_sliding_window_gives_up_what_lies_behind_it() {
    let mut session = serving(&[full(4), window(8, 4)], KvCacheConfig::default());
    let id = session.request(1, (1..=24).collect());
    let request = session.row_mut(id);
    request.set_computed_tokens_for_test(20);
    request.blocks_mut_for_test()[0] = Blocks {
        first: 0,
        shared: 0,
        end: 6,
        asked: 6,
    };
    request.blocks_mut_for_test()[1] = Blocks {
        first: 0,
        shared: 1,
        end: 6,
        asked: 6,
    };

    // Later calls read from token 12 on: blocks 0 to 2 go, the full-attention class keeps all.
    session
        .scheduler
        .give_up_behind(id, &batch(Phase::Decode, 0), 0);
    assert_eq!(session.stamped(), [release(1, 1, 0, 3)]);
    assert_eq!(
        session.row(id).blocks_for_test()[1],
        Blocks {
            first: 3,
            shared: 3,
            end: 6,
            asked: 6
        }
    );
    assert_eq!(session.row(id).blocks_for_test()[0].first, 0);
}

/// A prompt that transfers its KV keeps the recurrent state at its last block boundary and at its
/// end, in two chunks: a chunk that would reach the end past the boundary stops there, and
/// the chunk after it keeps the state at the end, inside a block, in the checkpoint of the
/// block that holds it. A prompt that does not transfer reaches its end in one chunk and
/// keeps the boundary alone.
#[test]
fn a_prompt_that_transfers_keeps_its_last_boundary_and_its_end() {
    let state = (CacheGroupKind::State, 4);
    let mut session = serving(&[full(4), state], KvCacheConfig::default());
    let id = session.request(1, (1..=18).collect());

    // Computed to 8, holding the checkpoint ending at 8 and the one ending at 16 ahead.
    session.row_mut(id).set_computed_tokens_for_test(8);
    session.row_mut(id).blocks_mut_for_test()[1] = Blocks {
        first: 1,
        shared: 2,
        end: 4,
        asked: 4,
    };
    let chunk = |session: &Session| {
        fit_chunk(
            session.row(id),
            Phase::Prefill,
            10,
            &session.scheduler.groups,
        )
    };
    let kept = |session: &Session| kept_for(session.row(id), Phase::Prefill, (16, 18), 4, 4);
    assert_eq!(chunk(&session), 10);
    assert_eq!(kept(&session), None);

    if let proto::request::Request::Generation(input) = session.row_mut(id).input_mut_for_test() {
        input.transfer = true;
    }
    assert_eq!(chunk(&session), 8);
    assert_eq!(kept(&session), Some(18));
    assert_eq!(state_position(18, 4), 4);
    assert_eq!(state_position(16, 4), 3);
}

/// A handoff's continuation from inside a block holds what its import brought: the full
/// pages, the partial last page and the checkpoint of the state after the lend's tokens as its
/// table's base; with the first call's page it is settled, and its first row restores that
/// checkpoint.
#[test]
fn a_continuation_from_inside_a_block_is_settled_on_its_imported_state() {
    let state = (CacheGroupKind::State, 4);
    let mut session = serving(&[full(4), state], KvCacheConfig::default());
    let id = session.request(1, (1..=18).collect());
    if let proto::request::Request::Generation(input) = session.row_mut(id).input_mut_for_test() {
        input.lend = Some(proto::request::Lend {
            endpoint: None,
            session: 1,
            owner: 7,
            tokens: 18,
            stored: 0,
        });
    }

    // Pages 0 to 3 committed and page 4 partial, of 18 tokens; the state after 18 tokens in
    // the checkpoint of page 4; the first call's page ahead.
    let request = session.row_mut(id);
    request.set_cached_tokens_for_test(18);
    request.blocks_mut_for_test()[0] = Blocks {
        first: 0,
        shared: 4,
        end: 6,
        asked: 6,
    };
    request.blocks_mut_for_test()[1] = Blocks {
        first: 4,
        shared: 4,
        end: 5,
        asked: 5,
    };
    assert!(settled(
        session.row(id),
        &session.scheduler.groups,
        &session.scheduler.budget
    ));
    assert_eq!(restored(session.row(id), 18, 4), Some(4));
    assert_eq!(restored(session.row(id), 17, 4), None);
}

#[test]
fn a_recurrent_state_table_keeps_its_base_and_one_checkpoint_ahead() {
    let state = (CacheGroupKind::State, 4);
    let mut session = serving(&[full(4), state], KvCacheConfig::default());
    let id = session.request(1, (1..=20).collect());

    // No hit: the live block, and the first chunk of 8 tokens, which keeps the checkpoint
    // ending at token 8.
    let asks = session.scheduler.admission_requests(id);
    let live = crate::batch::cache::LIVE;
    assert_eq!(
        asks,
        [
            allocate(1, 1, live, 1),
            allocate(1, 0, 0, 3),
            allocate(1, 1, 1, 1)
        ]
    );
    session.respond(&asks, &[allocated(1), allocated(3), allocated(1)]);
    assert_eq!(session.row(id).live(), 1);
    assert!(settled(
        session.row(id),
        &session.scheduler.groups,
        &session.scheduler.budget
    ));
    session
        .row_mut(id)
        .set_status_for_test(RequestStatus::Running);

    // The chunk ran: the next one keeps the checkpoint ending at 16, asked ahead.
    session.row_mut(id).set_computed_tokens_for_test(8);
    session
        .scheduler
        .give_up_behind(id, &batch(Phase::Prefill, 8), 0);
    assert!(session.stamped().is_empty());
    assert_eq!(
        ahead(session.row(id), &session.scheduler.kv_step())[1],
        (1, 3, 1, 1)
    );
    count_asked(session.row_mut(id), 1, 3, 1);
    session.respond(&[allocate(1, 1, 3, 1)], &[allocated(1)]);
    session.row_mut(id).blocks_mut_for_test()[0].end = 5;

    // A chunk ends where the table holds its checkpoint, or short of the next boundary.
    assert!(holds_blocks_for(
        session.row(id),
        (Phase::Prefill, 8),
        &session.scheduler.groups,
        &session.scheduler.config
    ));
    assert!(!holds_blocks_for(
        session.row(id),
        (Phase::Prefill, 5),
        &session.scheduler.groups,
        &session.scheduler.config
    ));
    assert_eq!(
        fit_chunk(
            session.row(id),
            Phase::Prefill,
            12,
            &session.scheduler.groups
        ),
        11
    );
    assert_eq!(
        fit_chunk(
            session.row(id),
            Phase::Prefill,
            5,
            &session.scheduler.groups
        ),
        3
    );

    // Once the call wrote the checkpoint ahead, the base is given up.
    session.row_mut(id).set_computed_tokens_for_test(16);
    session
        .scheduler
        .give_up_behind(id, &batch(Phase::Prefill, 16), 0);
    assert_eq!(session.stamped(), [release(1, 1, 1, 1)]);
    assert_eq!(
        session.row(id).blocks_for_test()[1],
        Blocks {
            first: 3,
            shared: 3,
            end: 4,
            asked: 4
        }
    );
    // Leaving as migratable, the base the target wrote is committed with the blocks.
    session.scheduler.commit_tails(id);
    let state = session.row(id).keys_for_test()[1][3];
    let committed = session.stamped();
    assert_eq!(
        committed.len(),
        5,
        "four full blocks and the checkpoint: {committed:?}"
    );
    assert_eq!(committed[4], commit(OwnerId(1), 1, 3, state, 4));
}

/// A verification keeps its checkpoint before it learns which drafts are accepted. When it
/// rejects a draft before the boundary, the checkpoint holds the state of tokens the request
/// does not have: it is neither committed nor taken for written, so the base stays and the
/// next call that reaches the boundary finds the entry writable and keeps it again, which is
/// committed once the accepted tokens reach the boundary.
#[test]
fn a_verification_commits_its_checkpoint_once_its_accepted_tokens_reach_the_boundary() {
    let kv = KvCacheConfig {
        state_interval: std::num::NonZeroU32::new(8).unwrap(),
        ..KvCacheConfig::default()
    };
    let mut session = serving(&[full(4), (CacheGroupKind::State, 4)], kv);
    let id = session.request(1, (1..=6).collect());
    let request = session.row_mut(id);
    request.set_status_for_test(RequestStatus::Running);
    request.placement_mut_for_test()[Phase::Verify.index()] = Some(A);
    // The verification of token 7 and its draft at position 7 ran up to 8 and kept the state
    // there; the draft was rejected, so 7 tokens are computed and the corrected token 9 is
    // sampled. The full-attention table holds three blocks, the first committed; the state
    // table its committed base at boundary 4 and the checkpoint at boundary 8 ahead of it.
    request.token_ids_mut_for_test().extend([7, 9]);
    request.set_computed_tokens_for_test(7);
    let table = |shared, end| Blocks {
        first: 0,
        shared,
        end,
        asked: end,
    };
    request.set_blocks_for_test(vec![table(1, 3), table(1, 2)]);
    // Its live block and the block of the state after its one verified token.
    request.set_live_for_test(2, 2);

    let verified = batch(Phase::Verify, 8);
    session.scheduler.commit_filled(id, &verified, 0);
    session.scheduler.give_up_behind(id, &verified, 0);
    assert!(session.stamped().is_empty());
    assert_eq!(session.row(id).blocks_for_test()[1], table(1, 2));
    assert!(holds_blocks_for(
        session.row(id),
        (Phase::Verify, 1),
        &session.scheduler.groups,
        &session.scheduler.config
    ));

    // The next verification reached 8 again and its draft was accepted: 9 tokens are
    // computed. Its checkpoint is committed with the full block it filled, and the base is
    // given up.
    let request = session.row_mut(id);
    request.token_ids_mut_for_test().extend([10, 11]);
    request.set_computed_tokens_for_test(9);
    session.scheduler.commit_filled(id, &verified, 0);
    session.scheduler.give_up_behind(id, &verified, 0);
    let keys = session.row(id).keys_for_test();
    assert_eq!(
        session.stamped(),
        [
            commit(OwnerId(1), 0, 1, keys[0][1], 4),
            commit(OwnerId(1), 1, 1, keys[1][1], 4),
            release(1, 1, 0, 1),
        ]
    );
    assert_eq!(
        session.row(id).blocks_for_test()[1],
        Blocks {
            first: 1,
            shared: 2,
            end: 2,
            asked: 2
        }
    );
}

#[test]
fn drafts_are_given_up_from_the_request_with_the_fewest_tokens_left() {
    let draft = (CacheGroupKind::Draft, 4);
    let mut session = serving(&[full(4), draft], KvCacheConfig::default());
    for (id, generated) in [(1, 2), (2, 10), (3, 0)] {
        let id = session.request(id, (1..=8).collect());
        let request = session.row_mut(id);
        request.set_status_for_test(RequestStatus::Running);
        request
            .token_ids_mut_for_test()
            .extend(std::iter::repeat_n(5, generated));
        request.set_draft_tokens_for_test(8);
        request.blocks_mut_for_test()[1] = Blocks {
            first: 0,
            shared: 1,
            end: 3,
            asked: 3,
        };
        session.scheduler.running.push(id);
    }
    // Request 3 has a draft block outstanding.
    session.row_mut(RequestId(3)).blocks_mut_for_test()[1].asked = 4;

    assert_eq!(
        draft_order(
            session.scheduler.running.iter().map(|id| session.row(*id)),
            0,
            &session.scheduler.groups
        ),
        [RequestId(2), RequestId(1)]
    );
    let freed = session.scheduler.give_up_draft(RequestId(2));
    assert_eq!(freed[0], 3);
    assert_eq!(session.stamped(), [release(2, 1, 0, 3)]);
    assert_eq!(
        session.row(RequestId(2)).blocks_for_test()[1],
        Blocks::default()
    );
    assert_eq!(session.row(RequestId(2)).num_draft_tokens(), 0);
}

#[test]
fn the_write_policy_stores_full_blocks_and_windows_before_aligned_boundaries() {
    let kv = KvCacheConfig {
        boundary_interval: std::num::NonZeroU32::new(4).unwrap(),
        ..KvCacheConfig::default()
    };
    let mut session = serving(&[full(4), window(4, 4)], kv);
    let id = session.request(1, (1..=100).collect());
    let key = session.row(id).keys_for_test()[0][5];
    // A `Commit` is written with the stamp of group A, whose table held the entry.
    let commit = |class, at| runtime::Request::Commit {
        owner: OwnerId(1),
        class,
        at,
        key,
        tokens: 4,
        after: vec![(A, 1)],
    };
    let store = |tier| runtime::Request::Store {
        group: A,
        keys: vec![key],
        tier,
    };
    let policy = |session: &Session, asked: &runtime::Request, response: &Completion| {
        let scheduler = &session.scheduler;
        let holder = scheduler.requests.get(&id);
        let response = (asked, response);
        let budget = &scheduler.budget;
        scheduler
            .kv
            .write_policy(response, holder, &scheduler.groups, budget)
    };

    assert_eq!(
        policy(&session, &commit(0, 5), &Completion::Committed),
        Some(store(Tier::Host))
    );
    assert_eq!(
        policy(&session, &commit(0, 5), &Completion::Duplicate),
        None
    );
    // A window block is stored only before a boundary of 16 blocks... of 4 tokens: block 15
    // ends at 64; block 14 lies outside the window of 4 tokens before it; the last boundary
    // a reissue reuses, 96, ends block 23.
    assert_eq!(
        policy(&session, &commit(1, 15), &Completion::Committed),
        Some(store(Tier::Host))
    );
    assert_eq!(
        policy(&session, &commit(1, 14), &Completion::Committed),
        None
    );
    assert_eq!(
        policy(&session, &commit(1, 23), &Completion::Committed),
        Some(store(Tier::Host))
    );

    // A host copy is stored on to the remote store only when the deployment has one.
    let stored = Completion::Stored { keys: Vec::new() };
    assert_eq!(policy(&session, &store(Tier::Host), &stored), None);
    let kv = KvCacheConfig {
        mooncake: Some(storage::connector::Settings {
            master: "master:1".parse().unwrap(),
            metadata: storage::connector::Metadata::P2pHandshake,
            transport: storage::connector::Transport::Tcp,
            device: String::new(),
            segment_gib: 0,
            events: None,
        }),
        ..KvCacheConfig::default()
    };
    session.scheduler.groups[0].capacity_mut().kv_cache = Some(kv);
    assert_eq!(
        policy(&session, &store(Tier::Host), &stored),
        Some(store(Tier::Remote))
    );
}

#[test]
fn an_admission_needs_its_first_chunk_or_what_its_prompt_needs_in_chunks() {
    // SD §7.2: blocks of 64 tokens, a 1000-token prompt and chunks of 512.
    let mut session = serving(&[full(64), window(128, 64)], KvCacheConfig::default());
    session
        .scheduler
        .tune(|tuning| tuning.chunked_prefill_size = std::num::NonZeroUsize::new(512));
    let id = session.request(1, (1..=1000).collect());

    // Without a hit: every block of the full class, and of the window what a chunk's window
    // and query span: 16 + min(16, ceil(640 / 64) + 1).
    assert_eq!(session.scheduler.units_alone(session.row(id))[0], 16 + 11);
    assert_eq!(
        session.scheduler.units_needed(session.row(id), 0)[0],
        16 + 11
    );

    // A hit of 896 tokens leaves 2 blocks after the prefix, the first chunk's and one more.
    assert_eq!(
        session.scheduler.units_needed(session.row(id), 896)[0],
        3 + 3
    );
}

#[test]
fn an_encoder_output_is_pinned_where_cached_and_else_allocated_and_committed_once_encoded() {
    let mut session = layout(&[full(4)], KvCacheConfig::default(), 14);
    let id = session.request(1, vec![1, 2, 3]);
    let image = proto::request::ImageInput {
        digest: [9; 32],
        encoded: Vec::new(),
        position: 1,
        num_positions: 1,
        encoders: vec![proto::request::ImageEncoderInput {
            encoder: proto::request::ImageEncoder::Vision,
            num_cache_tokens: Some(32),
            max_cache_tokens: None,
            height: None,
            width: None,
        }],
    };
    if let proto::request::Request::Generation(input) = session.row_mut(id).input_mut_for_test() {
        input.multimodal_inputs.images = vec![image];
    }
    // SD §4.3: the output's key covers the image's digest, and no draw.
    let mut inputs = Digest::new(b"image-encoding");
    inputs.bytes(&[9; 32]);
    inputs.number(0);
    let key = Key(encoder_output("vision_features", "", &inputs.finish()));
    let encodings = session.scheduler.kv.encodings_of(session.row(id));
    assert_eq!(encodings, [(key, None)]);
    *session.row_mut(id).encodings_mut_for_test() = encodings;

    // Not cached: allocated at its input's position, 32 rows of 64 KiB in 1 MiB units.
    let encoder = |asks: Vec<runtime::Request>| -> Vec<runtime::Request> {
        let class =
            |ask: &runtime::Request| super::super::span(ask).and_then(|(_, class, _)| class);
        asks.into_iter()
            .filter(|ask| class(ask) == Some(1))
            .collect()
    };
    let asks = session.scheduler.admission_requests(id);
    assert_eq!(encoder(asks), [sized(1, 1, 0, 2)]);

    // Cached on the device: pinned; a pin that finds nothing allocates it at once.
    session.list(&[(key, 1, DEVICE)]);
    let asks = encoder(session.scheduler.admission_requests(id));
    assert_eq!(asks, [pin(1, 1, 0, &[key])]);
    assert_eq!(session.respond(&asks, &[pinned(0)]), [sized(1, 1, 0, 2)]);
    assert_eq!(session.row(id).encodings_for_test()[0].1, None);

    // The encode computed it: it is committed under its key, its rows as tokens, and held.
    let mut encoded = batch(Phase::VisionEncode, 0);
    encoded.media.push(crate::batch::MediaRow {
        request: id,
        slot: 1,
        conditioning: Vec::new(),
        media: Vec::new(),
        step: 0,
        steps: 0,
        seed: 0,
        width: 0,
        height: 0,
        frames: 0,
        rounds: 0,
        unit: 0,
        rank: None,
        image: None,
        results: vec![0],
        reads: 0,
    });
    session.scheduler.commit_encoding(id, &encoded, 0);
    assert_eq!(session.stamped(), [commit(OwnerId(1), 1, 0, key, 32)]);
    assert_eq!(session.row(id).encodings_for_test()[0].1, Some(0));
}

#[test]
fn the_admission_reserve_is_what_running_requests_need_to_their_low_watermark() {
    let mut session = serving(&[full(4)], KvCacheConfig::default());
    for (id, computed) in [(1, 10), (2, 12)] {
        let id = session.request(id, (1..=computed).collect());
        let request = session.row_mut(id);
        request.set_status_for_test(RequestStatus::Running);
        request.set_computed_tokens_for_test(computed);
        request.blocks_mut_for_test()[0] = run(0, 0, 3);
        request.blocks_mut_for_test()[0].asked = 3;
        session.scheduler.running.push(id);
    }
    // Request 1 decodes token 10 and lacks one block beyond it; request 2 decodes token 12
    // into block 3 and lacks it and one more.
    assert_eq!(session.scheduler.admission_reserve()[0], 1 + 2);
}

/// The KV decisions built alone respond to an admission from the keys its request needs and the
/// group it runs on: the leading blocks `cache` holds on the device in that group are pinned
/// as the hit, and the blocks of the first chunk after it and the low watermark are
/// allocated, for the request's owner there.
#[test]
fn the_kv_decisions_alone_pin_the_hit_and_allocate_the_first_chunk() {
    use proto::config::DEFAULT_PREFETCH_MIN_TOKENS;

    use super::super::super::Budget;
    use super::super::super::tests::{KV, OWNER_A, attached};
    use super::super::tests::kv;

    // Group A keeps one full-attention cache group of 2-token blocks, which prefixes are
    // cached in; the request prefills and decodes there.
    let (mut kv, mut groups) = kv(4096);
    groups[0].capacity_mut().cache_groups = vec![full(2)];
    groups[0].capacity_mut().kv_cache = Some(KvCacheConfig {
        prefix_caching: true,
        ..KvCacheConfig::default()
    });
    let mut request = attached(&[(A, OWNER_A, 3)]);
    request.placement_mut_for_test()[Phase::Prefill.index()] = Some(A);
    *request.token_ids_mut_for_test() = (1..=9).collect();
    request.set_prompt_tokens_for_test(9);
    *request.keys_mut_for_test() = kv.keys_of(&request, &groups);
    let keys = request.keys_for_test()[0].clone();
    assert_eq!(keys.len(), 4, "the complete blocks of nine tokens");

    // The buffer pool lists the first three blocks on group A's device.
    let listing = keys[..3]
        .iter()
        .map(|&key| (key, KV, 2, DEVICE, 1, 0))
        .collect();
    kv.submitted(&runtime::Request::List);
    let listed = (&runtime::Request::List, None);
    let completion = Completion::Listing { keys: listing };
    kv.learn(listed, None, &completion, &groups);

    let config = SchedulerConfig::default();
    let budget = Budget {
        revision: 0,
        tokens: 64,
        calls: 8,
        chunk: 64,
        queued: None,
        prefix_caching: true,
        host_tier: true,
        copy_budget: 0,
        state_blocks: 1,
    };
    let step = super::super::Step {
        groups: &groups,
        config: &config,
        budget: &budget,
        prefetch_min_tokens: DEFAULT_PREFETCH_MIN_TOKENS,
    };
    assert_eq!(kv.expected(&request, &groups, &budget), 6);
    let asks = kv.admission_requests(&mut request, &step);
    assert_eq!(
        asks,
        [
            pin(OWNER_A.0, KV, 0, &keys[..3]),
            allocate(OWNER_A.0, KV, 3, 3)
        ]
    );
    // The table holds nothing until the responses arrive, and asked for six positions.
    assert_eq!(request.num_cached_tokens(), 6);
    let asked = Blocks {
        first: 0,
        shared: 0,
        end: 0,
        asked: 6,
    };
    assert_eq!(request.blocks_for_test()[0], asked);
}
