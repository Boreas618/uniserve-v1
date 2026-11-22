//! The scheduler's end of its queue pair, over a real `storage::QueuePair` whose buffer pool end
//! the tests play by hand: they read the records the scheduler wrote and write completions.
//! The executor is a recording double of the [`Executor`] interface.

use std::collections::BTreeMap;
use std::num::NonZeroUsize;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use crate::batch::cache::ContextPolicy;
use crate::batch::{Numerics, Shape, StepMode};
use arc_swap::ArcSwap;
use crossbeam_channel::{Receiver, Sender};
use proto::config::{SchedulerConfig, Tuning, WorkerGroupConfig};
use proto::request::{GenerationLimits, GenerationRequest};
use storage::runtime::{self, Class, Completion, GroupId, Medium, OwnerId, Region};
use storage::{Key, QueuePair};

use super::kv::{Cached, DEVICE};
use super::{
    Blocks, Capacity, Executor, Message, Output, Request, RequestStatus, Scheduler, WorkerGroup,
};

pub(super) const A: GroupId = GroupId(0);
pub(super) const B: GroupId = GroupId(1);

/// The class of KV blocks, one unit each, in a region of each group's own memory.
pub(super) const KV: u8 = 0;
/// A sized class both groups take from one region: a product one group writes and the other
/// reads.
pub(super) const PRODUCT: u8 = 1;

/// The owners of request 1: one on each group, in slot rows 3 and 4.
pub(super) const OWNER_A: OwnerId = OwnerId(10);
const OWNER_B: OwnerId = OwnerId(11);

/// What the executor was passed.
#[derive(Default)]
struct Recorded {
    stamps: Vec<(GroupId, runtime::Request)>,
    maps: Vec<(
        GroupId,
        u32,
        runtime::RequestId,
        runtime::Request,
        Completion,
    )>,
}

struct Recording(Arc<Mutex<Recorded>>);

impl Executor for Recording {
    fn submit(&self, _: crate::batch::Batch) {}

    fn map(
        &self,
        group: GroupId,
        slot: u32,
        id: runtime::RequestId,
        request: runtime::Request,
        completion: Completion,
    ) {
        let mut recorded = self.0.lock().unwrap();
        recorded.maps.push((group, slot, id, request, completion));
    }

    fn stamp(&self, group: GroupId, requests: Vec<runtime::Request>) {
        let mut recorded = self.0.lock().unwrap();
        recorded
            .stamps
            .extend(requests.into_iter().map(|request| (group, request)));
    }
}

/// A scheduler of two groups on its queue pair, and the buffer pool's end of that queue pair.
pub(super) struct Bench {
    pub(super) scheduler: Scheduler,
    pub(super) pool: QueuePair,
    executor: Arc<Mutex<Recorded>>,
}

/// The bench of [`built`] over groups A and B, both as [`capacity`] states them, once the
/// scheduler's startup `List` was responded to with an empty `Listing`: each case starts with an
/// empty cache and nothing outstanding.
pub(super) fn bench(ring_bytes: usize) -> Bench {
    let groups = configs().into_iter().map(|config| (config, capacity()));
    let config = SchedulerConfig::default();
    let Ok(mut bench) = built(ring_bytes, config, groups.collect()) else {
        panic!("the startup checks pass the bench's groups");
    };

    bench.scheduler.post().unwrap();
    let taken = bench.take();
    let [(list, runtime::Request::List)] = taken[..] else {
        panic!("the scheduler starts with a `List`: {taken:?}");
    };
    bench.complete(list, &Completion::Listing { keys: Vec::new() });
    assert_eq!(bench.responses().len(), 1);
    bench
}

/// The configurations of groups A and B: one rank each, on one host.
fn configs() -> Vec<WorkerGroupConfig> {
    WorkerGroupConfig::data_parallel(
        &["localhost".to_owned()],
        proto::config::DeviceKind::Cpu,
        2,
        1,
        2,
        BTreeMap::new(),
    )
}

/// The session of the bench's scheduler over the first `count` of groups A and B: regions
/// numbered 4 to 7 (the KV regions of groups A and B, the product region both state, the slot
/// rows), class `KV` of one-unit blocks and the sized class `PRODUCT`, which is the class of
/// trajectories too, and the capacity words of region `n` at register `2 + 3 * (n - 4)`.
fn layouts(count: usize) -> (runtime::Open, runtime::Opened) {
    let region = |name: &str, units| Region {
        name: name.to_owned(),
        tier: Medium::Device,
        space: name.to_owned(),
        unit_bytes: 1 << 20,
        part_bytes: 1 << 20,
        reserved: 1,
        units,
        limit: units,
        segments: Vec::new(),
        memory: String::new(),
    };
    let group = |id: GroupId, kv: u8| runtime::Group {
        id,
        memory: format!("memory-{}", id.0),
        slots: 3,
        regions: vec![vec![kv], vec![2]],
        receives: Vec::new(),
        parts: Vec::new(),
    };
    let class = |units| Class {
        units,
        host: None,
        tensors: [0; 32],
        encoding: [0; 32],
    };
    let layout = runtime::Open {
        oldest: runtime::VERSIONS.oldest(),
        newest: Some(runtime::VERSIONS.newest()),
        epoch: 1,
        trial: false,
        regions: vec![
            region("kv-a", 64),
            region("kv-b", 64),
            region("products", 64),
            region("slots", 16),
        ],
        classes: vec![class(1), class(0)],
        trajectory: PRODUCT,
        groups: vec![group(A, 0), group(B, 1)],
        schedulers: vec![[A, B][..count].to_vec()],
    };
    let opened = runtime::Opened {
        regions: vec![(4, 64), (5, 64), (6, 64), (7, 16)],
        segments: Vec::new(),
        limits: Vec::new(),
        registers: vec![runtime::Registers {
            completed: vec![0, 1],
            capacity: vec![(4, 2), (5, 5), (6, 8), (7, 11)],
        }],
        session: 0,
        version: None,
    };
    (layout, opened)
}

/// The session of the bench's scheduler over groups A and B, with its groups as [`capacity`]
/// states them.
pub(super) fn session() -> (runtime::Open, runtime::Opened, Vec<WorkerGroup>) {
    let (layout, opened) = layouts(2);
    let groups = configs()
        .into_iter()
        .zip(&layout.groups)
        .map(|(config, group)| WorkerGroup::new(config, capacity(), group.clone()).unwrap())
        .collect();
    (layout, opened, groups)
}

/// A scheduler of `config` over the first `groups.len()` of groups A and B, each with its
/// configuration and capacity, serving the built-in schedule, on its queue pair with rings of `ring_bytes`, and the buffer pool's end of that queue pair; or the
/// constructor's refusal. The session is [`layouts`]'.
fn built(
    ring_bytes: usize,
    config: SchedulerConfig,
    groups: Vec<(WorkerGroupConfig, Capacity)>,
) -> Result<Bench, super::Error> {
    let (layout, opened) = layouts(groups.len());
    let pool = QueuePair::create(ring_bytes, 14).unwrap();
    let engine = QueuePair::open(pool.duplicate().unwrap(), true).unwrap();

    let executor = Arc::new(Mutex::new(Recorded::default()));
    let (output, _) = crossbeam_channel::unbounded();
    let scheduler = Scheduler::new(
        config,
        GenerationLimits::default(),
        &layout,
        &opened,
        0,
        engine,
        groups,
        built_in(),
        Box::new(Recording(Arc::clone(&executor))),
        output,
        Arc::new(crate::batch::Generations::default()),
        crate::scheduler::tests::tuned(),
    )?;

    Ok(Bench {
        scheduler,
        pool,
        executor,
    })
}

pub(super) fn buckets_for(functions: &[&str], rows: u32) -> Vec<Shape> {
    let mut buckets = Vec::new();
    for &function in functions {
        match function {
            "prefill" => buckets.push(Shape::prefill(rows, 8192, StepMode::PREFILL_OUTPUT)),
            "decode" => buckets.push(Shape::decode(rows, false)),
            "verify" => buckets.push(Shape::verify(rows, rows * 4, false)),
            "encode_image" => buckets.push(Shape::encode_image(rows, 0)),
            "encode_latent" => buckets.push(Shape::host_tokens("encode_latent", rows, 0)),
            _ => {}
        }
    }
    buckets
}

pub(super) fn serve_functions(capacity: &mut Capacity, functions: &[&str]) {
    let rows = capacity.slots.max(1);
    capacity.functions = functions
        .iter()
        .map(|name| ((*name).to_owned(), capacity.slots))
        .collect();
    capacity.buckets = buckets_for(functions, rows);
    capacity.encoders.clear();
    for &function in functions {
        match function {
            "encode_image" => {
                capacity
                    .encoders
                    .insert(proto::request::ImageEncoder::Vision, function.to_owned());
            }
            "encode_latent" => {
                capacity
                    .encoders
                    .insert(proto::request::ImageEncoder::Latent, function.to_owned());
            }
            _ => {}
        }
    }
}

pub(crate) fn capacity() -> Capacity {
    Capacity {
        functions: BTreeMap::new(),
        slots: 16,
        kv_cache: None,
        cache_groups: Vec::new(),
        seeds: Vec::new(),
        buckets: Vec::new(),
        max_model_len: 4096,
        bos_token_id: 0,
        eos_token_ids: Vec::new(),
        token_history: 0,
        feature_bytes: 0,
        encoder_identity: String::new(),
        call_window: 2,
        ..Capacity::default()
    }
}

/// Request 1, a token request of three prompt tokens waiting for its admission's responses,
/// attached to the groups `attachments` names, each with its owner and slot row.
pub(super) fn attached(attachments: &[(GroupId, OwnerId, u32)]) -> Request {
    let id = proto::request::RequestId(1);
    let input = GenerationRequest {
        trace: 0,
        request_id: id,
        prompt_token_ids: vec![1, 2, 3],
        multimodal_inputs: Default::default(),
        sampling: Default::default(),
        max_und_tokens: 4,
        priority: 0,
        cache: Default::default(),
        generated_token_ids: Vec::new(),
        adapter: 0,
        transfer: false,
        lend: None,
    };
    let now = Instant::now();
    Request {
        id,
        input: input.into(),
        arrival: now,
        status: RequestStatus::WaitingForRemoteKvs,
        groups: BTreeMap::new(),
        attachments: attachments
            .iter()
            .map(|&(group, owner, slot)| (group, owner, slot, false))
            .collect(),
        scheduled: BTreeMap::new(),
        completed: BTreeMap::new(),
        early: Vec::new(),
        blocks: vec![Blocks::default(); 2],
        queued: true,
        pending: 0,
        token_ids: vec![1, 2, 3],
        num_prompt_tokens: 3,
        num_computed_tokens: 0,
        num_tokens_in_flight: 0,
        num_ingest_in_flight: 0,
        unwritten: false,
        unkeyed_state: None,
        num_cached_tokens: 0,
        num_host_tokens: 0,
        listing: 0,
        keys: Vec::new(),
        spec_token_ids: Vec::new(),
        live: 0,
        live_asked: 0,
        num_encoded_inputs: 0,
        encodings: Vec::new(),
        unpinned: Vec::new(),
        terminal: None,
        event_credit: 64,
        event_window: 64,
        draft_limit: 0,
        last_progress: now,
        wait_sum: std::time::Duration::ZERO,
        wait_start: None,
        callable: true,
        path: None,
    }
}

impl Bench {
    /// Request 1, attached to the groups `attachments` names, with live owners ([`attached`]).
    pub(super) fn attach(&mut self, attachments: &[(GroupId, OwnerId, u32)]) {
        let request = attached(attachments);
        let id = request.id;
        for &(_, owner, _) in attachments {
            self.scheduler.owners.insert(owner, id);
        }
        self.scheduler.requests.insert(id, request);
    }

    /// Every request the scheduler wrote that the buffer pool has not taken, with its number.
    pub(super) fn take(&mut self) -> Vec<(runtime::RequestId, runtime::Request)> {
        let mut record = Vec::new();
        let mut taken = Vec::new();
        while self.pool.next_request(&mut record).unwrap() {
            taken.push(runtime::Request::decode(&record).unwrap());
        }
        taken
    }

    /// Responds request `id` with `completion`.
    pub(super) fn complete(&mut self, id: runtime::RequestId, completion: &Completion) {
        let mut record = Vec::new();
        completion.encode(id, &mut record);
        assert!(self.pool.complete(&record).unwrap());
    }

    /// Every completion the scheduler applies, as it reads them.
    pub(super) fn responses(
        &mut self,
    ) -> Vec<(
        runtime::RequestId,
        Option<OwnerId>,
        runtime::Request,
        Completion,
    )> {
        let mut responses = Vec::new();
        while let Some(response) = self.scheduler.next_completion().unwrap() {
            responses.push(response);
        }
        responses
    }

    pub(super) fn stamps(&self) -> Vec<(GroupId, runtime::Request)> {
        std::mem::take(&mut self.executor.lock().unwrap().stamps)
    }

    fn maps(
        &self,
    ) -> Vec<(
        GroupId,
        u32,
        runtime::RequestId,
        runtime::Request,
        Completion,
    )> {
        std::mem::take(&mut self.executor.lock().unwrap().maps)
    }
}

pub(super) fn key(byte: u8) -> Key {
    Key([byte; 32])
}

fn allocate(owner: OwnerId, class: u8, at: u32, count: u32) -> runtime::Request {
    runtime::Request::Allocate {
        owner,
        class,
        at,
        count,
        units: if class == PRODUCT { 4 } else { 0 },
    }
}

fn release(owner: OwnerId, class: u8, at: u32, count: u32) -> runtime::Request {
    runtime::Request::Release {
        owner,
        class,
        at,
        count,
        after: Vec::new(),
    }
}

#[test]
fn each_request_gets_a_fresh_number_and_each_completion_finds_its_request_in_any_order() {
    let mut bench = bench(1024);
    let submitted = [
        runtime::Request::Evict { keys: vec![key(1)] },
        runtime::Request::Evict { keys: vec![key(2)] },
        runtime::Request::Victims {
            region: 4,
            keys: vec![key(3)],
        },
    ];
    for request in submitted.clone() {
        bench.scheduler.submit(request);
    }
    bench.scheduler.post().unwrap();

    // The buffer pool takes them in the order submitted, under rising numbers (BP §7).
    let taken = bench.take();
    let requests: Vec<_> = taken.iter().map(|(_, request)| request.clone()).collect();
    assert_eq!(requests, submitted);
    assert!(taken.windows(2).all(|pair| pair[0].0 < pair[1].0));

    // A later request's number is above every number before it.
    bench
        .scheduler
        .submit(runtime::Request::Evict { keys: vec![key(4)] });
    bench.scheduler.post().unwrap();
    let later = bench.take();
    assert_eq!(later.len(), 1);
    assert!(later[0].0 > taken[2].0);

    // Completions arrive in another order than their requests; each carries only its number.
    let responded = [
        (taken[2].0, Completion::Done),
        (later[0].0, Completion::Evicted { keys: vec![key(4)] }),
        (taken[0].0, Completion::Evicted { keys: vec![key(1)] }),
        (taken[1].0, Completion::Evicted { keys: vec![] }),
    ];
    for (id, completion) in &responded {
        bench.complete(*id, completion);
    }

    let everything: Vec<_> = taken.iter().chain(&later).cloned().collect();
    let expected: Vec<_> = responded
        .iter()
        .map(|(id, completion)| {
            let request = everything
                .iter()
                .find(|(number, _)| number == id)
                .map(|(_, request)| request.clone())
                .unwrap();
            (*id, None, request, completion.clone())
        })
        .collect();
    assert_eq!(bench.responses(), expected);
}

#[test]
fn a_full_submission_queue_holds_requests_and_merges_a_further_allocate_of_one_owner_and_class() {
    let mut bench = bench(128);
    bench.attach(&[(A, OWNER_A, 3)]);

    // Two records of 56 bytes leave 16 of the ring's 128: no room for an `Allocate` (40).
    for byte in [1, 2] {
        bench.scheduler.submit(runtime::Request::Victims {
            region: 4,
            keys: vec![key(byte)],
        });
    }
    bench.scheduler.submit(allocate(OWNER_A, KV, 0, 1));
    bench.scheduler.post().unwrap();

    // The next need of the same owner and class raises the held one's count.
    bench.scheduler.submit(allocate(OWNER_A, KV, 1, 1));
    bench.scheduler.post().unwrap();

    let taken = bench.take();
    assert_eq!(taken.len(), 2, "only the victims fit the submission queue");
    for (id, _) in &taken {
        bench.complete(*id, &Completion::Done);
    }
    assert_eq!(bench.responses().len(), 2);

    bench.scheduler.post().unwrap();
    let requests: Vec<_> = bench
        .take()
        .into_iter()
        .map(|(_, request)| request)
        .collect();
    assert_eq!(requests, [allocate(OWNER_A, KV, 0, 2)]);
}

#[test]
fn nothing_is_written_while_the_completion_queue_lacks_room_for_every_outstanding_response() {
    let mut bench = bench(256);
    bench.attach(&[(A, OWNER_A, 3)]);

    // A `Load` of one key takes 72 bytes of the submission queue. Its response may be a `Copy` of
    // that key with one run to read, one to write and one key evicted for it: a record of 108
    // bytes, 120 in the completion queue. Two responses fit its 256 bytes; a third does not.
    let load = |at| runtime::Request::Load {
        owner: OWNER_A,
        class: KV,
        at,
        keys: vec![key(at as u8)],
    };
    for at in 0..3 {
        bench.scheduler.submit(load(at));
    }
    bench.scheduler.post().unwrap();
    let taken = bench.take();
    assert_eq!(
        taken
            .iter()
            .map(|(_, request)| request.clone())
            .collect::<Vec<_>>(),
        [load(0), load(1)]
    );

    // Still no room while both are outstanding.
    bench.scheduler.post().unwrap();
    assert!(bench.take().is_empty());

    // Once a response is read, the third is written.
    bench.complete(taken[0].0, &Completion::Full { region: 4 });
    assert_eq!(bench.responses().len(), 1);
    bench.scheduler.post().unwrap();
    let requests: Vec<_> = bench
        .take()
        .into_iter()
        .map(|(_, request)| request)
        .collect();
    assert_eq!(requests, [load(2)]);
}

#[test]
fn a_stamped_request_is_written_once_every_group_holding_its_entries_stamped_it() {
    let mut bench = bench(1024);
    bench.attach(&[(A, OWNER_A, 3), (B, OWNER_B, 4)]);

    // A product block both groups map: the writer's group and the reader's stamp its release.
    bench.scheduler.submit(release(OWNER_A, PRODUCT, 0, 1));
    let mut stamps = bench.stamps();
    stamps.sort_by_key(|(group, _)| *group);
    assert_eq!(
        stamps,
        [
            (A, release(OWNER_A, PRODUCT, 0, 1)),
            (B, release(OWNER_A, PRODUCT, 0, 1))
        ]
    );

    // A KV block lies in the memory of the owner's group alone.
    bench.scheduler.submit(release(OWNER_A, KV, 0, 1));
    assert_eq!(bench.stamps(), [(A, release(OWNER_A, KV, 0, 1))]);

    // A block allocated at the position the product release frees waits behind it.
    bench.scheduler.submit(allocate(OWNER_A, PRODUCT, 0, 1));
    bench.scheduler.post().unwrap();
    assert!(bench.take().is_empty());

    let stamped = |group: GroupId, sequence, class| runtime::Request::Release {
        owner: OWNER_A,
        class,
        at: 0,
        count: 1,
        after: vec![(group, sequence)],
    };
    bench.scheduler.stamped(vec![stamped(A, 7, PRODUCT)]);
    bench.scheduler.post().unwrap();
    assert!(bench.take().is_empty(), "group B has not stamped it");

    bench
        .scheduler
        .stamped(vec![stamped(A, 8, KV), stamped(B, 3, PRODUCT)]);
    bench.scheduler.post().unwrap();
    let requests: Vec<_> = bench
        .take()
        .into_iter()
        .map(|(_, request)| request)
        .collect();
    assert_eq!(
        requests,
        [
            runtime::Request::Release {
                owner: OWNER_A,
                class: KV,
                at: 0,
                count: 1,
                after: vec![(A, 8)],
            },
            runtime::Request::Release {
                owner: OWNER_A,
                class: PRODUCT,
                at: 0,
                count: 1,
                after: vec![(A, 7), (B, 3)],
            },
            allocate(OWNER_A, PRODUCT, 0, 1),
        ]
    );
}

#[test]
fn entries_a_release_given_after_their_request_names_are_not_mapped() {
    let mut bench = bench(1024);
    bench.attach(&[(A, OWNER_A, 3)]);

    bench.scheduler.submit(allocate(OWNER_A, KV, 0, 2));
    bench.scheduler.submit(allocate(OWNER_A, PRODUCT, 0, 1));
    bench.scheduler.post().unwrap();
    let taken = bench.take();

    // Position 1 of the KV table is given up before the `Allocate` that fills it is responded to.
    bench.scheduler.submit(release(OWNER_A, KV, 1, 1));
    let kv = Completion::Allocated {
        runs: vec![(4, 9, 1), (4, 10, 1)],
        evicted: Vec::new(),
    };
    let product = Completion::Allocated {
        runs: vec![(6, 0, 4)],
        evicted: Vec::new(),
    };
    bench.complete(taken[0].0, &kv);
    bench.complete(taken[1].0, &product);

    // The KV response is dropped; the product's, whose entries the release does not name, is
    // passed to the owner's group under the owner's slot and applied.
    let responses = bench.responses();
    assert_eq!(
        responses,
        [(
            taken[1].0,
            Some(OWNER_A),
            allocate(OWNER_A, PRODUCT, 0, 1),
            product.clone()
        )]
    );
    assert_eq!(
        bench.maps(),
        [(A, 3, taken[1].0, allocate(OWNER_A, PRODUCT, 0, 1), product)]
    );
}

#[test]
fn a_completion_for_a_forgotten_owner_is_dropped_and_its_copy_given_up() {
    let mut bench = bench(1024);
    bench.attach(&[(A, OWNER_A, 0)]);

    let load = runtime::Request::Load {
        owner: OWNER_A,
        class: KV,
        at: 0,
        keys: vec![key(1)],
    };
    bench.scheduler.submit(runtime::Request::Attach {
        owner: OWNER_A,
        group: A,
    });
    bench.scheduler.submit(load);
    bench.scheduler.post().unwrap();
    let taken = bench.take();

    // The admission is returned: its owner is detached before its responses arrive.
    bench.scheduler.submit(runtime::Request::Detach {
        owner: OWNER_A,
        after: Vec::new(),
    });
    bench.stamps();

    bench.complete(taken[0].0, &Completion::Attached { slot: 3 });
    let copy = Completion::Copy {
        group: A,
        keys: vec![key(1)],
        from: vec![(9, 0, 1)],
        to: vec![(4, 2, 1)],
        evicted: Vec::new(),
        encodings: None,
        parts: Vec::new(),
    };
    bench.complete(taken[1].0, &copy);

    assert!(bench.responses().is_empty());
    assert!(bench.maps().is_empty());
    // The copy no worker will run is given up through the executor.
    assert_eq!(
        bench.stamps(),
        [(
            A,
            runtime::Request::Finish {
                copy: taken[1].0,
                ok: false,
                after: Vec::new(),
            }
        )]
    );
}

#[test]
fn the_response_to_a_copys_finish_is_mapped_and_applied_as_the_copys_result() {
    let mut bench = bench(1024);
    bench.attach(&[(A, OWNER_A, 3)]);

    let load = runtime::Request::Load {
        owner: OWNER_A,
        class: KV,
        at: 0,
        keys: vec![key(1)],
    };
    bench.scheduler.submit(load.clone());
    bench.scheduler.post().unwrap();
    let taken = bench.take();
    let [(id, _)] = taken[..] else {
        panic!("one request was written");
    };

    let copy = Completion::Copy {
        group: A,
        keys: vec![key(1)],
        from: vec![(9, 0, 1)],
        to: vec![(4, 2, 1)],
        evicted: Vec::new(),
        encodings: None,
        parts: Vec::new(),
    };
    bench.complete(id, &copy);
    assert_eq!(
        bench.responses(),
        [(id, Some(OWNER_A), load.clone(), copy.clone())]
    );
    assert_eq!(bench.maps(), [(A, 3, id, load.clone(), copy)]);

    // The executor ran the copy and returns its `Finish`, which is written as it is.
    let finish = runtime::Request::Finish {
        copy: id,
        ok: true,
        after: vec![(A, 12)],
    };
    bench.scheduler.stamped(vec![finish.clone()]);
    bench.scheduler.post().unwrap();
    let taken = bench.take();
    let [(finished, ref written)] = taken[..] else {
        panic!("one request was written");
    };
    assert_eq!(*written, finish);

    // Its response gives the loaded entries: passed to the copy's group with the `Finish`, and
    // applied as the result of the `Load`.
    bench.complete(finished, &Completion::Loaded);
    assert_eq!(
        bench.responses(),
        [(id, Some(OWNER_A), load, Completion::Loaded)]
    );
    assert_eq!(bench.maps(), [(A, 3, finished, finish, Completion::Loaded)]);
}

/// A `Finish` is written past held requests that wait for room in the completion queue, which
/// keep their order (SD §3.1): a `List` owes the whole ring and waits for every response
/// outstanding, among them the copy whose `Finish` is held, which owes until that `Finish` is
/// responded. Once it is, the `List` is written, and the request behind it once the `Listing` is
/// read.
#[test]
fn a_finish_is_written_past_requests_that_wait_for_room() {
    let mut bench = bench(1024);
    bench.attach(&[(A, OWNER_A, 3)]);

    let load = runtime::Request::Load {
        owner: OWNER_A,
        class: KV,
        at: 0,
        keys: vec![key(1)],
    };
    bench.scheduler.submit(load);
    bench.scheduler.post().unwrap();
    let [(id, _)] = bench.take()[..] else {
        panic!("one request was written");
    };
    let copy = Completion::Copy {
        group: A,
        keys: vec![key(1)],
        from: vec![(9, 0, 1)],
        to: vec![(4, 2, 1)],
        evicted: Vec::new(),
        encodings: None,
        parts: Vec::new(),
    };
    bench.complete(id, &copy);
    assert_eq!(bench.responses().len(), 1);

    // A `Tail` (which owes the full completion ring and preserves order) and an `Allocate` are
    // held when the executor returns the copy's `Finish`.
    let finish = runtime::Request::Finish {
        copy: id,
        ok: true,
        after: vec![(A, 12)],
    };
    let tail = runtime::Request::Tail {
        region: 4,
        units: 0,
    };
    bench.scheduler.submit(tail.clone());
    bench.scheduler.submit(allocate(OWNER_A, KV, 1, 1));
    bench.scheduler.stamped(vec![finish.clone()]);
    bench.scheduler.post().unwrap();
    let taken = bench.take();
    let [(finished, ref written)] = taken[..] else {
        panic!("the `Finish` alone was written: {taken:?}");
    };
    assert_eq!(*written, finish);

    bench.complete(finished, &Completion::Loaded);
    assert_eq!(bench.responses().len(), 1);
    bench.scheduler.post().unwrap();
    let taken = bench.take();
    let [(tailed, ref written)] = taken[..] else {
        panic!("the `Tail` alone was written: {taken:?}");
    };
    assert_eq!(*written, tail);

    bench.complete(tailed, &Completion::Tail { keys: Vec::new() });
    assert_eq!(bench.responses().len(), 1);
    bench.scheduler.post().unwrap();
    let written: Vec<runtime::Request> = bench
        .take()
        .into_iter()
        .map(|(_, request)| request)
        .collect();
    assert_eq!(written, [allocate(OWNER_A, KV, 1, 1)]);
}

/// A read-only `List` waiting for the whole completion ring to drain must not head-of-line block
/// running requests' allocations while long-running requests (such as `Import` or `Load`) are
/// outstanding.
#[test]
fn a_list_waiting_for_room_does_not_block_other_requests() {
    let mut bench = bench(1024);
    bench.attach(&[(A, OWNER_A, 3)]);

    // Put a request in `outstanding` so `owed > 0` and a full-ring `List` cannot be posted yet.
    bench.scheduler.submit(allocate(OWNER_A, KV, 0, 1));
    bench.scheduler.post().unwrap();
    let [(first, _)] = bench.take()[..] else {
        panic!("one allocation was written");
    };

    bench.scheduler.submit(runtime::Request::List);
    bench.scheduler.submit(allocate(OWNER_A, KV, 1, 1));
    bench.scheduler.post().unwrap();
    let taken = bench.take();
    let [(second, ref written)] = taken[..] else {
        panic!("the `Allocate` behind `List` should post while `List` waits: {taken:?}");
    };
    assert_eq!(*written, allocate(OWNER_A, KV, 1, 1));

    // Once all outstanding completions return, the held `List` posts cleanly.
    bench.complete(
        first,
        &Completion::Allocated {
            runs: vec![(4, 0, 1)],
            evicted: Vec::new(),
        },
    );
    bench.complete(
        second,
        &Completion::Allocated {
            runs: vec![(4, 1, 1)],
            evicted: Vec::new(),
        },
    );
    assert_eq!(bench.responses().len(), 2);
    bench.scheduler.post().unwrap();
    let taken = bench.take();
    assert!(matches!(taken.as_slice(), [(_, runtime::Request::List)]));
}

#[test]
fn available_is_the_buffer_pools_word_less_the_units_of_allocates_not_yet_responded() {
    let mut bench = bench(1024);
    bench.attach(&[(A, OWNER_A, 3)]);

    // Region 4 (the KV region of group A): 50 units available, 3 retiring.
    bench.pool.register(2).store(50, Ordering::Release);
    bench.pool.register(3).store(3, Ordering::Release);
    // Region 6 (the products): 40 available.
    bench.pool.register(8).store(40, Ordering::Release);

    // Two KV blocks outstanding, and a held product block of 4 units.
    bench.scheduler.submit(allocate(OWNER_A, KV, 0, 2));
    bench.scheduler.post().unwrap();
    bench.scheduler.submit(allocate(OWNER_A, PRODUCT, 0, 1));
    bench.scheduler.read_capacity();

    assert_eq!(bench.scheduler.kv.available(0), 48);
    assert_eq!(bench.scheduler.kv.retiring(0), 3);
    assert_eq!(bench.scheduler.kv.available(2), 36);
}

/// The scheduler's first request is `List` (SD §4.5): what the `Listing` states it knows, and its
/// next step installs those blocks, which no request holds, as the eviction order of their region.
#[test]
fn a_scheduler_starts_by_listing_its_sessions_cached_blocks_and_orders_them() {
    let groups = configs().into_iter().map(|config| (config, capacity()));
    let Ok(mut bench) = built(1024, SchedulerConfig::default(), groups.collect()) else {
        panic!("the startup checks pass the bench's groups");
    };

    bench.scheduler.step();
    let taken = bench.take();
    let [(list, runtime::Request::List)] = taken[..] else {
        panic!("the first request written is a `List`: {taken:?}");
    };

    // Two blocks of the KV class whose device copies lie in group A's memory (region 4).
    let block = |byte| (key(byte), KV, 16, DEVICE, 1 << A.0, 0);
    let keys = vec![block(1), block(2)];
    bench.complete(list, &Completion::Listing { keys });
    bench.scheduler.step();

    let requests: Vec<_> = bench
        .take()
        .into_iter()
        .map(|(_, request)| request)
        .collect();
    let victims = runtime::Request::Victims {
        region: 4,
        keys: vec![key(1), key(2)],
    };
    assert_eq!(requests, [victims]);
}

/// The constructor refuses a deployment its workers cannot serve (SD §7.1): no group, a group
/// of token sequences without a longest sequence, encoders of weights of different identities,
/// whose outputs no one key finds (SD §4.3), and a video decoder whose units no video encoder
/// reads on the hosts that decoded them. A KV cache of fewer slots than the stated running
/// requests runs as many requests as it holds slots.
#[test]
fn the_startup_checks_refuse_a_deployment_its_workers_cannot_serve() {
    let refusal = |groups| match built(1024, SchedulerConfig::default(), groups) {
        Err(super::Error::InvalidRequest(message)) => message,
        Err(other) => panic!("refused for another cause: {other}"),
        Ok(_) => panic!("the deployment passed the startup checks"),
    };
    let serving = |function: &str| {
        let mut buckets = Vec::new();
        let mut encoders = BTreeMap::new();
        match function {
            "prefill" => buckets.push(Shape::prefill(16, 512, StepMode::PREFILL_OUTPUT)),
            "decode" => buckets.push(Shape::decode(16, false)),
            "verify" => buckets.push(Shape::verify(16, 64, false)),
            "encode_image" => {
                encoders.insert(proto::request::ImageEncoder::Vision, function.to_owned());
                buckets.push(Shape::encode_image(16, 0));
            }
            "encode_latent" => {
                encoders.insert(proto::request::ImageEncoder::Latent, function.to_owned());
                buckets.push(Shape::host_tokens(function.to_owned(), 16, 0));
            }
            _ => {}
        }
        Capacity {
            functions: BTreeMap::from([(function.to_owned(), 16)]),
            buckets,
            encoders,
            ..capacity()
        }
    };
    let [a, b] = <[WorkerGroupConfig; 2]>::try_from(configs()).unwrap();

    assert!(refusal(Vec::new()).contains("no worker group"));

    let unbounded = Capacity {
        max_model_len: 0,
        ..serving("prefill")
    };
    assert!(refusal(vec![(a.clone(), unbounded)]).contains("longest sequence"));

    // Two groups of 16 slots for the 128 running requests of the default limits run 32.
    let cached = Capacity {
        cache_groups: vec![(ContextPolicy::append(), 16)],
        ..serving("prefill")
    };
    let groups = vec![(a.clone(), cached.clone()), (b.clone(), cached)];
    let Ok(bench) = built(1024, SchedulerConfig::default(), groups) else {
        panic!("a cache of fewer slots than running requests is served");
    };
    assert_eq!(bench.scheduler.max_running_requests(), 32);

    let encoding = |identity: &str| Capacity {
        encoder_identity: identity.to_owned(),
        ..serving("encode_image")
    };
    let differing = vec![
        (a.clone(), encoding("vision-weights-a")),
        (b.clone(), encoding("vision-weights-b")),
    ];
    assert!(refusal(differing).contains("compute their encoder outputs"));
    let alike = vec![
        (a, encoding("vision-weights-a")),
        (b, encoding("vision-weights-a")),
    ];
    assert!(built(1024, SchedulerConfig::default(), alike).is_ok());
}

/// A step's budget is the step values of the snapshot it began with, lowered to what the
/// workers captured: a step's tokens and its prefill chunk at most the widest prefill bucket's
/// tokens, its calls at most the largest bucket's rows; a value the snapshot leaves unstated is
/// the ceiling's. The batches of the step name the snapshot's revision (SD §7.1;
/// the architecture documentation, step values).
#[test]
fn a_step_takes_the_step_values_it_began_with_within_the_workers_capture() {
    // Both groups prefill and captured one bucket of 8 rows and 512 tokens.
    let prefills = Capacity {
        functions: BTreeMap::from([("prefill".to_owned(), 16)]),
        buckets: vec![Shape::prefill(8, 512, StepMode::PREFILL_WRITE)],
        ..capacity()
    };
    let groups = configs()
        .into_iter()
        .map(|config| (config, prefills.clone()));
    let Ok(mut bench) = built(1024, SchedulerConfig::default(), groups.collect()) else {
        panic!("the startup checks pass both groups");
    };

    bench.scheduler.tune(|tuning| {
        tuning.revision = 7;
        tuning.max_batch = NonZeroUsize::new(4).unwrap();
        tuning.max_num_batched_tokens = NonZeroUsize::new(256);
        tuning.chunked_prefill_size = NonZeroUsize::new(64);
        tuning.max_queued_requests = NonZeroUsize::new(3);
    });
    bench.scheduler.step();
    assert_eq!(
        bench.scheduler.budget,
        super::Budget {
            revision: 7,
            tokens: 256,
            calls: 4,
            chunk: 64,
            queued: Some(3),
            prefix_caching: true,
            host_tier: true,
            copy_budget: proto::config::DEFAULT_COPY_BUDGET,
            state_blocks: 1,
            synthetic_conditional_rates: Vec::new(),
        }
    );

    // Values above the capture are lowered to it; unstated ones take the capture's.
    bench.scheduler.tune(|tuning| {
        tuning.revision = 8;
        tuning.max_batch = NonZeroUsize::new(9).unwrap();
        tuning.max_num_batched_tokens = None;
        tuning.chunked_prefill_size = NonZeroUsize::new(4096);
        tuning.max_queued_requests = None;
    });
    bench.scheduler.step();
    assert_eq!(
        bench.scheduler.budget,
        super::Budget {
            revision: 8,
            tokens: 512,
            calls: 8,
            chunk: 512,
            queued: None,
            prefix_caching: true,
            host_tier: true,
            copy_budget: proto::config::DEFAULT_COPY_BUDGET,
            state_blocks: 1,
            synthetic_conditional_rates: Vec::new(),
        }
    );
}

/// The step values a scheduler keeps beside the budget follow the snapshot from the next step
/// on: a group's queue depth and the call window it bounds, the statistics' report period, and
/// the copy budget, the synthetic acceptance rates and the cache switches the step's batches and
/// blocks are given.
#[test]
fn a_step_takes_the_groups_depths_and_the_switches_of_its_snapshot() {
    let groups = configs().into_iter().map(|config| (config, capacity()));
    let Ok(mut bench) = built(1024, SchedulerConfig::default(), groups.collect()) else {
        panic!("the startup checks pass both groups");
    };
    let named = bench.scheduler.groups[0].config.id.0.clone();
    let other = bench.scheduler.groups[1].config.queue_depth;

    bench.scheduler.tune(|tuning| {
        tuning.revision = 9;
        tuning
            .queue_depths
            .insert(named.clone(), NonZeroUsize::new(5).unwrap());
        tuning.report_period = std::time::Duration::from_millis(250);
        tuning.copy_budget = 4096;
        tuning.synthetic_conditional_rates = vec![1.0, 1.0, 0.25];
        tuning.prefix_caching = false;
        tuning.host_tier = false;
    });
    bench.scheduler.step();
    let group = &bench.scheduler.groups[0];
    assert_eq!(group.config.queue_depth, 5);
    assert_eq!(group.capacity.call_window, 5);
    assert_eq!(bench.scheduler.groups[1].config.queue_depth, other);
    assert_eq!(
        bench.scheduler.config.report_period,
        std::time::Duration::from_millis(250)
    );
    let budget = &bench.scheduler.budget;
    assert_eq!(budget.copy_budget, 4096);
    assert_eq!(budget.synthetic_conditional_rates, [1.0, 1.0, 0.25]);
    assert!(!budget.prefix_caching && !budget.host_tier);
}

/// A flush evicts every cached block the scheduler knows of by `Evict`, as many keys per record
/// as the submission queue takes (SD §2.4), whatever the requests in flight do.
#[test]
fn a_flush_evicts_every_cached_block_the_scheduler_knows_of() {
    // Rings of 2048 bytes: an `Evict` record holds at most (2040 - 13) / 32 = 63 keys. The
    // scheduler knows of 80 blocks on the host, more than one record, or one `Listing`, holds.
    let mut bench = bench(2048);
    let known: Vec<Key> = (0..80).map(key).collect();
    for &key in &known {
        let block = Cached {
            key,
            class: KV,
            tokens: 16,
            tiers: 0b010,
            groups: 0,
            pins: 0,
            last_used: 1,
            refused: None,
        };
        bench.scheduler.kv.insert(block);
    }

    let (reply, replied) = crossbeam_channel::bounded(1);
    bench.scheduler.apply(Message::Flush(reply));
    assert!(replied.try_recv().is_ok());

    // Each step writes what the queues have room for; the buffer pool evicts what it is named.
    let mut evicted = Vec::new();
    for _ in 0..4 {
        bench.scheduler.step();
        for (id, request) in bench.take() {
            let completion = match request {
                runtime::Request::Evict { keys } => {
                    assert!(keys.len() <= 63, "{} keys in one record", keys.len());
                    evicted.extend(keys.iter().copied());
                    Completion::Evicted { keys }
                }
                _ => Completion::Done,
            };
            bench.complete(id, &completion);
        }
    }
    evicted.sort_unstable();
    assert_eq!(evicted, known);
}

/// Runs the bench's scheduler on a thread of its own over `inbox`, its outputs sent to `output`;
/// the receiver returned responds once `run` has returned.
fn running(inbox: Receiver<Message>, output: Sender<Output>) -> Receiver<()> {
    let _ = built_in();
    let (ended, end) = crossbeam_channel::bounded(1);
    std::thread::spawn(move || {
        let mut bench = bench(1024);
        bench.scheduler.output = output;
        bench.scheduler.run(inbox);
        ended.send(()).unwrap();
    });
    end
}

/// The loop ends at `Shutdown`, and once no sender of its inbox is left, without a failure.
#[test]
fn the_loop_ends_at_shutdown_and_once_its_inbox_has_no_sender() {
    for shutdown in [true, false] {
        let (inbox, messages) = crossbeam_channel::unbounded();
        let (output, outputs) = crossbeam_channel::unbounded();
        let end = running(messages, output);

        if shutdown {
            inbox.send(Message::Shutdown).unwrap();
        } else {
            drop(inbox);
        }
        end.recv_timeout(Duration::from_secs(10)).unwrap();
        assert!(
            !outputs
                .try_iter()
                .any(|output| matches!(output, Output::Failed(_)))
        );
    }
}

/// A store to the host in flight when `Shutdown` arrives gets its grace time (BP §20): the
/// scheduler hands its copy to the workers, writes the copy's `Finish`, and stops once that is
/// responded with what was stored. A scheduler with nothing in flight stops at once.
#[test]
fn a_store_in_flight_at_shutdown_ends_before_the_scheduler_stops() {
    let mut idle = bench(1024);
    idle.scheduler.apply(Message::Shutdown);
    assert!(idle.scheduler.stopped);

    let mut bench = bench(1024);
    let store = runtime::Request::Store {
        group: A,
        keys: vec![key(1)],
        tier: Medium::Host,
    };
    bench.scheduler.submit(store.clone());
    bench.scheduler.post().unwrap();
    let [(id, _)] = bench.take()[..] else {
        panic!("the `Store` was written");
    };

    bench.scheduler.apply(Message::Shutdown);
    assert!(!bench.scheduler.stopped, "a store is in flight");

    // The buffer pool responds to the store with its copy, which the workers are passed to run.
    let copy = Completion::Copy {
        group: A,
        keys: vec![key(1)],
        from: vec![(4, 2, 1)],
        to: vec![(9, 0, 1)],
        evicted: Vec::new(),
        encodings: None,
        parts: Vec::new(),
    };
    bench.complete(id, &copy);
    bench.scheduler.step();
    assert!(
        bench
            .maps()
            .iter()
            .any(|(group, _, mapped, request, _)| *group == A
                && *mapped == id
                && *request == store),
        "the copy was passed to the workers"
    );
    assert!(!bench.scheduler.stopped, "the copy runs");

    // The workers ran it: its `Finish` is written, and its response ends the store.
    let finish = runtime::Request::Finish {
        copy: id,
        ok: true,
        after: vec![(A, 1)],
    };
    bench.scheduler.stamped(vec![finish.clone()]);
    bench.scheduler.step();
    let taken = bench.take();
    let [(finished, ref written)] = taken[..] else {
        panic!("the `Finish` was written: {taken:?}");
    };
    assert_eq!(*written, finish);
    assert!(
        !bench.scheduler.stopped,
        "the `Finish` is without a response"
    );

    bench.complete(finished, &Completion::Stored { keys: vec![key(1)] });
    bench.scheduler.step();
    assert!(bench.scheduler.stopped);
}

/// The executor's failed job outside a batch stops the scheduler at once: `run` returns, and the
/// engine is told with `Output::Failed`, which carries the executor's error.
#[test]
fn a_failed_executor_job_stops_the_loop_and_reaches_the_engine() {
    let (inbox, messages) = crossbeam_channel::unbounded();
    let (output, outputs) = crossbeam_channel::unbounded();
    let end = running(messages, output);

    let failure = "worker group 1 did not apply and stamp requests";
    inbox
        .send(Message::Failed(super::Error::Executor(failure.to_owned())))
        .unwrap();
    end.recv_timeout(Duration::from_secs(10)).unwrap();

    let failed: Vec<String> = outputs
        .try_iter()
        .filter_map(|output| match output {
            Output::Failed(error) => Some(error.to_string()),
            _ => None,
        })
        .collect();
    assert_eq!(failed, [format!("an executor failed: {failure}")]);
}

/// The modules of the built-in schedule alone, which a scheduler of the tests serves: the source
/// tree's built-in packages' module and no deployment's, with the numerics of the tests' kernels
/// ([`numerics`]).
pub(crate) fn built_in() -> (registry::Module, Option<registry::Module>, Numerics) {
    let builtins = registry::tree_builtins().expect("the built-in packages build");
    (builtins.clone(), None, numerics())
}

/// What the kernels of the tests' schedulers compute with: the numerics of the built-in packages
/// of no device slice and no kernel source, compiled for no device.
pub(crate) fn numerics() -> Numerics {
    let build = compile::Build {
        toolchain: "meta".to_owned(),
        target: "meta".to_owned(),
        device: "meta".to_owned(),
    };
    Numerics::of(&build, ("", &proto::config::Kernels::new()), None)
}

/// The step values of a scheduler of the tests, which no deployment changes: the default batch,
/// and the capture's tokens and the default chunk.
pub(crate) fn tuned() -> Arc<ArcSwap<Tuning>> {
    Arc::new(ArcSwap::from_pointee(Tuning {
        revision: 0,
        chunked_prefill_size: None,
        max_batch: NonZeroUsize::new(proto::config::DEFAULT_MAX_BATCH).unwrap(),
        max_num_batched_tokens: None,
        max_queued_requests: None,
        queue_depths: Default::default(),
        prefix_caching: true,
        host_tier: true,
        copy_budget: proto::config::DEFAULT_COPY_BUDGET,
        report_period: proto::config::DEFAULT_REPORT_PERIOD,
        watchdog_timeout: proto::config::DEFAULT_WATCHDOG_TIMEOUT,
        compare_timeout: proto::config::DEFAULT_COMPARE_TIMEOUT,
        compare_tolerance: proto::config::DEFAULT_COMPARE_TOLERANCE,
        nvtx_ranges: false,
        kv_events: Default::default(),
        starvation_timeout: proto::config::DEFAULT_STARVATION_TIMEOUT,
        prefetch_min_tokens: proto::config::DEFAULT_PREFETCH_MIN_TOKENS,
        schedule_fuel: proto::config::DEFAULT_SCHEDULE_FUEL,
        prefetch_timeout_base: proto::config::DEFAULT_PREFETCH_TIMEOUT_BASE,
        prefetch_timeout_per_ki_token: proto::config::DEFAULT_PREFETCH_TIMEOUT_PER_KI_TOKEN,
        lease: proto::config::DEFAULT_LEASE,
        boundary_interval: proto::config::DEFAULT_BOUNDARY_INTERVAL,
        state_interval: proto::config::DEFAULT_STATE_INTERVAL,
        synthetic_conditional_rates: Vec::new(),
    }))
}

impl Scheduler {
    /// Replaces the step values the scheduler's engine shares by `change` of them, as the
    /// engine's `Tune` does, and takes them as the next step begins.
    pub(crate) fn tune(&mut self, change: impl FnOnce(&mut Tuning)) {
        let mut tuning = Tuning::clone(&self.tuning.load());
        change(&mut tuning);
        self.tuning.store(Arc::new(tuning));
        self.budget = super::Budget::of(&self.tuning.load(), &self.ceilings, &self.config);
    }
}

/// A kernel generation's graphs bound the steps from the next one on (`Message::SetGraphs`): the
/// group they name forms its batches within their shapes, a step's tokens and calls stay within
/// them, a verification carries their drafts at most, and a request may ask for their candidates
/// at a position; the serving graphs' limits, given back, bound the steps again.
#[test]
fn a_generation_s_graphs_bound_the_steps_from_the_next_one_on() {
    use proto::request::SamplingParams;

    let mut bench = bench(1024);
    let scheduler = &mut bench.scheduler;
    let storage_endpoint = Some("10.0.0.1:39509".to_owned());
    scheduler.config.storage = storage_endpoint.clone();
    scheduler.groups[0].capacity.kv_cache = Some(proto::config::KvCacheConfig::default());
    scheduler.limits.features = proto::request::GenerationFeatures::all();
    scheduler.groups[0].capacity.buckets = vec![
        Shape::decode(8, true),
        Shape::prefill(8, 512, StepMode::PREFILL_GREEDY),
    ];
    let serving = Arc::new(super::GraphLimits {
        config: SchedulerConfig::default(),
        buckets: vec![(A, scheduler.groups[0].capacity.buckets.clone())],
        functions: Vec::new(),
        max_logprobs: 0,
    });
    let asking = |logprobs: u32| {
        let sampling = SamplingParams {
            return_logprobs: true,
            n_logprobs: logprobs,
            ..SamplingParams::default()
        };
        proto::request::Request::from(GenerationRequest {
            trace: 0,
            request_id: proto::request::RequestId(7),
            prompt_token_ids: vec![1; 4],
            multimodal_inputs: Default::default(),
            sampling,
            max_und_tokens: 4,
            priority: 0,
            cache: Default::default(),
            generated_token_ids: Vec::new(),
            adapter: 0,
            transfer: false,
            lend: None,
        })
    };
    let take = |scheduler: &mut Scheduler, limits: &Arc<super::GraphLimits>| {
        let (reply, replied) = crossbeam_channel::bounded(1);
        scheduler.apply(Message::SetGraphs(Arc::clone(limits), reply));
        replied.recv_timeout(Duration::from_secs(1)).unwrap();
    };
    assert!(scheduler.validate(&asking(3)).is_err());

    // The generation's graphs capture decodes of four rows and prefills of 128 tokens, with
    // verifications of two drafts and three candidates a position.
    let next = Arc::new(super::GraphLimits {
        config: SchedulerConfig {
            max_num_batched_tokens: 1024,
            draft_tokens: 2,
            ..SchedulerConfig::default()
        },
        buckets: vec![(
            A,
            vec![
                Shape::decode(4, true),
                Shape::prefill(4, 128, StepMode::PREFILL_GREEDY),
            ],
        )],
        functions: Vec::new(),
        max_logprobs: 3,
    });
    take(scheduler, &next);
    assert_eq!(scheduler.validate(&asking(3)), Ok(()));
    assert!(scheduler.validate(&asking(4)).is_err());
    assert_eq!(scheduler.ceilings.tokens, 128);
    assert_eq!(scheduler.ceilings.rows, 4);
    assert_eq!(scheduler.config.max_num_batched_tokens, 128);
    assert_eq!(scheduler.config.draft_tokens, 2);
    assert_eq!(scheduler.config.storage, storage_endpoint);
    assert_eq!(scheduler.groups[0].capacity.buckets, next.buckets[0].1);

    // The serving graphs' limits, given back, bound the steps as before.
    take(scheduler, &serving);
    assert!(scheduler.validate(&asking(3)).is_err());
    assert_eq!(scheduler.ceilings.tokens, 512);
    assert_eq!(scheduler.ceilings.rows, 8);
    assert_eq!(scheduler.config.draft_tokens, 0);
    assert_eq!(scheduler.config.storage, storage_endpoint);
}

/// Updating the shared `Tuning` snapshot and sending `Message::Retune` updates every step-scoped
/// scheduler setting immediately so the very next step observes the new limits, timeouts, fuel,
/// queue depths, and KV checkpoint intervals without waiting for a generation or epoch update.
#[test]
fn step_tuning_applies_immediately_on_retune() {
    use std::num::{NonZeroU32, NonZeroU64};

    let mut bench = bench(1024);
    let scheduler = &mut bench.scheduler;
    scheduler.groups[0].capacity.kv_cache = Some(proto::config::KvCacheConfig::default());
    scheduler.groups[0].capacity.buckets = vec![
        Shape::decode(8, true),
        Shape::prefill(8, 512, StepMode::PREFILL_GREEDY),
    ];

    let mut updated = Tuning::clone(&scheduler.tuning.load());
    updated.revision = 7;
    updated.chunked_prefill_size = NonZeroUsize::new(128);
    updated.starvation_timeout = Duration::from_secs(7);
    updated.prefetch_min_tokens = 1024;
    updated.schedule_fuel = NonZeroU64::new(50_000).unwrap();
    updated.prefetch_timeout_base = Duration::from_secs(9);
    updated.prefetch_timeout_per_ki_token = Duration::from_millis(750);
    updated.lease = Duration::from_secs(45);
    updated.boundary_interval = NonZeroU32::new(4).unwrap();
    updated.state_interval = NonZeroU32::new(8).unwrap();
    updated.queue_depths.insert(
        scheduler.groups[0].config.id.0.clone(),
        NonZeroUsize::new(4).unwrap(),
    );
    scheduler.tuning.store(Arc::new(updated));

    scheduler.apply(Message::Retune);

    assert_eq!(scheduler.budget.revision, 7);
    assert_eq!(scheduler.budget.chunk, 128);
    assert_eq!(scheduler.config.starvation_timeout, Duration::from_secs(7));
    assert_eq!(scheduler.config.prefetch_min_tokens, 1024);
    assert_eq!(
        scheduler.config.schedule_fuel,
        NonZeroU64::new(50_000).unwrap()
    );
    assert_eq!(
        scheduler.config.prefetch_timeout_base,
        Duration::from_secs(9)
    );
    assert_eq!(
        scheduler.config.prefetch_timeout_per_ki_token,
        Duration::from_millis(750)
    );
    assert_eq!(scheduler.config.lease, Duration::from_secs(45));
    assert_eq!(scheduler.groups[0].capacity.call_window, 4);
    let kv = scheduler.groups[0].capacity.kv_cache.as_ref().unwrap();
    assert_eq!(kv.boundary_interval, NonZeroU32::new(4).unwrap());
    assert_eq!(kv.state_interval, NonZeroU32::new(8).unwrap());
}

/// A `Lend` takes every entry of its owner away from the device block tables before it is
/// stamped, as a `Release` takes the entries it names: an allocation of the owner written before
/// the lend and responded to after its stamp is not mapped, so the slot the owner leaves holds
/// none of its entries and the next owner attached there maps the same positions.
#[test]
fn an_allocation_responded_after_its_owners_lend_is_stamped_is_not_mapped() {
    let mut bench = bench(1024);
    bench.attach(&[(A, OWNER_A, 3)]);
    bench.scheduler.submit(allocate(OWNER_A, KV, 0, 1));
    bench.scheduler.post().unwrap();
    let taken = bench.take();
    let [(allocation, _)] = taken[..] else {
        panic!("one request was written: {taken:?}");
    };

    let lend = runtime::Request::Lend {
        owner: OWNER_A,
        lease: 1,
        after: Vec::new(),
    };
    bench.scheduler.submit(lend.clone());
    let stamps = bench.stamps();
    assert_eq!(stamps, [(A, lend)]);

    let allocated = Completion::Allocated {
        runs: vec![(4, 9, 1)],
        evicted: Vec::new(),
    };
    bench.complete(allocation, &allocated);
    assert!(bench.responses().is_empty());
    let maps = bench.maps();
    assert!(maps.is_empty(), "{maps:?}");

    // The rank's tables of group A, fed what its executor was passed in order: the owner's
    // attachment, the lend's stamp and every map. Owner 12, attached in the slot next, maps the
    // position the lent owner's allocation named.
    let mut tables = crate::memory::tables::BlockTables::new(A, &[4, 7], &[(4, 1 << 20)]);
    let attach = |owner| runtime::Request::Attach { owner, group: A };
    let attached = Completion::Attached { slot: 3 };
    tables
        .map(3, runtime::RequestId(1), &attach(OWNER_A), &attached)
        .unwrap();
    for (_, stamped) in &stamps {
        tables.apply(stamped).unwrap();
    }
    for (_, slot, id, request, completion) in &maps {
        tables.map(*slot, *id, request, completion).unwrap();
    }

    let next = OwnerId(12);
    tables
        .map(3, runtime::RequestId(2), &attach(next), &attached)
        .unwrap();
    let reallocated = Completion::Allocated {
        runs: vec![(4, 11, 1)],
        evicted: Vec::new(),
    };
    tables
        .map(
            3,
            runtime::RequestId(3),
            &allocate(next, KV, 0, 1),
            &reallocated,
        )
        .unwrap();
    assert_eq!(tables.run(3, KV, 0), Some((4, 11, 1)));
    assert_eq!(tables.slot(OWNER_A), None);
}
